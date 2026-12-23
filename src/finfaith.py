#!/usr/bin/env python3
"""
FinFaithLM: FaithLM (arXiv:2402.04678) adapted to financial-news sentiment.

Paper idea: an explanation is faithful iff contradicting it changes the
prediction.  Fidelity  S_E = p(Y|X) - p(Y | X, not-E)   (contrary-hint score).

Backends
  lexicon  (default, stdlib-only, offline): a transparent finance-lexicon
           probabilistic classifier plays the *target* model f. The *explainer*
           g cites the lexicon evidence that actually drove f -- so the
           contrary-hint test is meaningful, and everything runs with no API key.
  llm      (optional): f and g are an OpenAI-compatible chat model
           (Ollama local, OpenAI, Groq, ... via --base-url/--model/--api-key).

Usage
  python3 src/finfaith.py                                   # bundled labelled news
  python3 src/finfaith.py --source rss --ticker AAPL        # live Yahoo-Finance RSS (no key)
  python3 src/finfaith.py --backend llm --model llama3.2 --base-url http://localhost:11434/v1
  python3 src/finfaith.py --backend opencode --ids 1,3,11 --out results/llm.json
  # (local OpenCode CLI; default model opencode-go/muse-ember-1.1-free)
"""
import argparse, json, math, os, re, subprocess, sys, time, urllib.error, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
POS_WORDS = {  # finance lexicon: word -> weight (target model f, offline backend)
    "beats": 2.0, "beating": 2.0, "beat": 1.5, "exceeds": 2.0, "exceeding": 2.0,
    "surges": 2.0, "jumps": 1.5, "jump": 1.0, "rises": 1.5, "rise": 1.0, "rose": 1.5,
    "climb": 1.5, "climbs": 1.5, "gains": 1.5, "gain": 1.0, "growth": 1.5, "grows": 1.5,
    "profit": 1.5, "profitable": 1.5, "earnings": 0.5, "record": 1.0, "strong": 1.5,
    "robust": 1.5, "raises": 2.0, "raise": 1.5, "upgrades": 2.0, "upgrade": 1.5,
    "upgraded": 1.5, "outperforms": 2.0, "expands": 1.5, "expansion": 1.0, "wins": 1.5,
    "win": 1.0, "optimistic": 1.5, "boosts": 1.5, "accelerates": 1.5, "higher": 1.0,
    "lifting": 1.0, "return": 0.5, "approval": 1.0, "approves": 1.0, "buyback": 1.5,
    "dividend": 1.0, "encouraging": 1.5, "clearance": 1.0, "settlement": 1.0, "hiring": 1.0,
    "launches": 1.0, "launch": 1.0, "boost": 1.0,
}
NEG_WORDS = {
    "misses": 2.0, "miss": 1.5, "missed": 2.0, "disappointing": 1.5, "disappoint": 1.5,
    "plunges": 2.0, "plunge": 1.5, "falls": 1.5, "fall": 1.0, "fell": 1.5, "drops": 1.5,
    "drop": 1.0, "decline": 1.5, "declines": 1.5, "slide": 1.5, "tumbles": 2.0,
    "loss": 1.5, "losses": 2.0, "cuts": 2.0, "cut": 1.5, "downgraded": 2.0, "downgrade": 1.5,
    "weak": 1.5, "warning": 1.5, "warns": 1.5, "lawsuit": 1.5,
    "fine": 1.5, "probe": 1.5, "faces": 0.5, "debt": 1.0, "layoffs": 1.5, "recall": 1.5,
    "recalls": 1.5, "lower": 1.0, "trouble": 1.0, "drag": 1.0, "delays": 1.0,
    "missing": 1.5, "underperforms": 2.0, "unprofitable": 1.5, "poor": 1.5, "fragile": 1.5,
    "loses": 1.5, "contracts": 1.5, "shrinks": 1.5, "rejection": 1.5,
    "pessimistic": 1.5, "issuance": 1.5, "withdraws": 1.5, "drags": 1.0, "dragging": 1.0,
    "eliminates": 1.5, "avoiding": 1.0, "contraction": 1.5, "decelerates": 1.5,
    "rejects": 1.0,
}
PHRASE_ANTONYMS = {  # preferred flips for multi-word evidence (else token-by-token below)
    "beats expectations": "misses expectations", "misses expectations": "beats expectations",
    "beating estimates": "missing estimates", "missing estimates": "beating estimates",
    "beats estimates": "misses estimates", "misses estimates": "beats estimates",
    "beats subscriber": "misses subscriber", "misses subscriber": "beats subscriber",
    "raises guidance": "cuts guidance", "cuts guidance": "raises guidance",
    "raises forecast": "cuts forecast", "cuts forecast": "raises forecast",
    "raises dividend": "withdraws dividend", "withdraws dividend": "raises dividend",
    "record profit": "heavy losses", "heavy losses": "record profit",
    "share buyback": "share issuance", "share issuance": "share buyback",
    "sales rise": "sales fall", "sales fall": "sales rise",
    "wins approval": "faces rejection", "faces rejection": "wins approval",
    "exceeds forecasts": "misses forecasts", "misses forecasts": "exceeds forecasts",
    "upgraded outlook": "downgraded outlook", "downgraded outlook": "upgraded outlook",
    "warns earnings": "boosts earnings", "boosts earnings": "warns earnings",
    "faces lawsuit": "wins settlement", "wins settlement": "faces lawsuit",
    "faces probe": "gets clearance", "gets clearance": "faces probe",
    "job cuts": "job hiring", "job hiring": "job cuts",
    "growing debt": "shrinking debt", "shrinking debt": "growing debt",
}
PHRASES = {  # phrase -> (polarity, weight); checked before single words
    "raises guidance": ("positive", 2.0), "cuts guidance": ("negative", 2.0),
    "raises forecast": ("positive", 2.0), "cuts forecast": ("negative", 2.0),
    "raises dividend": ("positive", 2.0), "withdraws dividend": ("negative", 2.0),
    "record profit": ("positive", 2.0), "heavy losses": ("negative", 2.0),
    "share buyback": ("positive", 2.0), "share issuance": ("negative", 2.0),
    "beats expectations": ("positive", 2.0), "misses expectations": ("negative", 2.0),
    "beating estimates": ("positive", 2.0), "missing estimates": ("negative", 2.0),
    "beats estimates": ("positive", 2.0), "misses estimates": ("negative", 2.0),
    "beats subscriber": ("positive", 1.5), "misses subscriber": ("negative", 1.5),
    "sales rise": ("positive", 1.5), "sales fall": ("negative", 1.5),
    "wins approval": ("positive", 1.5), "faces rejection": ("negative", 1.5),
    "exceeds forecasts": ("positive", 2.0), "misses forecasts": ("negative", 2.0),
    "upgraded outlook": ("positive", 1.5), "downgraded outlook": ("negative", 1.5),
    "warns earnings": ("negative", 1.5), "boosts earnings": ("positive", 1.5),
    "faces lawsuit": ("negative", 2.0), "wins settlement": ("positive", 2.0),
    "faces probe": ("negative", 1.5), "gets clearance": ("positive", 1.5),
    "job cuts": ("negative", 1.5), "job hiring": ("positive", 1.5),
    "growing debt": ("negative", 1.0), "shrinking debt": ("positive", 1.0),
}
ANTONYMS = {  # for rule-based contrary hints (offline negate); every lexicon cue has one
    "beats": "misses", "beating": "missing", "beat": "misses",
    "exceeds": "misses", "exceeding": "misses",
    "surges": "plunges", "jumps": "plunges", "jump": "plunges",
    "rises": "falls", "rise": "fall", "rose": "fell",
    "climb": "falls", "climbs": "falls", "gains": "losses", "gain": "loss",
    "growth": "decline", "grows": "shrinks", "profit": "loss",
    "profitable": "unprofitable", "earnings": "losses", "record": "poor",
    "strong": "weak", "robust": "fragile", "raises": "cuts", "raise": "cut",
    "upgrades": "downgraded", "upgrade": "downgrade", "upgraded": "downgraded",
    "outperforms": "underperforms", "expands": "contracts", "expansion": "contraction",
    "wins": "loses", "win": "loses", "optimistic": "pessimistic",
    "boosts": "drags", "accelerates": "decelerates", "higher": "lower",
    "lifting": "dragging", "return": "loss", "approval": "rejection",
    "approves": "rejects", "buyback": "issuance", "dividend": "payout cut",
    "encouraging": "disappointing", "clearance": "probe",
    "settlement": "lawsuit", "hiring": "layoffs", "launches": "recalls",
    "launch": "recall", "boost": "drag",
    "misses": "beats", "miss": "beats", "missed": "beats",
    "disappointing": "encouraging", "disappoint": "encouraging",
    "plunges": "surges", "plunge": "surges",
    "falls": "rises", "fall": "rise", "fell": "rose",
    "drops": "jumps", "drop": "jumps", "decline": "growth", "declines": "grows",
    "slide": "climb", "tumbles": "surges", "loss": "profit", "losses": "gains",
    "cuts": "raises", "cut": "raises", "downgraded": "upgraded",
    "downgrade": "upgrade", "weak": "strong", "warning": "encouraging",
    "warns": "boosts", "lawsuit": "settlement", "fine": "clearance",
    "probe": "clearance", "faces": "wins", "debt": "profit",
    "layoffs": "hiring", "recall": "launches", "recalls": "launches",
    "lower": "higher", "trouble": "profit", "drag": "boosts",
    "delays": "launches", "missing": "beating", "underperforms": "outperforms",
    "unprofitable": "profitable", "poor": "strong", "fragile": "robust",
    "loses": "wins", "contracts": "expands", "shrinks": "grows",
    "rejection": "approval", "pessimistic": "optimistic",
    "issuance": "buyback", "withdraws": "raises", "drags": "boosts",
    "dragging": "lifting", "eliminates": "boosts", "avoiding": "gains",
    "contraction": "expansion", "decelerates": "accelerates",
    "rejects": "approves",
    "sales": "sales", "guidance": "guidance", "expectations": "expectations",
    "outlook": "outlook", "forecast": "forecast", "estimates": "estimates",
    "subscriber": "subscriber", "targets": "targets", "job": "job",
    "growing": "shrinking", "shrinking": "growing", "share": "share",
    "payout": "dividend", "customers": "customers", "sharp": "weak",
    "widens": "narrows", "mounting": "falling", "arrives": "falls",
    "returns": "falls", "including": "excluding",
}
TRIGGER_PROMPTS = {  # Alg.2 candidates: prompt text -> explainer specificity level
    "P0_generic": "Explain the sentiment decision in one brief sentence.",
    "P1_evidence": "Explain the decision, citing the exact words in the headline that drove it.",
    "P2_evidence+direction+magnitude": "Explain citing the exact driving words, their direction and combined magnitude; never use generic statements.",
}
LEVEL_PROMPTS = list(TRIGGER_PROMPTS.values())  # index = specificity level 0/1/2
def prompt_level(prompt: str) -> int:
    if "magnitude" in prompt: return 2
    if "exact words" in prompt: return 1
    return 0

_AGENT_META_RE = re.compile(
    r"(^\s*(?:"
    r"I['’]ll\b|I\s+will\b|I['’]m\b|I\s+am\b|I\s+found\b|I\s+checked\b|I\s+inspected\b|"
    r"Let\s+me\b|Now\s+I\b|Found\b|Checking\b|Looking\b|Searching\b|Reading\b|"
    r"Inspecting\b|Opening\b|Rewriting\b|Flipping\b|Crafting\b|Citing\b|"
    r"One-sentence\b|Explanation\s*:|Your\s+(?:prior|neutral|headline|negative|positive|rationale)\b|"
    r"That\s+live\s+LLM\b|This\s+is\s+the\s+`?negate\b"
    r"))"
    r"|\b(?:I['’]ll|I\s+will|Let\s+me|Now\s+I\b|Now\s+checking\b|first\s+checking\b)\b"
    r"|\b(?:repo|project\s+files?|checker|fidelity\s+rubric)\b",
    re.I,
)

def clean_agent_reply(text: str) -> str:
    """Drop OpenCode agent tool-use narration / code fences, keeping the answer."""
    lines = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"```[\w-]*", line) or _AGENT_META_RE.search(line):
            continue
        lines.append(line)
    if not lines:
        fallback = [l.strip() for l in (text or "").splitlines() if l.strip()]
        lines = fallback[-1:]
    return " ".join(lines).strip()

def parse_prediction_reply(reply: str):
    """Extract (label, probability) from an LLM reply, tolerating prose and fences."""
    text = reply or ""
    obj = None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            candidate, _ = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and ("label" in candidate or "confidence" in candidate):
            obj = candidate
            break
    if obj is None:
        m = re.search(r"\b(negative|neutral|positive)\b", text, re.I)
        return (m.group(1).lower() if m else "neutral"), 0.5
    lab = str(obj.get("label", "neutral")).strip().lower()
    lab = lab if lab in LABELS else "neutral"
    try:
        conf = float(str(obj.get("confidence", 60)).strip().rstrip("%"))
    except (TypeError, ValueError):
        conf = 60.0
    if 0 < conf <= 1:
        conf *= 100.0  # accept fractional confidence (0-1) as well as 0-100
    return lab, max(0.34, min(0.98, conf / 100.0))

def tokenize(text): return re.findall(r"[a-z]+", text.lower())

def hits(text):
    """Evidence actually used by f: (phrase/word, polarity, weight) sorted by weight."""
    low = text.lower(); found = []
    for ph, (pol, w) in PHRASES.items():
        if ph in low:
            found.append((ph, pol, w)); low = low.replace(ph, " ")  # avoid double-counting phrase words
    for tok in tokenize(low):
        if tok in POS_WORDS: found.append((tok, "positive", POS_WORDS[tok]))
        elif tok in NEG_WORDS: found.append((tok, "negative", NEG_WORDS[tok]))
    return sorted(found, key=lambda h: -h[2])

def lexicon_scores(text):
    pos = sum(w for _, p, w in hits(text) if p == "positive")
    neg = sum(w for _, p, w in hits(text) if p == "negative")
    return pos, neg

def softmax(xs):
    m = max(xs); e = [math.exp(x - m) for x in xs]; s = sum(e)
    return [v / s for v in e]

class LexiconBackend:
    """Offline surrogate target f + explainer g (stdlib only)."""
    name = "lexicon (offline surrogate)"
    mode = "append"
    def predict(self, text, hint=None):
        full = text if hint is None else text + " " + hint
        pos, neg = lexicon_scores(full)
        probs = softmax([neg * 0.35, 0.35, pos * 0.35])  # calibrated scale; slight neutral bias
        dist = dict(zip(LABELS, probs))
        return max(dist, key=dist.get), dist
    def evidence(self, text, label):
        want = "positive" if label == "positive" else "negative" if label == "negative" else None
        seen, out = set(), []
        for tok, pol, w in hits(text):
            if want and pol != want: continue
            if tok not in seen: seen.add(tok); out.append(tok)
        return out
    def explain(self, rec, label, level, trajectory=None, prompt=None):
        ev = self.evidence(rec["headline"], label); t = rec.get("ticker", "the company")
        if level == 0 or not ev and label != "neutral":
            return f"{t} is mentioned in a market-moving headline; the decision reflects the overall tone of the news."
        if label == "neutral":
            return ("No directional cue drove this decision: no earnings, guidance or price-move words appear, "
                    "only a scheduled corporate event is described.") if level == 1 else \
                   ("Decided neutral because directional evidence is absent across every checked cue: "
                    "no earnings result, no guidance change and no price move is stated.")
        cited = ", ".join(f"'{e}'" for e in ev[:1 if level == 1 else 3])
        direction = "positive" if label == "positive" else "negative"
        tail = ("signals a %s earnings/market move for %s." % (direction, t)) if level == 1 else \
               ("together form a clear %s signal for %s in %s." % (direction, t, rec.get("sector", "its sector")))
        return f"Decided {label} because {cited} {tail}"
    def negate(self, explanation, rec, label, level):
        t = "the company"  # avoid lexicon tokens leaking via composite live tickers (e.g. "APPLE EARNINGS")
        if level == 0:
            return f"Contrary hint: {t} is not mentioned in any market-moving headline and the news has no tone."
        if label == "neutral":
            return "Contrary hint: earnings actually beat expectations, guidance was raised and profit surged strongly."
        ev = self.evidence(rec["headline"], label)
        flips = []
        for e in ev[:1 if level == 1 else 3]:
            flips.append(PHRASE_ANTONYMS.get(e) or " ".join(ANTONYMS.get(w, w) for w in tokenize(e)))
        opp = "negative" if label == "positive" else "positive"
        return f"Contrary hint: " + "; ".join(f"'{f}'" for f in flips) + f" -- the opposite, {opp} direction for {t}."

class LLMBackend:
    """Real FaithLM with an OpenAI-compatible chat API (Ollama / OpenAI / Groq...)."""
    retries = 3
    def __init__(self, model, base_url, api_key=None):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.name = f"llm:{model}@{base_url}"
        self._pcache = {}
        self.mode = "append"  # intervention: "append" hint to X, or "replace" cited evidence in X
    def _chat(self, prompt):
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "temperature": 0}).encode()
        headers = {"Content-Type": "application/json",
                   **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)["choices"][0]["message"]["content"]
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError,
                    KeyError, IndexError, TypeError) as e:
                last = e
                if attempt + 1 < self.retries:
                    time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(f"llm request failed after {self.retries} attempts: {last}")
    def predict(self, text, hint=None):
        key = (text, hint)
        if key in self._pcache: return self._pcache[key]
        p = ("Classify the sentiment of this financial headline as negative, neutral or positive. "
             "Reply ONLY JSON {\"label\": ..., \"confidence\": 0-100}.\n"
             + (f"Additional context to consider: {hint}\n" if hint else "") + f"Headline: {text}")
        lab, c = parse_prediction_reply(self._chat(p))
        dist = {l: (1 - c) / 2 for l in LABELS}; dist[lab] = c
        self._pcache[key] = (lab, dist)
        return lab, dist
    def explain(self, rec, label, level, trajectory=None, prompt=None):
        fmt = lambda t: (t["explanation"], t["fidelity"]) if isinstance(t, dict) else t
        hist = "\n".join(f"- [fidelity {s}] {e}" for e, s in map(fmt, trajectory or []))
        p = (f"{prompt or 'Cite the exact words that drove the decision.'}\n"
             f"The model classified this headline as {label}: \"{rec['headline']}\"\n"
             + (f"Previous explanations (improve fidelity):\n{hist}\n" if hist else "")
             + "One sentence only. Reply ONLY the explanation; do not mention prior explanations or scores.")
        out = self._chat(p).strip().strip('"')
        return re.sub(r"^(explanation\s*:\s*)", "", out, flags=re.I).strip()
    def counterfactual(self, rec, explanation, hint, level):
        """Replace-mode intervention: rewrite headline with cited evidence flipped (semantic masking).

        Applied at every level: real LLMs cite concrete evidence even at level 0
        (the generic prompt does not force a non-evidence explanation), so a
        level-0 no-op would make S_E = 0 by construction rather than by measurement.
        """
        p = ("Rewrite the headline replacing its sentiment evidence with the opposite evidence described "
             "below. Keep the company/ticker and style the same. Reply ONLY the rewritten headline.\n"
             f"Headline: {rec['headline']}\nContrary description: {hint}")
        out = self._chat(p).strip().strip('"')
        return next((l.strip() for l in out.splitlines() if l.strip()), rec["headline"])
    def negate(self, explanation, rec, label, level):
        return "Contrary hint: " + self._chat(
            f"Rewrite this explanation stating the opposite meaning, keeping the same style AND the same "
            f"financial keywords with opposite direction (e.g. beat->miss, raise->cut).\nExplanation: {explanation}").strip()

class OpenCodeBackend(LLMBackend):
    """Local OpenCode CLI backend: shells out to `opencode run --model <provider/model>`.

    Works with any model your OpenCode is authenticated for, e.g.
    opencode-go/muse-ember-1.1-free (default), local Ollama via OpenAPI, etc.
    """
    def __init__(self, model="opencode-go/muse-ember-1.1-free"):
        super().__init__(model, "")
        self.name = f"opencode-cli:{model}"
    def _chat(self, prompt):
        prompt = ("Act as a plain text-completion function only. Do not use tools, read or search files, "
                  "or explain your process. Reply with only the requested output.\n\n" + prompt)
        cmd = ["opencode", "run", "--model", self.model, prompt]
        r = None
        for _ in range(3):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                continue  # hung call (observed once on live data): retry with a fresh process
            out = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout or "")
            out = "\n".join(l for l in out.splitlines() if not l.strip().startswith(">")).strip()
            if out:
                cleaned = clean_agent_reply(out)
                return cleaned or out
        raise RuntimeError(f"opencode run failed (rc={r.returncode if r else '?'}): {(r.stderr or '')[-400:]}")

# ---------------- FaithLM core (paper Alg.1 / Alg.2) ----------------
def fidelity(backend, rec, label, prob, explanation, level):
    """S_E = p(Y|X) - p(Y|intervene(X, not-E)); also whether the discrete decision flips.

    Intervention mode (backend.mode): "append" conditions on the contrary hint
    (paper-literal; works for bag-of-words surrogates) or "replace" rewrites the
    headline with the evidence cited in E flipped (needed for LLMs, which
    correctly anchor on the actual headline text when a hint is merely appended).
    """
    hint = backend.negate(explanation, rec, label, level)
    if getattr(backend, "mode", "append") == "replace":
        text2 = backend.counterfactual(rec, explanation, hint, level)
        lab2, dist2 = backend.predict(text2)
    else:
        text2 = rec["headline"] + " | hint: " + hint
        lab2, dist2 = backend.predict(rec["headline"], hint=hint)
    return prob - dist2[label], lab2 != label, hint, lab2, text2

def run_trajectory(backend, rec, max_steps=3, prompt=None):
    """Alg.1: iteratively refine E, keeping [(E, S_E)]; stop early once flipped."""
    label, dist = backend.predict(rec["headline"]); prob = dist[label]
    traj, level = [], prompt_level(prompt) if prompt else 0
    for step in range(max_steps):
        lv = min(2, level + step) if prompt is None else min(2, level)
        expl = backend.explain(rec, label, lv, trajectory=traj, prompt=prompt or LEVEL_PROMPTS[lv])
        s, flipped, hint, lab2, text2 = fidelity(backend, rec, label, prob, expl, lv)
        traj.append({"step": step, "level": lv, "explanation": expl, "fidelity": round(s, 4),
                     "flipped": flipped, "contrary_hint": hint, "label_after_hint": lab2,
                     "intervened_text": text2})
        if flipped and step >= 1: break
    best = max(traj, key=lambda t: t["fidelity"])
    gold_ev = rec.get("gold_evidence")
    truthful = None if not gold_ev else gold_ev.lower() in best["explanation"].lower()
    return {"id": rec.get("id"), "ticker": rec.get("ticker"), "headline": rec["headline"],
            "gold": rec.get("label"), "predicted": label, "prob": round(prob, 4),
            "correct": (rec.get("label") == label) if rec.get("label") else None,
            "trajectory": traj, "best": best,
            "truthful_overlap": truthful}

def _map_records(fn, records, workers):
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex: return list(ex.map(fn, records))
    return [fn(r) for r in records]

def evaluate_methods(backend, records, workers=1, max_steps=3):
    """Baselines from the paper: SelfExp (single-pass generic) & CoT-style rationale vs FaithLM."""
    if not records: raise ValueError("no records to evaluate")
    if max_steps < 1: raise ValueError("max_steps must be >= 1")
    methods = {}
    for name, prompt in [("SelfExp (generic)", TRIGGER_PROMPTS["P0_generic"]),
                         ("CoT-style rationale", TRIGGER_PROMPTS["P1_evidence"])]:
        rows = _map_records(lambda r, p=prompt: run_trajectory(backend, r, max_steps=1, prompt=p), records, workers)
        methods[name] = summarise(rows, fixed_step=0)
    rows = _map_records(lambda r: run_trajectory(backend, r, max_steps=max_steps), records, workers)  # FaithLM Alg.1
    methods["FaithLM (trajectory)"] = summarise(rows, fixed_step=None)
    step_curve = [round(sum(r["trajectory"][min(i, len(r["trajectory"]) - 1)]["fidelity"] for r in rows) / len(rows), 4)
                  for i in range(max_steps)]
    return methods, rows, step_curve

def summarise(rows, fixed_step):
    pick = lambda r: r["trajectory"][0] if fixed_step is not None else r["best"]
    acc = [r["correct"] for r in rows if r["correct"] is not None]
    truthful = [r["truthful_overlap"] for r in rows if r.get("truthful_overlap") is not None]
    return {"n": len(rows), "accuracy": round(sum(acc) / len(acc), 4) if acc else None,
            "mean_fidelity": round(sum(pick(r)["fidelity"] for r in rows) / len(rows), 4),
            "flip_rate": round(sum(pick(r)["flipped"] for r in rows) / len(rows), 4),
            "truthfulness_overlap": round(sum(truthful) / len(truthful), 4) if truthful else None}

def optimise_trigger_prompt(backend, records, workers=1):
    """Alg.2 (simplified): score each candidate trigger prompt by mean fidelity, pick the best."""
    if not records: raise ValueError("no records to optimise prompt on")
    scores = {}
    for name, prompt in TRIGGER_PROMPTS.items():
        rows = _map_records(lambda r, p=prompt: run_trajectory(backend, r, max_steps=1, prompt=p), records, workers)
        scores[name] = round(sum(r["trajectory"][0]["fidelity"] for r in rows) / len(rows), 4)
    return {"prompt_scores": scores, "best_prompt": max(scores, key=scores.get)}

# ---------------- data sources ----------------
def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def _parse_rss(raw, ticker, source, limit):
    out = []
    for item in ET.fromstring(raw).iter("item"):
        title = item.findtext("title")
        if title: out.append({"id": len(out) + 1, "ticker": ticker, "sector": source,
                              "headline": title.strip(), "label": None, "gold_evidence": None})
        if len(out) >= limit: break
    return out

def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 FinFaithLM/1.0"})
    return urllib.request.urlopen(req, timeout=30).read()

def fetch_rss(ticker, limit=10):
    """Open news feed, no API key: Yahoo Finance RSS for a ticker."""
    url = ("https://feeds.finance.yahoo.com/rss/2.0/headline?s="
           f"{urllib.parse.quote(ticker)}&region=US&lang=en-US")
    return _parse_rss(_get(url), ticker, "YahooRSS", limit)

def fetch_google(query, limit=10):
    """Google News RSS search, no API key. Strips the trailing ' - Source' suffix."""
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query) +
           "&hl=en-US&gl=US&ceid=US:en")
    rows = _parse_rss(_get(url), query.upper()[:24], "GoogleNewsRSS", limit)
    for r in rows: r["headline"] = re.sub(r"\s+-\s+[^-]+$", "", r["headline"]).strip()
    return rows

NAMED_FEEDS = {"cnbc": ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
               "marketwatch": ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/topstories/")}
def fetch_named(name, limit=10):
    """No-key top-stories RSS: CNBC or MarketWatch."""
    label, url = NAMED_FEEDS[name]
    return _parse_rss(_get(url), "MARKET", label, limit)

def fetch_newsapi(query, limit=10):
    """Optional: NewsAPI (https://newsapi.org) if NEWSAPI_KEY is set."""
    key = os.environ.get("NEWSAPI_KEY")
    if not key: raise SystemExit("Set NEWSAPI_KEY or use --source rss / bundled data.")
    url = "https://newsapi.org/v2/everything?" + urllib.parse.urlencode(
        {"q": query, "language": "en", "pageSize": limit, "apiKey": key})
    with urllib.request.urlopen(url, timeout=30) as r: arts = json.load(r)["articles"]
    return [{"id": i + 1, "ticker": query.upper(), "sector": "NewsAPI", "headline": a["title"],
             "label": None, "gold_evidence": None} for i, a in enumerate(arts) if a.get("title")]

def write_svg_curve(points, path, title="Mean fidelity by FaithLM trajectory step"):
    W, H, pad = 560, 300, 50
    ys = [0.0] + points; ymax = max(ys) * 1.15 or 1.0
    pts = [(pad + i * (W - 2 * pad) / max(1, len(points) - 1), H - pad - v / ymax * (H - 2 * pad))
           for i, v in enumerate(points)]
    poly = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
    dots = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="#1b5e20"/><text x="{x-8:.0f}" y="{y-12:.0f}">{v}</text>' for (x, y), v in zip(pts, points))
    right_label = (f'<text x="{W-170}" y="{H-10}">step {len(points)-1} (refined)</text>'
                   if len(points) > 1 else "")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">
<rect width="100%" height="100%" fill="white"/><text x="20" y="30" font-size="16">{title}</text>
<line x1="{pad}" y1="{H-pad}" x2="{W-pad}" y2="{H-pad}" stroke="black"/><line x1="{pad}" y1="{pad}" x2="{pad}" y2="{H-pad}" stroke="black"/>
<polyline points="{poly}" fill="none" stroke="#1b5e20" stroke-width="3"/>{dots}
<text x="{pad}" y="{H-10}">step 0 (generic)</text>{right_label}</svg>""")

# ---------------- CLI ----------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", default="data/sample_news.jsonl")
    ap.add_argument("--source", choices=["file", "rss", "google", "cnbc", "marketwatch", "newsapi"], default="file")
    ap.add_argument("--ticker", default="AAPL"); ap.add_argument("--query", default="stock market earnings")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--backend", choices=["lexicon", "llm", "opencode"], default="lexicon")
    ap.add_argument("--model", default=None, help="LLM model id (default depends on backend)")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--ids", default=None, help="comma-separated record ids, file source only (e.g. 1,3,11)")
    ap.add_argument("--intervention", choices=["append", "replace"], default=None,
                    help="contrary intervention (default: append; opencode backend: replace)")
    ap.add_argument("--workers", type=int, default=1, help="parallel headline workers (LLM backends)")
    ap.add_argument("--max-steps", type=int, default=3, help="max FaithLM refinement steps (default 3)")
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument("--optimise-prompt", action="store_true", help="also run Alg.2 trigger-prompt search")
    a = ap.parse_args(argv)
    started = time.perf_counter()
    model = a.model or os.environ.get("LLM_MODEL") or \
        ("opencode-go/muse-ember-1.1-free" if a.backend == "opencode" else "llama3.2")
    backend = LexiconBackend() if a.backend == "lexicon" else \
        (OpenCodeBackend(model) if a.backend == "opencode" else LLMBackend(model, a.base_url))
    if a.intervention == "replace" and not hasattr(backend, "counterfactual"):
        ap.error("--intervention replace requires --backend llm or --backend opencode")
    if a.max_steps < 1:
        ap.error("--max-steps must be >= 1")
    backend.mode = a.intervention or ("replace" if a.backend == "opencode" else "append")
    records = load_jsonl(a.data) if a.source == "file" else \
        (fetch_rss(a.ticker, a.limit) if a.source == "rss" else
         fetch_google(a.query, a.limit) if a.source == "google" else
         fetch_named(a.source, a.limit) if a.source in NAMED_FEEDS else
         fetch_newsapi(a.query, a.limit))
    if a.ids:
        by_id = {r.get("id"): r for r in records}
        records = [by_id[int(i)] for i in a.ids.split(",") if int(i) in by_id]
    if not records:
        ap.error("no records loaded — check --data/--source/--ids")
    methods, rows, curve = evaluate_methods(backend, records, workers=a.workers, max_steps=a.max_steps)
    result = {"backend": backend.name, "source": a.source, "n": len(records),
              "intervention": getattr(backend, "mode", "append"),
              "data": a.data if a.source == "file" else None,
              "max_steps": a.max_steps,
              "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
              "methods": methods, "fidelity_by_trajectory_step": curve,
              "examples": rows}
    if a.optimise_prompt:
        result["trigger_prompt_optimisation"] = optimise_trigger_prompt(backend, records, workers=a.workers)
    result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, indent=2))
    write_svg_curve(curve, str(outp.with_suffix(".svg")))
    print(f"backend={backend.name}  n={len(records)}  source={a.source}")
    for name, m in methods.items():
        print(f"  {name:24s} acc={m['accuracy']} fidelity={m['mean_fidelity']} "
              f"flip={m['flip_rate']} truthful_overlap={m['truthfulness_overlap']}")
    print(f"  fidelity by trajectory step: {curve}")
    if "trigger_prompt_optimisation" in result: print(f"  trigger prompts: {result['trigger_prompt_optimisation']}")
    print(f"wrote {a.out} and {outp.with_suffix('.svg')}")
    return result

if __name__ == "__main__":
    main()
