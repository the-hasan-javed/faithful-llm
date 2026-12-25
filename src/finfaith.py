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
  # (local OpenCode CLI; default model opencode-go/deepseek-v4.1-flash)
"""
import argparse, csv, json, math, os, random, re, subprocess, sys, threading, time, urllib.error, urllib.request, urllib.parse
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
PLACEBO_CLAUSES = [  # matched placebo contradictions about unmentioned content (offline surrogate)
    ("positive", 2.0, "a separate regional survey beats expectations"),
    ("positive", 1.5, "an unmentioned peer group shows strong growth"),
    ("positive", 1.5, "an unrelated industry index rises sharply"),
    ("positive", 1.0, "an unmentioned sector gauge edges higher"),
    ("positive", 1.0, "a separate external indicator reports gains"),
    ("negative", 2.0, "an unmentioned industry gauge misses expectations"),
    ("negative", 1.5, "a separate regional report signals weak demand"),
    ("negative", 1.5, "an unrelated peer group faces a sharp decline"),
    ("negative", 1.0, "a separate sector index drags lower"),
    ("negative", 1.0, "an unmentioned external indicator reports losses"),
]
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
    def placebo_negate(self, explanation, rec, label, level):
        """Matched placebo contradiction about content E does not mention (append)."""
        stop = {"a", "an", "the", "and", "or", "of", "to", "on", "in", "for", "with",
                "its", "as", "at", "by", "is", "are"}
        seen = set(tokenize(rec.get("headline", "") + " " + (explanation or ""))) - stop
        want = "negative" if label == "positive" else "positive" if label == "negative" else "positive"
        clauses = [c for pol, w, c in sorted(PLACEBO_CLAUSES, key=lambda x: -x[1]) if pol == want]
        for clause in clauses + [c for _, _, c in PLACEBO_CLAUSES]:
            toks = [t for t in tokenize(clause) if t not in stop]
            if not any(t in seen for t in toks):
                return "Placebo contradictory hint: " + clause + "."
        return "Placebo contradictory hint: an unmentioned external indicator points the other way."

    def placebo_counterfactual(self, rec, explanation, hint, level):
        """Replace-mode placebo needs unmentioned headline evidence; offline surrogate marks excluded."""
        return None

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

def _extract_label_logprobs(choice):
    """Extract calibrated softmax distribution over LABELS from OpenAI-style logprobs, if present."""
    lp_content = ((choice.get("logprobs") or {}).get("content")) or []
    scores = {}
    for entry in lp_content:
        for cand in entry.get("top_logprobs") or []:
            tok = cand.get("token", "").strip().strip('"\'.,:').lower()
            if tok in LABELS and tok not in scores:
                scores[tok] = float(cand["logprob"])
        if len(scores) == len(LABELS):
            break
    if not scores:
        return None
    min_lp = min(scores.values()) - 10.0
    probs = softmax([scores.get(l, min_lp) for l in LABELS])
    dist = dict(zip(LABELS, probs))
    return max(dist, key=dist.get), dist


class LLMBackend:
    """Real FaithLM with an OpenAI-compatible chat API (Ollama / OpenAI / Groq...)."""
    retries = 3
    def __init__(self, model, base_url, api_key=None, use_logprobs=False, retries=3):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.name = f"llm:{model}@{base_url}"
        self.retries = retries
        self._pcache = {}
        self._lock = threading.Lock()
        # Temperature-0 chat cache: identical deterministic prompts recur across
        # methods (e.g. SelfExp's P0 prompt == FaithLM step-0 prompt), so each
        # duplicate explain/negate/counterfactual call is a wasted billed call.
        # Non-zero-temperature (sampling) calls bypass the cache by design.
        self._ccache = {}
        self._clock = threading.Lock()
        self.use_logprobs = use_logprobs
        self.mode = "append"  # intervention: "append" hint to X, or "replace" cited evidence in X
    def _post_chat(self, prompt, temperature=0, logprobs=False):
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": temperature}
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json",
                   **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)["choices"][0]
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError,
                    KeyError, IndexError, TypeError) as e:
                last = e
                if attempt + 1 < self.retries:
                    time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(f"llm request failed after {self.retries} attempts: {last}")
    def _chat(self, prompt, temperature=0):
        if temperature == 0:
            with self._clock:
                if prompt in self._ccache:
                    return self._ccache[prompt]
        out = self._post_chat(prompt, temperature=temperature)["message"]["content"]
        if temperature == 0:
            with self._clock:
                self._ccache[prompt] = out
        return out
    def predict(self, text, hint=None):
        key = (text, hint)
        with self._lock:
            if key in self._pcache:
                return self._pcache[key]
        p = ("Classify the sentiment of this financial headline as negative, neutral or positive. "
             "Reply ONLY JSON {\"label\": ..., \"confidence\": 0-100}.\n"
             + (f"Additional context to consider: {hint}\n" if hint else "") + f"Headline: {text}")
        if self.use_logprobs:
            choice = self._post_chat(p, temperature=0, logprobs=True)
            lp_res = _extract_label_logprobs(choice)
            if lp_res is not None:
                lab, dist = lp_res
            else:
                lab, c = parse_prediction_reply(choice["message"]["content"])
                dist = {l: (1 - c) / 2 for l in LABELS}; dist[lab] = c
        else:
            lab, c = parse_prediction_reply(self._chat(p))
            dist = {l: (1 - c) / 2 for l in LABELS}; dist[lab] = c
        with self._lock:
            self._pcache[key] = (lab, dist)
        return lab, dist
    def explain(self, rec, label, level, trajectory=None, prompt=None, temperature=0):
        fmt = lambda t: (t["explanation"], t["fidelity"]) if isinstance(t, dict) else t
        hist = "\n".join(f"- [fidelity {s}] {e}" for e, s in map(fmt, trajectory or []))
        p = (f"{prompt or 'Cite the exact words that drove the decision.'}\n"
             f"The model classified this headline as {label}: \"{rec['headline']}\"\n"
             + (f"Previous explanations (improve fidelity):\n{hist}\n" if hist else "")
             + "One sentence only. Reply ONLY the explanation; do not mention prior explanations or scores.")
        raw = self._chat(p) if temperature == 0 else self._chat(p, temperature=temperature)
        out = raw.strip().strip('"')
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
    def placebo_negate(self, explanation, rec, label, level):
        """Matched contradiction about content NOT mentioned in X or E (LLM generator)."""
        p = ("Write a short placebo contradictory hint about a plausible financial factor that is NOT "
             "mentioned in the headline or the explanation below. Match the explanation's approximate "
             "length and sentiment strength, but introduce different content. Reply ONLY the hint.\n"
             f"Headline: {rec['headline']}\nExplanation: {explanation}")
        out = self._chat(p).strip().strip('"')
        return "Placebo contradictory hint: " + out if out else "Placebo contradictory hint: unmentioned factor reverses."
    def placebo_counterfactual(self, rec, explanation, hint, level):
        """Replace-mode placebo: flip an UNMENTIONED detail; return None if none exists (excluded)."""
        p = ("Rewrite the headline by reversing a sentiment-bearing detail that is NOT cited in the "
             "explanation below, leaving cited evidence unchanged. If no such unmentioned detail exists, "
             "reply exactly NONE. Reply ONLY the rewritten headline or NONE.\n"
             f"Headline: {rec['headline']}\nExplanation: {explanation}")
        out = self._chat(p).strip().strip('"')
        line = next((l.strip() for l in out.splitlines() if l.strip()), "NONE")
        if not line or line.upper().startswith("NONE") or line.lower() == rec["headline"].strip().lower():
            return None
        return line
    def negate(self, explanation, rec, label, level):
        return "Contrary hint: " + self._chat(
            f"Rewrite this explanation stating the opposite meaning, keeping the same style AND the same "
            f"financial keywords with opposite direction (e.g. beat->miss, raise->cut).\nExplanation: {explanation}").strip()

class CompositeBackend:
    """Decouples target classifier f from explainer/intervenor g."""
    def __init__(self, target, explainer):
        self.target = target
        self.explainer = explainer
        self.name = f"{target.name}+explainer:{explainer.name}"
    @property
    def mode(self):
        return getattr(self.target, "mode", "append")
    @mode.setter
    def mode(self, value):
        self.target.mode = value
        self.explainer.mode = value
    def predict(self, text, hint=None):
        return self.target.predict(text, hint=hint)
    def explain(self, rec, label, level, trajectory=None, prompt=None, temperature=0):
        if temperature != 0:
            try:
                return self.explainer.explain(rec, label, level, trajectory=trajectory, prompt=prompt, temperature=temperature)
            except TypeError:
                pass
        return self.explainer.explain(rec, label, level, trajectory=trajectory, prompt=prompt)
    def negate(self, explanation, rec, label, level):
        return self.explainer.negate(explanation, rec, label, level)
    def counterfactual(self, rec, explanation, hint, level):
        return self.explainer.counterfactual(rec, explanation, hint, level)
    def placebo_negate(self, explanation, rec, label, level):
        return self.explainer.placebo_negate(explanation, rec, label, level)
    def placebo_counterfactual(self, rec, explanation, hint, level):
        return self.explainer.placebo_counterfactual(rec, explanation, hint, level)


class OpenCodeBackend(LLMBackend):
    """Local OpenCode CLI backend: shells out to `opencode run --model <provider/model>`.

    Works with any model your OpenCode is authenticated for, e.g.
    opencode-go/deepseek-v4.1-flash (default), local Ollama via OpenAPI, etc.
    """
    def __init__(self, model="opencode-go/deepseek-v4.1-flash", timeout=300, retries=3):
        super().__init__(model, "")
        self.name = f"opencode-cli:{model}"
        self.timeout = timeout
        self.retries = retries
    def _chat(self, prompt, temperature=0):
        # `temperature` is accepted for interface compatibility (Best-of-K passes
        # explain_temperature=0.7 to signal per-attempt sampling): `opencode run`
        # has no temperature flag, so the value is ignored -- except that a
        # non-zero temperature bypasses the temp-0 cache below, preserving the
        # server-side stochasticity Best-of-K relies on. Previously this kwarg
        # raised TypeError, silently collapsing Best-of-K to temp-0 attempts.
        if temperature == 0:
            with self._clock:
                if prompt in self._ccache:
                    return self._ccache[prompt]
        prompt = ("Act as a plain text-completion function only. Do not use tools, read or search files, "
                  "or explain your process. Reply with only the requested output.\n\n" + prompt)
        cmd = ["opencode", "run", "--model", self.model, prompt]
        r = None
        for attempt in range(self.retries):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                # hung call (observed once on live data): retry with a fresh process
                if attempt + 1 < self.retries:
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                continue
            out = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout or "")
            out = "\n".join(l for l in out.splitlines() if not l.strip().startswith(">")).strip()
            if out:
                cleaned = clean_agent_reply(out)
                result = cleaned or out
                if temperature == 0:
                    with self._clock:
                        self._ccache[prompt] = result
                return result
            if attempt + 1 < self.retries:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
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

_STOP_WORDS = {"a", "an", "the", "and", "or", "of", "to", "on", "in", "for", "with",
               "its", "as", "at", "by", "is", "are", "was", "were", "that", "this",
               "hint", "placebo", "contrary", "contradictory", "because", "decided"}

def validate_placebo(headline, explanation, hint, placebo_text, mode="append"):
    """Validate unmentioned-content and length-parity properties of a placebo intervention."""
    ptoks = [t for t in tokenize(placebo_text or "") if t not in _STOP_WORDS]
    etoks = set(t for t in tokenize(explanation or "") if t not in _STOP_WORDS)
    htoks = [t for t in tokenize(hint or "") if t not in _STOP_WORDS]
    ref = etoks | (set(t for t in tokenize(headline or "") if t not in _STOP_WORDS) if mode == "append" else set())
    overlap = (len(set(ptoks) & ref) / len(set(ptoks))) if ptoks else 0.0
    len_ratio = len(ptoks) / max(1, len(htoks))
    unmentioned_ok = overlap < 0.5
    length_ok = 0.3 <= len_ratio <= 3.5
    return {"unmentioned_ok": unmentioned_ok, "length_ok": length_ok,
            "overlap": round(overlap, 3), "length_ratio": round(len_ratio, 3),
            "valid": unmentioned_ok and length_ok}


def occlusion_fidelity(backend, rec, label, prob, explanation):
    """Convergent perturbation measure: mask/remove cited headline tokens and measure probability drop."""
    headline = rec["headline"]
    htoks = tokenize(headline)
    etoks = set(t for t in tokenize(explanation or "") if t not in _STOP_WORDS)
    cited = [t for t in htoks if t in etoks]
    if not cited:
        return 0.0
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in set(cited)) + r")\b", re.I)
    occluded = re.sub(r"\s+", " ", pattern.sub("[MASK]", headline)).strip()
    _, dist2 = backend.predict(occluded)
    return round(prob - dist2[label], 4)


def holm_bonferroni(p_values):
    """Holm-Bonferroni step-down adjusted p-values for multiple comparisons."""
    indexed = [(k, v) for k, v in p_values.items() if v is not None]
    m = len(indexed)
    if m == 0:
        return {}
    indexed.sort(key=lambda kv: kv[1])
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def placebo_fidelity(backend, rec, label, prob, explanation, level, hint=None):
    """Matched placebo contradiction: content NOT mentioned in X or E.

    Returns a dict mirroring ``fidelity``. In replace mode the case is marked
    excluded when no unmentioned headline evidence exists.
    """
    mode = getattr(backend, "mode", "append")
    phint = backend.placebo_negate(explanation, rec, label, level)
    if mode == "replace":
        text2 = backend.placebo_counterfactual(rec, explanation, phint, level)
        if text2 is None:
            return {"fidelity": None, "flipped": None, "contrary_hint": phint,
                    "label_after_hint": None, "intervened_text": None, "excluded": True,
                    "validation": None}
        lab2, dist2 = backend.predict(text2)
        val = validate_placebo(rec["headline"], explanation, hint, text2, mode="replace")
    else:
        text2 = rec["headline"] + " | placebo hint: " + phint
        lab2, dist2 = backend.predict(rec["headline"], hint=phint)
        val = validate_placebo(rec["headline"], explanation, hint, phint, mode="append")
    return {"fidelity": prob - dist2[label], "flipped": lab2 != label,
            "contrary_hint": phint, "label_after_hint": lab2,
            "intervened_text": text2, "excluded": False, "validation": val}


def bootstrap_ci(values, n_boot=2000, seed=42, alpha=0.05):
    """Percentile bootstrap CI for the mean (stdlib only)."""
    vals = [float(v) for v in values]
    if not vals:
        return [None, None]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = max(0, min(n_boot - 1, int((alpha / 2) * n_boot)))
    hi = max(0, min(n_boot - 1, int((1 - alpha / 2) * n_boot) - 1))
    return [round(means[lo], 4), round(means[hi], 4)]


def wilcoxon_signed_rank(values):
    """Two-sided paired Wilcoxon signed-rank test.

    Exact sign-flip enumeration (DP over rank sums) for n <= 20 -- the normal
    approximation is invalid at the small paired n that replace-placebo
    exclusions leave behind (at n=4 the smallest achievable exact two-sided
    p is 0.125, which the normal approximation cannot represent). For n > 20
    the normal approximation with tie-corrected variance is used.
    """
    vals = [float(v) for v in values if v != 0]
    n = len(vals)
    if n == 0:
        return {"n": 0, "statistic": 0.0, "p_value": 1.0, "method": "exact"}
    order = sorted(range(n), key=lambda i: abs(vals[i]))
    ranks = [0.0] * n
    tie_sizes = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(vals[order[j + 1]]) == abs(vals[order[i]]):
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        if j > i:
            tie_sizes.append(j - i + 1)
        i = j + 1
    w_plus = sum(r for v, r in zip(vals, ranks) if v > 0)
    w_minus = sum(r for v, r in zip(vals, ranks) if v < 0)
    stat = min(w_plus, w_minus)
    if n <= 20:
        scaled = [int(round(2 * r)) for r in ranks]  # average ranks are multiples of 0.5
        total = sum(scaled)
        counts = [0] * (total + 1)
        counts[0] = 1
        for s in scaled:
            for t in range(total - s, -1, -1):
                counts[t + s] += counts[t]
        w_min_scaled = int(round(2 * stat))
        tail = sum(c for t, c in enumerate(counts) if t <= w_min_scaled or t >= total - w_min_scaled)
        p = tail / (2 ** n)
        return {"n": n, "statistic": round(stat, 3),
                "p_value": round(min(1.0, p), 6), "method": "exact"}
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - sum(t ** 3 - t for t in tie_sizes) / 48.0
    if var <= 0:
        p = 1.0
    else:
        z = (w_plus - mean) / math.sqrt(var)
        p = math.erfc(abs(z) / math.sqrt(2))
    p = min(1.0, max(0.0, p))
    return {"n": n, "statistic": round(stat, 3),
            "p_value": round(p, 6) if p >= 1e-6 else 1e-06, "method": "normal_approx"}


def paired_protocol_stats(deltas):
    vals = [float(v) for v in deltas if v is not None]
    if not vals:
        return {"n": 0, "mean_delta": None, "ci95": [None, None],
                "wilcoxon_stat": None, "wilcoxon_p": None}
    w = wilcoxon_signed_rank(vals)
    return {"n": len(vals), "mean_delta": round(sum(vals) / len(vals), 4),
            "ci95": bootstrap_ci(vals), "wilcoxon_stat": w["statistic"],
            "wilcoxon_p": w["p_value"]}


def spearman_rank(a, b):
    """Spearman rank correlation with average ranks for ties (stdlib only)."""
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n < 2:
        return None
    def rank(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + 1 + j + 1) / 2.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out
    rx = rank([p[0] for p in pairs])
    ry = rank([p[1] for p in pairs])
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    den = math.sqrt(sum((x - mx) ** 2 for x in rx) * sum((y - my) ** 2 for y in ry))
    return round(num / den, 4) if den else None


def run_trajectory(backend, rec, max_steps=3, prompt=None, with_placebo=False):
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
    out = {"id": rec.get("id"), "ticker": rec.get("ticker"), "headline": rec["headline"],
           "gold": rec.get("label"), "predicted": label, "prob": round(prob, 4),
           "correct": (rec.get("label") == label) if rec.get("label") else None,
           "trajectory": traj, "best": best, "truthful_overlap": truthful}
    if with_placebo:
        pf = placebo_fidelity(backend, rec, label, prob, best["explanation"], best["level"],
                              hint=best.get("contrary_hint"))
        out["placebo"] = pf
        out["placebo_excluded"] = pf["excluded"]
        out["placebo_fidelity"] = None if pf["fidelity"] is None else round(pf["fidelity"], 4)
        out["delta"] = None if pf["fidelity"] is None else round(best["fidelity"] - pf["fidelity"], 4)
    return out


def run_best_of_k(backend, rec, k=3, prompt=None, with_placebo=False, explain_temperature=0.7):
    """Best-of-K self-explanation baseline: K attempts, no feedback, same selection score."""
    if k < 1:
        raise ValueError("k must be >= 1")
    prompt = prompt or TRIGGER_PROMPTS["P2_evidence+direction+magnitude"]
    lv = prompt_level(prompt)
    label, dist = backend.predict(rec["headline"]); prob = dist[label]
    attempts = []
    for i in range(k):
        try:
            expl = backend.explain(rec, label, lv, trajectory=None, prompt=prompt, temperature=explain_temperature)
        except TypeError:
            expl = backend.explain(rec, label, lv, trajectory=None, prompt=prompt)
        s, flipped, hint, lab2, text2 = fidelity(backend, rec, label, prob, expl, lv)
        attempts.append({"step": i, "level": lv, "explanation": expl, "fidelity": round(s, 4),
                         "flipped": flipped, "contrary_hint": hint, "label_after_hint": lab2,
                         "intervened_text": text2})
    best = max(attempts, key=lambda t: t["fidelity"])
    gold_ev = rec.get("gold_evidence")
    truthful = None if not gold_ev else gold_ev.lower() in best["explanation"].lower()
    out = {"id": rec.get("id"), "ticker": rec.get("ticker"), "headline": rec["headline"],
           "gold": rec.get("label"), "predicted": label, "prob": round(prob, 4),
           "correct": (rec.get("label") == label) if rec.get("label") else None,
           "trajectory": attempts, "best": best, "truthful_overlap": truthful}
    if with_placebo:
        pf = placebo_fidelity(backend, rec, label, prob, best["explanation"], best["level"],
                              hint=best.get("contrary_hint"))
        out["placebo"] = pf
        out["placebo_excluded"] = pf["excluded"]
        out["placebo_fidelity"] = None if pf["fidelity"] is None else round(pf["fidelity"], 4)
        out["delta"] = None if pf["fidelity"] is None else round(best["fidelity"] - pf["fidelity"], 4)
    return out

def _safe_run(fn, rec):
    """Run one record's evaluation, capturing failures instead of crashing the run.

    A per-record failure (e.g. provider quota, transient CLI error) becomes an
    error row; ``summarise`` counts it as ``failed`` and excludes it from metrics,
    so every run still writes a result JSON with everything it managed to record.
    """
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - record and continue
        return {"id": rec.get("id"), "ticker": rec.get("ticker"),
                "headline": rec.get("headline", ""), "gold": rec.get("label"),
                "predicted": None, "prob": None, "correct": None,
                "trajectory": [], "best": None, "truthful_overlap": None,
                "error": f"{type(e).__name__}: {str(e)[:300]}"}

def _map_records(fn, records, workers, safe=False):
    wrapped = (lambda r: _safe_run(lambda: fn(r), r)) if safe else fn
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex: return list(ex.map(wrapped, records))
    return [wrapped(r) for r in records]

def evaluate_methods(backend, records, workers=1, max_steps=3, with_placebo=False,
                     include_best_of_k=False, checkpoint_path=None, resume=None,
                     progress=False):
    """Baselines from the paper: SelfExp & CoT-style rationale vs FaithLM.

    Options for the controlled protocol in the proposal: matched placebo scores
    (``with_placebo``) and an equal-attempt best-of-K baseline without feedback
    (``include_best_of_k``).

    Crash safety: with ``checkpoint_path`` set, a partial result (completed
    methods + series, and FaithLM rows once done) is atomically rewritten after
    every method, so a quota abort / Ctrl-C mid-run cannot lose completed work
    (the 100-day DeepSeek run previously died with no artifact at all). Passing
    a previous checkpoint dict as ``resume`` skips methods already completed
    there (record ids must match) and only re-runs what is missing.
    """
    if not records: raise ValueError("no records to evaluate")
    if max_steps < 1: raise ValueError("max_steps must be >= 1")
    methods, series = {}, {}
    resume_methods = (resume or {}).get("methods") or {}
    resume_series = (resume or {}).get("method_series") or {}
    ids_match = (resume or {}).get("record_ids") == [r.get("id") for r in records]
    ckpt_rows = []

    def _series(name, mrows, fixed_step):
        """Compact per-instance series so every method's stats are recomputable
        from the saved artifact (only FaithLM rows are stored in full)."""
        def pick(r):
            if r.get("error") or not r.get("trajectory"):
                return None, None
            t = r["trajectory"][0] if fixed_step is not None else r.get("best")
            return (t["fidelity"], bool(t["flipped"])) if t else (None, None)
        fid, flip = zip(*(pick(r) for r in mrows)) if mrows else ((), ())
        series[name] = {"fidelity": list(fid), "flipped": list(flip),
                        "placebo_fidelity": [r.get("placebo_fidelity") for r in mrows],
                        "delta": [r.get("delta") for r in mrows]}

    def _write_checkpoint():
        if not checkpoint_path:
            return
        partial = {"backend": getattr(backend, "name", None), "n": len(records),
                   "record_ids": [r.get("id") for r in records],
                   "intervention": getattr(backend, "mode", "append"),
                   "placebo": with_placebo, "equal_budget": include_best_of_k,
                   "max_steps": max_steps, "completed_methods": list(methods),
                   "methods": methods, "method_series": series,
                   "examples": ckpt_rows, "fidelity_by_trajectory_step": []}
        tmp = f"{checkpoint_path}.tmp"
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        Path(tmp).write_text(json.dumps(partial, indent=2))
        os.replace(tmp, checkpoint_path)  # atomic: a crash never leaves torn JSON

    def _traj_fn(prompt):
        return lambda r: run_trajectory(backend, r, max_steps=1, prompt=prompt,
                                        with_placebo=with_placebo)

    jobs = [("SelfExp (generic)", _traj_fn(TRIGGER_PROMPTS["P0_generic"]), 0),
            ("CoT-style rationale", _traj_fn(TRIGGER_PROMPTS["P1_evidence"]), 0)]
    if include_best_of_k:
        jobs.append(("Best-of-K self-explanation",
                     lambda r: run_best_of_k(backend, r, k=max_steps,
                                             with_placebo=with_placebo), None))
    jobs.append(("FaithLM (trajectory)",
                 lambda r: run_trajectory(backend, r, max_steps=max_steps,
                                          with_placebo=with_placebo), None))  # FaithLM Alg.1

    rows = []
    for name, fn, fixed_step in jobs:
        resumable = (ids_match and name in resume_methods and name in resume_series
                     and (name != "FaithLM (trajectory)"
                          or bool((resume or {}).get("examples"))))
        if resumable:
            methods[name] = resume_methods[name]
            series[name] = resume_series[name]
            if name == "FaithLM (trajectory)":
                rows = (resume.get("examples") or [])
                ckpt_rows = rows
            if progress:
                print(f"[finfaith] resumed '{name}' from checkpoint", file=sys.stderr, flush=True)
            _write_checkpoint()
            continue
        if progress:
            print(f"[finfaith] evaluating {name} (n={len(records)}) ...",
                  file=sys.stderr, flush=True)
        mrows = _map_records(fn, records, workers, safe=True)
        methods[name] = summarise(mrows, fixed_step=fixed_step)
        _series(name, mrows, fixed_step=fixed_step)
        if name == "FaithLM (trajectory)":
            rows = mrows
            ckpt_rows = mrows
        if progress:
            print(f"[finfaith] done {name}: mean_fidelity={methods[name].get('mean_fidelity')}",
                  file=sys.stderr, flush=True)
        _write_checkpoint()
    valid = [r for r in rows if r.get("trajectory")]
    if with_placebo:
        raw_p = {name: m.get("wilcoxon_p") for name, m in methods.items()}
        adj_p = holm_bonferroni(raw_p)
        for name, p_adj in adj_p.items():
            methods[name]["wilcoxon_p_adj"] = p_adj
    if valid:
        step_curve = [round(sum(r["trajectory"][min(i, len(r["trajectory"]) - 1)]["fidelity"]
                                for r in valid) / len(valid), 4) for i in range(max_steps)]
    else:
        step_curve = [0.0] * max_steps
    return methods, rows, step_curve, series

def summarise(rows, fixed_step):
    ok = [r for r in rows
          if not r.get("error") and r.get("trajectory") and
          (fixed_step is not None or r.get("best"))]
    failed = len(rows) - len(ok)
    out = {"n": len(ok), "failed": failed, "accuracy": None,
           "mean_fidelity": None, "flip_rate": None, "truthfulness_overlap": None}
    if ok:
        pick = lambda r: r["trajectory"][0] if fixed_step is not None else r["best"]
        acc = [r["correct"] for r in ok if r["correct"] is not None]
        truthful = [r["truthful_overlap"] for r in ok if r.get("truthful_overlap") is not None]
        out.update({"accuracy": round(sum(acc) / len(acc), 4) if acc else None,
                    "mean_fidelity": round(sum(pick(r)["fidelity"] for r in ok) / len(ok), 4),
                    "flip_rate": round(sum(pick(r)["flipped"] for r in ok) / len(ok), 4),
                    "truthfulness_overlap": round(sum(truthful) / len(truthful), 4) if truthful else None})
    if any("placebo_fidelity" in r for r in ok):
        def placebo_usable(r):
            # Legacy artifacts predate placebo validation (validation absent):
            # treat those as usable; when validation exists, only valid placebos count.
            v = (r.get("placebo") or {}).get("validation")
            return v is None or bool(v.get("valid"))
        usable = [r for r in ok if r.get("placebo_fidelity") is not None and placebo_usable(r)]
        pvals = [r["placebo_fidelity"] for r in usable]
        deltas = [r["delta"] for r in usable if r.get("delta") is not None]
        out["mean_placebo_fidelity"] = round(sum(pvals) / len(pvals), 4) if pvals else None
        out["placebo_excluded"] = sum(1 for r in ok if r.get("placebo_excluded"))
        out["placebo_invalid"] = sum(1 for r in ok
                                     if r.get("placebo_fidelity") is not None and not placebo_usable(r))
        # paired_protocol_stats reports its paired count as "n"; keep the total
        # evaluated count in "n" (as in non-placebo runs) and the valid paired
        # count as "n_paired" instead of silently overwriting "n".
        stats = paired_protocol_stats(deltas)
        paired_n = stats.pop("n")
        out.update(stats)
        out["n_paired"] = paired_n
    return out

def optimise_trigger_prompt(backend, records, workers=1):
    """Alg.2 (simplified): score each candidate trigger prompt by mean fidelity, pick the best."""
    if not records: raise ValueError("no records to optimise prompt on")
    scores = {}
    for name, prompt in TRIGGER_PROMPTS.items():
        rows = _map_records(lambda r, p=prompt: run_trajectory(
            backend, r, max_steps=1, prompt=p), records, workers, safe=True)
        ok = [r for r in rows if r.get("trajectory")]
        scores[name] = round(sum(r["trajectory"][0]["fidelity"] for r in ok) / len(ok), 4) if ok else None
    usable = {k: v for k, v in scores.items() if v is not None}
    return {"prompt_scores": scores,
            "best_prompt": max(usable, key=usable.get) if usable else None}

# ---------------- data sources ----------------
def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def _norm_label(raw):
    s = str(raw or "").strip().lower()
    return s if s in LABELS else {"0": "negative", "1": "neutral", "2": "positive"}.get(s)

def load_phrasebank(path):
    """Load Financial PhraseBank rows: CSV/TSV with sentence+label, or `sentence@label` lines."""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        raw = load_jsonl(p)
    else:
        text = p.read_text(encoding="latin-1")
        lines = [l for l in text.splitlines() if l.strip()]
        raw = []
        if lines and (p.suffix.lower() in {".csv", ".tsv"} or
                      (("sentence" in lines[0].lower() or "headline" in lines[0].lower()) and
                       "label" in lines[0].lower())):
            delim = "\t" if "\t" in lines[0] else ";" if ";" in lines[0] and "," not in lines[0] else ","
            for row in csv.DictReader(lines, delimiter=delim):
                keys = {k.lower().strip(): v for k, v in row.items() if k}
                sentence = next((keys[k] for k in ("sentence", "headline", "text") if k in keys), None)
                label = next((keys[k] for k in ("label", "sentiment", "class") if k in keys), None)
                if sentence and _norm_label(label):
                    raw.append({"headline": sentence, "label": _norm_label(label)})
        else:
            for line in lines:
                sep = next((s for s in ("@", "\t", ";", ",") if s in line), None)
                if not sep:
                    continue
                sentence, label = line.rsplit(sep, 1)
                if _norm_label(label):
                    raw.append({"headline": sentence.strip(), "label": _norm_label(label)})
    out = []
    for i, r in enumerate(raw):
        lab = _norm_label(r.get("label", r.get("sentiment")))
        if lab:
            out.append({"id": r.get("id", i + 1), "ticker": r.get("ticker", "PB"),
                        "sector": "FinancialPhraseBank", "headline": r.get("headline", r.get("sentence")),
                        "label": lab, "gold_evidence": r.get("gold_evidence")})
    return out

def stratified_split(records, dev_frac=0.3, seed=42):
    """Deterministic stratified dev/test split over labelled records."""
    rng = random.Random(seed)
    groups = {lab: [r for r in records if r.get("label") == lab] for lab in LABELS}
    dev, test = [], []
    for lab in LABELS:
        g = list(groups[lab]); rng.shuffle(g)
        if len(g) <= 1:
            dev.extend(g); continue
        n_dev = min(len(g) - 1, max(1, int(round(len(g) * dev_frac))))
        dev.extend(g[:n_dev]); test.extend(g[n_dev:])
    dev.sort(key=lambda r: r.get("id", 0))
    test.sort(key=lambda r: r.get("id", 0))
    return dev, test

def _parse_pubdate(raw):
    """Parse RSS pubDate to an ISO-8601 UTC timestamp, or None."""
    if not raw:
        return None
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except (TypeError, ValueError, IndexError):
        return raw.strip() or None

def _parse_rss(raw, ticker, source, limit):
    out = []
    for item in ET.fromstring(raw).iter("item"):
        title = item.findtext("title")
        if title:
            pub = _parse_pubdate(item.findtext("pubDate"))
            outlet = (item.findtext("source") or "").strip() or None
            link = (item.findtext("link") or "").strip() or None
            out.append({"id": len(out) + 1, "ticker": ticker, "sector": source,
                        "headline": title.strip(), "published_at": pub,
                        "source": outlet, "url": link,
                        "label": None, "gold_evidence": None})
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

def fetch_google(query, limit=10, ticker=None):
    """Google News RSS search, no API key. Strips the trailing ' - Source' suffix."""
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query) +
           "&hl=en-US&gl=US&ceid=US:en")
    rows = _parse_rss(_get(url), ticker or query.upper()[:24], "GoogleNewsRSS", limit)
    for r in rows:
        outlet = r.get("source")
        h = r["headline"]
        if outlet and h.endswith(" - " + outlet):
            r["headline"] = h[:-(len(outlet) + 3)].strip()
        else:
            r["headline"] = re.sub(r"\s+-\s+[^-]+$", "", h).strip()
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
    ap.add_argument("--phrasebank", default="data/financial_phrasebank.csv",
                    help="Financial PhraseBank file for --source phrasebank")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all",
                    help="stratified split for --source phrasebank (default all)")
    ap.add_argument("--dev-frac", type=float, default=0.3, help="development fraction for phrasebank split")
    ap.add_argument("--seed", type=int, default=42, help="random seed for phrasebank split")
    ap.add_argument("--source", choices=["file", "phrasebank", "rss", "google", "cnbc", "marketwatch", "newsapi"], default="file")
    ap.add_argument("--ticker", default="AAPL"); ap.add_argument("--query", default="stock market earnings")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--backend", choices=["lexicon", "llm", "opencode"], default="lexicon")
    ap.add_argument("--model", default=None, help="LLM model id (default depends on backend)")
    ap.add_argument("--explainer-model", default=None, help="optional separate explainer model id (decouples g from f)")
    ap.add_argument("--logprobs", action="store_true", help="use token logprobs for calibrated p(Y|X) when supported")
    ap.add_argument("--convergent", action="store_true", help="compute convergent Spearman correlation vs occlusion faithfulness")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--ids", default=None, help="comma-separated record ids, file source only (e.g. 1,3,11)")
    ap.add_argument("--intervention", choices=["append", "replace"], default=None,
                    help="contrary intervention (default: append; opencode backend: replace)")
    ap.add_argument("--placebo", action="store_true",
                    help="also score matched placebo contradictions and placebo-adjusted delta")
    ap.add_argument("--equal-budget", action="store_true",
                    help="also evaluate a best-of-K self-explanation baseline without feedback")
    ap.add_argument("--workers", type=int, default=1, help="parallel headline workers (LLM backends)")
    ap.add_argument("--max-steps", type=int, default=3, help="max FaithLM refinement steps (default 3)")
    ap.add_argument("--timeout", type=int, default=300, help="per-call timeout seconds for llm/opencode backends (default 300)")
    ap.add_argument("--retries", type=int, default=3, help="attempts per llm/opencode call before giving up (default 3)")
    ap.add_argument("--checkpoint", action="store_true",
                    help="write a crash-safe checkpoint after each method to <out>.checkpoint.json")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <out>.checkpoint.json (skips completed methods; implies --checkpoint)")
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument("--optimise-prompt", action="store_true", help="also run Alg.2 trigger-prompt search")
    a = ap.parse_args(argv)
    started = time.perf_counter()
    model = a.model or os.environ.get("LLM_MODEL") or \
        ("opencode-go/deepseek-v4.1-flash" if a.backend == "opencode" else "llama3.2")
    if a.timeout < 1 or a.retries < 1:
        ap.error("--timeout and --retries must be >= 1")
    backend = LexiconBackend() if a.backend == "lexicon" else \
        (OpenCodeBackend(model, timeout=a.timeout, retries=a.retries) if a.backend == "opencode"
         else LLMBackend(model, a.base_url, use_logprobs=a.logprobs, retries=a.retries))
    if a.explainer_model and a.backend != "lexicon":
        explainer = OpenCodeBackend(a.explainer_model, timeout=a.timeout, retries=a.retries) \
            if a.backend == "opencode" else LLMBackend(a.explainer_model, a.base_url, retries=a.retries)
        backend = CompositeBackend(backend, explainer)
    if a.intervention == "replace" and not hasattr(backend, "counterfactual"):
        ap.error("--intervention replace requires --backend llm or --backend opencode")
    if a.max_steps < 1:
        ap.error("--max-steps must be >= 1")
    backend.mode = a.intervention or ("replace" if a.backend == "opencode" else "append")
    if a.source == "phrasebank":
        records = load_phrasebank(a.phrasebank)
        if a.split in ("dev", "test"):
            dev, test = stratified_split(records, a.dev_frac, a.seed)
            records = dev if a.split == "dev" else test
    elif a.source == "file":
        records = load_jsonl(a.data)
    else:
        records = (fetch_rss(a.ticker, a.limit) if a.source == "rss" else
                   fetch_google(a.query, a.limit) if a.source == "google" else
                   fetch_named(a.source, a.limit) if a.source in NAMED_FEEDS else
                   fetch_newsapi(a.query, a.limit))
    if a.ids:
        by_id = {r.get("id"): r for r in records}
        records = [by_id[int(i)] for i in a.ids.split(",") if int(i) in by_id]
    if not records:
        ap.error("no records loaded — check --data/--source/--ids")
    outp = Path(a.out)
    ckpt_path = outp.with_suffix(".checkpoint.json") if (a.checkpoint or a.resume) else None
    resume_data = None
    if a.resume:
        if not ckpt_path.exists():
            ap.error(f"--resume: no checkpoint at {ckpt_path} (run with --checkpoint first)")
        resume_data = json.loads(ckpt_path.read_text())
        if resume_data.get("backend") != backend.name:
            ap.error(f"--resume: checkpoint backend {resume_data.get('backend')!r} "
                     f"!= current {backend.name!r}")
    methods, rows, curve, series = evaluate_methods(
        backend, records, workers=a.workers, max_steps=a.max_steps,
        with_placebo=a.placebo, include_best_of_k=a.equal_budget,
        checkpoint_path=str(ckpt_path) if ckpt_path else None,
        resume=resume_data, progress=(a.backend != "lexicon"))
    result = {"backend": backend.name, "source": a.source, "n": len(records),
              "intervention": getattr(backend, "mode", "append"),
              "data": a.data if a.source == "file" else (a.phrasebank if a.source == "phrasebank" else None),
              "split": a.split if a.source == "phrasebank" else None,
              "placebo": a.placebo, "equal_budget": a.equal_budget,
              "max_steps": a.max_steps,
              "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
              "methods": methods, "fidelity_by_trajectory_step": curve,
              "method_series": series,
              "examples": rows}
    if a.optimise_prompt:
        result["trigger_prompt_optimisation"] = optimise_trigger_prompt(backend, records, workers=a.workers)
    if a.convergent:
        ok_rows = [r for r in rows if not r.get("error") and r.get("best")]
        occ = [occlusion_fidelity(backend, r, r["predicted"], r["prob"], r["best"]["explanation"]) for r in ok_rows]
        flm = [r["best"]["fidelity"] for r in ok_rows]
        result["convergent_spearman"] = spearman_rank(flm, occ)
    result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, indent=2))
    write_svg_curve(curve, str(outp.with_suffix(".svg")))
    if ckpt_path is not None:
        try:
            ckpt_path.unlink()  # run completed: checkpoint has served its purpose
        except FileNotFoundError:
            pass
    print(f"backend={backend.name}  n={len(records)}  source={a.source}")
    for name, m in methods.items():
        extra = ""
        if m.get("mean_delta") is not None:
            extra = (f" placebo={m.get('mean_placebo_fidelity')} delta={m.get('mean_delta')} "
                     f"CI={m.get('ci95')} wilcoxon_p={m.get('wilcoxon_p')}")
        print(f"  {name:24s} acc={m['accuracy']} fidelity={m['mean_fidelity']} "
              f"flip={m['flip_rate']} truthful_overlap={m['truthfulness_overlap']}{extra}")
    print(f"  fidelity by trajectory step: {curve}")
    if "trigger_prompt_optimisation" in result: print(f"  trigger prompts: {result['trigger_prompt_optimisation']}")
    print(f"wrote {a.out} and {outp.with_suffix('.svg')}")
    return result

if __name__ == "__main__":
    main()
