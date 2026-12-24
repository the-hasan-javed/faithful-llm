# FinFaithLM — FaithLM (arXiv:2402.04678) for Financial News

**One-line idea:** an LLM's explanation for a stock-news sentiment call is only
trustworthy if *contradicting* it changes the call — and does so more than a matched
placebo contradiction. We test that with FaithLM's contrary-hint intervention, a placebo
control and iteratively refined explanations.

- **Protocol:** aligns with *Faithful or Merely Persuasive? Evaluating Contrary-Hint Faithfulness in Explanations of Financial News Sentiment* — placebo-controlled and equal-budget evaluation built on the FaithLM base method.
- **Paper:** Chuang et al., *FaithLM: Towards Faithful Explanations for Large Language Models* — https://arxiv.org/abs/2402.04678
- **Task:** 3-class sentiment (negative / neutral / positive) of financial headlines, with a faithful natural-language explanation for every prediction.
- **Runs:** fully offline with the stdlib-only surrogate backend, or against a real LLM (local OpenCode CLI — default `opencode-go/deepseek-v4.1-flash`, also tested with `opencode-go/muse-ember-1.1-free` on the pilot and `opencode-go/gpt-6-luna` on the 100-day study — Ollama, or any OpenAI-compatible API).
- **Deck:** `presentation.pdf` (blackboard theme, ready to present) + `presentation.tex` (local pdfLaTeX / Overleaf — see [Presentation](#presentation-local--overleaf)).

---

## Table of contents

1. [Why this application?](#why-this-application)
2. [The paper in brief](#the-paper-in-brief)
3. [Method](#method)
4. [Backends](#backends)
5. [Intervention modes: append, replace, placebo](#intervention-modes-append-replace-placebo)
6. [Controlled-protocol alignment](#controlled-protocol-alignment)
7. [Data](#data)
8. [Quickstart](#quickstart)
9. [Results and Discussion](#results-and-discussion)
10. [Worked example](#worked-example)
11. [Project structure](#project-structure)
12. [Presentation (local + Overleaf)](#presentation-local--overleaf)
13. [Reproducibility](#reproducibility)
14. [Limitations](#limitations)
15. [Future work](#future-work)
16. [References](#references)

---

## Why this application?

| Option | Verdict |
|---|---|
| **Sentiment explanation for a headline (chosen)** | Clear 3-class decision, gold evidence is quotable ("beats expectations"), fidelity = probability drop / label flip. Succinct for a term project. |
| Sector classification with explanation | Easy, but sector is usually explicit in the text — explanations trivially faithful, little to test. |
| Buy/sell/hold recommendation | High-stakes and attractive, but needs price data, look-ahead care, and advice disclaimers — scope creep. |
| Earnings-call Q&A explanation | Rich evidence, but data licensing/format effort is large for one term. |

Sentiment keeps the scope honest: the same fidelity loop (predict → explain → contradict → measure → refine) transfers unchanged to sector, recommendation, or QA later — only labels/prompts change.

## The paper in brief

FaithLM makes three contributions we build on:

1. **Faithfulness as an intervention property.** Given target model `f`, input `X`, prediction `Y = f(X)` and a natural-language explanation `E`, build the *contrary hint* `¬E` (the same statement with meaning reversed). Fidelity is the prediction shift under that intervention:
   `S_E = p(Y|X) − p(Y | X, ¬E)`. A faithful explanation contains decision-relevant content, so contradicting it must move the prediction; a decorative explanation leaves `S_E ≈ 0`. The paper proves (under a latent-context intervention assumption) that `S_E > 0 ⟺ E` is faithful.
2. **Fidelity-enhanced explanations (Alg. 1).** Iteratively refine `E`, keeping a trajectory of `(E, S_E)` pairs, until the decision flips.
3. **Trigger-prompt optimization (Alg. 2).** Score candidate explanation-eliciting prompts by mean fidelity and keep the best.

Baselines in the paper: **SelfExp** (single-pass self-explanation) and **CoT-as-explanation** (chain-of-thought reused as explanation, never fidelity-checked). We keep both as comparators.

## Method

```
headline X ──f──► Y (sentiment + confidence p(Y|X))
                │
             explainer g ──► E (why Y?)
                │
        contrary hint ¬E ──► intervene on X ──► f ──► Y′, p(Y′|X)
                │
        S_E = p(Y|X) − p(Y|X intervened)     flip? Y′ ≠ Y
```

- **Alg. 1 (trajectory):** level 0 generic → level 1 cite strongest cue → level 2 cite top cues + direction + magnitude; stop early once flipped; report the best-fidelity explanation and mean fidelity per step (max steps configurable via `--max-steps`, default 3).
- **Alg. 2 (trigger prompts):** P0 generic / P1 exact-words / P2 exact-words+direction+magnitude scored by mean fidelity on the evaluation set.
- **Metrics:** accuracy vs gold labels (labelled set only), mean fidelity `S_E`, flip rate, and truthfulness proxy = gold-evidence phrase appearing in `E`.

## Backends

| Backend | Flag | Target `f` / explainer `g` | Needs |
|---|---|---|---|
| Offline surrogate (default) | `--backend lexicon` | Transparent finance-lexicon probabilistic classifier; `g` cites the lexicon cues `f` actually used | Nothing — Python stdlib only |
| Local OpenCode CLI | `--backend opencode` | Any model your OpenCode is authenticated for; default `opencode-go/deepseek-v4.1-flash` | Local `opencode` install |
| OpenAI-compatible API | `--backend llm` | Ollama / OpenAI / Groq / … via `--base-url` + `--model` | API key or local server |

The fidelity loop is backend-independent: swap `f`/`g` by flag. The lexicon backend demonstrates the mechanism reproducibly; the LLM backends remove the surrogate (explainer ≠ classifier features) and are the real FaithLM test.

## Intervention modes: append, replace, placebo

FaithLM's paper-literal intervention **appends** `¬E` to the input. That works for the
bag-of-words surrogate (appended antonyms directly cancel evidence scores), but with a real
LLM on sentiment it scores **≈ 0.000**: the model correctly classifies the actual headline
text and discounts the appended contradiction. Our **`replace`** mode instead rewrites the
headline with the evidence *cited in E* flipped (a semantic-level counterfactual), which
separates generic from evidence-citing explanations — but because it rewrites the input
itself, a high `S_E` under replace is **not evidence of faithfulness** on its own. Both
modes are implemented (`--intervention append|replace`; default `append`, `replace` for
`--backend opencode`) and reported separately.

The **`placebo`** control contradicts content that `E` does **not** mention, matched to the
contrary condition in length, placement and sentiment strength where possible. It is
computed for both append and replace; replace cases with no suitable unmentioned content
are excluded and counted. The placebo-adjusted score is

`Δ = S_explained − S_placebo`

Only `Δ` reliably above zero supports decision relevance over general susceptibility to
contradiction. `--placebo` computes `S_placebo`, `Δ`, bootstrap 95% CIs and paired Wilcoxon
signed-rank tests. The offline placebo is an approximate matched clause bank (protocol
scaffold); LLM-generated placebos prompt for unmentioned content and still need validation.

## Controlled-protocol alignment

The project follows the design in *Faithful or Merely Persuasive? Evaluating
Contrary-Hint Faithfulness in Explanations of Financial News Sentiment*:

- **RQ1 — transfer:** does the contrary-hint intervention transfer to three-class financial
  sentiment? The 30 labelled + 56 live headlines are **piloting/debugging only**; the main
  evaluation uses **Financial PhraseBank** with a stratified development/test split
  (`--source phrasebank --split dev|test`; prompts, attempts and thresholds fixed on dev).
- **RQ2 — placebo control:** append, replace and matched placebo conditions; paired
  within-instance design; `Δ` as the primary contrast; paired Wilcoxon signed-rank tests,
  bootstrap 95% CIs and multiple-comparison corrections.
- **RQ3 — convergent measure:** Spearman rank correlation between `S_E` and an occlusion
  perturbation measure (`occlusion_fidelity`, opt-in via `--convergent`, stored as
  `convergent_spearman`). True CC-SHAP remains to be implemented.
- **Equal budget:** `--equal-budget` adds a **Best-of-K self-explanation** baseline with
  no feedback; the last two methods use the same K attempts and selection score. The
  offline surrogate is deterministic, so Best-of-K and FaithLM tie there by construction;
  stochastic LLM runs are needed to isolate the value of feedback.
- **Safeguards:** semantic-opposition and comparable-length checks, exclusion counts for
  replace-placebo, and at least two open-weight target LLMs plus a separate explainer in
  the full study.

**Implemented and tested now:** append/replace/placebo scaffolds, placebo `Δ` with
bootstrap CI + Wilcoxon test, Best-of-K equal-attempt baseline, Financial PhraseBank
loader + stratified split, Spearman helper, and the existing trajectory / trigger-prompt
search. **Still to run for the full study:** Financial PhraseBank dev/test runs on ≥2
open-weight LLMs, validated LLM placebos, true CC-SHAP, CoT-style self-consistency sampling
with controlled temperature and the human truthfulness study. (Holm correction, exact
small-n Wilcoxon and placebo validation are implemented in code; the committed GPT-6 Luna
artifact predates them — see Reproducibility.) The pilot numbers below are not the
controlled study.

## Data

### Main evaluation corpus — Financial PhraseBank

Load with `--source phrasebank --phrasebank path/to/file --split all|dev|test`
(`--dev-frac`, `--seed`). CSV/TSV files with `sentence`/`headline` + `label` columns, and
`sentence@label` text files, are accepted. The 30 labelled and 56 live bundled sets below
are pilot data only.

### Pilot labelled bundled set — `data/sample_news.jsonl` (30 headlines)

10 positive / 10 negative / 10 neutral, tickers AAPL, MSFT, NVDA, JPM, HD, XOM, AMZN, PFE,
UNH, TSLA, INTC, BA, NKE, META, WFC, CVX, DIS, UBER, F, LLY; each with a gold label and a
gold evidence phrase (used for the truthfulness proxy).

### Pilot live corpus — `data/live_news.jsonl` (56 headlines, unlabelled)

Free, no-key sources verified live at fetch time:

| Source | Access | Fetched |
|---|---|---|
| Yahoo Finance RSS | per-ticker feed (`--source rss --ticker …`), no key | 28 |
| Google News RSS | search feed (`--source google --query …`), no key | 19 |
| CNBC top stories RSS | fixed feed (`--source cnbc`), no key | 4 |
| MarketWatch top stories RSS | fixed feed (`--source marketwatch`), no key | 5 |
| NewsAPI | free-tier key (`NEWSAPI_KEY` env) | optional (`--source newsapi`) |

Regenerate anytime: `python3 scripts/fetch_live_news.py` (deduplicated by headline).
Nasdaq's public endpoints returned HTTP 404 at fetch time and are not used.
Live headlines carry `label: null` → evaluation reports fidelity/flip only; accuracy and
gold-evidence overlap are `null` (n/a), never a misleading 0.

### Expanded 100-day focus corpus — `data/news_100d.jsonl` (4,350 headlines, unlabelled)

Systematic last-100-days snapshot (2026-09-15 → 2026-12-23) for two focus names:

| Entity | Headlines | Notes |
|---|---:|---|
| **NVDA** | 2,390 | listed stock; queried as "Nvidia stock" + "Nvidia"; Yahoo Finance RSS included |
| **SpaceX** | 1,960 | private→listed in this window (trades as SPCX); queried as "SpaceX" + "SpaceX IPO" |

- Collection is date-first: Google News RSS is queried in 5-day windows with one-day
  padding, filtered locally by `pubDate`, and any window that hits the RSS 100-item cap
  is split recursively (down to 2 days) so the snapshot does not collapse onto the most
  recent articles. Each unsaturated query-window is evenly capped at 25 headlines.
- Every day of the 100-day window has coverage (min 1–2, max 45–49 headlines/day across
  the two entities); normalized-headline dedupe; each row stores `published_at`,
  `source`, `url`, `ticker`/`entity`, and `label: null`.
- Regenerate with `make news100` (`python3 scripts/fetch_window_news.py`, ~2 min at the
  conservative 1 s request interval).
- **Evaluation sample `data/eval_100d.jsonl` (40 headlines):** 20 NVDA + 20 SpaceX,
  sampled deterministically (seed 42) with 2 headlines per entity per 10-day bin across
  the full window — `make sample100` / `python3 scripts/sample_eval.py`. The full 4,350
  corpus is used for the offline lexicon baseline; the stratified sample is used for the
  two-model real-LLM runs (cost-managed, paired design).

## Quickstart

```bash
# 0) (optional) peek at options
python3 src/finfaith.py --help

# 1) Offline demo on the 30 labelled headlines (+ Alg. 2 prompt search)
python3 src/finfaith.py --optimise-prompt
#    equivalently:  make demo

# 1b) Protocol probe on the pilot set: placebo control + equal-attempt baseline
python3 src/finfaith.py --placebo --equal-budget --out results/protocol_lexicon.json
#    equivalently:  make protocol

# 2) Tests (stdlib unittest; LLM backend is mocked — no network, no key)
python3 -m unittest discover -s tests -v
#    equivalently:  make test

# 3) Refresh the live corpus, then evaluate it (lexicon backend, instant)
python3 scripts/fetch_live_news.py        # or: make live
python3 src/finfaith.py --data data/live_news.jsonl --out results/live_lexicon.json

# 4) Real LLM via local OpenCode (DeepSeek V4.1 Flash default), stratified subset:
python3 src/finfaith.py --backend opencode --workers 4 \
    --ids 1,3,4,10,11,14,16,19,21,24,28,30 \
    --out results/llm_labelled_replace.json
#    paper-literal append comparison on the same subset:
python3 src/finfaith.py --backend opencode --intervention append --workers 4 \
    --ids 1,3,4,10,11,14,16,19,21,24,28,30 \
    --out results/llm_labelled_append.json
#    live headlines with the LLM:
python3 src/finfaith.py --backend opencode --workers 4 --data data/live_news.jsonl \
    --ids 4,6,8,13,23,25,35,37,38,44,48,56 --out results/llm_live_replace.json

# 5) Real LLM via any OpenAI-compatible API
python3 src/finfaith.py --backend llm --model llama3.2 --base-url http://localhost:11434/v1
OPENAI_API_KEY=... python3 src/finfaith.py --backend llm --model gpt-4o-mini \
    --base-url https://api.openai.com/v1

# 6) Full protocol options (placebo Δ, equal-budget baseline; Financial PhraseBank split)
python3 src/finfaith.py --placebo --equal-budget --backend llm --model <open-weight-llm>
python3 src/finfaith.py --source phrasebank --phrasebank <file> --split dev --placebo --equal-budget

# 7) Expanded last-100-days NVDA + SpaceX corpus and stratified evaluation sample
make news100                 # data/news_100d.jsonl (4,350 headlines, 100 days)
make sample100               # data/eval_100d.jsonl (40 headlines: 20 NVDA + 20 SpaceX)
python3 src/finfaith.py --data data/news_100d.jsonl --backend lexicon \
    --placebo --equal-budget --out results/news100_lexicon.json

# 8) Real-LLM study on the 100-day sample (GPT-6 Luna artifact saved;
#    DeepSeek commands below are to-run — no saved artifact exists yet)
python3 src/finfaith.py --backend opencode --model opencode-go/deepseek-v4.1-flash \
    --data data/eval_100d.jsonl --placebo --equal-budget --workers 4 \
    --out results/llm_news100_deepseek_replace.json
python3 src/finfaith.py --backend opencode --model opencode-go/gpt-6-luna \
    --data data/eval_100d.jsonl --placebo --equal-budget --workers 4 \
    --out results/llm_news100_gpt6luna_replace.json
# paper-literal append comparison on the same sample (no placebo/best-of-K):
python3 src/finfaith.py --backend opencode --model opencode-go/deepseek-v4.1-flash \
    --intervention append --data data/eval_100d.jsonl --workers 4 \
    --out results/llm_news100_deepseek_append.json
python3 src/finfaith.py --backend opencode --model opencode-go/gpt-6-luna \
    --intervention append --data data/eval_100d.jsonl --workers 4 \
    --out results/llm_news100_gpt6luna_append.json
```

Outputs per run: `results/<name>.json` (per-headline trajectories: explanation, contrary hint,
intervened text, fidelity, flip, plus `generated_at` / `max_steps` metadata) +
`results/<name>.svg` (mean fidelity by trajectory step). Summarise the newest saved run with
`python3 scripts/summarise_results.py` (`make report`; add `--all` to cover every result file).
Nothing to install for the core pipeline — see `requirements.txt` (stdlib only).

## Results and Discussion

### Results

### Offline surrogate — labelled 30 (`results/results.json`)

| Method | Mean fidelity S_E | Flip rate | Gold-evidence overlap |
|---|---|---|---|
| SelfExp (generic, 1-shot) | 0.000 | 0% | 0% |
| CoT-style rationale | 0.100 | 33% | 57% |
| **FaithLM trajectory (ours)** | **0.209** | **57%** | **67%** |

Fidelity by trajectory step: 0.000 → 0.100 → 0.209.
Trigger-prompt search (Alg. 2): P0 generic 0.000 < P1 exact-words 0.100 < **P2 exact-words+direction+magnitude 0.209**.

### Protocol probe on the pilot set — placebo + equal budget (`results/protocol_lexicon.json`)

Offline lexicon surrogate, `--placebo --equal-budget`, n = 30, append intervention, 0 exclusions:

| Method | Mean S_E | Mean placebo S_E | Mean Δ | Δ 95% CI | Wilcoxon p |
|---|---:|---:|---:|---|---:|
| SelfExp (generic) | 0.000 | 0.082 | −0.082 | [−0.087, −0.077] | <0.001 |
| CoT-style rationale | 0.100 | 0.082 | 0.017 | [0.002, 0.033] | 0.040 |
| Best-of-K self-explanation | 0.209 | 0.082 | 0.127 | [0.110, 0.145] | <0.001 |
| **FaithLM trajectory** | **0.209** | 0.082 | **0.127** | [0.110, 0.145] | <0.001 |

Evidence-citing methods have positive `Δ` after subtracting a matched placebo; generic
SelfExp cites nothing, so `S_E = 0` while the placebo still moves the model (`Δ < 0`). This
is a **protocol-feasibility probe only**: the offline surrogate is deterministic and
circular, Best-of-K ties FaithLM by construction, and placebo matching is approximate.
It is not evidence for the controlled study's hypotheses; that study needs Financial
PhraseBank dev/test runs with at least two open-weight LLMs.

### Offline surrogate — live 56 (`results/live_lexicon.json`)

| Method | Mean fidelity S_E | Flip rate |
|---|---|---|
| SelfExp (generic) | 0.000 | 0% |
| CoT-style rationale | 0.151 | 87.5% |
| **FaithLM trajectory** | **0.162** | **98.2%** |

Real headlines rarely contain lexicon tokens (44/56 predicted neutral), so live fidelity is
dominated by neutral→directional flips under contrary injection — a surrogate limitation the
LLM run below addresses.

### Real LLM — Muse Ember 1.1 Free via local OpenCode (12 stratified labelled headlines)

| Intervention | Method | Mean fidelity S_E | Flip rate | Accuracy |
|---|---|---|---|---|
| replace | SelfExp (generic) | *pre-fix no-op* | *pre-fix no-op* | 12/12 |
| replace | CoT-style rationale | 0.643 | 67% | 12/12 |
| replace | **FaithLM trajectory** | **0.785** | **83%** | 12/12 |
| append | FaithLM trajectory | ≈0.000 (−0.005) | 0% | 12/12 |

Accuracy is not the story (the model is confident, p ≈ 0.95): under `replace`, sensitivity
separates decoration (0.000 on the generic surrogate) from evidence-citing explanations
(CoT 0.643; FaithLM 0.785, 83% flips; legacy trajectory steps 1→2: 0.667 → 0.766).
Under `append` every method scores ≈0 — the model answers about the real headline and
ignores the appended contradiction. Two neutral headlines (ids 28, 30) did not flip even
under `replace` (S_E ≈ 0.15–0.18). **Caution:** because `replace` rewrites the headline
itself, these high scores are a stress test of sensitivity, **not evidence of
faithfulness**; `append ≈ 0` may reflect anchoring on the real headline as well.

> **Validity note on the committed replace JSONs:** they predate the level-0
> counterfactual fix. The old `counterfactual` returned the original headline whenever
> `level == 0`, so the SelfExp row and step-0 point were forced to exactly 0.000 by
> construction even though the LLM's level-0 explanations cited evidence. The CoT and
> FaithLM steps 1–2 rows are unaffected. The model endpoint
> (`opencode-go/muse-ember-1.1-free`) was unavailable when this bug was fixed, so those
> two legacy cells need a rerun (see [Reproducibility](#reproducibility)); they are **not**
> measured zeros.

**Live headlines (12, `replace`, Muse Ember):** CoT-style **0.705** (100% flips) ≈ FaithLM
**0.666** (92% flips, 11/12) — both evidence-citing methods ≫ the generic lexicon baseline
(0.000; the committed LLM SelfExp row is the same pre-fix level-0 no-op, not a measured zero).
The one non-flip was a mixed-cue
headline ("…two strongest AI stocks as Nvidia stock tumbles", predicted negative p=0.65;
its counterfactual mixed "weakest" with "surges", S_E=0.050). Full trajectories:
`results/llm_labelled_replace.json`, `results/llm_labelled_append.json`,
`results/llm_live_replace.json`.

### Discussion

- **Pilot signal: cited evidence matters.** Generic self-explanations score
  `S_E = 0.000`; citing the cues actually used by the classifier raises mean fidelity to
  `0.209` (57% flips) offline and `0.785` (83% flips) for the real LLM. The ordering is
  stable across the pilot datasets, but these samples are debugging/piloting only.
- **A shift can be persuasion.** The protocol probe gives FaithLM `Δ = 0.127`
  (CI `[0.110, 0.145]`, `p < 0.001`) while generic SelfExp has `Δ = −0.082`: subtracting a
  matched placebo separates decision relevance from general susceptibility to
  contradiction. `Δ` is the evidence criterion in the controlled protocol, not raw `S_E`.
- **Replace is a stress test, not proof.** Rewriting the input itself can manufacture high
  scores, and a generic explanation that cites nothing leaves `X` unchanged by design.
  Append gives `≈0` for the real LLM because it anchors on the real headline and discounts
  the hint. Report append and replace separately; never call replace alone faithfulness.
- **Equal budget changes the interpretation.** The offline deterministic surrogate ties
  Best-of-K and FaithLM at `0.209`, so the value of trajectory feedback is untested here;
  stochastic LLM runs under equal attempts are needed.
- **Accuracy is not faithfulness.** The LLM gets 12/12 labels right under both methods
  (`p ≈ 0.95`), so the task is saturated on this subset. Correct predictions can still
  carry rationales that do not drive them.
- **Implication for financial review.** A fluent explanation should not enter an analyst
  review or audit trail until it passes a contradiction test with a placebo control. The
  test is cheap and model-agnostic (it needs only API access).
- **Interpretation caveats.** The offline surrogate is circular by construction, the
  samples are small (30 labelled + 56 live; LLM 12 + 12), neutral headlines resist flipping
  (ids 28 and 30), and the live set is unlabelled. The controlled Financial PhraseBank
  dev/test study, CC-SHAP comparison and human study remain future work.

## Worked example

Headline: *"Nvidia stock jumps on robust demand and upgraded outlook"* (gold: positive)

| Step | Explanation `E` | Contrary `¬E` (replace → intervened headline) | S_E | Result |
|---|---|---|---|---|
| 0 generic | generic template cites no lexicon cue (offline surrogate) | no cited evidence → headline unchanged | 0.000 | positive |
| 1 cites evidence (real LLM) | cites *"jumps", "robust demand", "upgraded outlook"* | "Nvidia stock falls on weak demand and downgraded outlook" | 0.925 | **flips to negative** |

(In the real-LLM run `replace`, p(positive)=0.95. On the same headline the lexicon
backend's ladder is 0.000 → 0.058 → 0.264, flipping at step 2.)

## Project structure

```
faithful-llm/
├── README.md                  # this file
├── Makefile                   # demo / test / live / report / svgpdf / slides / clean
├── requirements.txt           # stdlib-only note (+ optional backend requirements)
├── .gitignore                 # LaTeX intermediates ignored; presentation.pdf tracked on purpose
├── presentation.tex           # blackboard Beamer deck (single file, pdfLaTeX)
├── presentation.pdf           # compiled deck — ready to present, no LaTeX needed
├── research_paper.tex         # short single-column paper draft (GPT-6 Luna 100d tables)
├── ResearchPaper/main.tex     # canonical IEEE-style paper (pilot + 100d results)
├── assets/
│   └── air-university-logo.png# title-page logo (includegraphics in presentation.tex)
├── src/
│   └── finfaith.py            # all logic: backends, FaithLM loop, data sources, CLI
├── data/
│   ├── sample_news.jsonl      # 30 labelled headlines (gold label + evidence)
│   ├── live_news.jsonl        # 56 live headlines (unlabelled) — regenerate via scripts/
│   ├── news_100d.jsonl        # 4,350 last-100-days NVDA + SpaceX headlines (unlabelled)
│   └── eval_100d.jsonl        # 40-headline stratified sample (20 NVDA + 20 SpaceX)
├── scripts/
│   ├── fetch_live_news.py     # Yahoo + Google News + CNBC + MarketWatch (no key)
│   ├── fetch_window_news.py   # recursive date-windowed 100-day NVDA/SpaceX corpus
│   ├── sample_eval.py         # reproducible entity/date-stratified evaluation sample
│   └── summarise_results.py   # Markdown summary of latest / all saved result JSONs
├── results/                   # per-run JSON trajectories + SVG fidelity curves
│   ├── pdf/*.pdf              # SVG renders embedded by presentation.tex (make svgpdf)
│   └── protocol_lexicon.json  # placebo Δ + equal budget probe
└── tests/
    ├── test_finfaith.py       # mocked backends, retries, protocol helpers, CLI guards
    └── test_dataset_scripts.py# date windows, capping, stratified sampling
```

## Presentation (local + Overleaf)

The deck is a single self-contained file: standard TeX Live packages only
(Beamer/Madrid, `lmodern`, `microtype`, `xcolor`, `booktabs`, `array`,
`graphicx`, `tikz` with `arrows.meta`/`positioning`/`calc`, and `tcolorbox`
with `skins`), ASCII text, no shell-escape, no external fonts or `.bib` files.
The dark board comes from Beamer's `background canvas` color, so slides are
dark even on a **single** compile pass.

**Locally**

```bash
pdflatex presentation.tex                      # suffices (dark on pass 1)
pdflatex presentation.tex                      # pass 2: frame numbers settle
# or: latexmk -pdf presentation.tex  /  make slides
```

**On Overleaf**

1. Create a blank project (or upload this repo as a zip).
2. Upload `presentation.tex`, `assets/air-university-logo.png` (keep the `assets/` path),
   **and `results/pdf/*.pdf`** (keep the `results/pdf/` path) — the "Actual Generated
   Result Plots" slide embeds these rendered SVGs. Regenerate them anytime with
   `make svgpdf` (needs `rsvg-convert`); `make slides` runs this automatically.
3. Set **Compiler: pdfLaTeX** and **Main document: presentation.tex**
   (the file also carries a `% !TEX program = pdflatex` magic comment).
4. Recompile — 18 slides, dark board guaranteed by the canvas color.

A prebuilt `presentation.pdf` is committed for instant presenting without any TeX install;
rebuild it after editing the `.tex` and commit the updated PDF.

## Reproducibility

- Offline backend: fully deterministic (lexicon weights in `src/finfaith.py`); `python3 src/finfaith.py --optimise-prompt` reproduces the labelled tables exactly.
- Protocol probe: `python3 src/finfaith.py --placebo --equal-budget --out results/protocol_lexicon.json` reproduces the placebo-Δ / equal-budget pilot table; `python3 scripts/summarise_results.py results/protocol_lexicon.json` prints it.
- Financial PhraseBank runs require the user-supplied data file (`--source phrasebank --phrasebank <file> --split dev|test`); no corpus is bundled. Prompts/thresholds are to be fixed on dev before touching test.
- Tests need no network/key (LLM backend mocked): `make test` (47 tests, including placebo, bootstrap/Wilcoxon, equal-budget, phrasebank loader/split, Spearman helpers, RSS date parsing, date windows, capping and stratified sampling).
- Statistics: Wilcoxon is exact (sign-flip enumeration) for paired n ≤ 20 and a tie-corrected normal approximation above that (`method` is stored per test); Holm-adjusted p-values (`wilcoxon_p_adj`) are computed across methods, and `scripts/summarise_results.py` recomputes them for legacy artifacts that predate the adjustment. Placebo validation (`validate_placebo`) is now applied in `summarise()`: invalid placebos are excluded from Δ and counted as `placebo_invalid` (legacy artifacts without validation remain usable and show `n/a`). Every run also stores compact per-method series (`method_series`: fidelity/flip/placebo/Δ per instance) so all methods' headline stats are recomputable from the artifact, not just FaithLM's.
- The committed GPT-6 Luna artifact (`llm_news100_gpt6luna_replace.json`) predates the exact-Wilcoxon/validation/series upgrades: its stored raw p-values are normal-approximation values (Holm-adjusted FaithLM p = 0.021; FaithLM exact p = 0.005 recomputable from its stored Δ values; Best-of-K at n=4 cannot reach p < 0.05 under the exact test, minimum p = 0.125). Regenerated lexicon artifacts carry the new schema.
- Live data will drift as feeds rotate; `scripts/fetch_live_news.py` regenerates the corpus and prints every headline fetched. The committed `data/live_news.jsonl` is the exact snapshot behind the reported live numbers.
- LLM runs are stochastic at the model level despite temperature-0 requests; per-headline explanations/hints/intervened texts are saved in the results JSON for audit.
- The OpenCode CLI is an agentic coding tool, so its raw stdout can include tool-use narration before the answer. `OpenCodeBackend` now instructs it to act as a plain text completion with no tools and strips narration/fence lines from replies; the committed LLM result JSONs predate this sanitiser and may still contain such lines inside stored explanation/hint strings.
- The committed `replace` LLM result JSONs also predate the counterfactual level-0 fix (previous code returned the headline unchanged at `level == 0`, forcing SelfExp and trajectory step 0 to 0.000). Code and tests are fixed; regenerate the two `replace` LLM runs when the model endpoint is available. Re-running the deterministic offline runs gives the updated lexicon tables above (complete antonym map + no ticker leakage into hints).

## Limitations

- **Pilot scale / surrogate circularity (offline):** the 30 labelled + 56 live headlines
  are debugging/piloting only; the main study uses Financial PhraseBank dev/test. The
  lexicon explainer cites cues the lexicon classifier uses by construction, so offline
  accuracy (100% on toy, lexicon-aligned headlines) is *not* a claim.
- **Replace and append confounds:** `replace` rewrites the input itself, so high scores
  are not evidence of faithfulness; `append ≈ 0` for real LLMs may reflect anchoring on
  the real headline. Both modes are reported separately and never conflated.
- **Placebo matching is approximate:** matched placebo content must be unmentioned and
  comparable in length, placement and sentiment strength. The offline placebo is a
  deterministic clause-bank scaffold; LLM-generated placebos still need semantic-opposition,
  length and unmentioned-content validation. Replace-placebo exclusions are reported.
- **Optimised score / equal budget:** FaithLM optimises against the same score it reports.
  The equal-attempt Best-of-K baseline now receives the same K=3 attempts and selection
  score: offline it deterministically ties FaithLM (0.209), and on GPT-6 Luna replace it
  reaches 0.738 vs FaithLM 0.807 raw fidelity — but its placebo Δ rests on only n=4 valid
  pairs, so the feedback advantage is suggestive, not established.
- **Main study still pending:** Financial PhraseBank dev/test runs with ≥2 open-weight
  LLMs, true CC-SHAP implementation and Spearman comparison, CoT-style self-consistency
  sampling and human truthfulness study remain to be run. (Holm multiple-comparison
  correction, exact small-n Wilcoxon and placebo validation are implemented; the committed
  GPT-6 Luna artifact predates them — see Reproducibility.)
- **Legacy LLM artifact:** committed `replace` LLM result JSONs predate the level-0
  counterfactual fix (SelfExp/step-0 zeros were no-ops); steps 1–2 are unaffected.
- **No trading claim / no internal access:** behavioural scores cannot establish which
  internal computations produced a prediction. Nothing here is investment advice.

## Future work

- Run the controlled protocol on Financial PhraseBank dev/test with at least two
  open-weight LLM targets and a separate explainer; fix prompts/thresholds on dev only.
- Validate LLM-generated placebos (semantic opposition, length, unmentioned content) and
  implement true CC-SHAP + Spearman correlation against `S_E`.
- Add CoT-style self-consistency sampling with temperature control and a fair equal-attempt
  comparison; apply multiple-comparison corrections.
- Human study of explanation truthfulness/trust; transfer the loop to sector
  classification and earnings-QA; guard the `replace` rewrite with a faithfulness check
  on the counterfactual itself.
- Cached/live dashboards over the RSS fetchers.

## References

- Y.-N. Chuang, G. Wang, C.-Y. Chang, et al. *FaithLM: Towards Faithful Explanations for Large Language Models.* EACL 2026, 3802–3824; arXiv:2402.04678. Code: https://github.com/ynchuang/xLLM
- *Faithful or Merely Persuasive? Evaluating Contrary-Hint Faithfulness in Explanations of Financial News Sentiment* (project proposal PDF; placebo-controlled protocol).
- A. Jacovi & Y. Goldberg. *Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?* ACL 2020.
- C. Agarwal, S. H. Tanneru & H. Lakkaraju. *Faithfulness vs. Plausibility: On the (Un)reliability of Explanations from Large Language Models.* arXiv:2402.04614 (2024).
- M. Turpin et al. *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.* NeurIPS 36 (2023).
- A. Madsen, S. Chandar & S. Reddy. *Are Self-Explanations from Large Language Models Faithful?* Findings of ACL 2024, 295–337.
- X. Wang et al. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023.
- J. DeYoung et al. *ERASER: A Benchmark to Evaluate Rationalized NLP Models.* ACL 2020, 4443–4458.
- L. Parcalabescu & A. Frank. *On Measuring Faithfulness or Self-Consistency of Natural Language Explanations.* ACL 2024.
- P. Malo et al. *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.* JASIST 65(4), 782–796 (2014) — Financial PhraseBank.
- D. Araci. *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063 (2019).
- T. Loughran & B. McDonald. *When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks.* Journal of Finance 66(1), 35–65 (2011).
- K. Zaman & S. Srivastava. *A Causal Lens for Evaluating Faithfulness Metrics.* EMNLP 2025; *Is Chain-of-Thought Really Not Explainability?* ACL 2026.
- Free news feeds: Yahoo Finance RSS, Google News RSS, CNBC RSS, MarketWatch RSS (see Data section).

---

*Term project — GenAI, Semester III, Air University. Sentiment predictions are for education/research only and are not investment advice.*
