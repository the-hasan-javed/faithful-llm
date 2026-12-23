# FinFaithLM — FaithLM (arXiv:2402.04678) for Financial News

**One-line idea:** an LLM's explanation for a stock-news sentiment call is only
trustworthy if *contradicting* the explanation changes the call. We test that with
FaithLM's contrary-hint intervention and iteratively refine the explanation until it does.

- **Paper:** Chuang et al., *FaithLM: Towards Faithful Explanations for Large Language Models* — https://arxiv.org/abs/2402.04678
- **Task:** 3-class sentiment (negative / neutral / positive) of financial headlines, with a faithful natural-language explanation for every prediction.
- **Runs:** fully offline with the stdlib-only surrogate backend, or against a real LLM (local OpenCode CLI — tested with `opencode-go/muse-ember-1.1-free` — Ollama, or any OpenAI-compatible API).
- **Deck:** `presentation.pdf` (blackboard theme, ready to present) + `presentation.tex` (local pdfLaTeX / Overleaf — see [Presentation](#presentation-local--overleaf)).

---

## Table of contents

1. [Why this application?](#why-this-application)
2. [The paper in brief](#the-paper-in-brief)
3. [Method](#method)
4. [Backends](#backends)
5. [Intervention modes: append vs replace](#intervention-modes-append-vs-replace)
6. [Data](#data)
7. [Quickstart](#quickstart)
8. [Results and Discussion](#results-and-discussion)
9. [Worked example](#worked-example)
10. [Project structure](#project-structure)
11. [Presentation (local + Overleaf)](#presentation-local--overleaf)
12. [Reproducibility](#reproducibility)
13. [Limitations](#limitations)
14. [Future work](#future-work)
15. [References](#references)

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
| Local OpenCode CLI | `--backend opencode` | Any model your OpenCode is authenticated for; default `opencode-go/muse-ember-1.1-free` | Local `opencode` install |
| OpenAI-compatible API | `--backend llm` | Ollama / OpenAI / Groq / … via `--base-url` + `--model` | API key or local server |

The fidelity loop is backend-independent: swap `f`/`g` by flag. The lexicon backend demonstrates the mechanism reproducibly; the LLM backends remove the surrogate (explainer ≠ classifier features) and are the real FaithLM test.

## Intervention modes: append vs replace

FaithLM's paper-literal intervention **appends** `¬E` to the input. That works for the
bag-of-words surrogate (appended antonyms directly cancel evidence scores), but with a real
LLM on sentiment it scores **≈ 0.000**: the model correctly classifies the actual headline
text and discounts the appended contradiction. Our **`replace`** mode instead rewrites the
headline with the evidence *cited in E* flipped (a semantic-level counterfactual — the
sentiment analogue of token-masking fidelity), which cleanly separates generic from
evidence-citing explanations. Both modes are implemented (`--intervention append|replace`;
default `append`, `replace` for `--backend opencode`) and reported side by side.

## Data

### Labelled bundled set — `data/sample_news.jsonl` (30 headlines)

10 positive / 10 negative / 10 neutral, tickers AAPL, MSFT, NVDA, JPM, HD, XOM, AMZN, PFE,
UNH, TSLA, INTC, BA, NKE, META, WFC, CVX, DIS, UBER, F, LLY; each with a gold label and a
gold evidence phrase (used for the truthfulness proxy).

### Live corpus — `data/live_news.jsonl` (56 headlines, unlabelled)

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

## Quickstart

```bash
# 0) (optional) peek at options
python3 src/finfaith.py --help

# 1) Offline demo on the 30 labelled headlines (+ Alg. 2 prompt search)
python3 src/finfaith.py --optimise-prompt
#    equivalently:  make demo

# 2) Tests (stdlib unittest; LLM backend is mocked — no network, no key)
python3 -m unittest discover -s tests -v
#    equivalently:  make test

# 3) Refresh the live corpus, then evaluate it (lexicon backend, instant)
python3 scripts/fetch_live_news.py        # or: make live
python3 src/finfaith.py --data data/live_news.jsonl --out results/live_lexicon.json

# 4) Real LLM via local OpenCode (Muse Ember 1.1 Free default), stratified subset:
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

Accuracy is not the story (the model is confident, p ≈ 0.95): under `replace`, fidelity
separates decoration (0.000 on the generic surrogate) from evidence-citing explanations
(CoT 0.643; FaithLM 0.785, 83% flips; legacy trajectory steps 1→2: 0.667 → 0.766).
Under `append` every method scores ≈0 — the model answers about the real headline and
ignores the appended contradiction. Two neutral headlines (ids 28, 30) did not flip even
under `replace` (S_E ≈ 0.15–0.18).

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

- **Fidelity separates decoration from evidence.** Generic self-explanations score
  `S_E = 0.000`; citing the cues actually used by the classifier raises mean fidelity to
  `0.209` (57% flips) offline and `0.785` (83% flips) for the real LLM. The method ordering
  is stable across both datasets, which is the project's main empirical claim.
- **Refinement helps, but does not guarantee a win.** The offline trajectory improves
  monotonically (`0.000 → 0.100 → 0.209`), and the labelled LLM trajectory rises from
  `0.667 → 0.766`. Yet on the 12 live LLM headlines CoT-style (`0.705`) slightly edges
  FaithLM (`0.666`): once a model already cites concrete evidence, a strong one-shot
  rationale can be competitive, and a 1-headline gap on `n = 12` is not meaningful.
- **Intervention choice is part of the result.** The paper-literal `append` mode gives
  `≈0` for the real LLM because it answers the real headline and discounts the appended
  contradiction; `replace` isolates dependence on the *cited* evidence. A fidelity score
  is therefore a property of the (model, task, intervention) triple and should always be
  reported with the intervention named.
- **Accuracy is not faithfulness.** The LLM gets 12/12 labels right under both methods
  (`p ≈ 0.95`), so the task is saturated on this subset. Correct predictions can still
  carry rationales that do not drive them — exactly the failure mode FaithLM is designed
  to expose.
- **Implication for financial review.** A fluent explanation should not enter an analyst
  review or audit trail until it passes a contradiction test. The test is cheap and
  model-agnostic (it needs only API access), and the generic-explanation baseline shows
  what fails: polished text with zero fidelity.
- **Interpretation caveats.** The offline surrogate is circular by construction (its
  explainer cites the classifier's own lexicon cues), the samples are small (30 labelled
  + 56 live; LLM 12 + 12), neutral headlines resist flipping (ids 28 and 30), and the live
  set is unlabelled. The conclusion is about the ordering of methods under a specified
  intervention, not about universal accuracy or trading performance.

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
├── Makefile                   # demo / test / live / report / slides / clean
├── requirements.txt           # stdlib-only note (+ optional backend requirements)
├── .gitignore                 # LaTeX intermediates ignored; presentation.pdf tracked on purpose
├── presentation.tex           # blackboard Beamer deck (single file, pdfLaTeX)
├── presentation.pdf           # compiled deck — ready to present, no LaTeX needed
├── assets/
│   └── air-university-logo.png# title-page logo (includegraphics in presentation.tex)
├── src/
│   └── finfaith.py            # all logic: backends, FaithLM loop, data sources, CLI
├── data/
│   ├── sample_news.jsonl      # 30 labelled headlines (gold label + evidence)
│   └── live_news.jsonl        # 56 live headlines (unlabelled) — regenerate via scripts/
├── scripts/
│   ├── fetch_live_news.py     # Yahoo + Google News + CNBC + MarketWatch (no key)
│   └── summarise_results.py   # Markdown summary of latest / all saved result JSONs
├── results/                   # per-run JSON trajectories + SVG fidelity curves
└── tests/
    └── test_finfaith.py       # 24 tests (mocked LLM/OpenCode backends, retries, sanitising, CLI guards)
```

## Presentation (local + Overleaf)

The deck is a single self-contained file: stock packages only
(Beamer/Madrid, `xcolor`, `booktabs`, `tikz` with `arrows.meta`; `graphicx` is
loaded by Beamer itself), ASCII text, no shell-escape, no external
fonts or `.bib` files. The dark board comes from Beamer's `background canvas`
color, so slides are dark even on a **single** compile pass.

**Locally**

```bash
pdflatex presentation.tex                      # suffices (dark on pass 1)
pdflatex presentation.tex                      # pass 2: frame numbers settle
# or: latexmk -pdf presentation.tex  /  make slides
```

**On Overleaf**

1. Create a blank project (or upload this repo as a zip).
2. Upload `presentation.tex` **and** `assets/air-university-logo.png` (keep the `assets/` path).
3. Set **Compiler: pdfLaTeX** and **Main document: presentation.tex**
   (the file also carries a `% !TEX program = pdflatex` magic comment).
4. Recompile — 16 slides, dark board guaranteed by the canvas color.

A prebuilt `presentation.pdf` is committed for instant presenting without any TeX install;
rebuild it after editing the `.tex` and commit the updated PDF.

## Reproducibility

- Offline backend: fully deterministic (lexicon weights in `src/finfaith.py`); `python3 src/finfaith.py --optimise-prompt` reproduces the labelled tables exactly.
- Tests need no network/key (LLM backend mocked): `make test`.
- Live data will drift as feeds rotate; `scripts/fetch_live_news.py` regenerates the corpus and prints every headline fetched. The committed `data/live_news.jsonl` is the exact snapshot behind the reported live numbers.
- LLM runs are stochastic at the model level despite temperature-0 requests; per-headline explanations/hints/intervened texts are saved in the results JSON for audit.
- The OpenCode CLI is an agentic coding tool, so its raw stdout can include tool-use narration before the answer. `OpenCodeBackend` now instructs it to act as a plain text completion with no tools and strips narration/fence lines from replies; the committed LLM result JSONs predate this sanitiser and may still contain such lines inside stored explanation/hint strings.
- The committed `replace` LLM result JSONs also predate the counterfactual level-0 fix (previous code returned the headline unchanged at `level == 0`, forcing SelfExp and trajectory step 0 to 0.000). Code and tests are fixed; regenerate the two `replace` LLM runs when the model endpoint is available. Re-running the deterministic offline runs gives the updated lexicon tables above (complete antonym map + no ticker leakage into hints).

## Limitations

- **Surrogate circularity (offline):** the lexicon explainer cites cues the lexicon classifier uses by construction, so offline accuracy (100% on toy, lexicon-aligned headlines) is *not* a claim — the fidelity contrast is the point. The LLM backend is the real test.
- **Intervention dependence:** sentiment fidelity is 0 under `append` for real LLMs; `replace` measures sensitivity to the *cited* evidence. Which notion matches a deployment's audit needs is a modelling choice — both modes are reported.
- **Contrary-strength confound:** longer/more numerous flipped cues push harder; we cap cited cues at 3 and report flip rate alongside `S_E`. Human-rated truthfulness is future work.
- **Small labelled set** (30 clean headlines) and **unlabelled live set**: ordering of methods is the finding, not accuracy.
- Nothing here is investment advice.

## Future work

- Financial PhraseBank (larger labelled set) and a FinBERT target model.
- Human study of explanation truthfulness/trust.
- Transfer the loop to sector classification and earnings-QA; guard the `replace` rewrite with a faithfulness check on the counterfactual itself.
- Cached/live dashboards over the RSS fetchers.

## References

- Chuang, Wang, Chang, Tang, Zhong, Yang, Du, Cai, Braverman & Hu. *FaithLM: Towards Faithful Explanations for Large Language Models.* arXiv:2402.04678 (2024, rev. 2025). Code: https://github.com/ynchuang/xLLM
- Madsen et al. Self-explanation / simulatable explanations (SelfExp baseline).
- Wang et al. Self-consistency (CoT-style rationale baseline family).
- Loughran & McDonald. Sentiment lexicon methodology for financial text (style reference for the offline lexicon).
- Free news feeds: Yahoo Finance RSS, Google News RSS, CNBC RSS, MarketWatch RSS (see Data section).

---

*Term project — GenAI, Semester III, Air University. Sentiment predictions are for education/research only and are not investment advice.*
