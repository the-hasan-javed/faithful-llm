# FinFaithLM — FaithLM (arXiv:2402.04678) for Financial News

**One-line idea:** an LLM's explanation for a stock-news sentiment call is only
trustworthy if *contradicting* it changes the call — and does so more than a matched
placebo contradiction. We test that with FaithLM's contrary-hint intervention, a placebo
control and iteratively refined explanations.

- **Protocol:** aligns with *Faithful or Merely Persuasive? Evaluating Contrary-Hint Faithfulness in Explanations of Financial News Sentiment* — placebo-controlled and equal-budget evaluation built on the FaithLM base method.
- **Paper:** Chuang et al., *FaithLM: Towards Faithful Explanations for Large Language Models* — https://arxiv.org/abs/2402.04678 — local PDF: [`FaithLM_2402.04678.pdf`](FaithLM_2402.04678.pdf)
- **Task:** 3-class sentiment (negative / neutral / positive) of financial headlines, with a faithful natural-language explanation for every prediction.
- **Runs:** fully offline with the stdlib-only surrogate backend, or against a real LLM (local OpenCode CLI — default `opencode-go/deepseek-v4.1-flash`, also tested with `opencode-go/muse-ember-1.1` (pilots + 100-day) and `opencode-go/gpt-6-luna` (100-day) — Ollama, or any OpenAI-compatible API).
- **Deck:** `presentation.pdf` (blackboard theme, ready to present) + `presentation.tex` (local pdfLaTeX / Overleaf — see [Presentation](#presentation-local--overleaf)).

---

## How FaithLM works: the short version

### What does the project do in 30 seconds?
For each financial headline `X`, a model predicts sentiment `Y` with probability `p(Y∣X)` and writes a natural-language explanation `E`. We negate `E` to get `¬E`, apply it to the headline (`append` or `replace`), and ask the model again. Fidelity `S_E = p(Y∣X) − p(Y∣X')` is how much the probability of the original label drops; a flip is `Y' ≠ Y`. If `S_E ≈ 0`, the explanation was decoration. A matched placebo contradiction of content `E` never mentioned gives `S_placebo`; the placebo-adjusted `Δ = S_E − S_placebo > 0` is the evidence that the cited content itself was decision-relevant.

### What is the core engine?
**`src/finfaith.py`** is the engine: one ~1,200-line, stdlib-only Python module that runs the whole experiment end to end. The CLI is the single entry point:

```bash
python3 src/finfaith.py --help
```

- **One loop, three backends** (swap with `--backend`):
  - `lexicon` (default) — deterministic finance-lexicon surrogate; the explainer `g` cites the cues the classifier `f` actually used. Runs offline, needs nothing installed.
  - `llm` — any OpenAI-compatible HTTP API (`--base-url` + `--model`; Ollama, OpenAI, Groq, vLLM, …).
  - `opencode` — the local `opencode` CLI with any authenticated model (default `opencode-go/deepseek-v4.1-flash`; the study used `opencode-go/gpt-6-luna` and `opencode-go/muse-ember-1.1`).
- **Same loop for every backend:** target `f` predicts, explainer `g` explains, the explanation is negated, the input is intervened, and `f` is re-queried. Target and explainer are the same backend by default (`--explainer-model` optionally decouples them).
- **Also inside the engine:** the intervention modes (`--intervention append|replace`), matched placebo (`--placebo`), equal-budget Best-of-K baseline (`--equal-budget`), Alg. 2 prompt search (`--optimise-prompt`), the statistics (exact Wilcoxon signed-rank, Holm correction, bootstrap CIs) and the RSS/JSON data loaders.
- **Per-run artefacts:** `results/<name>.json` stores every headline's trajectory (explanations, contrary hints, intervened text, `S_E`, flip, placebo, `Δ`); `<name>.svg` plots side-by-side fidelity per step. `python3 scripts/summarise_results.py --all` prints the tables. `scripts/` also holds the RSS collectors, 100-day window fetcher and stratified sampler.

### Which packages are used, and why?
**None to install — only the Python 3 standard library.** That keeps the project offline, deterministic (default lexicon backend) and reproducible on any Python 3 machine; `requirements.txt` intentionally documents this.

| Standard-library module | Used for |
|---|---|
| `argparse`, `json`, `csv`, `pathlib` | CLI flags, JSON/CSV artefacts and data loaders |
| `urllib.request` / `urllib.parse` / `urllib.error` | OpenAI-compatible HTTP API calls and RSS feeds |
| `xml.etree.ElementTree` | Parsing Yahoo Finance / Google News / CNBC / MarketWatch RSS |
| `subprocess` | Local `opencode` CLI backend |
| `concurrent.futures` | `--workers N` parallel headline evaluation |
| `math`, `random` | exact Wilcoxon sign-flip enumeration, bootstrap CIs, seeded splits |
| `re`, `datetime`, `time` | text normalisation, date-window collection, retries/timing |

**Optional, only when you need them:** the local `opencode` CLI or any OpenAI-compatible endpoint + key for real-LLM runs; `NEWSAPI_KEY` for the optional NewsAPI source; `rsvg-convert` only to regenerate `results/pdf/` chart renders (`make svgpdf`). No numpy/pandas/scikit-learn/LLM SDKs — the surrogate is a small bag-of-words scorer with softmax probabilities, and the statistics are implemented directly.

### Core algorithm
For each headline `X`, with target model `f` and explainer `g`:

1. **Predict** — `Y, p(·|X) = f(X)` (label + class probabilities).
2. **Explain** — `E = g(X, Y, level)`. Specificity level rises `0 → 1 → 2`: generic rationale → cite the exact driving words → cite words + direction + magnitude.
3. **Contradict** — negate the explanation: `¬E = negate(E)`.
4. **Intervene** — apply `¬E` to the input: `append` (paper-literal: keep `X`, append `¬E`) or `replace` (rewrite the cited evidence in `X` with its opposite) → `X'`.
5. **Measure** — re-query `f(X') → Y', p'`: fidelity `S_E = p(Y|X) − p(Y|X')`; flip if `Y' ≠ Y`.
6. **Refine (Alg. 1)** — feed prior `(E, S_E)` back as feedback for up to `K=3` steps; stop once a flip happens at step ≥ 1; keep the highest-`S_E` explanation.
7. **Placebo control** — repeat the same test with a contradiction of content `E` never mentioned → `S_placebo`; report `Δ = S_E − S_placebo` (replace-placebo exclusions counted).
8. **Trigger-prompt search (Alg. 2)** — score candidate prompts P0 (generic), P1 (exact words), P2 (exact words + direction + magnitude) by mean `S_E`; keep the best. Pilot means: 0.000 < 0.100 < 0.209.
9. **Equal-budget baseline** — Best-of-K gets the same `K=3` attempts at level 2 with **no feedback** and the same "highest `S_E`" selection; the only difference from FaithLM is the feedback.

```text
Y, p ← f(X)
repeat up to K=3 times:
    E ← g(X, Y, level=min(2, step), feedback=prior (E, S_E))
    S_E ← p(Y|X) − p(Y|X')      where X' = intervene(X, negate(E))   # append or replace
    stop if flipped and step ≥ 1
keep E* with max S_E;  S_placebo from a matched unmentioned contradiction;  Δ = S_E* − S_placebo
```

### How `p(Y|X)` is obtained

| Backend | How the probability is computed |
|---|---|
| `lexicon` (offline surrogate) | Sum positive and negative lexicon-cue weights in the text (`pos`, `neg`), form logits `[neg·0.35, 0.35, pos·0.35]` for negative / neutral / positive, and apply a softmax. `p(Y∣X)` is the softmax probability of the predicted label. |
| `llm` (OpenAI-compatible API) | The prompt asks for JSON `{"label": ..., "confidence": 0-100}`; the confidence is clamped to `[0.34, 0.98]` and mapped to a distribution: predicted label gets `c`, the other two labels split `(1−c)/2`. With `--logprobs`, label-token log-probabilities (when the API returns them) are softmaxed into the distribution instead. |
| `opencode` (local CLI) | Same JSON prompt and parser as `llm`; the CLI reply is parsed for `label` and `confidence`. |

After the intervention, the same backend is re-queried on `X'`; `p(Y∣X')` is the probability it assigns to the **original** label `Y` (even if the new argmax label `Y'` is different). Then `S_E = p(Y∣X) − p(Y∣X')`, and `p(Y∣X)` from this step is stored as the per-headline `prob` in the result JSON. LLM confidences are self-reported, so they are treated as probabilities but not assumed perfectly calibrated.

### Results involved
Headline numbers from the committed artefacts (full tables in [Results and Discussion](#results-and-discussion)):

| Study (artefact) | Mode | Mean `S_E` (flip rate) | Placebo-adjusted `Δ` |
|---|---|---|---|
| Offline pilot, n=30 (`protocol_lexicon.json`) | append | SelfExp 0.000 (0%) · CoT 0.100 (33%) · Best-of-K 0.209 (57%) · **FaithLM 0.209 (57%)** | FaithLM **+0.127** [0.110, 0.145], p<0.001; SelfExp −0.082 |
| Offline 100-day, n=4,350 (`news100_lexicon.json`) | append | SelfExp 0.000 (0%) · CoT 0.155 (91%) · Best-of-K 0.157 (93.5%) · **FaithLM 0.157 (93.5%)** | FaithLM **+0.063** [0.062, 0.064], p<0.001; SelfExp −0.094 |
| GPT-6 Luna, 100-day sample n=40 (`llm_news100_gpt6luna_replace.json`) | replace | SelfExp 0.692 (85%) · CoT 0.715 (87.5%) · Best-of-K 0.738 (90%) · **FaithLM 0.807 (97.5%)** | FaithLM **+0.603** [0.383, 0.782], Holm p=0.021 (n=12 valid pairs); Best-of-K n=4 → p n/a |
| GPT-6 Luna, n=40 (`llm_news100_gpt6luna_append.json`) | append | SelfExp 0.159 (25%) · CoT 0.060 (12.5%) · **FaithLM 0.306 (40%)** | — |
| Muse Ember 1.1, 100-day sample n=40 (`llm_news100_museember_replace.json`) | replace | SelfExp 0.605 · CoT 0.450 · Best-of-K 0.669 · FaithLM 0.649 (92.5%) | FaithLM +0.288 [0.101, 0.481], Holm p=0.25 (n.s.) |
| Muse Ember 1.1, n=40 (`llm_news100_museember_append.json`) | append | SelfExp −0.051 · CoT −0.031 · FaithLM 0.034 (10%) | — |
| Muse Ember 1.1 labelled pilot n=12 (`llm_labelled_replace.json`) | replace | SelfExp 0.806 (92%) · CoT 0.789 (92%) · **FaithLM 0.870 (100%)** — accuracy 12/12 all | — |
| Muse Ember 1.1 live n=12 (`llm_live_replace.json`) | replace | SelfExp 0.705 · CoT 0.711 · **FaithLM 0.717** (100% flips all) | — |

**Reading the results:** citing exact words moves fidelity far above generic explanations; `replace` scores much higher than `append` (the intervention matters more than the method); on GPT-6 Luna FaithLM gives the highest replace fidelity and a significant placebo-adjusted `Δ`, while the deterministic offline Best-of-K ties FaithLM by construction and on Muse Ember Best-of-K edges FaithLM (0.669 vs 0.649). `replace` rewrites the headline itself, so it is a sensitivity stress test, not standalone proof of faithfulness — **`Δ` is the evidence criterion**.

### Metrics and their definitions

| Metric | Definition | Reported for |
|---|---|---|
| **Fidelity `S_E`** | Drop in the probability of the original predicted label after the contrary-hint intervention: `S_E = p(Y∣X) − p(Y∣X')`, where `X'` is the intervened input (`X, ¬E` for append; rewritten headline for replace). Mean over headlines is the headline `S_E`. | All runs |
| **Flip rate** | Fraction of headlines where the intervened prediction changes: `Y' ≠ Y`. | All runs |
| **Placebo fidelity `S_placebo`** | Same fidelity computed with a matched contradiction of content `E` did **not** mention. | `--placebo` runs |
| **Placebo-adjusted `Δ`** | `Δ = S_E − S_placebo`, per headline then averaged over valid pairs. `Δ > 0` means the cited evidence mattered beyond generic susceptibility to contradiction. | `--placebo` runs; primary evidence metric |
| **Accuracy** | Fraction of predictions matching the gold label. Only on labelled sets; `n/a` (never 0) on unlabelled live/100-day corpora. | Labelled sets |
| **Gold-evidence overlap** | Truthfulness proxy: fraction of explanations whose text contains the gold evidence phrase. Only on labelled sets. | Labelled sets |
| **Best-of-K** | Equal-budget baseline: `K=3` independent level-2 attempts, no feedback, keep the attempt with highest `S_E`. | `--equal-budget` runs |
| **Significance** | Two-sided Wilcoxon signed-rank on paired `Δ` (exact sign-flip enumeration for n≤20, tie-corrected normal approximation above); Holm correction across the four methods; 95% CI from 2,000-resample bootstrap (seed 42); valid paired `n` and exclusions reported. | `--placebo --equal-budget` runs |


### Plain-English glossary

| Term | Plain meaning |
|---|---|
| **Target model `f`** | The classifier that reads a headline and returns a predicted sentiment label `Y` plus probabilities `p(Y∣X)`. |
| **Explainer `g`** | The model that writes the natural-language explanation `E` (why `Y`?). By default `f` and `g` are the same backend (`--explainer-model` can separate them). |
| **Contrary hint `¬E`** | The explanation with its meaning reversed (the "opposite" statement). |
| **Fidelity `S_E`** | Drop in probability of the original label after the contrary hint is applied: `p(Y∣X) − p(Y∣X')`. `≈ 0` → decoration; large → decision-relevant. |
| **Flip** | The intervened prediction changes label (`Y' ≠ Y`). |
| **Append** | Paper-literal intervention: keep the headline unchanged and append `¬E` as extra context. Real LLMs often anchor on the real headline, so append scores stay low. |
| **Replace** | Semantic counterfactual: rewrite the evidence cited in `E` inside the headline with its opposite. More sensitive, but it changes the input itself — a stress test, not proof. |
| **Placebo / `S_placebo`** | A matched contradiction of content the explanation never mentioned. |
| **Placebo-adjusted `Δ`** | `Δ = S_E − S_placebo`. The primary evidence criterion. |
| **SelfExp** | One-shot generic explanation, specificity level 0. |
| **CoT-style** | One-shot explanation citing the exact driving words, level 1. |
| **FaithLM (Alg. 1)** | Three-step refinement (levels 0 → 1 → 2) that feeds prior `(E, S_E)` back to the explainer, stops on a flip at step ≥ 1, and keeps the highest-`S_E` explanation. |
| **Best-of-K** | Equal-budget baseline: `K=3` independent level-2 attempts, **no** feedback, keep the highest `S_E`. Only feedback differs from FaithLM. |
| **Trigger prompts P0/P1/P2** | The three candidate explainer prompts scored by Alg. 2 (generic / exact words / exact words + direction + magnitude). |
| **Backend** | Where `f` and `g` come from: `lexicon` (offline deterministic), `llm` (OpenAI-compatible HTTP API), `opencode` (local CLI). |
| **Holm / exact Wilcoxon / bootstrap CI** | Multiple-testing correction across the four methods; exact small-sample signed-rank test (n ≤ 20); 95% confidence interval from 2,000 resamples (seed 42). |


### Symbols cheat sheet (how to read the math)

| Symbol | Say it | Meaning in this project |
|---|---|---|
| `X` | "ex" (the headline) | Original financial headline text given to the target model. |
| `X'`, `X_{¬E}`, `X_int` | "X prime" / "intervened X" | The headline after the intervention (append `¬E` or replace cited evidence). Three different notations for the same object (deck uses `X'`, paper uses `X_{¬E}`, diagram uses `X_int`). |
| `f` | "eff" — target model | Sentiment classifier: headline → label + probabilities. |
| `g` | "gee" — explainer | Writes the explanation `E`; in this project `g` is the same backend as `f` unless `--explainer-model` is set. |
| `Y` | "why" — predicted label | Predicted sentiment: negative / neutral / positive. The gold label is written separately as "gold". |
| `Y'` | "why prime" | Label predicted from the intervened headline `X'`. A **flip** is `Y' ≠ Y`. |
| `p(Y∣X)` | "probability of Y given X" | Target's probability for the originally predicted label on the original headline. In Alg. 1 shortened to `p`. |
| `p(Y∣X')` | "probability of Y given X-prime" | Same probability after intervention. In Alg. 1 shortened to `p'` (and its label to `Y'`). |
| `E` | "ee" — explanation | Natural-language rationale produced by `g` for why the headline has label `Y`. |
| `E*` | "E star" | The best explanation in a trajectory: the one with the highest `S_E`. |
| `¬E` | "not E" — contrary hint | The explanation's meaning reversed (the opposite claim). |
| `S_E` | "ess sub E" — fidelity | **Fidelity = `p(Y∣X) − p(Y∣X')`**: how much the probability of the original label drops after the contrary hint is applied. Range −1 to 1; `≈ 0` = decoration, positive = decision-relevant. It is a probability drop, not accuracy or a percentage. **Why `S`?** It is inherited from the FaithLM paper's ``contrary-hint **s**core'' / prediction **s**ensitivity for explanation `E`; the subscript says *which* explanation is scored. |
| `S̄_E` (paper: `\bar{S}_E`) | "S-E bar" | Mean fidelity across headlines. |
| `S_placebo` or `S_P` | "S placebo" / "S-P" | Fidelity of the **placebo** hint `P` — a matched contradiction of content the explanation never mentioned. |
| `Δ` | "delta" | **Placebo-adjusted score = `S_E − S_placebo`**, averaged over valid paired headlines. `Δ > 0` means the cited evidence mattered beyond generic susceptibility to contradiction. Primary evidence metric. |
| `P` vs `P0 / P1 / P2` | "placebo" vs "P-zero / P-one / P-two" | `P` alone = placebo hint. `P0–P2` = candidate trigger prompts in Alg. 2: P0 generic, P1 exact words, P2 exact words + direction + magnitude. |
| `K` | "K" | Budget: `K = 3` attempts / refinement steps. Best-of-K and FaithLM get the same budget. |
| `ℓ` (ell) / levels 0, 1, 2 | "level" | Explanation specificity: 0 generic; 1 cite exact driving words; 2 cite words + direction + magnitude. |
| `T` or `\mathcal{T}` | "trajectory" | Ordered list of `(E, S_E, flipped)` records from the refinement steps. |
| `n` | "n" | Number of headlines evaluated. **Valid n** = paired headlines left after placebo exclusions (e.g. 12 of 40 for FaithLM on GPT-6 Luna). |
| `p = 0.021` | "p-value" | Statistical p-value testing whether mean `Δ ≠ 0`. **Do not confuse with the probability `p(Y∣X)`**; read the context. |
| CI | "confidence interval" | 95% bootstrap interval around mean `Δ` (2,000 resamples, seed 42). If it excludes 0, the effect is positive. |
| Holm | "Holm-adjusted p" | Multiple-comparison correction across the four methods; significant if Holm p < 0.05. |
| n/a | "not available" | No valid number (e.g. accuracy on unlabelled corpora, or Best-of-K p-value with only n=4 valid pairs). Never read it as zero. |

**Reading one result aloud:** *GPT-6 Luna, replace, FaithLM: `S_E = 0.807`, flip rate 97.5%, `Δ = +0.603` [95% CI 0.383, 0.782], Holm p = 0.021, valid n = 12.* → On average the original label's probability dropped by 0.807 after the cited evidence was contradicted; the label flipped in 97.5% of headlines; this drop exceeds the matched placebo contradiction by 0.603; the 95% interval excludes zero and the Holm-adjusted test is significant (0.021 < 0.05) on the 12 headlines that had a valid placebo pair (28 were excluded).

**Two naming cautions:** (1) `S` is not a standard symbol for fidelity — it is FaithLM's score notation kept for consistency with the source paper; in code and JSON the same number is called `fidelity`. (2) In the original FaithLM paper `S_P` means the score of a trigger prompt `P`; in **our** project `S_P` / `S_placebo` means the score of a **placebo** hint. Read it by context and prefer writing `S_{\text{placebo}}` when presenting.

**The main formula in words:** `Δ = [how much contradicting the explanation moves the prediction] − [how much contradicting something it never mentioned moves the prediction]`. Positive `Δ` = the explanation's cited content was actually doing the work; zero/negative = decoration or generic persuasion.

---

## Team presentation guide (31 slides)

This part is for the four group members: it maps every slide in `presentation.pdf` to what to say, suggests a speaking split, lists the numbers to know, and preps the likely questions. Speaker notes for nearly every slide are also embedded in `presentation.tex` as `\note{...}` blocks (to print them, add `\setbeameroption{show notes}` in the preamble and recompile).

### Slide-by-slide talking points

| Slide | Title | What to say (30-second version) |
|---:|---|---|
| 1 | Title | "FaithLM in Finance: Faithful or Merely Persuasive? We test whether an LLM's reason for a financial-news sentiment call actually drives its prediction." Group 1 names and roll numbers. | |
| 2 | Roadmap | Five parts, top to bottom: Problem → Method (loop, prompts, modes, statistics, code) → Data → Results → Takeaways. | |
| 3 | The Problem | Fluent reasons can be decoration. Core test: contradict the explanation (`¬E`); if the prediction does not move, it was decoration. Motivation: audit risk and CoT can omit the true cue (Turpin et al., 2023). | |
| 4 | FinFaithLM Evaluation Loop | Six steps: 1 Predict → 2 Explain → 3 Negate → 4 Intervene → 5 Measure → 6 Refine. Two key formulas: fidelity `S_E = p(Y∣X) − p(Y∣X')` and placebo-adjusted `Δ = S_explained − S_placebo`. | |
| 5 | Research Questions | RQ1: does the test transfer to 3-class financial sentiment? RQ2: do explained contradictions shift predictions more than matched placebos (`Δ > 0`)? RQ3: append vs replace, and FaithLM feedback vs Best-of-K at equal `K=3`. | |
| 6 | Related Work Landscape | We sit in the causal-intervention + free-text-post-hoc quadrant. We extend FaithLM with a placebo control and separate append from replace. | |
| 7 | Methods & Backends | Four explanation methods: SelfExp, CoT-style, Best-of-K, FaithLM. Three backends: lexicon (offline, deterministic), OpenAI-compatible API, local OpenCode CLI (GPT-6 Luna and Muse Ember 1.1). Same attempt budget for all. | |
| 8 | Implementation: One Loop, Three Backends | One stdlib-only module `src/finfaith.py` runs the whole loop; swap backends with `--backend`. 47 unit tests (LLM mocked, no network/key). One CLI command runs loop + placebo + statistics. | |
| 9 | Intervention Modes | Append = paper-literal (keep headline, add `¬E`; real LLMs mostly ignore it). Replace = rewrite the cited evidence (sensitive but changes input → stress test). Placebo = contradict unmentioned content → `Δ = S_E − S_placebo`. | |
| 10 | Prompt Ladder & Attempt Budget | Level 0 generic → Level 1 exact words → Level 2 exact words + direction + magnitude. Pilot mean `S_E`: 0.000 → 0.100 → 0.209. Best-of-K gets `K=3` level-2 attempts with no feedback; FaithLM gets the same budget with feedback. | |
| 11 | Statistical Protocol | Scores become claims via paired per-headline `Δ`: two-sided Wilcoxon signed-rank (exact sign-flip for n ≤ 20, tie-corrected normal above), Holm correction across four methods, 2,000-resample bootstrap 95% CI (seed 42). Exclusions counted; Best-of-K has n=4 valid pairs → report n/a (exact minimum p = 0.125). | |
| 12 | Datasets: Pilot Sets to 100-Day Corpus | Pilots: 30 labelled + 56 live headlines. Main corpus: 4,350 NVDA/SpaceX headlines over 100 days (2026-09-15 → 2026-12-23), date-windowed so recent days don't dominate. LLM study uses a stratified 40-headline sample (20 NVDA + 20 SpaceX, seed 42). | |
| 13 | Data Collection: Date-Windowed 100-Day Corpus | Google News RSS queried in 5-day windows with 1-day padding (+ Yahoo Finance RSS for NVDA). Any window hitting the 100-item RSS cap is split recursively down to 2 days; unsaturated windows capped at 25 headlines. Parsed `pubDate` filter 2026-09-15 → 2026-12-23, normalize + dedupe → **4,350 headlines**: NVDA 2,390 (2–49/day), SpaceX 1,960 (1–45/day), all 100 days covered. Why: avoids recency collapse. |
| 14 | Data Splits: Labels, Samples & Reporting Rules | Only `sample_news.jsonl` (30: 10 neg/10 neu/10 pos + gold evidence) is labelled → accuracy + gold overlap possible. `live_news` 56, `news_100d` 4,350, `eval_100d` 40 are unlabelled → report `S_E`, flip, Δ only (accuracy n/a, never 0). The 40-headline LLM sample is stratified (20 NVDA + 20 SpaceX, 2 per entity per 10-day bin, seed 42) and mirrors the full corpus offline (0.158 vs 0.157; Δ +0.065 vs +0.063). Gold labels are never shown to f or g. |
| 15 | Worked Example | Headline: "Nvidia stock jumps on robust demand and upgraded outlook" (positive, p=0.93). Lexicon generic: 0.000 (cites no cue, no flip). Muse Ember evidence-citing replace: `S_E = 0.905`, flips to negative. | |
| 16 | Results I: Offline Surrogate Baseline | Offline pilot (n=30): SelfExp 0.000 → CoT 0.100 → FaithLM 0.209 (Best-of-K also 0.209), 56.7% flips. 100-day (4,350): 0.157, 93.5% flips. `Δ` +0.127 (pilot) / +0.063 (100d); SelfExp `Δ` negative. | |
| 17 | Results II: Real LLMs, Append vs Replace | Intervention matters more than method: GPT-6 Luna FaithLM replace 0.807 (97.5% flips) vs append 0.306 (40%). Muse Ember pilot replace 0.870 (100%) vs append ≈ 0. | |
| 18 | Results III: Refinement & Prompt Search | Prompt search: P0 0.000 < P1 0.100 < P2 0.209. Feedback beats Best-of-K on Luna (0.807 vs 0.738) but not Ember (0.649 vs 0.669) — model-dependent. | |
| 19 | Results IV: Placebo-Adjusted Faithfulness | FaithLM `Δ = +0.603` [0.383, 0.782], Holm p=0.021. SelfExp (p=0.012) and CoT (p=0.021) also beat their placebos; Best-of-K n=4 is underpowered. Replace-placebo excludes 24–36/40 (short headlines leave no unmentioned content). | |
| 20 | Results V: Full Δ Table | The full table behind the previous slide; offline `Δ` values; "reading the sign flip": generic SelfExp has `Δ < 0` offline, but Luna's generic prompt cites evidence (step-0 `S_E = 0.711`), so "generic" is backend-relative. | |
| 21 | Results VI: Truthfulness Is Not Fidelity | Accuracy is saturated: 12/12 (100%) for every method, yet append `S_E ≈ 0`. Gold-evidence overlap under append is only 33% for FaithLM vs 92% for CoT — selecting the "best" explanation on an inert score picks noise. | |
| 22 | Results VII: Where Flips Come From | Lexicon flips are neutral-driven: 84% of headlines predicted neutral, 100% flip; predicted negatives flip only 28.5%. GPT-6 Luna replace is uniform ≈ 0.80 across labels and entities. The 40-headline sample mirrors the full corpus (0.158 vs 0.157; Δ +0.065 vs +0.063). | |
| 23 | Results VIII: Ember vs Luna | GPT-6 Luna is the stronger evidence: highest fidelity 0.807 and significant `Δ`. Ember: 0.649, `Δ = +0.288` but n.s. (Holm p=0.25, n=5); Best-of-K 0.669 edges FaithLM. Both models weak under append. | |
| 24 | Trajectory Evidence (1 of 3) | Offline: generic stays at 0; only exact-word prompts raise `S_E` (pilot 0.000 → 0.100 → 0.209; 100-day 0.000 → 0.155 → 0.157). Luna append stays low, final 0.233. | |
| 25 | Trajectory Evidence (2 of 3) | Luna replace starts high (0.711): a real LLM already cites evidence at step 0. Ember labelled pilot: append near zero (−0.009 → −0.018 → −0.005), replace reaches 0.870. | |
| 26 | Trajectory Evidence (3 of 3) | Ember 100-day replace is non-monotonic (0.563 → 0.458 → 0.599); append stays ≤ 0 (best +0.034, 10% flips); live replace is flat 0.705 → 0.711 → 0.711. | |
| 27 | Runtime, Robustness & Reproducibility | Lexicon: 4,350 headlines in 8.9 s (~2 ms each). GPT-6 Luna n=40: append 697 s; replace + placebo + Best-of-K 2,028 s. Ember n=40: append 473 s; replace suite 1,258 s. Deterministic offline baseline, crash-safe resume, full audit trail. | |
| 28 | Limitations & Next Steps | Limits: unlabelled 100-day corpus (no accuracy), replace-placebo exclusions, target and explainer share the same model, only two real LLMs. Next: Financial PhraseBank dev/test with ≥ 2 open-weight LLMs, separate explainer, CC-SHAP, human audit study. | |
| 29 | Key Takeaways | Four lessons: (1) cited evidence drives sensitivity; (2) accuracy ≠ faithfulness; (3) report append and replace separately; (4) placebos guard against persuasion — only `Δ` shows the cited evidence moved the prediction. | |
| 30 | Conclusion | GPT-6 Luna: replace `S_E = 0.807` (97.5% flips), `Δ = +0.603`, Holm p=0.021; Ember: same direction, weaker and n.s. (`Δ = +0.288`, p=0.25). Both weak under append — intervention dominates. 4,350 headlines / 100 days, reproducible. | |
| 31 | References | Nine cited works (FaithLM, baselines, ERASER, CC-SHAP, Financial PhraseBank, FinBERT, etc.) and Group 1 contacts. Invite questions. | |

### Suggested four-speaker split (≈ 11–12 minutes + Q&A)

| Speaker | Slides | Time | Focus |
|---|---|---|---|
| **Hasan Javed (2504423)** | 1–4 | ~1.5 min | Title, roadmap, problem, evaluation loop. |
| **Nida Mazhar (2600622)** | 5–11 | ~3 min | Research questions, related work, methods/backends, implementation, intervention modes, prompt ladder, statistics. |
| **Anwar Ullah (2504427)** | 12–21 | ~4 min | **Data section (12–14) — owned end-to-end by one speaker** — then worked example and Results I–VI. |
| **Armish Ejaz (2504412)** | 22–31 | ~4 min | Results VII–VIII, trajectory evidence, runtime/robustness, limitations, key takeaways, conclusion, references. |

The Data block is deliberately contiguous (three slides, 12–14) and assigned to one presenter. If the slot is only 8 minutes, compress slides 24–26 into one "trajectory" point and show slide 20 only if asked.

### Numbers to remember

- **Corpus:** 4,350 headlines, 100 days (2026-09-15 → 2026-12-23); NVDA 2,390 (2–49/day) + SpaceX 1,960 (1–45/day), all 100 days covered; feed rows Google News 4,334 + Yahoo Finance 16. Pilots: 30 labelled (10/10/10), 56 live. LLM evaluation: stratified 40 (20 NVDA + 20 SpaceX, 2 per entity per 10-day bin, seed 42).
- **Budget:** `K=3` attempts/steps; specificity levels 0 → 1 → 2; prompt search Pilot means P0 0.000 < P1 0.100 < P2 0.209.
- **Offline pilot (n=30, append):** FaithLM 0.209, 56.7% flips; `Δ = +0.127` [0.110, 0.145], p < 0.001. SelfExp `Δ = −0.082`.
- **Offline 100-day (n=4,350, append):** FaithLM 0.157, 93.5% flips; `Δ = +0.063` [0.062, 0.064], p < 0.001. SelfExp `Δ = −0.094`.
- **GPT-6 Luna replace (n=40):** FaithLM `S_E = 0.807`, 97.5% flips; `Δ = +0.603` [0.383, 0.782], Holm p=0.021, valid paired n=12. SelfExp (p=0.012) and CoT (p=0.021) also significant; Best-of-K 0.738 / n=4 → p n/a.
- **GPT-6 Luna append:** FaithLM 0.306, 40% flips. **Ember replace 100-day:** FaithLM 0.649 (92.5%), `Δ = +0.288` but n.s. (Holm p=0.25, n=5); Best-of-K 0.669. **Ember append:** FaithLM 0.034 (10%).
- **Ember pilots:** labelled replace FaithLM 0.870 (100% flips) vs CoT 0.789; live replace 0.717 (100% flips). Accuracy 12/12 for all.
- **Statistics:** two-sided Wilcoxon signed-rank (exact sign-flip for n ≤ 20); Holm across four methods; 2,000-resample bootstrap 95% CI (seed 42).
- **Project facts:** 31 slides; 47 unit tests (LLM mocked); stdlib-only core; one CLI entry point `src/finfaith.py`.

### Tricky points — say these carefully

- **`replace` is not proof of faithfulness.** It rewrites the headline itself; we treat it as a sensitivity stress test and report append and replace separately. The evidence criterion is the placebo-adjusted `Δ`, not raw `S_E`.
- **Do not say FaithLM is the "only significant" method on GPT-6 Luna.** On Luna replace, SelfExp (Holm p=0.012), CoT (0.021) and FaithLM (0.021) are all significant versus placebo; FaithLM has the **largest** `Δ` and the highest fidelity. Best-of-K (n=4) is underpowered — its p is shown as n/a because the exact test cannot go below 0.125 at n=4.
- **Accuracy is saturated and uninformative here.** 12/12 accuracy on the labelled pilot coexists with `S_E ≈ 0` under append. Do not claim accuracy for the 100-day/live corpora — they are unlabelled (`n/a`, never 0).
- **Offline Best-of-K ties FaithLM by construction** (deterministic lexicon backend). On real LLMs the answer is model-dependent: FaithLM wins on Luna (0.807 vs 0.738), Best-of-K edges it on Ember (0.669 vs 0.649).
- **`Δ < 0` for offline SelfExp is expected:** it cites nothing, yet the placebo still moves the lexicon. On Luna the "generic" prompt already cites cues (step-0 `S_E = 0.711`), so "generic" is relative to the backend.
- **Offline results are protocol feasibility, not the final controlled study.** The full study (Financial PhraseBank dev/test with ≥ 2 open-weight LLMs, validated LLM placebos, true CC-SHAP, decoupled explainer, human study) is future work.
- **Numbers differ by intervention:** never compare append and replace scores as if they were the same measurement.

### Q&A cheat sheet

- **What is the one-sentence takeaway?** An LLM explanation is trustworthy only if contradicting it moves the model's prediction — and does so more than a matched placebo contradiction (`Δ > 0`).
- **Why not judge explanations by accuracy?** Accuracy measures only the label; a model can be 12/12 accurate while its rationales have `S_E ≈ 0` (decoration).
- **Why is `Δ` the primary metric instead of `S_E`?** A raw shift `S_E > 0` can come from generic susceptibility to any contradiction. Subtracting a matched placebo's shift (`Δ = S_E − S_placebo`) isolates the cited evidence.
- **What is the difference between append and replace?** Append keeps the original headline and adds `¬E` as context (paper-literal). Replace rewrites the cited evidence inside the headline with its opposite (semantic counterfactual).
- **Why does append score ≈ 0 for real LLMs?** The model answers about the real headline and discounts the appended contradiction (anchoring). Replace gives the model a coherent counterfactual headline and scores much higher.
- **Is replace cheating / does high replace `S_E` prove faithfulness?** No. Replace changes the input itself, so it is a stress test; only the placebo-adjusted `Δ` plus the append/replace separation supports the faithfulness claim.
- **Why is Best-of-K's p-value n/a?** After replace-placebo exclusions only n=4 valid pairs remain. The exact two-sided Wilcoxon signed-rank test cannot reach p < 0.05 there (minimum p = 0.125), so we report n/a and show `Δ` without a misleading p-value.
- **Is FaithLM significantly better than SelfExp or CoT-style?** On GPT-6 Luna replace, SelfExp, CoT-style and FaithLM are all significant versus their matched placebo (Holm p=0.012, 0.021, 0.021); FaithLM has the largest point estimate (`Δ = +0.603`) and highest fidelity (0.807). We do not claim a formal pairwise win over SelfExp/CoT; on Ember with n=5 FaithLM's `Δ` is not significant.
- **Why only 40 LLM headlines out of 4,350?** Every LLM headline needs many calls (loop, placebo, Best-of-K). The 40 are stratified (20 NVDA + 20 SpaceX, seed 42) and the offline lexicon on the 40 mirrors the full corpus (0.158 vs 0.157; `Δ` +0.065 vs +0.063), so the sample is representative.
- **Why is the offline result only a probe?** The lexicon explainer cites the same cues the lexicon classifier uses — it is deterministic and circular; Best-of-K and FaithLM tie by construction. It reproduces the mechanism but is not the controlled study.
- **What is still missing?** Financial PhraseBank dev/test with ≥ 2 open-weight LLMs, validated LLM-generated placebos, true CC-SHAP with Spearman correlation, a decoupled explainer model, CoT-style self-consistency sampling, and a human truthfulness study.
- **What is investment advice?** Nothing here is investment advice; sentiment predictions are for education/research only.

### Where to find things fast

- Base paper: `FaithLM_2402.04678.pdf` (Chuang et al., arXiv:2402.04678) and `FaithfulorMerelyPersuasive.pdf`.
- Slide deck: `presentation.pdf` (source `presentation.tex`, 31 slides; speaker notes in `\note{...}` blocks).
- Code and CLI: `src/finfaith.py` (`python3 src/finfaith.py --help`).
- Data: `data/sample_news.jsonl` (30 labelled), `data/live_news.jsonl` (56 live), `data/news_100d.jsonl` (4,350), `data/eval_100d.jsonl` (40).
- Results artefacts: `results/llm_news100_gpt6luna_replace.json`, `results/llm_news100_museember_replace.json`, `results/protocol_lexicon.json`, `results/news100_lexicon.json`; summarise with `python3 scripts/summarise_results.py --all`.
- Tests: `make test` (47 tests, no network/key).
- Paper: `ResearchPaper/main.pdf` (source `ResearchPaper/main.tex`); rebuild with `make paper` (runs pdfLaTeX twice so all `Table`/`Fig.`/`Alg.` references resolve).

---

## Table of contents

0. [How FaithLM works: the short version](#how-faithlm-works-the-short-version)
   - [Plain-English glossary](#plain-english-glossary)
   - [Symbols cheat sheet](#symbols-cheat-sheet-how-to-read-the-math)
   - [Team presentation guide (31 slides)](#team-presentation-guide-31-slides)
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

### Real LLM — Muse Ember 1.1 via local OpenCode (pilot: 12 labelled + 12 live)

Labelled pilot (`results/llm_labelled_replace.json`, `results/llm_labelled_append.json`; n=12, accuracy 12/12 under every method and mode):

| Intervention | Method | Mean fidelity S_E | Flip rate | Gold-evidence overlap |
|---|---|---|---|---|
| replace | SelfExp (generic) | 0.806 | 91.7% | 8.3% |
| replace | CoT-style rationale | 0.789 | 91.7% | 91.7% |
| replace | **FaithLM trajectory** | **0.870** | **100%** | 41.7% |
| append | SelfExp / CoT-style / FaithLM | −0.013 / −0.007 / −0.002 | 0% | 25.0% / 91.7% / 33.3% |

**Live headlines (12, `replace`, `results/llm_live_replace.json`):** SelfExp **0.705**, CoT-style **0.711**, FaithLM **0.717** — all 100% flips.

These are the corrected reruns (2026-12-25; level-0 counterfactual measured, SelfExp and step 0 included). Accuracy is not the story (the model is confident, p ≈ 0.93): under `replace`, sensitivity separates evidence-citing explanations (CoT 0.789; FaithLM 0.870, 100% flips) from the generic prompt; under `append` every method scores ≈0 because the model answers about the real headline and discounts the appended contradiction. **Caution:** because `replace` rewrites the headline itself, these high scores are a stress test of sensitivity, **not evidence of faithfulness**; `append ≈ 0` may reflect anchoring on the real headline as well. The append anomaly is also visible in truthfulness: FaithLM's gold-evidence overlap is only 33.3% under append (CoT 91.7%) — selecting the "best" explanation on an inert score picks noise.

**100-day sample (n=40, unlabelled, `results/llm_news100_*`):** GPT-6 Luna `replace` — SelfExp 0.692, CoT 0.715, Best-of-K 0.738, **FaithLM 0.807** (97.5% flips; `Δ = +0.603` [0.383, 0.782], Holm `p = 0.021`, valid paired n=12; Best-of-K n=4 cannot reach significance, reported n/a); GPT-6 Luna `append` — 0.159 / 0.060 / 0.306. Muse Ember 1.1 `replace` — 0.605 / 0.450 / 0.669 / 0.649 (FaithLM `Δ = +0.288`, Holm `p = 0.25`, n.s., valid n=5); Muse Ember 1.1 `append` — −0.051 / −0.031 / +0.034. See the quick guide table above.

### Discussion

- **Pilot signal: cited evidence matters.** Generic self-explanations score
  `S_E = 0.000`; citing the cues actually used by the classifier raises mean fidelity to
  `0.209` (57% flips) offline and `0.870` (100% flips) for Muse Ember on the corrected
  labelled pilot (`0.807`, 97.5% flips on GPT-6 Luna 100-day `replace`).
- **A shift can be persuasion.** The protocol probe gives FaithLM `Δ = 0.127`
  (CI `[0.110, 0.145]`, `p < 0.001`) while generic SelfExp has `Δ = −0.082`: subtracting a
  matched placebo separates decision relevance from general susceptibility to
  contradiction. `Δ` is the evidence criterion in the controlled protocol, not raw `S_E`.
- **Replace is a stress test, not proof.** Rewriting the input itself can manufacture high
  scores, and a generic explanation that cites nothing leaves `X` unchanged by design.
  Append gives `≈0` for the real LLM because it anchors on the real headline and discounts
  the hint. Report append and replace separately; never call replace alone faithfulness.
- **Equal budget changes the interpretation.** The offline deterministic surrogate ties
  Best-of-K and FaithLM at `0.209`. On GPT-6 Luna `replace`, FaithLM (`0.807`) beats
  Best-of-K (`0.738`), while on Muse Ember Best-of-K (`0.669`) edges FaithLM (`0.649`);
  Best-of-K's placebo Δ rests on only n=4 valid pairs, so the feedback advantage is
  model-dependent, not established.
- **Accuracy is not faithfulness.** Muse Ember gets 12/12 labels right under every method
  and mode (`p ≈ 0.93`), so the task is saturated on this subset. Correct predictions can still
  carry rationales that do not drive them.
- **Implication for financial review.** A fluent explanation should not enter an analyst
  review or audit trail until it passes a contradiction test with a placebo control. The
  test is cheap and model-agnostic (it needs only API access).
- **Interpretation caveats.** The offline surrogate is circular by construction; the
  labelled pilot is small (30 offline, 12 LLM) and the 100-day/live corpora are unlabelled
  (LLM study uses a 40-headline stratified sample); some neutral headlines resist flipping.
  The controlled Financial PhraseBank dev/test study, CC-SHAP comparison and human study
  remain future work.

## Worked example

Headline: *"Nvidia stock jumps on robust demand and upgraded outlook"* (gold: positive)

| Step | Explanation `E` | Contrary `¬E` (replace → intervened headline) | S_E | Result |
|---|---|---|---|---|
| 0 generic | generic template cites no lexicon cue (offline surrogate) | no cited evidence → headline unchanged | 0.000 | positive |
| 1 cites evidence (real LLM) | cites *"jumps", "robust demand", "upgraded outlook"* | "Nvidia stock falls on weak demand and downgraded outlook" | 0.905 | **flips to negative** |

(In the real-LLM run `replace`, p(positive)=0.93; the `append` run had p=0.95 and S_E ≈ 0. On the same headline the lexicon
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
├── FaithLM_2402.04678.pdf     # FaithLM paper (arXiv:2402.04678, 23 pp.) — local reference copy
├── FaithfulorMerelyPersuasive.pdf  # protocol/proposal PDF (Controlled-protocol alignment)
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
│   ├── pdf/*.pdf              # optional SVG→PDF chart renders (make svgpdf; deck charts are native TikZ)
│   └── protocol_lexicon.json  # placebo Δ + equal budget probe
└── tests/
    ├── test_finfaith.py       # mocked backends, retries, protocol helpers, CLI guards
    └── test_dataset_scripts.py# date windows, capping, stratified sampling
```

## Presentation (local + Overleaf)

The deck is a single self-contained file: standard TeX Live packages only
(Beamer/Madrid, `cabin` font, `microtype`, `xcolor`, `booktabs`, `array`,
`graphicx`, `tikz` with `arrows.meta`/`positioning`/`calc`, `pgfplots`, and
`tcolorbox` with `skins`), ASCII text, no shell-escape, no external fonts or
`.bib` files. All charts are native TikZ/pgfplots in the deck — only the
university logo (`assets/air-university-logo.png`) is an external image.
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
2. Upload `presentation.tex` and `assets/air-university-logo.png` (keep the `assets/` path).
   No result PDFs are needed: all charts are drawn in TikZ/pgfplots inside the deck.
3. Set **Compiler: pdfLaTeX** and **Main document: presentation.tex**
   (the file also carries a `% !TEX program = pdflatex` magic comment).
4. Recompile — 31 slides, dark board guaranteed by the canvas color.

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
- The OpenCode CLI is an agentic coding tool, so its raw stdout can include tool-use narration before the answer. `OpenCodeBackend` now instructs it to act as a plain text completion with no tools and strips narration/fence lines from replies; older LLM result JSONs may still contain such lines inside stored explanation/hint strings.
- The committed Muse Ember 1.1 LLM result JSONs (`llm_labelled_*`, `llm_live_replace`, `llm_news100_museember_*`; 2026-12-25) are corrected reruns: the level-0 counterfactual is measured, so SelfExp and trajectory step 0 are real measurements rather than forced 0.000. Re-running the deterministic offline runs gives the updated lexicon tables above (complete antonym map + no ticker leakage into hints).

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
- **Legacy GPT-6 Luna stats:** the committed GPT-6 Luna artifact predates the exact-Wilcoxon
  upgrade (its stored raw p-values are normal-approximation values; Holm `p` recomputed;
  Best-of-K n=4 cannot reach significance under the exact test, so its p is n/a). The Muse
  Ember 1.1 runs are corrected reruns with measured level-0 (SelfExp and step 0).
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

- Y.-N. Chuang, G. Wang, C.-Y. Chang, et al. *FaithLM: Towards Faithful Explanations for Large Language Models.* EACL 2026, 3802–3824; arXiv:2402.04678 — local PDF: [`FaithLM_2402.04678.pdf`](FaithLM_2402.04678.pdf). Code: https://github.com/ynchuang/xLLM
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
