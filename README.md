# FinFaithLM — FaithLM (arXiv:2402.04678) for financial news

**Idea in one line:** an LLM's explanation for a stock-news sentiment call is only
trustworthy if *contradicting* the explanation changes the call. We test that with
FaithLM's contrary-hint intervention and iteratively refine the explanation until it does.

## Why this application? (options considered)

| Option | Verdict |
|---|---|
| Sentiment explanation for a headline (chosen) | Clear 3-class decision, gold evidence is quotable, fidelity = flip/probability drop. Succinct for a term project. |
| Sector classification w/ explanation | Easy, but sector is usually explicit in the text — explanations trivially faithful, little to test. |
| Buy/sell/hold recommendation | High-stakes and attractive, but needs price data, look-ahead care, and advice disclaimers — scope creep. |
| Earnings-call Q&A explanation | Rich evidence, but data licensing/format effort is large for one term. |
| **Sentiment (chosen)** | Same pipeline extends to all of the above: swap the prompt/labels, keep the fidelity loop. |

## Method (paper → this repo)

- Target model `f(X)` predicts sentiment (negative/neutral/positive); explainer `g` produces a natural-language explanation `E`.
- **Contrary hint** `¬E`: semantically opposite rewrite of `E`. Fidelity `S_E = p(Y|X) − p(Y|X,¬E)`; large drop / label flip ⇒ faithful.
- **Alg. 1**: trajectory of `(E, S_E)` pairs iteratively refines `E` (generic → 1 cue → 3 cues + direction), stopping on a flip.
- **Alg. 2**: candidate trigger prompts scored by mean fidelity; best prompt kept.

## Run it (no API key, stdlib only)

```bash
python3 src/finfaith.py --optimise-prompt          # bundled labelled headlines (30)
python3 src/finfaith.py --source rss --ticker AAPL # live Yahoo Finance RSS, no key
python3 -m unittest discover -s tests -v
```

Optional real-LLM backend (Ollama local or any OpenAI-compatible API):

```bash
python3 src/finfaith.py --backend llm --model llama3.2 --base-url http://localhost:11434/v1
OPENAI_API_KEY=... python3 src/finfaith.py --backend llm --model gpt-4o-mini --base-url https://api.openai.com/v1
python3 src/finfaith.py --source newsapi --query "earnings"   # if NEWSAPI_KEY set
```

Outputs: `results/results.json` (per-headline trajectories) + `results/results.svg` (fidelity by step).

## Results on the bundled set (offline surrogate backend)

| Method | Mean fidelity S_E | Flip rate | Gold-evidence overlap |
|---|---|---|---|
| SelfExp (generic, 1-shot) | 0.000 | 0% | 0% |
| CoT-style rationale | 0.097 | 33% | 57% |
| **FaithLM trajectory (ours)** | **0.171** | **43%** | **63%** |

Trigger-prompt search: P0 generic 0.000 < P1 evidence 0.097 < **P2 evidence+direction+magnitude 0.167**.

## Honest limitations

- Offline backend is a transparent lexicon surrogate for `f`, so accuracy (100% on toy, lexicon-aligned headlines) is *not* a claim — the fidelity contrast is the point. The `llm` backend removes the surrogate (explainer ≠ classifier features) and is the real FaithLM test.
- Fidelity can be gamed by longer contrary hints (ours cites ≤3 cues); human-rated truthfulness is future work.
- RSS headlines are unlabelled → fidelity/flip only, no accuracy. Nothing here is investment advice.

## Files

`src/finfaith.py` (all logic) · `data/sample_news.jsonl` (30 labelled headlines) · `tests/` · `presentation.tex` (blackboard Beamer deck; build: `pdflatex presentation.tex`)
