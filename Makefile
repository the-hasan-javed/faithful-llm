.PHONY: demo test slides paper live report protocol clean news100 sample100 svgpdf

demo: ## offline lexicon run on the 30 labelled headlines (+ Alg.2 search)
	python3 src/finfaith.py --optimise-prompt

protocol: ## offline protocol probe: placebo Δ + equal-budget best-of-K baseline
	python3 src/finfaith.py --placebo --equal-budget --out results/protocol_lexicon.json

test: ## unit tests (stdlib unittest, mocked LLM backend)
	python3 -m unittest discover -s tests -v

live: ## fetch the 56-headline live corpus (no API key) into data/live_news.jsonl
	python3 scripts/fetch_live_news.py

news100: ## fetch last-100-days NVDA + SpaceX corpus into data/news_100d.jsonl
	python3 scripts/fetch_window_news.py --out data/news_100d.jsonl

sample100: ## draw the reproducible 40-headline stratified evaluation sample
	python3 scripts/sample_eval.py --data data/news_100d.jsonl --out data/eval_100d.jsonl --per-bin 2

report: ## summarise the newest results/*.json run (use --all for every run)
	python3 scripts/summarise_results.py

svgpdf: ## render results/*.svg to results/pdf/*.pdf for the deck (needs rsvg-convert)
	mkdir -p results/pdf
	for f in results/*.svg; do rsvg-convert -f pdf -o "results/pdf/$$(basename $$f .svg).pdf" "$$f"; done

slides: svgpdf ## build the blackboard deck locally (single file, pdfLaTeX)
	pdflatex -interaction=nonstopmode -halt-on-error presentation.tex
	pdflatex -interaction=nonstopmode -halt-on-error presentation.tex

paper: ## build the IEEE paper (two passes resolve all Table/Fig./Alg. cross-references)
	cd ResearchPaper && pdflatex -interaction=nonstopmode -halt-on-error main.tex
	cd ResearchPaper && pdflatex -interaction=nonstopmode -halt-on-error main.tex

clean: ## remove LaTeX intermediates (keeps the tracked PDFs)
	rm -f presentation.aux presentation.log presentation.nav presentation.out \
	      presentation.snm presentation.toc presentation.fdb_latexmk presentation.fls
	rm -f ResearchPaper/main.aux ResearchPaper/main.log ResearchPaper/main.out \
	      ResearchPaper/main.fdb_latexmk ResearchPaper/main.fls
	rm -rf src/__pycache__ tests/__pycache__
