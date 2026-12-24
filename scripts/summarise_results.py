#!/usr/bin/env python3
"""Print a concise Markdown summary of FinFaithLM result JSON files.

Examples
  python3 scripts/summarise_results.py                 # newest results/*.json
  python3 scripts/summarise_results.py --all           # every result JSON
  python3 scripts/summarise_results.py results/foo.json
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import finfaith as _F  # for Holm-Bonferroni adjustment of legacy artifacts

def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"

def fmt(x, digits=4):
    return "n/a" if x is None else f"{x:.{digits}f}"

def display_path(path):
    for base in (Path.cwd(), ROOT):
        try: return path.resolve().relative_to(base.resolve())
        except ValueError: continue
    return path

def latest_result(results_dir):
    files = sorted(Path(results_dir).glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise SystemExit(f"no result JSON files found in {results_dir}")
    return files[0]

def summarise_run(path):
    path = Path(path)
    data = json.loads(path.read_text())
    lines = [f"## `{display_path(path)}`", ""]
    meta = [f"backend: `{data.get('backend')}`", f"n: {data.get('n')}",
            f"source: {data.get('source')}", f"intervention: `{data.get('intervention', 'append')}`"]
    if data.get("placebo"): meta.append("placebo: yes")
    if data.get("equal_budget"): meta.append("best-of-K: yes")
    if data.get("split"): meta.append(f"split: {data['split']}")
    if data.get("max_steps") is not None: meta.append(f"max_steps: {data['max_steps']}")
    if data.get("generated_at"): meta.append(f"generated_at: {data['generated_at']}")
    if data.get("elapsed_seconds") is not None: meta.append(f"elapsed: {data['elapsed_seconds']}s")
    lines += ["- " + " | ".join(meta), "",
              "| Method | Mean fidelity S_E | Flip rate | Accuracy | Gold-evidence overlap |",
              "|---|---:|---:|---:|---:|"]
    for name, m in data.get("methods", {}).items():
        lines.append(f"| {name} | {fmt(m.get('mean_fidelity'))} | {pct(m.get('flip_rate'))} | "
                     f"{pct(m.get('accuracy'))} | {pct(m.get('truthfulness_overlap'))} |")
    if any(m.get("mean_delta") is not None for m in data.get("methods", {}).values()):
        # Holm-adjusted p: stored if present, else recomputed from stored raw p
        # (artifacts generated before the adjustment was added stay auditable).
        adj = _F.holm_bonferroni({k: v.get("wilcoxon_p") for k, v in data.get("methods", {}).items()})
        lines += ["", "| Method | Mean S_E | Mean placebo S_E | Mean Δ | Δ 95% CI | Wilcoxon p | Holm p | Excluded | Invalid placebo |",
                  "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
        for name, m in data.get("methods", {}).items():
            ci = m.get("ci95") or [None, None]
            p_adj = m.get("wilcoxon_p_adj", adj.get(name))
            lines.append(f"| {name} | {fmt(m.get('mean_fidelity'))} | {fmt(m.get('mean_placebo_fidelity'))} | "
                         f"{fmt(m.get('mean_delta'))} | [{fmt(ci[0])}, {fmt(ci[1])}] | "
                         f"{fmt(m.get('wilcoxon_p'), 4)} | {fmt(p_adj, 4)} | {m.get('placebo_excluded', 0)} | "
                         f"{fmt(m.get('placebo_invalid'), 0) if m.get('placebo_invalid') is not None else 'n/a'} |")
    curve = data.get("fidelity_by_trajectory_step") or []
    if curve:
        lines += ["", "- Fidelity by trajectory step: " + " → ".join(fmt(v) for v in curve)]
    tpo = data.get("trigger_prompt_optimisation")
    if tpo:
        scores = ", ".join(f"{k} {fmt(v)}" for k, v in tpo.get("prompt_scores", {}).items())
        lines.append(f"- Alg.2 trigger prompt search: {scores}; best = `{tpo.get('best_prompt')}`")
    non_flips = []
    for ex in data.get("examples", []):
        best = ex.get("best") or {}
        if not best.get("flipped", False):
            expl = " ".join(str(best.get("explanation", "")).split())
            if len(expl) > 180: expl = expl[:177] + "..."
            ident = f"id {ex.get('id')}"
            if ex.get("ticker"): ident += f" ({ex['ticker']})"
            non_flips.append(f"  - {ident}: predicted {ex.get('predicted')}, "
                             f"S_E={fmt(best.get('fidelity'))} — {expl}")
    if non_flips:
        lines += ["", f"### Non-flips in best trajectory ({len(non_flips)})", *non_flips]
    return "\n".join(lines)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="result JSON files (default: latest run)")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--all", action="store_true", help="summarise every result JSON, newest first")
    a = ap.parse_args(argv)
    if a.files:
        paths = [Path(f) for f in a.files]
    else:
        rdir = Path(a.results_dir)
        if a.all:
            paths = sorted(rdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not paths: raise SystemExit(f"no result JSON files found in {rdir}")
        else:
            paths = [latest_result(rdir)]
    for i, p in enumerate(paths):
        print(summarise_run(p))
        if i + 1 < len(paths): print()

if __name__ == "__main__":
    main()
