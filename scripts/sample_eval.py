#!/usr/bin/env python3
"""Draw a reproducible stratified evaluation sample from the 100-day corpus.

The sample is balanced across entities (default NVDA and SpaceX) and across
10-day bins spanning the corpus window, so all 100 days are represented.

Usage:
  python3 scripts/sample_eval.py --data data/news_100d.jsonl --out data/eval_100d.jsonl
  python3 scripts/sample_eval.py --per-bin 3 --seed 42   # 60 headlines: 30 per entity
"""
import argparse
import json
import random
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _date(row):
    raw = row.get("published_at") or ""
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).date()
    except ValueError:
        return date.fromisoformat(str(raw)[:10])


def sample_corpus(rows, entities, per_bin=2, bins=10, seed=42):
    rng = random.Random(seed)
    dated = [(r, _date(r)) for r in rows if r.get("entity") in entities or r.get("ticker") in entities]
    if not dated:
        return []
    lo = min(d for _, d in dated)
    hi = max(d for _, d in dated)
    total_days = (hi - lo).days + 1
    out = []
    for ent in entities:
        ent_rows = [(r, d) for r, d in dated if (r.get("entity") or r.get("ticker")) == ent]
        for b in range(bins):
            b_start = date.fromordinal(lo.toordinal() + (b * total_days) // bins)
            b_end = date.fromordinal(lo.toordinal() + ((b + 1) * total_days) // bins - 1)
            pool = sorted((r for r, d in ent_rows if b_start <= d <= b_end),
                          key=lambda r: (r.get("published_at") or "", r.get("headline") or ""))
            rng.shuffle(pool)
            out.extend(pool[:per_bin])
    out.sort(key=lambda r: (r.get("published_at") or "", r.get("id") or 0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data/news_100d.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/eval_100d.jsonl"))
    ap.add_argument("--entities", default="NVDA,SpaceX")
    ap.add_argument("--per-bin", type=int, default=2,
                    help="headlines per entity per 10-day bin (default 2 -> 40 total)")
    ap.add_argument("--bins", type=int, default=10, help="number of date bins")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
    entities = [e.strip() for e in a.entities.split(",") if e.strip()]
    sample = sample_corpus(rows, entities, per_bin=a.per_bin, bins=a.bins, seed=a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in sample))
    print(f"wrote {len(sample)} sampled headlines -> {out}")
    for ent in entities:
        sub = [r for r in sample if (r.get("entity") or r.get("ticker")) == ent]
        if sub:
            dates = sorted(str(r.get("published_at"))[:10] for r in sub)
            print(f"  {ent}: {len(sub)}  dates {dates[0]}..{dates[-1]}")


if __name__ == "__main__":
    main()
