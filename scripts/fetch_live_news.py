#!/usr/bin/env python3
"""Fetch a live, no-key financial-headline corpus into data/live_news.jsonl.

Sources (verified reachable, no API key): Yahoo Finance RSS (per ticker),
Google News RSS (per query), CNBC top-stories RSS, MarketWatch top-stories RSS.
Labels stay None: live headlines are unlabelled, so evaluation on this set
reports fidelity/flip only, never accuracy.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import finfaith as F

def main():
    rows, seen = [], set()
    def add(new):
        for r in new:
            k = r["headline"].lower()
            if k not in seen:
                seen.add(k); rows.append({**r, "id": len(rows) + 1})
    for t in ["AAPL", "NVDA", "MSFT", "TSLA", "JPM", "XOM"]:
        try: add(F.fetch_rss(t, limit=5))
        except Exception as e: print(f"skip Yahoo {t}: {e}")
    for q in ["Nvidia stock", "Apple earnings", "Tesla stock", "JPMorgan stock"]:
        try: add(F.fetch_google(q, limit=5))
        except Exception as e: print(f"skip Google {q}: {e}")
    for name in ["cnbc", "marketwatch"]:
        try: add(F.fetch_named(name, limit=5))
        except Exception as e: print(f"skip {name}: {e}")
    out = Path(__file__).resolve().parents[1] / "data" / "live_news.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} live headlines -> {out}")
    for r in rows: print(f"  {r['id']:2d} [{r['sector']}/{r['ticker']}] {r['headline'][:90]}")

if __name__ == "__main__":
    main()
