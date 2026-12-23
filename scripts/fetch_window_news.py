#!/usr/bin/env python3
"""Fetch a comprehensive date-windowed news corpus (default: last 100 days).

Focus entities by default are NVDA (listed stock) and SpaceX (private company
news).  Every Google News query is run per short date window; windows that hit
the RSS 100-item cap are split recursively until they do not, so the snapshot
covers the whole window instead of filling up with the most recent articles.

Usage:
  python3 scripts/fetch_window_news.py                    # last 100 days, NVDA + SpaceX
  python3 scripts/fetch_window_news.py --days 100 --out data/news_100d.jsonl
  python3 scripts/fetch_window_news.py --entities NVDA --days 30
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import finfaith as F

ENTITY_QUERIES = {
    "NVDA": [
        "Nvidia stock",
        "Nvidia",
    ],
    "SpaceX": [
        "SpaceX",
        "SpaceX IPO",
    ],
}
YAHOO_TICKERS = {"NVDA": "NVDA"}


_RATE_LOCK = threading.Lock()
_LAST_CALL = [0.0]
MIN_INTERVAL = 0.75


def _throttle():
    with _RATE_LOCK:
        wait = MIN_INTERVAL - (time.monotonic() - _LAST_CALL[0])
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL[0] = time.monotonic()


def _retry_get_google(query, ticker, attempts=5):
    last = None
    for i in range(attempts):
        _throttle()
        try:
            return F.fetch_google(query, limit=100, ticker=ticker)
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:
                # Respect Retry-After when present, else exponential backoff.
                try:
                    delay = float(e.headers.get("Retry-After", ""))
                except (TypeError, ValueError):
                    delay = 5.0 * (2 ** i)
                time.sleep(min(60.0, delay))
            else:
                time.sleep(1.0 * (2 ** i))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            last = e
            time.sleep(1.0 * (2 ** i))
    raise RuntimeError(f"fetch_google failed for {query!r}: {last}")


def _window_query(query, start, end):
    # One-day padding so boundary semantics of after:/before: cannot drop a day;
    # the caller filters to [start, end] after parsing pubDate locally.
    lo = (start - timedelta(days=1)).isoformat()
    hi = (end + timedelta(days=1)).isoformat()
    return f"{query} after:{lo} before:{hi}"


def _row_date(row):
    raw = row.get("published_at")
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(str(raw)[:10])
        except ValueError:
            return None


def _norm_headline(headline):
    return re.sub(r"\W+", " ", (headline or "").lower()).strip()


def _even_cap(rows, cap):
    if not cap or len(rows) <= cap:
        return rows
    if cap == 1:
        return rows[:1]
    n = len(rows)
    idxs = [round(i * (n - 1) / (cap - 1)) for i in range(cap)]
    return [rows[i] for i in idxs]


def _fetch_task(task, min_window_days, max_per_window=25):
    """Fetch one (entity, query, start, end); split saturated windows.

    Returns a list of (row, task_start, task_end) tuples.
    """
    entity, query, start, end = task
    q = _window_query(query, start, end)
    rows = _retry_get_google(q, entity)
    raw_count = len(rows)
    rows = [r for r in rows if (d := _row_date(r)) is not None and start <= d <= end]
    rows.sort(key=lambda r: (r.get("published_at") or "", r.get("headline") or ""))
    span = (end - start).days + 1
    if raw_count >= 100 and span > min_window_days:
        mid = start + timedelta(days=span // 2)
        out = []
        for sub in ((entity, query, start, mid - timedelta(days=1)),
                    (entity, query, mid, end)):
            out.extend(_fetch_task(sub, min_window_days, max_per_window))
        return out
    return [(r, start, end) for r in _even_cap(rows, max_per_window)]


def _windows(start, end, window_days):
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=window_days - 1))
        yield cur, nxt
        cur = nxt + timedelta(days=1)


_FAILURES = []


def _safe_fetch(task, min_window_days, max_per_window=25):
    try:
        return _fetch_task(task, min_window_days, max_per_window)
    except RuntimeError as e:
        _FAILURES.append(str(e))
        print(f"warning: skipping window after retries: {e}", file=sys.stderr)
        return []


def fetch_window_corpus(entities, days=100, end_date=None, window_days=5,
                        min_window_days=2, workers=1, max_per_window=25):
    end = end_date or datetime.now(timezone.utc).date()
    start = end - timedelta(days=days - 1)
    tasks = []
    for entity in entities:
        for query in ENTITY_QUERIES.get(entity, [entity]):
            for s, e in _windows(start, end, window_days):
                tasks.append((entity, query, s, e))

    collected = []
    _FAILURES.clear()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(lambda t: _safe_fetch(t, min_window_days, max_per_window), tasks):
            collected.extend(res)

    # Optional Yahoo Finance ticker feeds (recent items only; still date-filtered).
    for entity in entities:
        ticker = YAHOO_TICKERS.get(entity)
        if not ticker:
            continue
        try:
            for r in F.fetch_rss(ticker, limit=100):
                collected.append((r, start, end))
        except Exception as e:  # noqa: BLE001 - network source is best-effort
            print(f"skip Yahoo {ticker}: {e}", file=sys.stderr)

    dedup = {}
    dropped_out_of_range = 0
    for row, s, e in collected:
        d = _row_date(row)
        if d is None:
            # Undated items cannot be guaranteed to belong to the 100-day window.
            dropped_out_of_range += 1
            continue
        if d < start or d > end:
            dropped_out_of_range += 1
            continue
        key = _norm_headline(row.get("headline"))
        if not key:
            continue
        if key not in dedup:
            dedup[key] = row

    rows = sorted(dedup.values(), key=lambda r: (r.get("published_at") or "", r["headline"]))
    out = []
    for i, r in enumerate(rows, 1):
        entity = r.get("ticker")
        out.append({
            "id": i,
            "ticker": entity,
            "entity": entity,
            "sector": r.get("sector", "GoogleNewsRSS"),
            "headline": r["headline"],
            "published_at": r.get("published_at"),
            "source": r.get("source"),
            "url": r.get("url"),
            "label": None,
            "gold_evidence": None,
        })
    stats = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "days": days,
        "dropped_out_of_range_or_undated": dropped_out_of_range,
        "duplicates_removed": len(collected) - dropped_out_of_range - len(out),
        "fetch_failures": len(_FAILURES),
    }
    return out, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=100, help="window length in days (default 100)")
    ap.add_argument("--end-date", default=None, help="window end YYYY-MM-DD (default today UTC)")
    ap.add_argument("--entities", default="NVDA,SpaceX",
                    help="comma-separated entities (default NVDA,SpaceX)")
    ap.add_argument("--window-days", type=int, default=5, help="initial query window size")
    ap.add_argument("--min-window-days", type=int, default=2, help="stop splitting at this size")
    ap.add_argument("--max-per-window", type=int, default=25,
                    help="cap sampled rows per query-window (0 = no cap)")
    ap.add_argument("--workers", type=int, default=1, help="parallel fetch workers")
    ap.add_argument("--min-interval", type=float, default=1.0,
                    help="minimum seconds between Google News requests")
    ap.add_argument("--out", default="data/news_100d.jsonl")
    a = ap.parse_args(argv)
    global MIN_INTERVAL
    MIN_INTERVAL = max(0.0, a.min_interval)
    entities = [e.strip() for e in a.entities.split(",") if e.strip()]
    end = date.fromisoformat(a.end_date) if a.end_date else None
    rows, stats = fetch_window_corpus(
        entities, days=a.days, end_date=end, window_days=a.window_days,
        min_window_days=a.min_window_days, workers=a.workers,
        max_per_window=a.max_per_window)
    out = Path(a.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parents[1] / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} headlines -> {out}")
    print(f"window: {stats['window_start']} .. {stats['window_end']} "
          f"({stats['days']} days); dropped={stats['dropped_out_of_range_or_undated']} "
          f"dups={stats['duplicates_removed']} failures={stats['fetch_failures']}")
    for ent in entities:
        sub = [r for r in rows if r.get("entity") == ent]
        if not sub:
            print(f"  {ent}: 0")
            continue
        dates = sorted(str(r.get("published_at"))[:10] for r in sub)
        sources = {}
        for r in sub:
            src = r.get("source") or "unknown"
            sources[src] = sources.get(src, 0) + 1
        top = ", ".join(f"{k} {v}" for k, v in sorted(sources.items(), key=lambda x: -x[1])[:5])
        print(f"  {ent}: {len(sub)}  dates {dates[0]}..{dates[-1]}  top sources: {top}")


if __name__ == "__main__":
    main()
