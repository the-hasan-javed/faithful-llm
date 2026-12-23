import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_window_news as W
import sample_eval as S


class TestDatasetScripts(unittest.TestCase):
    def test_row_date_and_normalisation(self):
        self.assertEqual(W._row_date({"published_at": "2026-12-21T16:26:55Z"}), date(2026, 12, 21))
        self.assertIsNone(W._row_date({"published_at": "bad"}))
        self.assertEqual(W._norm_headline("Nvidia's stock  jumps!"), "nvidia s stock jumps")

    def test_window_query_pads_dates(self):
        q = W._window_query("Nvidia stock", date(2026, 10, 1), date(2026, 10, 5))
        self.assertIn("after:2026-09-30", q)
        self.assertIn("before:2026-10-06", q)

    def test_even_cap_spreads_selection(self):
        rows = list(range(100))
        capped = W._even_cap(rows, 25)
        self.assertEqual(len(capped), 25)
        self.assertEqual(capped[0], 0)
        self.assertEqual(capped[-1], 99)
        self.assertEqual(len(set(capped)), 25)
        self.assertEqual(W._even_cap(rows[:5], 25), rows[:5])

    def test_windows_cover_range_without_gaps(self):
        wins = list(W._windows(date(2026, 9, 15), date(2026, 12, 23), 5))
        self.assertEqual(wins[0][0], date(2026, 9, 15))
        self.assertEqual(wins[-1][1], date(2026, 12, 23))
        for (_, prev_end), (next_start, _) in zip(wins, wins[1:]):
            self.assertEqual(next_start.toordinal(), prev_end.toordinal() + 1)

    def test_sample_corpus_is_entity_and_date_balanced(self):
        rows = []
        for ent in ("NVDA", "SpaceX"):
            for day in range(100):
                d = date(2026, 9, 15).toordinal() + day
                rows.append({"id": len(rows) + 1, "entity": ent, "ticker": ent,
                             "published_at": date.fromordinal(d).isoformat(),
                             "headline": f"{ent} headline {day}"})
        out = S.sample_corpus(rows, ["NVDA", "SpaceX"], per_bin=2, bins=10, seed=42)
        self.assertEqual(len(out), 40)
        self.assertEqual(sum(r["entity"] == "NVDA" for r in out), 20)
        self.assertEqual(sum(r["entity"] == "SpaceX" for r in out), 20)
        self.assertEqual(len({r["id"] for r in out}), 40)
        out2 = S.sample_corpus(rows, ["NVDA", "SpaceX"], per_bin=2, bins=10, seed=42)
        self.assertEqual([r["id"] for r in out], [r["id"] for r in out2])


if __name__ == "__main__":
    unittest.main()
