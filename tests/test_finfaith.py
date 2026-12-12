import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import finfaith as F

class TestFinFaithLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = F.LexiconBackend()
        cls.records = F.load_jsonl(Path(__file__).resolve().parents[1] / "data/sample_news.jsonl")

    def test_classifier_accuracy_on_bundled_news(self):
        ok = sum(self.backend.predict(r["headline"])[0] == r["label"] for r in self.records)
        self.assertGreaterEqual(ok / len(self.records), 0.9)

    def test_generic_explanation_has_zero_fidelity(self):
        row = F.run_trajectory(self.backend, self.records[0], max_steps=1,
                               prompt=F.TRIGGER_PROMPTS["P0_generic"])
        self.assertEqual(row["trajectory"][0]["fidelity"], 0.0)
        self.assertFalse(row["trajectory"][0]["flipped"])

    def test_refined_explanation_beats_generic(self):
        rows = [F.run_trajectory(self.backend, r) for r in self.records]
        generic = sum(r["trajectory"][0]["fidelity"] for r in rows) / len(rows)
        best = sum(r["best"]["fidelity"] for r in rows) / len(rows)
        self.assertGreater(best, generic)
        self.assertGreater(sum(r["best"]["flipped"] for r in rows), 0)

    def test_contrary_hint_opposes_evidence(self):
        rec = self.records[0]
        hint = self.backend.negate(self.backend.explain(rec, "positive", 2), rec, "positive", 2)
        self.assertIn("misses", hint)
        self.assertNotIn("surges", hint)

    def test_trigger_prompt_optimisation_picks_specific_prompt(self):
        out = F.optimise_trigger_prompt(self.backend, self.records[:10])
        self.assertEqual(out["best_prompt"], "P2_evidence+direction+magnitude")
        self.assertGreater(out["prompt_scores"]["P2_evidence+direction+magnitude"],
                           out["prompt_scores"]["P0_generic"])

    def test_rss_parser(self):
        import xml.etree.ElementTree as ET
        xml = "<rss><channel><item><title>Apple beats expectations</title></item></channel></rss>"
        titles = [i.findtext("title") for i in ET.fromstring(xml).iter("item")]
        self.assertEqual(titles, ["Apple beats expectations"])

if __name__ == "__main__":
    unittest.main()
