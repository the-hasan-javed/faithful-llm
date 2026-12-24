import contextlib, io, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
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

    def test_opencode_backend_predict_and_cache(self):
        b = F.OpenCodeBackend("opencode-go/muse-ember-1.1-free")
        fake = mock.Mock(stdout='{"label": "positive", "confidence": 90}\n', stderr="", returncode=0)
        with mock.patch.object(F.subprocess, "run", return_value=fake) as run:
            lab, dist = b.predict("Nvidia stock jumps on robust demand")
            self.assertEqual(lab, "positive"); self.assertAlmostEqual(dist["positive"], 0.9)
            cmd = run.call_args[0][0]
            self.assertEqual(cmd[:4], ["opencode", "run", "--model", "opencode-go/muse-ember-1.1-free"])
            b.predict("Nvidia stock jumps on robust demand")  # cached: no second call
            self.assertEqual(run.call_count, 1)

    def test_opencode_backend_retries_after_timeout(self):
        b = F.OpenCodeBackend()
        fake = mock.Mock(stdout='{"label": "negative", "confidence": 80}\n', stderr="", returncode=0)
        hang = F.subprocess.TimeoutExpired(cmd="opencode", timeout=300)
        with mock.patch.object(F.subprocess, "run", side_effect=[hang, fake]) as run:
            lab, _ = b.predict("Intel misses estimates")
            self.assertEqual(lab, "negative"); self.assertEqual(run.call_count, 2)

    def test_llm_explain_accepts_trajectory_dicts(self):
        b = F.OpenCodeBackend()
        b._chat = lambda p: "because exact words drove it"
        out = b.explain(self.records[0], "positive", 2,
                        trajectory=[{"explanation": "old", "fidelity": 0.1}],
                        prompt=F.LEVEL_PROMPTS[2])
        self.assertEqual(out, "because exact words drove it")

    def test_rss_parser(self):
        import xml.etree.ElementTree as ET
        xml = "<rss><channel><item><title>Apple beats expectations</title></item></channel></rss>"
        titles = [i.findtext("title") for i in ET.fromstring(xml).iter("item")]
        self.assertEqual(titles, ["Apple beats expectations"])

    def test_rss_parser_extracts_date_source_url(self):
        xml = ("<rss><channel><item><title>Nvidia beats expectations - Reuters</title>"
               "<pubDate>Mon, 21 Dec 2026 16:26:55 GMT</pubDate>"
               "<source url='https://reuters.com'>Reuters</source>"
               "<link>https://example.com/a</link></item></channel></rss>")
        rows = F._parse_rss(xml, "NVDA", "GoogleNewsRSS", 10)
        self.assertEqual(rows[0]["published_at"], "2026-12-21T16:26:55Z")
        self.assertEqual(rows[0]["source"], "Reuters")
        self.assertEqual(rows[0]["url"], "https://example.com/a")
        self.assertEqual(rows[0]["ticker"], "NVDA")

    def test_parse_pubdate_handles_bad_or_missing(self):
        self.assertIsNone(F._parse_pubdate(None))
        self.assertEqual(F._parse_pubdate("not a date"), "not a date")
        self.assertEqual(F._parse_pubdate("Mon, 21 Dec 2026 16:26:55 GMT"), "2026-12-21T16:26:55Z")

    def test_lexicon_backend_uniform_interface(self):
        self.assertEqual(self.backend.mode, "append")
        out = self.backend.explain(self.records[0], "positive", 1,
                                   trajectory=[{"explanation": "old", "fidelity": 0.0}],
                                   prompt=F.LEVEL_PROMPTS[1])
        self.assertIn("beats expectations", out)

    def test_cli_rejects_replace_for_lexicon(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                F.main(["--backend", "lexicon", "--intervention", "replace",
                        "--out", str(Path(td) / "r.json")])
            self.assertEqual(cm.exception.code, 2)

    def test_llm_predict_parses_fenced_json_and_fractional_confidence(self):
        b = F.LLMBackend("m", "http://localhost:9/v1")
        b._chat = lambda p: 'Here you go:\n```json\n{"label": "Positive", "confidence": 0.9}\n```'
        lab, dist = b.predict("headline")
        self.assertEqual(lab, "positive")
        self.assertAlmostEqual(dist["positive"], 0.9)

    def test_llm_predict_label_fallback_without_json(self):
        b = F.LLMBackend("m", "http://localhost:9/v1")
        b._chat = lambda p: "The tone of this news is clearly negative."
        lab, _ = b.predict("headline")
        self.assertEqual(lab, "negative")

    def test_llm_chat_retries_transient_error(self):
        b = F.LLMBackend("m", "http://localhost:9/v1")
        payload = io.BytesIO(b'{"choices": [{"message": {"content": "ok"}}]}')
        with mock.patch.object(F.urllib.request, "urlopen",
                               side_effect=[F.urllib.error.URLError("temp"), payload]) as op, \
             mock.patch.object(F.time, "sleep", return_value=None):
            self.assertEqual(b._chat("hi"), "ok")
            self.assertEqual(op.call_count, 2)

    def test_llm_chat_gives_up_after_retries(self):
        b = F.LLMBackend("m", "http://localhost:9/v1")
        b.retries = 2
        with mock.patch.object(F.urllib.request, "urlopen",
                               side_effect=F.urllib.error.URLError("down")) as op, \
             mock.patch.object(F.time, "sleep", return_value=None):
            with self.assertRaises(RuntimeError):
                b._chat("hi")
            self.assertEqual(op.call_count, 2)

    def test_clean_agent_reply_strips_tool_narration(self):
        raw = ("Your prior rationale scored 0 — I'll inspect the repo to find what drove the positive call.\n"
               "I found the exact-word mechanism in `src/finfaith.py`. Now I'll check the recorded runs.\n"
               'The headline is positive because "up at least 5%" signals strong gains.')
        self.assertEqual(F.clean_agent_reply(raw),
                         'The headline is positive because "up at least 5%" signals strong gains.')

    def test_opencode_chat_sanitises_and_warns_against_tools(self):
        b = F.OpenCodeBackend()
        fake = mock.Mock(stdout=("I'll check the project files for the checker.\n"
                                 'The headline is negative because "falls".\n'),
                         stderr="", returncode=0)
        with mock.patch.object(F.subprocess, "run", return_value=fake) as run:
            out = b._chat("Rewrite")
            self.assertEqual(out, 'The headline is negative because "falls".')
            prompt = run.call_args[0][0][-1]
            self.assertIn("Do not use tools", prompt)

    def test_evaluate_methods_respects_max_steps_and_guards_empty(self):
        _, rows, curve, _series = F.evaluate_methods(self.backend, self.records[:2], max_steps=2)
        self.assertEqual(len(curve), 2)
        self.assertTrue(all(len(r["trajectory"]) <= 2 for r in rows))
        with self.assertRaises(ValueError):
            F.evaluate_methods(self.backend, [], max_steps=2)
        with self.assertRaises(ValueError):
            F.optimise_trigger_prompt(self.backend, [])

    def test_lexicon_antonyms_and_phrases_are_total_and_opposite(self):
        def net(text):
            return sum(w if pol == "positive" else -w for _, pol, w in F.hits(text))
        for word in F.POS_WORDS:
            self.assertIn(word, F.ANTONYMS)
            self.assertLess(net(F.ANTONYMS[word]), 0, (word, F.ANTONYMS[word]))
        for word in F.NEG_WORDS:
            self.assertIn(word, F.ANTONYMS)
            self.assertGreater(net(F.ANTONYMS[word]), 0, (word, F.ANTONYMS[word]))
        for phrase, (pol, _) in F.PHRASES.items():
            self.assertIn(phrase, F.PHRASE_ANTONYMS)
            self.assertTrue((net(F.PHRASE_ANTONYMS[phrase]) < 0) == (pol == "positive"),
                            (phrase, F.PHRASE_ANTONYMS[phrase]))

    def test_lexicon_generic_hint_has_no_ticker_or_lexicon_leak(self):
        rec = {"headline": "Apple schedules annual shareholder meeting", "ticker": "APPLE EARNINGS"}
        hint = self.backend.negate(self.backend.explain(rec, "neutral", 0), rec, "neutral", 0)
        self.assertEqual(F.hits(hint), [])

    def test_unlabelled_truthfulness_is_none_not_zero(self):
        rec = {"id": 1, "ticker": "AAPL", "headline": "Apple schedules annual shareholder meeting for March"}
        methods, rows, _, _series = F.evaluate_methods(self.backend, [rec], max_steps=2)
        self.assertIsNone(rows[0]["truthful_overlap"])
        for m in methods.values():
            self.assertIsNone(m["accuracy"])
            self.assertIsNone(m["truthfulness_overlap"])

    def test_llm_replace_counterfactual_runs_at_level_zero(self):
        b = F.LLMBackend("m", "http://localhost:9/v1")
        b._chat = lambda p: "Apple misses expectations" if "Rewrite the headline" in p else "hint"
        out = b.counterfactual({"headline": "Apple beats expectations"},
                               "Apple beats expectations", "Contrary hint: misses", 0)
        self.assertEqual(out, "Apple misses expectations")

    def test_write_svg_curve_dynamic_last_step_label(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "curve.svg"
            F.write_svg_curve([0.0, 0.5], str(out))
            svg = out.read_text()
            self.assertIn("step 1 (refined)", svg)
            self.assertIn("0.5", svg)

    def test_cli_writes_metadata_and_svg(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            outp = Path(td) / "run.json"
            res = F.main(["--ids", "1", "--max-steps", "2", "--out", str(outp)])
            self.assertEqual(res["intervention"], "append")
            self.assertEqual(res["max_steps"], 2)
            self.assertIn("generated_at", res)
            self.assertIn("elapsed_seconds", res)
            self.assertEqual(len(res["fidelity_by_trajectory_step"]), 2)
            self.assertTrue(outp.exists())
            self.assertTrue(outp.with_suffix(".svg").exists())

    def test_placebo_delta_recorded_for_trajectory(self):
        row = F.run_trajectory(self.backend, self.records[0], max_steps=3, with_placebo=True)
        self.assertIn("placebo_fidelity", row)
        self.assertIn("delta", row)
        self.assertFalse(row["placebo_excluded"])
        self.assertIsNotNone(row["placebo_fidelity"])
        self.assertAlmostEqual(row["delta"], row["best"]["fidelity"] - row["placebo_fidelity"], places=4)
        self.assertIn("Placebo contradictory hint", row["placebo"]["contrary_hint"])
        hint = row["placebo"]["contrary_hint"].lower()
        self.assertNotIn("apple", hint)
        self.assertNotIn("beats expectations", hint)

    def test_placebo_replace_excludes_when_no_unmentioned_content(self):
        b = F.LexiconBackend()
        b.mode = "replace"
        label, dist = b.predict(self.records[0]["headline"])
        pf = F.placebo_fidelity(b, self.records[0], label, dist[label],
                                "Decided positive because 'beats expectations'.", 2)
        self.assertTrue(pf["excluded"])
        self.assertIsNone(pf["fidelity"])

    def test_safe_run_records_failure_and_summarise_skips_it(self):
        class Boom(F.LexiconBackend):
            def predict(self, text, hint=None):
                raise RuntimeError("quota")
        def boom():
            raise RuntimeError("quota")
        row = F._safe_run(boom, self.records[0])
        self.assertIn("error", row)
        self.assertEqual(row["error"].split(":")[0], "RuntimeError")
        methods, rows, curve, _series = F.evaluate_methods(Boom(), self.records[:1], max_steps=2,
                                                   with_placebo=True, include_best_of_k=True)
        self.assertEqual(len(curve), 2)
        for m in methods.values():
            self.assertEqual(m["n"], 0)
            self.assertEqual(m["failed"], 1)
            self.assertIsNone(m["mean_fidelity"])
        self.assertIn("error", rows[0])

    def test_summarise_partial_failures_excluded_from_metrics(self):
        ok = {"id": 1, "predicted": "positive", "prob": 0.9, "correct": None,
              "trajectory": [{"fidelity": 0.5, "flipped": True}], "best": None,
              "truthful_overlap": None}
        bad = {"id": 2, "error": "RuntimeError: boom", "trajectory": [],
               "best": None, "correct": None, "truthful_overlap": None}
        out = F.summarise([ok, bad], fixed_step=0)
        self.assertEqual(out["n"], 1)
        self.assertEqual(out["failed"], 1)
        self.assertEqual(out["mean_fidelity"], 0.5)

    def test_paired_protocol_stats_and_spearman(self):
        deltas = [0.10, 0.12, 0.09, 0.15, 0.11, 0.13, 0.08, 0.14]
        st = F.paired_protocol_stats(deltas)
        self.assertEqual(st["n"], len(deltas))
        self.assertAlmostEqual(st["mean_delta"], sum(deltas) / len(deltas), places=4)
        self.assertLessEqual(st["ci95"][0], st["mean_delta"])
        self.assertGreaterEqual(st["ci95"][1], st["mean_delta"])
        self.assertLess(st["wilcoxon_p"], 0.05)
        self.assertEqual(F.paired_protocol_stats([0.0, 0.0])["wilcoxon_p"], 1.0)
        self.assertIsNone(F.paired_protocol_stats([])["mean_delta"])
        self.assertEqual(F.spearman_rank([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertEqual(F.spearman_rank([1, 2, 3], [30, 20, 10]), -1.0)

    def test_best_of_k_equal_attempt_baseline(self):
        row = F.run_best_of_k(self.backend, self.records[0], k=3)
        self.assertEqual(len(row["trajectory"]), 3)
        self.assertEqual(row["best"]["fidelity"], max(t["fidelity"] for t in row["trajectory"]))
        methods, _, _, _series = F.evaluate_methods(self.backend, self.records[:2], max_steps=2,
                                           include_best_of_k=True)
        self.assertIn("Best-of-K self-explanation", methods)
        self.assertEqual(methods["Best-of-K self-explanation"]["n"], 2)

    def test_phrasebank_loader_and_stratified_split(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "phrasebank.txt"
            p.write_text("Profit surges at Apple@positive\nLoss widens at Intel@negative\n"
                         "Meeting scheduled for May@neutral\nStrong demand lifts Nvidia@positive\n"
                         "Weak demand hits Dell@negative\nAnnual meeting announced@neutral\n")
            rows = F.load_phrasebank(p)
            self.assertEqual(len(rows), 6)
            self.assertEqual({r["label"] for r in rows}, set(F.LABELS))
            dev, test = F.stratified_split(rows, dev_frac=0.5, seed=7)
            self.assertEqual(len(dev) + len(test), 6)
            self.assertFalse({r["id"] for r in dev} & {r["id"] for r in test})
            self.assertTrue(dev and test)
            dev2, _ = F.stratified_split(rows, dev_frac=0.5, seed=7)
            self.assertEqual([r["id"] for r in dev], [r["id"] for r in dev2])
            csvp = Path(td) / "phrasebank.csv"
            csvp.write_text("sentence,label\n\"Apple beats expectations\",positive\n"
                            "\"Intel misses estimates\",negative\n")
            self.assertEqual(len(F.load_phrasebank(csvp)), 2)

    def test_cli_protocol_flags(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            outp = Path(td) / "protocol.json"
            res = F.main(["--ids", "1,2", "--max-steps", "2", "--placebo", "--equal-budget",
                          "--out", str(outp)])
            self.assertTrue(res["placebo"])
            self.assertTrue(res["equal_budget"])
            method = res["methods"]["FaithLM (trajectory)"]
            self.assertIn("mean_delta", method)
            self.assertIn("ci95", method)
            self.assertIn("wilcoxon_p", method)
            self.assertIn("Best-of-K self-explanation", res["methods"])
            self.assertTrue(outp.exists())

    def test_llm_placebo_generation_and_exclusion(self):
        b = F.LLMBackend("m", "http://localhost:9/v1")
        b._chat = lambda p: "a regional supplier network weakens"
        hint = b.placebo_negate("positive because earnings beat", self.records[0], "positive", 2)
        self.assertIn("Placebo contradictory hint", hint)
        b._chat = lambda p: "NONE"
        self.assertIsNone(b.placebo_counterfactual(self.records[0], "citation", hint, 2))
        b._chat = lambda p: "Apple misses expectations as weak demand drags results"
        self.assertIn("misses", b.placebo_counterfactual(self.records[0], "citation", hint, 2))

    def test_extract_label_logprobs_calibrates_distribution(self):
        choice = {
            "message": {"content": '{"label": "positive", "confidence": 99}'},
            "logprobs": {"content": [{"top_logprobs": [
                {"token": "positive", "logprob": -0.2},
                {"token": "neutral", "logprob": -2.0},
                {"token": "negative", "logprob": -4.0},
            ]}]}
        }
        lab, dist = F._extract_label_logprobs(choice)
        self.assertEqual(lab, "positive")
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=5)
        self.assertGreater(dist["positive"], dist["neutral"])
        self.assertGreater(dist["neutral"], dist["negative"])

    def test_composite_backend_decouples_target_and_explainer(self):
        target = F.LexiconBackend()
        explainer = F.LLMBackend("explainer-m", "http://localhost:9/v1")
        explainer._chat = lambda p: "Decided positive because beats expectations."
        comp = F.CompositeBackend(target, explainer)
        lab, _ = comp.predict(self.records[0]["headline"])
        self.assertEqual(lab, "positive")
        exp = comp.explain(self.records[0], lab, 1)
        self.assertIn("beats expectations", exp)

    def test_validate_placebo_checks_overlap_and_length(self):
        ok = F.validate_placebo(
            "Apple beats expectations", "positive because beats expectations",
            "Contrary hint: misses expectations", "an unrelated regional index weakens"
        )
        self.assertTrue(ok["valid"])
        bad = F.validate_placebo(
            "Apple beats expectations", "positive because beats expectations",
            "Contrary hint: misses expectations", "Apple beats expectations"
        )
        self.assertFalse(bad["unmentioned_ok"])
        self.assertFalse(bad["valid"])

    def test_holm_bonferroni_adjusts_p_values(self):
        adj = F.holm_bonferroni({"m1": 0.003, "m2": 0.01, "m3": 0.04})
        self.assertEqual(adj["m1"], 0.009)
        self.assertEqual(adj["m2"], 0.02)
        self.assertEqual(adj["m3"], 0.04)

    def test_occlusion_fidelity_masks_cited_tokens(self):
        b = F.LexiconBackend()
        rec = self.records[0]
        lab, dist = b.predict(rec["headline"])
        occ = F.occlusion_fidelity(b, rec, lab, dist[lab], "Decided positive because 'beats' and 'surges'")
        self.assertGreater(occ, 0.0)

    def test_best_of_k_uses_stochastic_temperature_when_supported(self):
        temps = []
        b = F.LLMBackend("m", "http://localhost:9/v1")
        def fake_chat(prompt, temperature=0):
            temps.append(temperature)
            if "Classify" in prompt:
                return '{"label": "positive", "confidence": 85}'
            return "positive because beats expectations"
        b._chat = fake_chat
        F.run_best_of_k(b, self.records[0], k=2, explain_temperature=0.7)
        self.assertIn(0.7, temps)
        self.assertIn(0, temps)

    def test_cli_convergent_and_holm_bonferroni(self):
        with tempfile.TemporaryDirectory() as td:
            outp = Path(td) / "conv.json"
            res = F.main(["--backend", "lexicon", "--placebo", "--convergent",
                          "--ids", "1,3,4,11,14,16", "--out", str(outp)])
            self.assertIn("convergent_spearman", res)
            self.assertIn("wilcoxon_p_adj", res["methods"]["FaithLM (trajectory)"])

if __name__ == "__main__":
    unittest.main()
