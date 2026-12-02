from __future__ import annotations
import csv, math, sys, tempfile, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from preprocess_lm import (
    unicode_diagnostics, normalize_conservative, normalize_buggy_demo,
    tokenize_reference, preprocess, NgramLM, read_csv
)

class Module03Tests(unittest.TestCase):
    def test_refit_does_not_accumulate_counts(self):
        m=NgramLM(n=2,alpha=0.1).fit(["кот идёт"])
        counts=dict(m.ngram_counts)
        m.fit(["кот идёт"])
        self.assertEqual(dict(m.ngram_counts),counts)

    def test_refit_replaces_vocabulary(self):
        m=NgramLM(n=2,alpha=0.1).fit(["кот"])
        m.fit(["пёс"])
        self.assertNotIn("кот",m.vocab)
        self.assertIn("пёс",m.vocab)

    def test_empty_training_corpus_rejected(self):
        with self.assertRaisesRegex(ValueError, "Training corpus is empty"):
            NgramLM(n=2, alpha=0.1).fit([])

    def test_empty_sentence_eos_event(self):
        model=NgramLM(n=2, alpha=0.1).fit([""])
        self.assertEqual(model.evaluate([""])["tokens"], 1)

    def test_nfc_canonical_equivalence(self):
        self.assertEqual(normalize_conservative("ёлка"), normalize_conservative("е\u0308лка"))

    def test_good_pipeline_preserves_yo(self):
        self.assertEqual(normalize_conservative("е\u0308лка"), "ёлка")

    def test_buggy_demo_loses_combining_mark(self):
        self.assertNotEqual(normalize_buggy_demo("е\u0308лка"), "ёлка")

    def test_nbsp_is_detected(self):
        self.assertTrue(unicode_diagnostics("a\u00A0b")["contains_nbsp"])

    def test_zwsp_is_detected(self):
        self.assertTrue(unicode_diagnostics("a\u200Bb")["contains_zwsp"])

    def test_zwj_is_detected(self):
        self.assertTrue(unicode_diagnostics("👨‍👩")["contains_zwj"])

    def test_mojibake_marker(self):
        self.assertTrue(unicode_diagnostics("ÐŸÑ€Ð¸Ð²ÐµÑ‚")["looks_mojibake"])

    def test_url_kept_as_one_token(self):
        toks=tokenize_reference("см https://example.org/a?q=x сейчас")
        self.assertIn("https://example.org/a?q=x",toks)

    def test_aggressive_differs_from_conservative(self):
        self.assertNotEqual(preprocess("язык и данные.","conservative"),
                            preprocess("язык и данные.","aggressive"))

    def test_unsmoothed_can_have_zero_events(self):
        train=["язык использует контекст","модель использует данные"]
        held=["язык проверяет данные"]
        m=NgramLM(n=2,alpha=0.0).fit(train).evaluate(held)
        self.assertGreater(m["zero_events"],0)
        self.assertTrue(math.isinf(m["perplexity"]))

    def test_smoothed_is_finite(self):
        train=["язык использует контекст","модель использует данные"]
        held=["язык проверяет данные"]
        m=NgramLM(n=2,alpha=0.1).fit(train).evaluate(held)
        self.assertEqual(m["zero_events"],0)
        self.assertTrue(math.isfinite(m["perplexity"]))

    def test_perplexity_matches_cross_entropy(self):
        train=["язык использует контекст","модель использует данные"]
        held=["язык использует данные"]
        m=NgramLM(n=2,alpha=0.1).fit(train).evaluate(held)
        self.assertAlmostEqual(m["perplexity"],2**m["cross_entropy"],places=10)

    def test_transfer_reference_pipeline_is_deterministic(self):
        text="е\\u0308лка и данные."
        self.assertEqual(preprocess(text,"conservative"), preprocess(text,"conservative"))

    def test_invalid_model_parameters(self):
        for n,alpha in [(0,.1),(1.5,.1),(True,.1),(2,-.1),(2,float("nan")),(2,float("inf")),(2,".1")]:
            with self.subTest(n=n,alpha=alpha), self.assertRaises(ValueError):
                NgramLM(n=n,alpha=alpha)

    def test_malformed_student_csv(self):
        header="case_id,case_type,text,expected_behavior,decision,note"
        cases=[header+"\nh01,canonical_equivalence,abc,pred,,,extra\n",
               header+"\nh01,canonical_equivalence\n",
               header+"\n,canonical_equivalence,abc,pred,,\n",
               header+"\nh01,canonical_equivalence,abc,pred,,\nh01,other,abc,pred,,\n",
               "case_id,text\nh01,abc\n"]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"homework_cases.csv"
            for content in cases:
                with self.subTest(content=content), self.assertRaises(ValueError):
                    path.write_text(content,encoding="utf-8")
                    read_csv(path)
            path.write_text(header+"\nh01,canonical_equivalence,,pred,,\n",encoding="utf-8")
            self.assertEqual(read_csv(path)[0]["text"], "")

    def test_student_input_directory_exists(self):
        self.assertTrue((ROOT/"data/student").exists())

if __name__=="__main__":
    unittest.main()
