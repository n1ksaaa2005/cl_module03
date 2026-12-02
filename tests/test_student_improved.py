
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess_lm import preprocess
from student_tokenizer import tokenize_improved


class StudentImprovedTests(unittest.TestCase):

    def test_accented_words(self):
        for word in ["café", "mañana", "français"]:
            with self.subTest(word=word):
                self.assertEqual(
                    tokenize_improved(word),
                    [word]
                )

    def test_canonical_equivalence(self):
        self.assertEqual(
            tokenize_improved("cafe\u0301"),
            ["café"]
        )

    def test_baseline_compatibility(self):
        examples = [
            "Русский язык",
            "E-mail isn't 2.0",
            "https://example.org/NLP?q=test",
            "123 !"
        ]

        for text in examples:
            with self.subTest(text=text):
                self.assertEqual(
                    tokenize_improved(text),
                    preprocess(text, "conservative")
                )


if __name__ == "__main__":
    unittest.main()
