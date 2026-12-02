
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess_lm import (
    normalize_conservative,
    unicode_diagnostics,
    preprocess
)


class StudentHomeworkTests(unittest.TestCase):

    def test_homework_canonical_equivalence(self):
        text = "и\u0306огурт"
        self.assertEqual(
            normalize_conservative(text),
            "йогурт"
        )

    def test_homework_invisible_character(self):
        text = "интер\u200bфейс"
        self.assertTrue(
            unicode_diagnostics(text)["contains_zwsp"]
        )
        self.assertEqual(
            preprocess(text, "conservative"),
            ["интер", "фейс"]
        )

    def test_homework_url_hashtag_emoji(self):
        text = (
            "Смотри https://example.org/API #новости "
            "\U0001f469\u200d\U0001f4bb"
        )
        tokens = preprocess(text, "conservative")
        self.assertIn("https://example.org/API", tokens)
        self.assertIn("#новости", tokens)
        self.assertEqual(len(tokens), 6)

    def test_homework_mojibake(self):
        text = "тест".encode("utf-8").decode("latin-1")
        self.assertTrue(
            unicode_diagnostics(text)["looks_mojibake"]
        )
        self.assertEqual(
            normalize_conservative(text),
            text
        )

    def test_homework_token_boundary(self):
        text = "онлайн-курс l'amour 3,14"
        self.assertEqual(
            preprocess(text, "conservative"),
            ["онлайн-курс", "l'amour", "3,14"]
        )


if __name__ == "__main__":
    unittest.main()
