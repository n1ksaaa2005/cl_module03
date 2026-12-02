
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess_lm import (
    normalize_conservative,
    tokenize_reference,
    preprocess,
)


class StudentPreprocessTests(unittest.TestCase):

    # Тест 1. Нормализация пробелов
    def test_whitespace_normalization(self):
        text = "Новый\u00A0текст\t  здесь"
        self.assertEqual(
            normalize_conservative(text),
            "Новый текст здесь"
        )

    # Тест 2. Пробел нулевой ширины
    def test_zwsp_splits_word(self):
        text = "токен\u200bизация"
        self.assertEqual(
            preprocess(text, "conservative"),
            ["токен", "изация"]
        )

    # Тест 3. Сохранение составного эмодзи
    def test_emoji_sequence_preserved(self):
        text = "".join(map(chr, [
            128104, 8205, 128105, 8205,
            128103, 8205, 128102
        ]))
        self.assertEqual(
            normalize_conservative(text),
            text
        )

    # Тест 4. Потеря отрицательной частицы
    def test_negation_loss(self):
        text = "Я не согласен."
        self.assertIn(
            "не", preprocess(text, "conservative")
        )
        self.assertNotIn(
            "не", preprocess(text, "aggressive")
        )

    # Тест 5. Изменение регистра URL
    def test_url_case_change(self):
        url = "https://example.org/NLP?q=test"
        self.assertIn(
            url, preprocess(url, "conservative")
        )
        self.assertIn(
            url.lower(), preprocess(url, "lexical")
        )

    # Тест 6. Ограничение токенизации
    def test_accented_letter_limitation(self):
        text = "cafe\u0301"
        normalized = normalize_conservative(text)
        self.assertEqual(normalized, "caf\u00e9")
        self.assertEqual(
            tokenize_reference(normalized),
            ["caf"]
        )

    # Тест 7. Сложные границы токенов
    def test_complex_token_boundaries(self):
        text = "E-mail isn't 2.0"
        self.assertEqual(
            tokenize_reference(text),
            ["E-mail", "isn't", "2.0"]
        )


if __name__ == "__main__":
    unittest.main()
