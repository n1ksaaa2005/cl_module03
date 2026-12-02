
import re

from preprocess_lm import normalize_conservative

LETTERS = "A-Za-zÀ-ÖØ-öø-ÿА-Яа-яЁё"

TOKEN_RE_IMPROVED = re.compile(
    r"https?://[^\s]+|"
    r"[#@][A-Za-zА-Яа-яЁё0-9_]+|"
    rf"[{LETTERS}]+(?:[-'][{LETTERS}]+)*|"
    r"\d+(?:[.,]\d+)*|[^\w\s]",
    re.UNICODE | re.IGNORECASE
)


def tokenize_improved(text):
    text = normalize_conservative(text)
    return TOKEN_RE_IMPROVED.findall(text)
