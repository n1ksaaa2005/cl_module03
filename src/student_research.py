"""LR3: reproducible research input, hand-review decisions and corpus counts.
Run from the project directory: python src/student_research.py
The original RAW file is opened for reading only.
"""
import csv
import hashlib
import re
from pathlib import Path

from preprocess_lm import normalize_conservative, preprocess, tokenize_reference

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/research_effective_lr2.csv"
STUDENT = ROOT / "data/student"
OUT = ROOT / "outputs/research_lr3"
EXPECTED_SHA = "135a536e9bda649715461ceb36249c2746f100965ea4e33181d9d91efb97ca48"

# Fixed forms from LR2 scripts/reproduce.py; not a morphological analyzer.
FORMS = re.compile(
    r"^(?:чат-бот(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"it-специалист(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"e-mail(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"веб-страниц(?:а|ы|е|у|ей|ою|ам|ами|ах)?|"
    r"веб-сервер(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"веб-приложени(?:е|я|ю|ем|и|й|ям|ями|ях)|"
    r"ip-адрес(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"http-запрос(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"dns-сервер(?:а|у|ом|е|ы|ов|ам|ами|ах)?)$", re.I
)
BASE_FORMS = {
    "чат-бот", "it-специалист", "e-mail", "веб-страница", "веб-сервер",
    "веб-приложение", "ip-адрес", "http-запрос", "dns-сервер"
}

# Manual decisions based on reading the first 600 characters, NOT on
# automatic search output. Check these against the displayed fragments.
# Pair order: IP-адрес (all inflections), веб-страница (all inflections).
MANUAL_LABELS = {
    "mdn-http": ("NO", "NO"),
    "mdn-dns": ("YES", "NO"),
    "mdn-url": ("NO", "YES"),
    "mdn-html": ("NO", "YES"),
    "doka-network": ("NO", "NO"),
    "doka-url": ("NO", "NO"),
    "doka-html": ("NO", "NO"),
}
POSITIVE_REASONS = {
    ("mdn-dns", "IP-адрес"): "Вручную отмечены формы IP-адресами и IP-адрес.",
    ("mdn-url", "веб-страница"): "Вручную отмечена форма веб-страницы.",
    ("mdn-html", "веб-страница"): "Вручную отмечена форма веб-страниц.",
}
ID_FIELDS = ["record_id", "source_id", "document_id"]
INDEX_FIELDS = ID_FIELDS + ["context", "target_form", "selection_rule"]
REVIEW_FIELDS = INDEX_FIELDS + ["manual_relevant", "automated_found", "rationale", "sampling_basis"]
ISSUE_FIELDS = ["case_id", "source_ref", "observed_issue", "action", "before", "after", "reason"]
SUMMARY_FIELDS = ["record_key", "pipeline", "documents", "token_count", "target_hits", "hits_per_1000_tokens"]


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def variants(text):
    return {
        "raw": tokenize_reference(text),
        "conservative": preprocess(text, "conservative"),
        "aggressive": preprocess(text, "aggressive"),
    }


def is_target(token):
    return bool(FORMS.fullmatch(token.casefold()))


def main():
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    print("RAW_SHA256:", sha)
    if sha != EXPECTED_SHA:
        raise ValueError("RAW SHA-256 differs from the previously recorded copy. Check source before continuing.")
    with RAW.open(encoding="utf-8-sig", newline="") as f:
        docs = list(csv.DictReader(f))
    by_key = {d["record_key"]: d for d in docs}
    if len(docs) != 7 or set(by_key) != set(MANUAL_LABELS):
        raise ValueError("Unexpected corpus composition")
    if len({d["document_id"] for d in docs}) != len(docs):
        raise ValueError("Unexpected duplicate document_id")
    if any(d["duplicate_status"] != "UNIQUE" or d["privacy_risk"] != "NO" for d in docs):
        raise ValueError("Check LR2 audit decisions before proceeding")

    index, summary, review, issues = [], [], [], []
    totals = {p: [0, 0] for p in ("raw", "conservative", "aggressive")}

    # Full-corpus automatic counts. A document/form combination is used once.
    # Include the nine base forms even where no exact occurrence is found.
    # Also include every allowed inflected form found in any representation.
    for doc in docs:
        text = doc["text"]
        ids = {k: doc[k] for k in ID_FIELDS}
        streams = variants(text)
        target_forms = BASE_FORMS | {
            tok.casefold() for toks in streams.values() for tok in toks if is_target(tok)
        }
        for form in sorted(target_forms):
            index.append({**ids, "context": text, "target_form": form,
                          "selection_rule": "LR2 fixed form list; full document; union of observed exact forms and base forms"})
        for name, toks in streams.items():
            n = len(toks)
            hits = sum(is_target(tok) for tok in toks)
            totals[name][0] += n
            totals[name][1] += hits
            summary.append({"record_key": doc["record_key"], "pipeline": name,
                            "documents": 1, "token_count": n, "target_hits": hits,
                            "hits_per_1000_tokens": round(hits * 1000 / n, 4) if n else ""})

        # Independent manual judgments are fixed above; exact search is computed here.
        # The manual task concerns a lexeme, the machine query only its base form.
        # Therefore MISSED is a diagnostic of that narrower query, not tokenizer recall.
        prefix = text[:600]
        for target, label in zip(("IP-адрес", "веб-страница"), MANUAL_LABELS[doc["record_key"]]):
            target_tokens = [t.casefold() for t in preprocess(target, "conservative")]
            tokens = [t.casefold() for t in preprocess(prefix, "conservative")]
            found = len(target_tokens) == 1 and target_tokens[0] in tokens
            reason = POSITIVE_REASONS.get((doc["record_key"], target),
                         "В просмотренном начальном фрагменте целевая лексема не обнаружена.")
            review.append({**ids, "context": prefix, "target_form": target,
                           "selection_rule": "exact_token_conservative", "manual_relevant": label,
                           "automated_found": "YES" if found else "NO", "rationale": reason,
                           "sampling_basis": "Первые 600 кодовых точек каждого из 7 документов; две лексемы; независимо от машинных совпадений."})

    # Manually motivated cases from the supplied source fragments.
    def issue(case, key, observed, action, before, reason, mode="conservative"):
        doc = by_key[key]
        if before not in doc["text"]:
            raise ValueError(f"Manual example {case} is not in the original document")
        after = " | ".join(preprocess(before, mode))
        issues.append({"case_id": case, "source_ref": f'{key}; {doc["record_id"]}; {doc["document_id"]}',
                       "observed_issue": observed, "action": action, "before": before,
                       "after": after or "[пустая последовательность]", "reason": reason})

    issue("r01", "mdn-dns", "Граница дефисной целевой словоформы", "KEEP", "IP-адрес",
          "Сохранение ASCII-дефиса позволяет искать целое слово.")
    issue("r02", "mdn-url", "Словоформа отличается от начальной формы", "NEEDS HUMAN RULE", "веб-страницы",
          "Токен сохраняется, но точный запрос веб-страница его пропускает; нужен заранее заданный список форм или морфологический анализ.")
    issue("r03", "doka-url", "Дефисное слово вне фиксированного списка ЛР2", "KEEP", "веб-сайт",
          "Дефис не является достаточным условием включения в заданный список целевых лексем.")
    issue("r04", "doka-html", "Пустые места в ранее извлечённом тексте HTML", "FLAG",
          "Внутри него лежит всё содержимое страницы: элементы   и  .",
          "Нормализация пробелов не восстанавливает отсутствующие элементы; требуется сверка с исходной версией статьи.")
    issue("r05", "mdn-dns", "Удаление предлога и пунктуации", "KEEP", "в IP-адрес.",
          "Агрессивная обработка сохраняет целевое слово, но теряет часть синтаксического окружения; для профилей предпочтительнее conservative.", "aggressive")

    for name, (n, hits) in totals.items():
        summary.append({"record_key": "ALL", "pipeline": name, "documents": len(docs),
                        "token_count": n, "target_hits": hits,
                        "hits_per_1000_tokens": round(hits * 1000 / n, 4) if n else ""})
        print(f"{name}: documents={len(docs)}, tokens={n}, target_hits={hits}")

    write_csv(STUDENT / "research_preprocessing.csv", INDEX_FIELDS, index)
    write_csv(STUDENT / "research_issue_audit.csv", ISSUE_FIELDS, issues)
    write_csv(STUDENT / "research_retrieval_review.csv", REVIEW_FIELDS, review)
    write_csv(OUT / "corpus_summary.csv", SUMMARY_FIELDS, summary)
    print("RESEARCH_INPUT_ROWS:", len(index))
    print("MANUAL_ISSUE_ROWS:", len(issues))
    print("RETRIEVAL_REVIEW_ROWS:", len(review))
    print("RAW_UNCHANGED:", hashlib.sha256(RAW.read_bytes()).hexdigest() == sha)


if __name__ == "__main__":
    main()
