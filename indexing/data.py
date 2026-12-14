"""Локальная загрузка текстовых записей и проверки качества до векторизации."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Any

from retrieval.files import sha256_file

# Символ замены, одиночные суррогаты и управляющие символы, кроме
# табуляции и перевода строк.
BROKEN_CHAR = re.compile(
    r"[\ufffd\ud800-\udfff\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


class DataValidationError(ValueError):
    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _lengths(values: Iterable[int]) -> dict[str, int | float]:
    lengths = sorted(values)
    result = {f"p{p}": lengths[round((len(lengths) - 1) * p / 100)]
              for p in (50, 90, 95, 99)}
    return {"min": lengths[0], **result,
            "max": lengths[-1], "mean": mean(lengths)}


def inspect_records(rows: list[dict[str, Any]],
                    text_field: str = "text") -> dict[str, Any]:
    """Собрать статистику исходных текстов и ID."""
    if not rows:
        raise ValueError("Expected a non-empty RuBQ JSON array")
    ids, empty, texts = [], [], defaultdict(list)
    broken = []
    for row in rows:
        uid = str(row["uid"])
        text = row[text_field]
        ids.append(uid)
        if not text.strip():
            empty.append(uid)
        if BROKEN_CHAR.search(text):
            broken.append(uid)
        texts[text].append(uid)
    duplicates = {uid: count for uid,
                  count in Counter(ids).items() if count > 1}
    groups = [uids for uids in texts.values() if len(uids) > 1]
    return {
        "count": len(rows),
        "empty_text_ids": empty,
        "broken_character_ids": broken,
        "duplicate_ids": duplicates,
        "identical_text_groups": groups,
        "identical_text_group_count": len(groups),
        "identical_text_extra_count": sum(len(group) - 1 for group in groups),
        "length_characters": _lengths(len(row[text_field]) for row in rows),
        "length_whitespace_words": _lengths(
            len(row[text_field].split()) for row in rows
        ),
    }


def validate_data_quality(report: dict[str, dict[str, Any]]) -> None:
    """Отклонить пустые или повреждённые тексты и повторные ID."""
    for kind, details in report.items():
        broken = details["broken_character_ids"]
        if details["empty_text_ids"] or details["duplicate_ids"] or broken:
            raise DataValidationError(
                f"Invalid {kind}: "
                f"empty text IDs={details['empty_text_ids'][:10]}, "
                f"duplicate IDs={list(details['duplicate_ids'])[:10]}, "
                f"broken character IDs={broken[:10]}. "
                "Preparation stopped; inspect exception.report. "
                "Source data were not changed.",
                report,
            )


def load_records(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    """Прочитать JSON и сверить хеш файла с манифестом при его наличии."""
    path = Path(path)
    digest = sha256_file(path)
    manifest_path = path.parent / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest["files"].get(path.name)
        if entry is not None and digest != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}; "
                "source file differs from manifest"
            )
    return json.loads(path.read_bytes()), digest


def load_corpus(
    path: str | Path = "data/raw/rubq/RuBQ_2.0_paragraphs.json",
) -> dict[str, str]:
    """Загрузить только абзацы: исходный ID → исходный текст, без benchmark.

    Пустые тексты и повторные ID останавливают загрузку. Текстовые дубликаты
    с разными ID и короткие тексты сохраняются. Скачивания и очистки здесь нет.
    """
    paragraphs, _ = load_records(path)
    validate_data_quality({"corpus": inspect_records(paragraphs)})
    return {str(row["uid"]): row["text"] for row in paragraphs}
