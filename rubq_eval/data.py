"""Prepare RuBQ without modifying texts or relevance annotations."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from .download import sha256_file


@dataclass
class RuBQDataset:
    """Корпус, вопросы и разметка релевантности с исходными ID в виде строк.

        RuBQDataset(
            corpus={
                "42": "Москва — столица России.",
                "91": "Москва расположена на Москве-реке.",
            },
            queries={
                "7": "Какова столица России?",
                "8": "Когда основана Москва?",
            },
            qrels={"7": {"42"}, "8": set()},
            split="dev",
            statistics={
                "documents": 2,
                "total_queries": 2,
                "labeled_queries": 1,
                "excluded_queries": 1,
            },
            data_hashes={
                "RuBQ_2.0_paragraphs.json": "<SHA-256 файла корпуса>",
                "RuBQ_2.0_dev.json": "<SHA-256 файла вопросов>",
            },
        )
    """

    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, set[str]]
    split: Literal["dev", "test"]
    statistics: dict[str, Any]
    data_hashes: dict[str, str] = field(default_factory=dict)


class DataValidationError(ValueError):
    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def _lengths(values: Iterable[int]) -> dict[str, int | float]:
    lengths = sorted(values)
    result = {f"p{p}": lengths[round((len(lengths) - 1) * p / 100)] for p in (50, 90, 95, 99)}
    return {"min": lengths[0], **result, "max": lengths[-1], "mean": mean(lengths)}


def _inspect(rows: list[dict[str, Any]], text_field: str) -> dict[str, Any]:
    if not rows:
        raise ValueError("Expected a non-empty RuBQ JSON array")
    ids, empty, texts = [], [], defaultdict(list)
    for row in rows:
        uid = str(row["uid"])
        text = row[text_field]
        ids.append(uid)
        if not text.strip():
            empty.append(uid)
        texts[text].append(uid)
    duplicates = {uid: count for uid, count in Counter(ids).items() if count > 1}
    groups = [uids for uids in texts.values() if len(uids) > 1]
    return {
        "count": len(rows),
        "empty_text_ids": empty,
        "duplicate_ids": duplicates,
        "identical_text_groups": groups,
        "identical_text_group_count": len(groups),
        "identical_text_extra_count": sum(len(group) - 1 for group in groups),
        "length_characters": _lengths(len(row[text_field]) for row in rows),
        "length_whitespace_words": _lengths(len(row[text_field].split()) for row in rows),
    }


def prepare_rubq(
    paragraphs: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    *,
    split: Literal["dev", "test"] = "dev",
    data_hashes: dict[str, str] | None = None,
) -> RuBQDataset:
    """Use original uid values; keep duplicates of text under distinct IDs.

    On empty texts/duplicate IDs, DataValidationError.report contains diagnostics.
    Lengths describe raw characters/whitespace words, not model tokens.
    """
    report = {"corpus": _inspect(paragraphs, "text"), "queries": _inspect(questions, "question_text")}
    for kind, details in report.items():
        if details["empty_text_ids"] or details["duplicate_ids"]:
            raise DataValidationError(
                f"Invalid {kind}: empty text IDs={details['empty_text_ids'][:10]}, "
                f"duplicate IDs={list(details['duplicate_ids'])[:10]}. "
                "Preparation stopped; inspect exception.report. Source data were not changed.",
                report,
            )
    corpus = {str(row["uid"]): row["text"] for row in paragraphs}
    queries = {str(row["uid"]): row["question_text"] for row in questions}
    qrels = {}
    for row in questions:
        uid = str(row["uid"])
        annotation = row["paragraphs_uids"]
        relevant = {str(value) for value in annotation["with_answer"]}
        missing = relevant - corpus.keys()
        if missing:
            raise DataValidationError(
                f"Question {uid}: relevant paragraph IDs absent from corpus: {sorted(missing)}", report
            )
        qrels[uid] = relevant
    labeled = sum(bool(values) for values in qrels.values())
    report.update({
        "documents": len(corpus),
        "total_queries": len(queries),
        "labeled_queries": labeled,
        "excluded_queries": len(queries) - labeled,
    })
    return RuBQDataset(
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        split=split,
        statistics=report,
        data_hashes=dict(data_hashes or {}),
    )


def load_rubq(
    data_dir: str | Path = "data/raw/rubq", split: Literal["dev", "test"] = "dev",
) -> RuBQDataset:
    """Read local files only. Download is always a separate explicit action."""
    data_dir = Path(data_dir)
    paths = {name: data_dir / f"RuBQ_2.0_{name}.json" for name in ("paragraphs", split)}
    hashes = {path.name: sha256_file(path) for path in paths.values()}
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for filename, digest in hashes.items():
            expected = manifest["files"][filename]["sha256"]
            if digest != expected:
                raise ValueError(f"SHA-256 mismatch for {filename}; source file differs from manifest")
    return prepare_rubq(
        json.loads(paths["paragraphs"].read_bytes()),
        json.loads(paths[split].read_bytes()),
        split=split,
        data_hashes=hashes,
    )
