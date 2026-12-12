"""Вопросы и qrels RuBQ для оценки; загрузка корпуса находится в indexing.data."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from indexing.data import DataValidationError, inspect_records, load_records, validate_data_quality
from retrieval.files import sha256_file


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
    report = {"corpus": inspect_records(paragraphs), "queries": inspect_records(questions, "question_text")}
    validate_data_quality(report)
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
    loaded = {name: load_records(path) for name, path in paths.items()}
    return prepare_rubq(
        loaded["paragraphs"][0],
        loaded[split][0],
        split=split,
        data_hashes={paths[name].name: digest for name, (_, digest) in loaded.items()},
    )


def load_benchmark(path: str | Path, *, root: str | Path = ".") -> RuBQDataset:
    """Прочитать подготовленные queries/qrels и связанный полный корпус.

    path и сохранённый corpus_path разрешаются относительно root.
    Исходные dev/test-вопросы для загрузки sub_dev_40 не требуются.
    """
    root = Path(root)
    path = root / path
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["queries"].keys() != saved["qrels"].keys():
        raise ValueError("Benchmark query IDs and qrels IDs differ")
    corpus_path = root / saved["corpus_path"]
    paragraphs, digest = load_records(corpus_path)
    if digest != saved["data_hashes"][corpus_path.name]:
        raise ValueError("Benchmark and corpus SHA-256 differ")
    questions = [
        {"uid": qid, "question_text": text, "paragraphs_uids": {"with_answer": saved["qrels"][qid]}}
        for qid, text in saved["queries"].items()
    ]
    return prepare_rubq(
        paragraphs, questions, split=saved["source_split"],
        data_hashes={**saved["data_hashes"], path.name: sha256_file(path)},
    )
