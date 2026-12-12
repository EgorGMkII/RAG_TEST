"""Подготовленные вопросы → split → тройки ID → текстовый HF Dataset."""

import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from datasets import Dataset

from rubq_eval import RuBQDataset
from rubq_eval.download import atomic_write


NegativeSampler = Callable[[str, RuBQDataset, random.Random], str]


def split_questions(
    dataset: RuBQDataset, validation_fraction: float = 0.2, seed: int = 42,
) -> dict[str, list[str]]:
    """Разделить подготовленные размеченные вопросы до сборки троек."""
    query_ids = [uid for uid in dataset.queries if dataset.qrels[uid]]
    random.Random(seed).shuffle(query_ids)
    validation_count = math.ceil(len(query_ids) * validation_fraction)
    return {"train": query_ids[validation_count:], "validation": query_ids[:validation_count]}


def sample_random_negative(
    question_id: str, dataset: RuBQDataset, rng: random.Random,
) -> str:
    """Выбрать случайный абзац, исключив позитивы и их точные текстовые дубли.

    Отсутствие ID в qrels не гарантирует нерелевантность: случайные негативы
    остаются кандидатами, а не новой ручной разметкой.
    """
    positives = dataset.qrels[question_id]
    positive_texts = {dataset.corpus[uid] for uid in positives}
    candidates = [uid for uid, text in dataset.corpus.items()
                  if uid not in positives and text not in positive_texts]
    if not candidates:
        raise ValueError(f"Question {question_id}: no eligible negative paragraphs")
    return rng.choice(candidates)


def build_triplets(
    dataset: RuBQDataset,
    question_ids: list[str],
    negative_sampler: NegativeSampler = sample_random_negative,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Одна тройка ID на каждый позитив; sampler можно заменить обычной функцией."""
    rng = random.Random(seed)
    triplets = []
    for question_id in question_ids:
        for positive_id in sorted(dataset.qrels[question_id]):
            triplets.append({
                "question_id": question_id,
                "positive_id": positive_id,
                "negative_id": negative_sampler(question_id, dataset, rng),
            })
    return triplets


def to_training_dataset(dataset: RuBQDataset, triplets: list[dict[str, str]]) -> Dataset:
    """Создать ровно три текстовые колонки в порядке, ожидаемом TripletLoss.

    Префиксы E5 здесь не добавляются: их задаёт будущий Trainer по колонкам.
    """
    return Dataset.from_dict({
        "anchor": [dataset.queries[row["question_id"]] for row in triplets],
        "positive": [dataset.corpus[row["positive_id"]] for row in triplets],
        "negative": [dataset.corpus[row["negative_id"]] for row in triplets],
    })


def save_prepared_data(prepared: dict[str, Any], path: str | Path) -> None:
    """Явно сохранить split, тройки и метаданные; сборка сама ничего не записывает."""
    atomic_write(path, json.dumps(prepared, ensure_ascii=False, indent=2).encode("utf-8"))
