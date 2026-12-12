"""Фильтр по леммам + выбор из top-5 по переданным embedding-score."""

import random
import re
from functools import lru_cache
from typing import Any, Literal

from pymorphy3 import MorphAnalyzer

from sampler import answer_aliases, normalize, related_candidates


@lru_cache(maxsize=1)
def analyzer() -> MorphAnalyzer:
    return MorphAnalyzer()


@lru_cache(maxsize=100_000)
def lemma(word: str) -> str:
    return analyzer().parse(word)[0].normal_form.replace("ё", "е")


def lemmatize(text: str) -> str:
    # Числа и латиницу сохраняем; словоформы русского приводим к леммам.
    return re.sub(r"[а-я]+", lambda m: lemma(m.group()), normalize(text))


def related_candidates_morph(
    question: dict[str, Any], corpus: dict[str, str], positive_ids: set[str],
) -> list[str]:
    aliases = {lemmatize(s) for s in answer_aliases(question)}
    if not aliases:
        return []
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(s) for s in sorted(aliases)) + r")(?!\w)")
    # Сохраняем исходный фильтр: неоднозначная лемма не должна вернуть исключённый текст.
    return [p for p in related_candidates(question, corpus, positive_ids)
            if not pattern.search(lemmatize(corpus[p]))]


def sample_scored_negative(
    candidates: list[str], scores: dict[str, float], rng: random.Random, *,
    method: Literal["random", "top1", "top5"] = "top5",
) -> str | None:
    """scores — близость к вопросу либо к позитивному абзацу, вычисленная снаружи.

    None явно означает пропуск обучающей пары. Здесь нет fallback на другой корпус.
    """
    if not candidates:
        return None
    if method == "random":
        return rng.choice(candidates)
    ranked = sorted(candidates, key=lambda p: (-scores[p], p))
    return ranked[0] if method == "top1" else rng.choice(ranked[:5])


def sample_weighted_negative(
    candidates: list[str], scores: dict[str, float], rng: random.Random,
) -> str | None:
    """P(negative=p) ∝ max(cosine(query, p), 0), по всему отфильтрованному пулу.

    Без top-k, softmax и температуры. None — нет кандидатов с положительным весом.
    """
    weights = [max(scores[p], 0.0) for p in candidates]
    if not any(weights):
        return None
    return rng.choices(candidates, weights=weights, k=1)[0]
