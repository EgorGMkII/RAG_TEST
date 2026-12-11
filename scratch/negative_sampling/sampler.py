"""Черновой related-sampler. Отсутствие совпадения с ответом не доказывает нерелевантность."""

import random
import re
import unicodedata
from typing import Any


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return " ".join(text.split())


def answer_aliases(question: dict[str, Any]) -> list[str]:
    """Варианты ответа, включая формы из Wikipedia и числовые literal-ответы."""
    names = [question.get("answer_text", "")]
    for answer in question["answers"]:
        names.extend(answer.get("wp_names", []))
        for language_names in answer.get("wd_names", {}).values():
            names.extend(language_names)
        names.append(answer.get("label", ""))
        if answer["type"] == "literal":
            names.append(str(answer["value"]))
    return sorted({normalize(s) for s in names if s.strip()}, key=lambda s: (-len(s), s))


def answer_pattern(question: dict[str, Any]) -> re.Pattern[str] | None:
    aliases = answer_aliases(question)
    if not aliases:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(s) for s in aliases) + r")(?!\w)")


def related_candidates(
    question: dict[str, Any], corpus: dict[str, str], positive_ids: set[str],
) -> list[str]:
    """Исключить позитивы, их нормализованные дубли и упоминания вариантов ответа."""
    pattern = answer_pattern(question)
    # Без вариантов ответа этот осторожный sampler не выдаёт кандидатов.
    if pattern is None:
        return []
    positive_texts = {normalize(corpus[p]) for p in positive_ids}
    candidates = []
    for uid in sorted(set(map(str, question["paragraphs_uids"]["all_related"]))):
        text = normalize(corpus[uid])
        if uid not in positive_ids and text not in positive_texts and not pattern.search(text):
            candidates.append(uid)
    return candidates


def sample_related_negative(
    question: dict[str, Any], corpus: dict[str, str], positive_ids: set[str], rng: random.Random,
) -> str | None:
    """Равномерно выбрать из отфильтрованных related; None — подходящих нет.

    positive_ids передаются из сохранённых триплетов, с ручными исправлениями.
    Модель и score-фильтр здесь не используются; fallback на случайный корпус отсутствует.
    """
    candidates = related_candidates(question, corpus, positive_ids)
    return rng.choice(candidates) if candidates else None
