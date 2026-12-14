"""Общий формат выдачи и простой контракт необязательного реранжирования."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class SearchHit:
    document_id: str
    text: str
    score: float


# Функция/метод получает вопрос и кандидатов; возвращает их с новым
# порядком и score.
Reranker = Callable[[str, list[SearchHit]], list[SearchHit]]
