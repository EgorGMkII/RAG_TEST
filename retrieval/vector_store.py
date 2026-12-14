"""Versioned vector storage interface used by the index service."""
from pathlib import Path
from typing import Protocol

import numpy as np


class VectorIndex(Protocol):
    """Поиск и чтение векторов в открытой версии индекса."""

    paragraph_ids: list[str]

    @property
    def dimension(self) -> int: ...

    def get_vectors(self, ids: list[str]) -> np.ndarray:
        """Вернуть матрицу эмбеддингов в порядке запрошенных ID."""
        ...

    def search(self, query_embeddings: np.ndarray, *,
               k: int) -> list[list[tuple[str, float]]]: ...


class VectorStore(Protocol):
    """Запись и открытие версий векторного индекса."""

    def write(self, version: Path, vectors: np.ndarray,
              ids: list[str], model: str) -> dict: ...

    def open(self, version: Path, model: str) -> VectorIndex: ...
