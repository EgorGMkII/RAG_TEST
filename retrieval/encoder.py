"""Encode with an existing model; prompt handling stays with the model API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal
from dataclasses import asdict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import EncoderConfig

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def normalize_embeddings(
    values: ArrayLike, *, expected_rows: int | None = None,
) -> NDArray[np.float32]:
    """Проверить выход encoder и вернуть L2-нормализованный NumPy float32."""
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError(
            "Expected a 2D embedding matrix with nonzero dimension, "
            f"got {vectors.shape}"
        )
    if expected_rows is not None and vectors.shape[0] != expected_rows:
        raise ValueError(
            f"Encoder returned {vectors.shape[0]} vectors "
            f"for {expected_rows} texts"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain NaN or infinity")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embeddings contain zero vectors")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    *,
    role: Literal["query", "document"],
    batch_size: int = 32,
    encode_kwargs: dict[str, Any] | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Кодировать запросы или документы с фиксированными параметрами baseline.

    encode_kwargs задаёт prompt/prompt_name и прочие настройки модели.
    Параметры формата ниже фиксированы и имеют приоритет над encode_kwargs.
    """
    kwargs = {
        "batch_size": batch_size,
        **(encode_kwargs or {}),
        "convert_to_numpy": True,
        "convert_to_tensor": False,
        "normalize_embeddings": True,
        "precision": "float32",
        "output_value": "sentence_embedding",
    }
    # SentenceTransformer добавляет prefix из prompt; исходные тексты не
    # меняем.
    if role == "query":
        values = model.encode_query(texts, **kwargs)
        method_name = "encode_query"
    else:
        values = model.encode_document(texts, **kwargs)
        method_name = "encode_document"

    vectors = normalize_embeddings(values, expected_rows=len(texts))
    return vectors, {"method": method_name, "kwargs": kwargs}


class Encoder:
    """Одна загруженная модель с едиными параметрами документов и запросов."""

    def __init__(self, model: SentenceTransformer, config: EncoderConfig, *,
                 batch_size: int = 32, show_progress_bar: bool = False):
        self.model = model
        self.config = config
        self.batch_size = batch_size
        self.show_progress_bar = show_progress_bar
        if config.max_seq_length is not None:
            model.max_seq_length = config.max_seq_length

    def encode(
        self, texts: list[str], *, role: Literal["query", "document"]
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        kwargs = (
            self.config.query_kwargs
            if role == "query"
            else self.config.document_kwargs
        )
        if self.show_progress_bar:
            kwargs = {**kwargs, "show_progress_bar": True}
        return encode_texts(self.model, texts, role=role,
                            batch_size=self.batch_size, encode_kwargs=kwargs)

    def signature(self) -> dict[str, Any]:
        """Сохраняются и явные настройки, и используемые моделью defaults."""
        return {
            "config": asdict(self.config),
            "max_seq_length": getattr(self.model, "max_seq_length", None),
            "prompts": getattr(self.model, "prompts", None),
            "default_prompt_name": getattr(
                self.model, "default_prompt_name", None
            ),
        }
