"""Параметры, определяющие пространство эмбеддингов и совместимость индекса."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EncoderConfig:
    model_name: str
    max_seq_length: int | None = None
    query_kwargs: dict[str, Any] = field(default_factory=dict)
    document_kwargs: dict[str, Any] = field(default_factory=dict)
