"""Совместимость старых импортов; реализация перенесена в retrieval.encoder."""

from retrieval.encoder import encode_texts, normalize_embeddings

__all__ = ["encode_texts", "normalize_embeddings"]
