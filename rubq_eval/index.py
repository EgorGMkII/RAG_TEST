"""Совместимость старых импортов; реализация перенесена в retrieval.index."""

from retrieval.index import FaissIndex, build_index, search_index, save_index, load_index

__all__ = ["FaissIndex", "build_index", "search_index", "save_index", "load_index"]
