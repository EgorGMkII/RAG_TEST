"""Совместимость старых eval-импортов: построение в indexing, поиск в retrieval."""

from retrieval.faiss import FaissIndex, build_index, load_index, save_index, search_index

__all__ = ["FaissIndex", "build_index", "search_index", "save_index", "load_index"]
