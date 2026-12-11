"""Последовательность инференса: dense → optional BM25/RRF → optional reranker."""

from time import perf_counter
from typing import Any

from .bm25 import BM25Index
from .encoder import Encoder
from .fusion import reciprocal_rank_fusion
from .index import FaissIndex
from .types import Reranker, SearchHit


class Retriever:
    def __init__(self, encoder: Encoder, index: FaissIndex, corpus: dict[str, str], *,
                 bm25: BM25Index | None = None, reranker: Reranker | None = None,
                 candidate_k: int = 100, rrf_constant: int = 60):
        if set(index.paragraph_ids) != set(corpus):
            raise ValueError("Index IDs and corpus IDs differ")
        if bm25 is not None and bm25.corpus != corpus:
            raise ValueError("BM25 and dense search must use the same corpus")
        if candidate_k <= 0 or rrf_constant <= 0:
            raise ValueError("candidate_k and rrf_constant must be positive")
        self.encoder = encoder
        self.index = index
        self.corpus = corpus
        self.bm25 = bm25
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_constant = rrf_constant
        self.build_timings: dict[str, float] = {}
        self.last_timings: dict[str, float] = {}
        self.document_settings: dict[str, Any] = {}
        self.query_settings: dict[str, Any] = {}

    def search(self, question: str, top_k: int = 10) -> list[SearchHit]:
        return self.search_many([question], top_k=top_k)[0]

    def search_many(self, questions: list[str], top_k: int = 10) -> list[list[SearchHit]]:
        """Кодирует вопросы одним пакетным вызовом. Модель и индексы уже загружены."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not questions:
            return []
        if self.encoder.show_progress_bar:
            print(f"Retrieval: кодирование запросов — {len(questions)} вопросов", flush=True)
        start = perf_counter()
        vectors, self.query_settings = self.encoder.encode(questions, role="query")
        self.last_timings = {"query_encoding": perf_counter() - start}
        if vectors.shape[1] != self.index.index.d:
            raise ValueError("Query and document embedding dimensions differ")

        if self.encoder.show_progress_bar:
            print("Retrieval: поиск кандидатов", flush=True)
        start = perf_counter()
        # Без дополнительных стадий не запрашиваем лишние dense-кандидаты.
        k = max(top_k, self.candidate_k) if self.bm25 is not None or self.reranker is not None else top_k
        matches = self.index.search(vectors, k=k)
        results = []
        for question, hits in zip(questions, matches):
            candidates = [SearchHit(uid, self.corpus[uid], score)
                          for uid, score in hits]
            if self.bm25 is not None:
                lexical_hits = self.bm25.search(question, k)
                candidates = reciprocal_rank_fusion([candidates, lexical_hits], constant=self.rrf_constant)[:k]
            if self.reranker is not None:
                candidates = self.reranker(question, candidates)
            results.append(candidates[:top_k])
        self.last_timings["search"] = perf_counter() - start
        return results
