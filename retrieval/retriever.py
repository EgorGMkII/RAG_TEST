"""Поиск по корпусу с BM25, векторами и опциональным реранкером."""

from .bm25 import BM25Index
from .encoder import Encoder
from .fusion import reciprocal_rank_fusion
from .preprocessing import Preprocessing
from .vector_store import VectorIndex
from .types import Reranker, SearchHit


class Retriever:
    """Ранжировать документы корпуса и возвращать исходные тексты."""

    def __init__(
        self,
        encoder: Encoder | None,
        index: VectorIndex | None,
        corpus: dict[str, str],
        *,
        preprocessing: Preprocessing = Preprocessing(),
        bm25: BM25Index | None = None,
        reranker: Reranker | None = None,
        candidate_k: int = 100,
        rrf_constant: int = 60,
    ):
        self.preprocessing = preprocessing
        if (index is None) != (encoder is None) or (
            index is None and bm25 is None
        ):
            raise ValueError(
                "Provide a dense index with an encoder, or a BM25 index")
        if index is not None and set(index.paragraph_ids) != set(corpus):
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

    def search(self, question: str, top_k: int = 10) -> list[SearchHit]:
        return self.search_many([question], top_k=top_k)[0]

    def search_many(self, questions: list[str],
                    top_k: int = 10) -> list[list[SearchHit]]:
        """Найти документы для каждого вопроса в исходном порядке."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not questions:
            return []
        questions = [self.preprocessing.apply(q) for q in questions]
        if self.index is None:
            k = max(top_k, self.candidate_k) if self.reranker else top_k
            results = []
            for question in questions:
                hits = self.bm25.search(question, k)
                if self.reranker:
                    hits = self.reranker(question, hits)
                results.append(hits[:top_k])
            return results

        if self.encoder.show_progress_bar:
            print(
                f"Retrieval: кодирование запросов — {len(questions)} вопросов",
                flush=True,
            )
        vectors, _ = self.encoder.encode(questions, role="query")
        if vectors.shape[1] != self.index.dimension:
            raise ValueError("Query and document embedding dimensions differ")

        if self.encoder.show_progress_bar:
            print("Retrieval: поиск кандидатов", flush=True)
        # Без дополнительных стадий не запрашиваем лишние dense-кандидаты
        k = (
            max(top_k, self.candidate_k)
            if self.bm25 is not None or self.reranker is not None
            else top_k
        )
        matches = self.index.search(vectors, k=k)
        results = []
        for question, hits in zip(questions, matches):
            candidates = [SearchHit(uid, self.corpus[uid], score)
                          for uid, score in hits]
            if self.bm25 is not None:
                lexical_hits = self.bm25.search(question, k)
                candidates = reciprocal_rank_fusion(
                    [candidates, lexical_hits], constant=self.rrf_constant)[:k]
            if self.reranker is not None:
                candidates = self.reranker(question, candidates)
            results.append(candidates[:top_k])
        return results
