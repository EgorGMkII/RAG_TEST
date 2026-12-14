"""Open a saved version with the requested search branches."""
import json
from pathlib import Path
from typing import Literal

from .bm25 import BM25Index
from .encoder import Encoder
from .files import sha256_file
from .preprocessing import Preprocessing
from .retriever import Retriever
from .types import Reranker
from .faiss import FaissStore
from .vector_store import VectorStore

SearchMode = Literal["dense", "bm25", "hybrid"]


def load_retriever(
    path: str | Path,
    encoder: Encoder | None,
    *,
    candidate_k: int | None = None,
    rrf_constant: int | None = None,
    reranker: Reranker | None = None,
    mode: SearchMode | None = None,
    store: VectorStore = FaissStore()
) -> Retriever:
    """Проверить сохранённую версию и открыть нужные ветки поиска."""
    path = Path(path)
    metadata = json.loads((path / "retrieval.json").read_bytes())
    if metadata.get("reranking", False) and reranker is None:
        raise ValueError(
            "Saved retriever requires a reranker; pass it explicitly")
    if sha256_file(path / "corpus.json") != metadata["corpus_sha256"]:
        raise ValueError("Saved corpus SHA-256 mismatch")
    corpus = json.loads((path / "corpus.json").read_bytes())
    if mode is None:
        mode = "hybrid" if metadata["hybrid"] else "dense" if metadata.get(
            "dense", True) else "bm25"
    index = bm25 = None
    if mode in ("dense", "hybrid"):
        if not metadata.get("dense", True) or encoder is None:
            raise ValueError("Dense branch unavailable")
        if metadata["encoder_signature"] != encoder.signature():
            raise ValueError("Saved index and encoder settings differ")
        index = store.open(path, metadata["model_key"])
    if mode in ("bm25", "hybrid"):
        if not metadata.get("lexical", metadata["hybrid"]):
            raise ValueError("BM25 branch unavailable")
        bm25 = BM25Index.load(path / "bm25", corpus)
    retriever = Retriever(
        encoder if index else None,
        index,
        corpus,
        bm25=bm25,
        reranker=reranker,
        preprocessing=Preprocessing(**metadata.get("preprocessing", {})),
        candidate_k=(
            candidate_k
            if candidate_k is not None
            else metadata.get("candidate_k", 100)
        ),
        rrf_constant=(
            rrf_constant
            if rrf_constant is not None
            else metadata.get("rrf_constant", 60)
        ),
    )
    return retriever
