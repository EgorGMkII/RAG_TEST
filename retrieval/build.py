"""Отдельные операции построения, сохранения и загрузки поискового контура."""

import json
from pathlib import Path
from time import perf_counter

from .bm25 import BM25Index
from .encoder import Encoder
from .files import atomic_write, sha256_file
from .index import build_index, load_index, save_index
from .retriever import Retriever
from .types import Reranker


def build_retriever(corpus: dict[str, str], encoder: Encoder, *, hybrid: bool = False,
                    candidate_k: int = 100, rrf_constant: int = 60,
                    reranker: Reranker | None = None, model_key: str | None = None) -> Retriever:
    """Кодирование всего корпуса выполняется только здесь, явно по запросу."""
    if not corpus:
        raise ValueError("Corpus must not be empty")
    if encoder.show_progress_bar:
        print(f"Retrieval: кодирование корпуса — {len(corpus)} абзацев", flush=True)
    start = perf_counter()
    vectors, settings = encoder.encode(list(corpus.values()), role="document")
    document_time = perf_counter() - start
    if encoder.show_progress_bar:
        print("Retrieval: построение FAISS-индекса", flush=True)
    start = perf_counter()
    index = build_index(vectors, list(corpus), model_key=model_key or encoder.config.model_name)
    index_time = perf_counter() - start
    bm25 = BM25Index(corpus) if hybrid else None
    retriever = Retriever(encoder, index, corpus, bm25=bm25, reranker=reranker,
                          candidate_k=candidate_k, rrf_constant=rrf_constant)
    retriever.build_timings = {"document_encoding": document_time, "index_build": index_time}
    retriever.document_settings = settings
    return retriever


def save_retriever(retriever: Retriever, output_dir: str | Path = "artifacts/indexes") -> Path:
    """Сохраняет индекс, тексты и настройки вместе, в новый уникальный каталог."""
    path = save_index(retriever.index, output_dir)
    atomic_write(path / "corpus.json", json.dumps(retriever.corpus, ensure_ascii=False).encode("utf-8"))
    if retriever.bm25 is not None:
        retriever.bm25.save(path / "bm25")
    metadata = {
        "encoder_signature": retriever.encoder.signature(),
        "model_key": retriever.index.model_key,
        "index_metadata_sha256": sha256_file(path / "metadata.json"),
        "corpus_sha256": sha256_file(path / "corpus.json"),
        "hybrid": retriever.bm25 is not None,
        "reranking": retriever.reranker is not None,
        "candidate_k": retriever.candidate_k, "rrf_constant": retriever.rrf_constant,
        "document_settings": retriever.document_settings,
    }
    atomic_write(path / "retrieval.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
    return path


def load_retriever(path: str | Path, encoder: Encoder, *, reranker: Reranker | None = None) -> Retriever:
    """Загрузить готовые FAISS/BM25; документы не кодируются и не токенизируются."""
    path = Path(path)
    metadata = json.loads((path / "retrieval.json").read_text(encoding="utf-8"))
    if metadata["reranking"] and reranker is None:
        raise ValueError("Saved retriever requires a reranker; pass it explicitly")
    if metadata["encoder_signature"] != encoder.signature():
        raise ValueError("Saved index and encoder settings differ")
    if sha256_file(path / "corpus.json") != metadata["corpus_sha256"]:
        raise ValueError("Saved corpus SHA-256 mismatch")
    if sha256_file(path / "metadata.json") != metadata["index_metadata_sha256"]:
        raise ValueError("Saved index metadata SHA-256 mismatch")
    corpus = json.loads((path / "corpus.json").read_text(encoding="utf-8"))
    index = load_index(path, expected_model_key=metadata["model_key"])
    bm25 = BM25Index.load(path / "bm25", corpus) if metadata["hybrid"] else None
    retriever = Retriever(encoder, index, corpus, bm25=bm25, reranker=reranker,
                          candidate_k=metadata["candidate_k"], rrf_constant=metadata["rrf_constant"])
    retriever.document_settings = metadata["document_settings"]
    return retriever
