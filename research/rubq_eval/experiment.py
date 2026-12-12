"""Orchestrate one supplied encoder and explicitly export its results."""

from __future__ import annotations

import csv
import json
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from .data import RuBQDataset
from .download import atomic_write
from retrieval.faiss import build_index
from retrieval.config import EncoderConfig
from retrieval.encoder import Encoder
from retrieval.faiss import FaissIndex
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorIndex
from .metrics import compute_retrieval_metrics

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class _MeasuredEncoder(Encoder):
    """Записывает время и параметры кодирования только для одного прогона eval."""

    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        self.show_progress_bar = encoder.show_progress_bar
        self.seconds = 0.0
        self.settings = {}

    def encode(self, texts, *, role):
        start = perf_counter()
        vectors, self.settings = self.encoder.encode(texts, role=role)
        self.seconds += perf_counter() - start
        return vectors, self.settings


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    per_query: dict[str, dict[str, Any]]
    rankings: dict[str, list[str]]
    scores: dict[str, list[float]]
    statistics: dict[str, Any]
    metadata: dict[str, Any]
    index: VectorIndex | None = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in (
            "metrics", "per_query", "rankings", "scores", "statistics", "metadata"
        )}


def evaluate_biencoder(
    *,
    model: SentenceTransformer,
    dataset: RuBQDataset,
    run_name: str,
    k_values: tuple[int, ...] = (1, 5, 10, 20, 50),
    batch_size: int = 32,
    query_encode_kwargs: dict[str, Any] | None = None,
    document_encode_kwargs: dict[str, Any] | None = None,
    show_progress_bar: bool = False,
) -> EvaluationResult:
    """Эмбеддинги → полный FAISS-индекс → поиск → метрики и отчёт.

    Принимает созданную модель и dataset из load_rubq/prepare_rubq.
    Данные уже проверены при подготовке и здесь повторно не валидируются.
    run_name обозначает модель и её настройки. Скачивания и сохранения нет.
    k_values — непустой кортеж положительных целых чисел.
    """
    encoder = Encoder(model, EncoderConfig(
        model_name=run_name, query_kwargs=query_encode_kwargs or {},
        document_kwargs=document_encode_kwargs or {},
    ), batch_size=batch_size, show_progress_bar=show_progress_bar)
    if show_progress_bar:
        print(f"Evaluation: кодирование корпуса — {len(dataset.corpus)} абзацев", flush=True)
    start = perf_counter()
    vectors, settings = encoder.encode(list(dataset.corpus.values()), role="document")
    document_time = perf_counter() - start
    if show_progress_bar:
        print("Evaluation: построение FAISS-индекса", flush=True)
    start = perf_counter()
    index = build_index(vectors, list(dataset.corpus), model_key=run_name)
    index_time = perf_counter() - start
    retriever = Retriever(encoder, index, dataset.corpus)
    return evaluate_retriever(
        retriever=retriever, dataset=dataset, run_name=run_name, k_values=k_values,
        document_settings=settings,
        build_timings={"document_encoding": document_time, "index_build": index_time},
    )


def evaluate_retriever(
    *, retriever: Retriever, dataset: RuBQDataset, run_name: str,
    k_values: tuple[int, ...] = (1, 5, 10, 20, 50),
    document_settings: dict[str, Any] | None = None,
    build_timings: dict[str, float] | None = None,
) -> EvaluationResult:
    """Оценить ту же выдачу, которую получает инференс, включая hybrid/reranker."""
    if retriever.corpus != dataset.corpus:
        raise ValueError("Evaluation and retrieval corpora differ")
    query_ids = [uid for uid in dataset.queries if dataset.qrels[uid]]
    if not query_ids:
        raise ValueError("No queries with nonempty relevance annotations to evaluate")
    measured_retriever = copy(retriever)
    encoder = _MeasuredEncoder(retriever.encoder) if retriever.encoder else None
    measured_retriever.encoder = encoder
    questions = [dataset.queries[uid] for uid in query_ids]
    start = perf_counter()
    results = measured_retriever.search_many(questions, top_k=max(k_values))
    elapsed = perf_counter() - start
    rankings = {uid: [hit.document_id for hit in hits] for uid, hits in zip(query_ids, results)}
    scores = {uid: [hit.score for hit in hits] for uid, hits in zip(query_ids, results)}
    index = retriever.index
    model = retriever.encoder.model if retriever.encoder else None
    mode = "bm25" if index is None else "hybrid" if retriever.bm25 is not None else "dense"
    timings = {**(build_timings or {}), "search": elapsed}
    if encoder:
        timings["query_encoding"] = encoder.seconds
        timings["search"] -= encoder.seconds
    measured = compute_retrieval_metrics(rankings, dataset.qrels, k_values)
    per_query = {
        uid: {
            "question_text": dataset.queries[uid],
            "relevant_paragraph_ids": sorted(dataset.qrels[uid]),
            **values,
        }
        for uid, values in measured.per_query.items()
    }
    statistics = {
        **dataset.statistics,
        **measured.statistics,
        "documents": len(dataset.corpus),
        "indexed_documents": len(retriever.corpus),
        "searched_queries": len(query_ids),
    }

    # Метаданные позволяют воспроизвести настройки и сравнить время разных запусков.
    versions = {}
    for package in ("sentence-transformers", "faiss-cpu", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    metadata = {
        "run_name": run_name,
        "split": dataset.split,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}" if model else None,
        "k_values": list(k_values),
        "query_encoding": encoder.settings if encoder else {},
        "document_encoding": document_settings or {},
        "model_prompts": getattr(model, "prompts", None),
        "model_default_prompt_name": getattr(model, "default_prompt_name", None),
        "embedding_dimension": index.dimension if index else None,
        "max_seq_length": getattr(model, "max_seq_length", None),
        "data_hashes": dataset.data_hashes,
        "versions": versions,
        "index_type": "BM25" if index is None else (
            "IndexFlatIP" if isinstance(index, FaissIndex) else type(index).__name__),
        "search_mode": mode,
        "candidate_k": retriever.candidate_k,
        "rrf_constant": retriever.rrf_constant if retriever.bm25 is not None else None,
        "reranking": retriever.reranker is not None,
        "score_type": "reranker" if retriever.reranker is not None else (
            {"hybrid": "rrf", "dense": "cosine", "bm25": "bm25"}[mode]),
        "l2_normalized": index is not None,
        "timings_seconds": timings,
        "limitations": [
            "Inputs longer than the model token limit may be truncated; raw texts are unchanged.",
            "Relevance is limited to annotated with_answer IDs; identical texts retain separate IDs.",
            "Ties follow FAISS ordering; the full exact index resides in RAM.",
        ],
    }
    return EvaluationResult(
        metrics=measured.metrics,
        per_query=per_query,
        rankings=rankings,
        scores=scores,
        statistics=statistics,
        metadata=metadata,
        index=index,
    )


def save_results_json(result: EvaluationResult, path: str | Path) -> Path:
    """Save all report fields, excluding the separately persisted FAISS index."""
    atomic_write(path, json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))
    return Path(path)


def save_results_csv(result: EvaluationResult, output_dir: str | Path) -> Path:
    """Write summary.csv, per_query.csv, rankings.csv to an explicit destination."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    common = {"run_name": result.metadata["run_name"], "split": result.metadata["split"]}
    summary = {**common, **result.metrics, **{key: value for key, value in result.statistics.items() if isinstance(value, int)}}
    per_query = [
        {**common, "question_id": uid, **values,
         "relevant_paragraph_ids": json.dumps(values["relevant_paragraph_ids"], ensure_ascii=False)}
        for uid, values in result.per_query.items()
    ]
    ranking_rows = [
        {**common, "question_id": uid, "rank": rank, "paragraph_id": doc_id, "score": score}
        for uid, ids in result.rankings.items()
        for rank, (doc_id, score) in enumerate(zip(ids, result.scores[uid]), 1)
    ]
    for name, rows in (("summary", [summary]), ("per_query", per_query), ("rankings", ranking_rows)):
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return output_dir
