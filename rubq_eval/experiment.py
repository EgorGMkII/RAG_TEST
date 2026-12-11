"""Orchestrate one supplied encoder and explicitly export its results."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .data import RuBQDataset
from .download import atomic_write
from retrieval.build import build_retriever
from retrieval.config import EncoderConfig
from retrieval.encoder import Encoder
from retrieval.index import FaissIndex
from retrieval.retriever import Retriever
from .metrics import compute_retrieval_metrics

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    per_query: dict[str, dict[str, Any]]
    rankings: dict[str, list[str]]
    scores: dict[str, list[float]]
    statistics: dict[str, Any]
    metadata: dict[str, Any]
    index: FaissIndex = field(repr=False)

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
    retriever = build_retriever(dataset.corpus, encoder, model_key=run_name)
    return evaluate_retriever(retriever=retriever, dataset=dataset, run_name=run_name, k_values=k_values)


def evaluate_retriever(
    *, retriever: Retriever, dataset: RuBQDataset, run_name: str,
    k_values: tuple[int, ...] = (1, 5, 10, 20, 50),
) -> EvaluationResult:
    """Оценить ту же выдачу, которую получает инференс, включая hybrid/reranker."""
    if retriever.corpus != dataset.corpus:
        raise ValueError("Evaluation and retrieval corpora differ")
    query_ids = [uid for uid in dataset.queries if dataset.qrels[uid]]
    if not query_ids:
        raise ValueError("No queries with nonempty relevance annotations to evaluate")
    results = retriever.search_many([dataset.queries[uid] for uid in query_ids], top_k=max(k_values))
    rankings = {uid: [hit.document_id for hit in hits] for uid, hits in zip(query_ids, results)}
    scores = {uid: [hit.score for hit in hits] for uid, hits in zip(query_ids, results)}
    index = retriever.index
    model = retriever.encoder.model
    timings = {**retriever.build_timings, **retriever.last_timings}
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
        "indexed_documents": index.index.ntotal,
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
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "k_values": list(k_values),
        "query_encoding": retriever.query_settings,
        "document_encoding": retriever.document_settings,
        "model_prompts": getattr(model, "prompts", None),
        "model_default_prompt_name": getattr(model, "default_prompt_name", None),
        "embedding_dimension": index.index.d,
        "max_seq_length": getattr(model, "max_seq_length", None),
        "data_hashes": dataset.data_hashes,
        "versions": versions,
        "index_type": "IndexFlatIP",
        "search_mode": "hybrid" if retriever.bm25 is not None else "dense",
        "candidate_k": retriever.candidate_k,
        "rrf_constant": retriever.rrf_constant if retriever.bm25 is not None else None,
        "reranking": retriever.reranker is not None,
        "score_type": "reranker" if retriever.reranker is not None else (
            "rrf" if retriever.bm25 is not None else "cosine"),
        "l2_normalized": True,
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
