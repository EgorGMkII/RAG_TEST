"""Pure retrieval metrics: no model, index, filesystem or network dependency."""

from dataclasses import dataclass


@dataclass
class RetrievalMetrics:
    metrics: dict[str, float]
    per_query: dict[str, dict[str, float]]
    statistics: dict[str, int]


def compute_retrieval_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, set[str]],
    k_values: tuple[int, ...] = (1, 5, 10, 20, 50),
) -> RetrievalMetrics:
    """Macro-average over nonempty qrels, including missing/empty rankings.

    rankings maps query IDs to ordered, unique paragraph IDs (no scores).
    qrels maps query IDs to relevant paragraph ID collections. IDs must be strings.
    k_values is a nonempty tuple of positive integers, supplied by the caller.
    An empty evaluation set is an error, since a mean would be undefined.
    """
    per_query = {}
    for query_id, relevant_ids in qrels.items():
        relevant = set(relevant_ids)
        if not relevant:
            continue
        ranking = rankings.get(query_id, [])
        if len(ranking) != len(set(ranking)):
            raise ValueError(f"Duplicate document IDs in ranking for {query_id}")
        values = {}
        for k in k_values:
            hits = [position for position, doc_id in enumerate(ranking[:k], 1) if doc_id in relevant]
            values[f"Recall@{k}"] = len(hits) / len(relevant)
            values[f"HitRate@{k}"] = float(bool(hits))
            values[f"MRR@{k}"] = 1.0 / hits[0] if hits else 0.0
        per_query[query_id] = values
    if not per_query:
        raise ValueError("No queries with nonempty relevance annotations to evaluate")
    aggregate = {
        name: sum(values[name] for values in per_query.values()) / len(per_query)
        for name in next(iter(per_query.values()))
    }
    statistics = {
        "total_queries": len(qrels),
        "labeled_queries": len(per_query),
        "excluded_queries": len(qrels) - len(per_query),
        "evaluated_queries": len(per_query),
    }
    return RetrievalMetrics(metrics=aggregate, per_query=per_query, statistics=statistics)
