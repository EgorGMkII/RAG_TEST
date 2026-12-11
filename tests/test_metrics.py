import subprocess
import sys

import pytest

from rubq_eval.metrics import compute_retrieval_metrics


def test_hand_calculated_multi_relevance_and_missing_rankings():
    result = compute_retrieval_metrics(
        {"q1": ["x", "a", "b"], "q2": ["y"], "q3": [], "unlabeled": ["a"]},
        {"q1": {"a", "b"}, "q2": {"a"}, "q3": {"b"}, "q4": {"c"}, "unlabeled": set()},
        (1, 2, 3),
    )
    assert result.per_query["q1"] == {
        "Recall@1": 0, "HitRate@1": 0, "MRR@1": 0,
        "Recall@2": 0.5, "HitRate@2": 1, "MRR@2": 0.5,
        "Recall@3": 1, "HitRate@3": 1, "MRR@3": 0.5,
    }
    assert result.metrics["Recall@2"] == pytest.approx(0.125)
    assert result.metrics["Recall@3"] == pytest.approx(0.25)
    assert result.metrics["HitRate@3"] == pytest.approx(0.25)
    assert result.metrics["MRR@3"] == pytest.approx(0.125)
    for query in ("q2", "q3", "q4"):
        assert set(result.per_query[query].values()) == {0}
    assert result.statistics == {
        "total_queries": 5, "labeled_queries": 4, "excluded_queries": 1, "evaluated_queries": 4,
    }


def test_pure_metrics_do_not_import_inference_libraries():
    subprocess.run([sys.executable, "-c", """
import sys
from rubq_eval import compute_retrieval_metrics
assert not {'faiss', 'sentence_transformers', 'numpy'} & sys.modules.keys()
assert compute_retrieval_metrics({'q': ['a']}, {'q': {'a'}}).metrics['Recall@1'] == 1
"""], check=True)


def test_duplicate_ranking_ids_and_no_labeled_queries():
    with pytest.raises(ValueError, match="Duplicate"):
        compute_retrieval_metrics({"q": ["a", "a"]}, {"q": {"a"}})
    with pytest.raises(ValueError, match="No queries"):
        compute_retrieval_metrics({}, {"q": set()})
