"""Small, explicit components for RuBQ bi-encoder experiments."""

from typing import Any

from .metrics import compute_retrieval_metrics

__all__ = [
    "DataValidationError", "RuBQDataset", "load_benchmark", "load_rubq", "prepare_rubq", "download_rubq",
    "compute_retrieval_metrics", "evaluate_biencoder", "evaluate_retriever", "save_results_json", "save_results_csv",
]


def __getattr__(name: str) -> Any:
    # HTTP evaluation needs only the benchmark JSON and metrics.
    if name in ("DataValidationError", "RuBQDataset", "load_benchmark", "load_rubq", "prepare_rubq"):
        from . import data

        return getattr(data, name)
    if name == "download_rubq":
        from .download import download_rubq

        return download_rubq
    if name in ("evaluate_biencoder", "evaluate_retriever", "save_results_json", "save_results_csv"):
        from . import experiment

        return getattr(experiment, name)
    raise AttributeError(name)
