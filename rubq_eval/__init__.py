"""Small, explicit components for RuBQ bi-encoder experiments."""

from typing import Any

from .data import DataValidationError, RuBQDataset, load_rubq, prepare_rubq
from .download import download_rubq
from .metrics import compute_retrieval_metrics

__all__ = [
    "DataValidationError", "RuBQDataset", "load_rubq", "prepare_rubq", "download_rubq",
    "compute_retrieval_metrics", "evaluate_biencoder", "evaluate_retriever", "save_results_json", "save_results_csv",
]


def __getattr__(name: str) -> Any:
    # Pure metrics remain usable even when inference dependencies are not installed.
    if name in ("evaluate_biencoder", "evaluate_retriever", "save_results_json", "save_results_csv"):
        from . import experiment

        return getattr(experiment, name)
    raise AttributeError(name)
