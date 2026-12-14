"""Build, persist and search local FAISS indexes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from .files import atomic_write, sha256_file

if TYPE_CHECKING:
    import faiss


@dataclass
class FaissIndex:
    index: faiss.IndexFlatIP
    paragraph_ids: list[str]
    model_key: str

    @property
    def dimension(self) -> int:
        return self.index.d

    def get_vectors(self, ids: list[str]) -> NDArray[np.float32]:
        positions = {uid: i for i, uid in enumerate(self.paragraph_ids)}
        rows = np.array([positions[uid] for uid in ids], dtype=np.int64)
        return self.index.reconstruct_batch(rows)

    def search(self, query_embeddings: NDArray[np.float32],
               *, k: int) -> list[list[tuple[str, float]]]:
        """Пакетный поиск: на каждый вектор — список (исходный ID, cosine)."""
        top_k = min(k, self.index.ntotal)
        scores, positions = self.index.search(query_embeddings, top_k)
        return [[(self.paragraph_ids[position], float(score))
                 for position, score in zip(row_positions, row_scores)]
                for row_positions, row_scores in zip(positions, scores)]


def build_index(
    document_embeddings: NDArray[np.float32],
    paragraph_ids: list[str],
    *,
    model_key: str,
) -> FaissIndex:
    """Построить индекс из векторов и ID в соответствующем порядке."""
    import faiss

    ids = list(paragraph_ids)
    if not ids or len(ids) != len(document_embeddings):
        raise ValueError(
            "One paragraph_id is required per document embedding; "
            "corpus must not be empty"
        )
    index = faiss.IndexFlatIP(document_embeddings.shape[1])
    index.add(document_embeddings)
    return FaissIndex(index, ids, model_key)


def save_index(artifact: FaissIndex, output_dir: str |
               Path = "artifacts/indexes") -> Path:
    """Save the index to a new directory for this run."""

    slug = re.sub(r"[^A-Za-z0-9._-]+", "-",
                  artifact.model_key).strip(".-")[:60] or "run"
    path = Path(output_dir) / f"{slug}-{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    write_index(artifact, path)
    return path


def write_index(artifact: FaissIndex, path: Path) -> None:
    import faiss

    # Byte serialization also works for Windows paths containing Cyrillic.
    atomic_write(path / "index.faiss",
                 faiss.serialize_index(artifact.index).tobytes())
    metadata = {
        "model_key": artifact.model_key,
        "paragraph_ids": artifact.paragraph_ids,
        "dimension": artifact.index.d,
        "index_type": "IndexFlatIP",
        "index_sha256": sha256_file(path / "index.faiss"),
    }
    atomic_write(path / "metadata.json", json.dumps(metadata,
                 ensure_ascii=False, indent=2).encode("utf-8"))


def search_index(
    artifact: FaissIndex,
    query_embeddings: NDArray[np.float32],
    query_ids: list[str],
    *,
    k: int,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Найти ближайшие векторы и вернуть исходные ID для каждого запроса.

    Ожидает выход encode_texts, query_ids в том же порядке и положительный k.
    """
    results = artifact.search(query_embeddings, k=k)
    rankings = {}
    query_scores = {}
    for query_id, hits in zip(query_ids, results):
        rankings[query_id] = [uid for uid, score in hits]
        query_scores[query_id] = [score for uid, score in hits]
    return rankings, query_scores


def load_index(path: str | Path, *, expected_model_key: str) -> FaissIndex:
    """Load the index and verify its encoder model key."""
    import faiss

    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata["model_key"] != expected_model_key:
        raise ValueError(
            "Saved FAISS index belongs to a different model/experiment")
    if sha256_file(path / "index.faiss") != metadata["index_sha256"]:
        raise ValueError("Saved FAISS index SHA-256 mismatch")
    ids = metadata["paragraph_ids"]
    if len(ids) != len(set(ids)):
        raise ValueError("paragraph_ids must be unique")
    index = faiss.deserialize_index(
        np.frombuffer(
            (path / "index.faiss").read_bytes(), dtype=np.uint8
        ).copy()
    )
    if (
        not isinstance(index, faiss.IndexFlatIP)
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
    ):
        raise ValueError("Expected an exact IndexFlatIP")
    if index.ntotal != len(ids) or index.d != metadata["dimension"]:
        raise ValueError(
            "Saved FAISS index does not match its ID mapping/dimension")
    return FaissIndex(index, ids, metadata["model_key"])


class FaissStore:
    def write(self, version: Path, vectors: np.ndarray,
              ids: list[str], model: str) -> dict:
        write_index(build_index(vectors, ids, model_key=model), version)
        return {"backend": "faiss", "metadata_sha256": sha256_file(
            version / "metadata.json")}

    def open(self, version: Path, model: str) -> FaissIndex:
        manifest = json.loads((version / "retrieval.json").read_bytes())
        storage = manifest.get("vector_store", {"backend": "faiss"})
        if storage["backend"] != "faiss":
            raise ValueError("Saved index requires a different vector backend")
        # Older bundles kept this checksum at the top level.
        digest = storage.get(
            "metadata_sha256", manifest.get("index_metadata_sha256")
        )
        if (
            digest is not None
            and sha256_file(version / "metadata.json") != digest
        ):
            raise ValueError("Saved index metadata SHA-256 mismatch")
        return load_index(version, expected_model_key=model)
