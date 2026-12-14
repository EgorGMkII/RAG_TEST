"""Qdrant adapters for versioned vector storage and search."""
import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient, models


@dataclass
class QdrantIndex:
    client: QdrantClient
    collection: str
    paragraph_ids: list[str]
    dimension: int

    def get_vectors(self, ids: list[str]) -> np.ndarray:
        positions = {uid: i for i, uid in enumerate(self.paragraph_ids)}
        vectors = np.empty((len(ids), self.dimension), dtype=np.float32)
        for start in range(0, len(ids), 256):
            rows = [positions[uid] for uid in ids[start:start + 256]]
            points = self.client.retrieve(
                collection_name=self.collection,
                ids=rows,
                with_vectors=True,
                with_payload=False,
            )
            # Порядок точек в ответе сервера может отличаться от порядка
            # запроса.
            by_id = {point.id: point.vector for point in points}
            vectors[start:start + len(rows)] = [by_id[i] for i in rows]
        return vectors

    def search(self, query_embeddings: np.ndarray, *,
               k: int) -> list[list[tuple[str, float]]]:
        responses = self.client.query_batch_points(
            collection_name=self.collection,
            requests=[models.QueryRequest(
                query=vector.tolist(), limit=k, with_payload=False,
                params=models.SearchParams(exact=True),
            ) for vector in query_embeddings],
        )
        return [
            [
                (self.paragraph_ids[int(point.id)], point.score)
                for point in response.points
            ]
            for response in responses
        ]


class QdrantStore:
    def __init__(self, client: QdrantClient):
        self.client = client

    def write(self, version: Path, vectors: np.ndarray,
              ids: list[str], model: str) -> dict:
        """Return the descriptor after writing the complete collection."""
        collection = "rubq_" + uuid4().hex
        self.client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.DOT),
        )
        try:
            for start in range(0, len(ids), 256):
                self.client.upsert(
                    collection_name=collection,
                    wait=True,
                    points=[
                        models.PointStruct(id=i, vector=vectors[i].tolist())
                        for i in range(start, min(start + 256, len(ids)))
                    ],
                )
        except Exception:
            # A failed build never becomes a usable version.
            self.client.delete_collection(collection)
            raise
        return {
            "backend": "qdrant",
            "collection": collection,
            "paragraph_ids": ids,
            "dimension": vectors.shape[1],
            "model": model,
        }

    def open(self, version: Path, model: str) -> QdrantIndex:
        storage = json.loads(
            (version / "retrieval.json").read_bytes()).get("vector_store", {})
        if storage.get("backend") != "qdrant":
            raise ValueError("Saved index requires a different vector backend")
        if storage["model"] != model:
            raise ValueError("Qdrant collection belongs to a different model")
        collection = storage["collection"]
        info = self.client.get_collection(collection)
        vectors = info.config.params.vectors
        if not isinstance(vectors, models.VectorParams) or (
            vectors.size != storage["dimension"]
            or vectors.distance != models.Distance.DOT
        ):
            raise ValueError("Qdrant collection vector settings differ")
        count = self.client.count(collection, exact=True).count
        if count != len(storage["paragraph_ids"]):
            raise ValueError("Qdrant collection document count differs")
        return QdrantIndex(self.client, collection,
                           storage["paragraph_ids"], storage["dimension"])
