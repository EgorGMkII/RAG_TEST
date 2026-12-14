import json
import os
from uuid import uuid4

import numpy as np
import pytest

from retrieval.files import atomic_write
from retrieval.faiss import FaissStore


@pytest.fixture
def qdrant():
    module = pytest.importorskip("qdrant_client")
    client = module.QdrantClient(url=os.environ["QDRANT_TEST_URL"]) if os.getenv(
        "QDRANT_TEST_URL") else module.QdrantClient(":memory:")
    yield client
    client.close()


def test_qdrant_roundtrip_matches_faiss_and_preserves_versions(tmp_path, qdrant):
    from retrieval.qdrant import QdrantStore

    vectors = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    queries = np.array([[.9, .1], [-.8, .2]], dtype=np.float32)
    ids = ["arbitrary/id", "42", "документ"]
    expected = [[("arbitrary/id", .9), ("42", .1), ("документ", -.9)],
                [("документ", .8), ("42", .2), ("arbitrary/id", -.8)]]
    collections = []
    try:
        for store in [FaissStore(), QdrantStore(qdrant), QdrantStore(qdrant)]:
            path = tmp_path / uuid4().hex
            path.mkdir()
            descriptor = store.write(path, vectors, ids, "test-model")
            if descriptor["backend"] == "qdrant":
                collections.append(descriptor["collection"])
                assert not (path / "metadata.json").exists()
            atomic_write(path / "retrieval.json", json.dumps({"vector_store": descriptor}).encode())
            index = store.open(path, "test-model")
            assert index.dimension == 2 and index.paragraph_ids == ids
            np.testing.assert_array_equal(index.get_vectors([ids[2], ids[0]]), vectors[[2, 0]])
            assert index.get_vectors([]).shape == (0, 2)
            for hits, reference in zip(index.search(queries, k=5), expected):
                assert [uid for uid, _ in hits] == [uid for uid, _ in reference]
                np.testing.assert_allclose([s for _, s in hits], [s for _, s in reference], atol=1e-6)
            if descriptor["backend"] == "qdrant":
                qdrant.delete(collection_name=descriptor["collection"], points_selector=[0], wait=True)
                with pytest.raises(ValueError, match="count differs"):
                    store.open(path, "test-model")
        assert len(set(collections)) == 2
    finally:
        for collection in collections:
            qdrant.delete_collection(collection)


def test_faiss_reads_legacy_manifest_and_checks_mapping(tmp_path):
    store = FaissStore()
    descriptor = store.write(tmp_path, np.eye(2, dtype=np.float32), ["a", "b"], "model")
    atomic_write(tmp_path / "retrieval.json", json.dumps({
        "index_metadata_sha256": descriptor["metadata_sha256"],
    }).encode())
    assert store.open(tmp_path, "model").paragraph_ids == ["a", "b"]
    metadata = tmp_path / "metadata.json"
    saved = json.loads(metadata.read_bytes())
    saved["paragraph_ids"].reverse()
    metadata.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="metadata SHA"):
        store.open(tmp_path, "model")


def test_qdrant_cleanup_on_failed_upload(tmp_path, qdrant, monkeypatch):
    from retrieval.qdrant import QdrantStore

    before = {c.name for c in qdrant.get_collections().collections}
    def fail(**kwargs):
        raise RuntimeError("Upload interrupted")
    monkeypatch.setattr(qdrant, "upsert", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        QdrantStore(qdrant).write(tmp_path, np.eye(2, dtype=np.float32), ["a", "b"], "model")
    assert {c.name for c in qdrant.get_collections().collections} == before
