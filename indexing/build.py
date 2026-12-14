"""Build a version of the search index and publish its manifest last."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from retrieval.encoder import Encoder
from retrieval.files import atomic_write, sha256_file
from retrieval.preprocessing import Preprocessing
from retrieval.faiss import FaissStore
from retrieval.vector_store import VectorStore
from .bm25 import build_bm25, save_bm25

if TYPE_CHECKING:
    from retrieval.retriever import Retriever


def _weights_sha256(encoder: Encoder) -> str:
    """Локальный checkpoint может измениться при том же имени модели."""
    import torch

    digest = hashlib.sha256()
    for name, tensor in encoder.model.state_dict().items():
        digest.update(f"{name}:{tensor.dtype}:{tensor.shape}".encode())
        digest.update(tensor.detach().cpu().contiguous(
        ).reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _document_vectors(corpus, texts, encoder, previous, metadata):
    """Собрать векторы в порядке нового корпуса, используя старый индекс."""
    ids = list(corpus)
    if previous is None:
        return encoder.encode(texts, role="document")

    old_path, retriever = previous
    old = json.loads((old_path / "retrieval.json").read_bytes())
    if retriever.index is None or any(
        old.get(key) != metadata[key]
        for key in ("encoder_signature", "preprocessing", "weights_sha256")
    ):
        return encoder.encode(texts, role="document")

    reused, changed = [], []
    for i, uid in enumerate(ids):
        if retriever.corpus.get(uid) == corpus[uid]:
            reused.append(i)
        else:
            changed.append(i)

    metadata["reused_vectors"] = len(reused)
    if not reused:
        return encoder.encode(texts, role="document")
    if not changed:
        return retriever.index.get_vectors(ids), old["document_settings"]

    vectors = np.empty((len(ids), retriever.index.dimension), dtype=np.float32)
    vectors[reused] = retriever.index.get_vectors([ids[i] for i in reused])
    vectors[changed], settings = encoder.encode(
        [texts[i] for i in changed], role="document")
    return vectors, settings


def index_corpus(
    corpus: dict[str, str],
    encoder: Encoder | None,
    *,
    output_dir: str | Path = "artifacts/indexes",
    hybrid: bool = False,
    preprocessing: Preprocessing = Preprocessing(),
    version: Path | None = None,
    store: VectorStore = FaissStore(),
    previous: tuple[Path, "Retriever"] | None = None,
) -> Path:
    """Нормализовать тексты, записать индексы и вернуть каталог готовой версии.

    corpus — исходные ID и тексты, сохраняемые для выдачи.
    encoder кодирует документы; при None строится только BM25.
    output_dir — родительский каталог новой версии, если version не передан.
    hybrid включает BM25 вместе с векторным поиском.
    preprocessing задаёт обработку документов и будущих запросов.
    version — заранее зарезервированный каталог для записи.
    store записывает векторы в FAISS или внешнюю БД.
    previous — каталог и загруженный ретривер активной версии.

    Сохраняет корпус и настройки; retrieval.json записывается последним.
    """
    if not corpus:
        raise ValueError("Corpus must not be empty")
    path = version or Path(output_dir) / uuid4().hex
    path.mkdir(parents=True, exist_ok=version is not None)
    texts = [preprocessing.apply(text) for text in corpus.values()]
    timings = {}
    metadata = {
        "preprocessing": asdict(preprocessing),
        "hybrid": hybrid,
        "dense": encoder is not None,
        "lexical": hybrid or encoder is None,
        "document_settings": {},
        "build_timings": timings,
    }
    if encoder is not None:
        start = perf_counter()
        metadata.update(
            model_key=encoder.config.model_name,
            encoder_signature=encoder.signature(),
            reused_vectors=0,
        )
        if hasattr(encoder.model, "state_dict"):
            metadata["weights_sha256"] = _weights_sha256(encoder)
        else:
            previous = None
        vectors, settings = _document_vectors(
            corpus, texts, encoder, previous, metadata)
        timings["document_encoding"] = perf_counter() - start
        start = perf_counter()
        metadata["vector_store"] = store.write(
            path, vectors, list(corpus), encoder.config.model_name)
        timings["index_build"] = perf_counter() - start
        metadata["document_settings"] = settings
    if metadata["lexical"]:
        save_bm25(build_bm25(corpus, texts=texts), path / "bm25")
    atomic_write(path / "corpus.json", json.dumps(corpus,
                 ensure_ascii=False).encode("utf-8"))
    metadata["corpus_sha256"] = sha256_file(path / "corpus.json")
    atomic_write(path / "retrieval.json", json.dumps(metadata,
                 ensure_ascii=False).encode("utf-8"))
    return path
