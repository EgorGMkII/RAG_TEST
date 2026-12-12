"""Build a version of the search index and publish its manifest last."""
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from retrieval.encoder import Encoder
from retrieval.files import atomic_write, sha256_file
from retrieval.preprocessing import Preprocessing
from retrieval.faiss import FaissStore
from retrieval.vector_store import VectorStore
from .bm25 import build_bm25, save_bm25


def index_corpus(corpus: dict[str, str], encoder: Encoder | None, *,
                 output_dir: str | Path = "artifacts/indexes", hybrid: bool = False,
                 preprocessing: Preprocessing = Preprocessing(),
                 version: Path | None = None, store: VectorStore = FaissStore()) -> Path:
    """Нормализовать тексты, записать индексы и вернуть каталог готовой версии.

    corpus — исходные ID и тексты, сохраняемые для выдачи.
    encoder кодирует документы; при None строится только BM25.
    output_dir — родительский каталог новой версии, если version не передан.
    hybrid включает BM25 вместе с векторным поиском.
    preprocessing задаёт обработку документов и будущих запросов.
    version — заранее зарезервированный каталог для записи.
    store записывает векторы в FAISS или внешнюю БД.

    Сохраняет корпус и настройки; retrieval.json записывается последним.
    """
    if not corpus:
        raise ValueError("Corpus must not be empty")
    path = version or Path(output_dir) / uuid4().hex
    path.mkdir(parents=True, exist_ok=version is not None)
    texts = [preprocessing.apply(text) for text in corpus.values()]
    timings = {}
    metadata = {"preprocessing": asdict(preprocessing), "hybrid": hybrid,
                "dense": encoder is not None, "lexical": hybrid or encoder is None,
                "document_settings": {}, "build_timings": timings}
    if encoder is not None:
        start = perf_counter()
        vectors, settings = encoder.encode(texts, role="document")
        timings["document_encoding"] = perf_counter() - start
        start = perf_counter()
        metadata["vector_store"] = store.write(path, vectors, list(corpus), encoder.config.model_name)
        timings["index_build"] = perf_counter() - start
        metadata.update(model_key=encoder.config.model_name, encoder_signature=encoder.signature(),
                        document_settings=settings)
    if metadata["lexical"]:
        save_bm25(build_bm25(corpus, texts=texts), path / "bm25")
    atomic_write(path / "corpus.json", json.dumps(corpus, ensure_ascii=False).encode("utf-8"))
    metadata["corpus_sha256"] = sha256_file(path / "corpus.json")
    atomic_write(path / "retrieval.json", json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
    return path
