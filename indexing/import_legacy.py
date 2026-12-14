"""Import the old E5/FAISS + BM25 experiment into a new immutable version."""
import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from retrieval.bm25 import BM25Index
from retrieval.files import atomic_write, sha256_file
from retrieval.faiss import load_index
from retrieval.preprocessing import Preprocessing
from .data import load_corpus
from .settings import IndexSettings, make_encoder
from .versions import FileVersionRepository, write_json


def import_legacy(source: Path, dense: Path, bm25: Path,
                  report: Path, settings: IndexSettings) -> Path:
    corpus = load_corpus(source)
    digest = sha256_file(source)
    recorded = json.loads(report.read_bytes())["metadata"]
    if recorded["data_hashes"][source.name] != digest:
        raise ValueError("Corpus differs from the original experiment")
    encoder = make_encoder(settings)
    index = load_index(dense, expected_model_key=settings.model)
    if (
        list(corpus) != index.paragraph_ids
        or recorded["max_seq_length"] != settings.max_length
    ):
        raise ValueError("Paragraph order or sequence length differs")
    for role, prefix in [("query", settings.query_prefix),
                         ("document", settings.document_prefix)]:
        if recorded[role + "_encoding"]["kwargs"]["prompt"] != prefix:
            raise ValueError("E5 prompt differs")
    # Old FAISS files lack an encoder signature. Check actual stored vectors
    # before stamping one.
    positions = np.linspace(0, len(corpus) - 1, min(8, len(corpus)), dtype=int)
    vectors, _ = encoder.encode(
        [corpus[index.paragraph_ids[i]] for i in positions], role="document")
    for pos, vector in zip(positions, vectors):
        if float(index.index.reconstruct(int(pos)) @ vector) < 0.999:
            raise ValueError(
                "Sampled document vectors differ from current encoder")
    BM25Index.load(bm25, corpus)
    target = settings.index_dir / uuid4().hex
    target.mkdir(parents=True)
    for name in ("metadata.json", "index.faiss"):
        shutil.copyfile(dense / name, target / name)
    shutil.copytree(bm25, target / "bm25")
    atomic_write(
        target / "corpus.json",
        json.dumps(corpus, ensure_ascii=False).encode("utf-8"),
    )
    write_json(
        target / "retrieval.json",
        {
            "dense": True,
            "lexical": True,
            "hybrid": True,
            "model_key": settings.model,
            "encoder_signature": encoder.signature(),
            "document_settings": recorded["document_encoding"],
            "preprocessing": asdict(Preprocessing()),
            "corpus_sha256": sha256_file(target / "corpus.json"),
            "index_metadata_sha256": sha256_file(target / "metadata.json"),
        },
    )
    FileVersionRepository(settings.index_dir).save_status(
        target.name, {"index_id": target.name, "state": "ready",
                      "documents": len(corpus), "source_sha256": digest},
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dense", "bm25", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(import_legacy(args.source, args.dense,
          args.bm25, args.report, IndexSettings.load()))
