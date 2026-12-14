"""Build and persist BM25 postings; runtime only loads and searches them."""

import json
from pathlib import Path

import numpy as np

from retrieval.bm25 import BM25Index, corpus_hash
from retrieval.files import atomic_write, sha256_file


def build_bm25(corpus: dict[str, str], *,
               texts: list[str] | None = None) -> BM25Index:
    from rank_bm25 import BM25Okapi
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "intfloat/multilingual-e5-base", model_max_length=10**9)
    result = BM25Index(corpus, list(corpus), tokenizer, {})
    tokens = result.tokenize(
        texts if texts is not None else list(corpus.values()))
    if not any(tokens):
        raise ValueError("BM25 corpus must contain at least one token")
    # Прямые частоты нужны только на этапе построения.
    index = BM25Okapi(tokens, k1=1.5, b=.75, epsilon=.25)
    postings = {}
    for position, frequencies in enumerate(index.doc_freqs):
        for token, count in frequencies.items():
            postings.setdefault(token, []).append((position, count))
    length_norm = index.k1 * (1-index.b + index.b *
                              np.array(index.doc_len)/index.avgdl)
    for token, rows in postings.items():
        positions = np.array(
            [position for position, count in rows], dtype=np.int32)
        counts = np.array(
            [count for position, count in rows], dtype=np.float64)
        weights = index.idf[token] * counts * \
            (index.k1+1) / (counts+length_norm[positions])
        result.postings[token] = positions, weights

    return result


def save_bm25(index: BM25Index, path: str | Path) -> None:
    """Сохранить массивы обратного индекса и токенизатор без pickle."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    tokens = sorted(index.postings)
    lengths = [len(index.postings[token][0]) for token in tokens]
    np.savez(
        path / "postings.npz",
        tokens=np.array(tokens, dtype=np.int64),
        offsets=np.cumsum([0, *lengths]),
        document_ids=np.array(index.document_ids),
        positions=np.concatenate(
            [index.postings[token][0] for token in tokens]
        ),
        weights=np.concatenate([index.postings[token][1] for token in tokens]),
    )
    index.tokenizer.save_pretrained(path / "tokenizer")
    metadata = {
        "corpus_sha256": corpus_hash(index.corpus),
        "postings_sha256": sha256_file(path / "postings.npz"),
        "tokenizer_sha256": sha256_file(path / "tokenizer/tokenizer.json"),
        "tokenizer": "intfloat/multilingual-e5-base",
        "k1": 1.5,
        "b": 0.75,
        "epsilon": 0.25,
    }
    atomic_write(
        path / "metadata.json", json.dumps(metadata, indent=2).encode("utf-8")
    )
