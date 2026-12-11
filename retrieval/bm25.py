"""BM25: готовые веса в обратном индексе, одинаковая токенизация корпуса и запросов."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .files import atomic_write, sha256_file
from .types import SearchHit


def corpus_hash(corpus: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(corpus, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class BM25Index:
    def __init__(self, corpus: dict[str, str]):
        from rank_bm25 import BM25Okapi
        from transformers import AutoTokenizer

        self.corpus = corpus
        self.document_ids = list(corpus)
        self.tokenizer = AutoTokenizer.from_pretrained(
            "intfloat/multilingual-e5-base", local_files_only=True, model_max_length=10**9)
        tokens = self.tokenize(list(corpus.values()))
        if not any(tokens):
            raise ValueError("BM25 corpus must contain at least one token")
        # Прямые частоты нужны только на этапе построения.
        index = BM25Okapi(tokens, k1=1.5, b=.75, epsilon=.25)
        postings = {}
        for position, frequencies in enumerate(index.doc_freqs):
            for token, count in frequencies.items():
                postings.setdefault(token, []).append((position, count))
        length_norm = index.k1 * (1-index.b + index.b*np.array(index.doc_len)/index.avgdl)
        self.postings: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for token, rows in postings.items():
            positions = np.array([position for position, count in rows], dtype=np.int32)
            counts = np.array([count for position, count in rows], dtype=np.float64)
            weights = index.idf[token] * counts * (index.k1+1) / (counts+length_norm[positions])
            self.postings[token] = positions, weights

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        result = []
        for start in range(0, len(texts), 256):
            batch = [" ".join(text.casefold().replace("ё", "е").split()) for text in texts[start:start+256]]
            result.extend(self.tokenizer(batch, add_special_tokens=False, truncation=False,
                                         return_attention_mask=False, return_token_type_ids=False)["input_ids"])
        return result

    def search(self, question: str, top_k: int) -> list[SearchHit]:
        scores = np.zeros(len(self.document_ids))
        matched = np.zeros(len(self.document_ids), dtype=bool)
        for token in self.tokenize([question])[0]:
            if token in self.postings:
                positions, weights = self.postings[token]
                scores[positions] += weights
                matched[positions] = True
        positions = np.flatnonzero(matched)
        # Равные score разрешаются порядком корпуса, включая нулевые и отрицательные.
        positions = positions[np.lexsort((positions, -scores[positions]))][:top_k]
        return [SearchHit(self.document_ids[i], self.corpus[self.document_ids[i]], float(scores[i]))
                for i in positions]

    def save(self, path: str | Path) -> None:
        """Без pickle: плоские массивы списков, их границы и локальный tokenizer."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        tokens = sorted(self.postings)
        lengths = [len(self.postings[token][0]) for token in tokens]
        np.savez(path / "postings.npz", tokens=np.array(tokens, dtype=np.int64),
                 offsets=np.cumsum([0, *lengths]), document_ids=np.array(self.document_ids),
                 positions=np.concatenate([self.postings[token][0] for token in tokens]),
                 weights=np.concatenate([self.postings[token][1] for token in tokens]))
        self.tokenizer.save_pretrained(path / "tokenizer")
        metadata = {"corpus_sha256": corpus_hash(self.corpus),
                    "postings_sha256": sha256_file(path / "postings.npz"),
                    "tokenizer_sha256": sha256_file(path / "tokenizer/tokenizer.json"),
                    "tokenizer": "intfloat/multilingual-e5-base", "k1": 1.5, "b": .75, "epsilon": .25}
        atomic_write(path / "metadata.json", json.dumps(metadata, indent=2).encode("utf-8"))

    @classmethod
    def load(cls, path: str | Path, corpus: dict[str, str]) -> "BM25Index":
        """Загрузить готовые веса; корпус не токенизируется и статистики не пересчитываются."""
        from transformers import AutoTokenizer

        path = Path(path)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata["corpus_sha256"] != corpus_hash(corpus):
            raise ValueError("Saved BM25 index belongs to a different corpus")
        if sha256_file(path / "postings.npz") != metadata["postings_sha256"]:
            raise ValueError("Saved BM25 postings SHA-256 mismatch")
        if sha256_file(path / "tokenizer/tokenizer.json") != metadata["tokenizer_sha256"]:
            raise ValueError("Saved BM25 tokenizer SHA-256 mismatch")
        result = cls.__new__(cls)
        result.corpus = corpus
        result.tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
        with np.load(path / "postings.npz", allow_pickle=False) as data:
            result.document_ids = data["document_ids"].tolist()
            positions, weights, offsets = data["positions"], data["weights"], data["offsets"]
            result.postings = {int(token): (positions[offsets[i]:offsets[i+1]], weights[offsets[i]:offsets[i+1]])
                               for i, token in enumerate(data["tokens"])}
        return result
