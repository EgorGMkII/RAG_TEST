"""Поиск BM25 по весам сохранённого обратного индекса."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any
from pathlib import Path

import numpy as np

from .files import sha256_file
from .types import SearchHit


def corpus_hash(corpus: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(corpus, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


@dataclass
class BM25Index:
    corpus: dict[str, str]
    document_ids: list[str]
    tokenizer: Any
    postings: dict[int, tuple[np.ndarray, np.ndarray]]

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        result = []
        for start in range(0, len(texts), 256):
            batch = [
                " ".join(text.casefold().replace("ё", "е").split())
                for text in texts[start: start + 256]
            ]
            result.extend(
                self.tokenizer(
                    batch,
                    add_special_tokens=False,
                    truncation=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )["input_ids"]
            )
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
        # Равные score разрешаются порядком корпуса, включая нулевые и
        # отрицательные.
        positions = positions[np.lexsort((positions, -scores[positions]))][
            :top_k
        ]
        return [
            SearchHit(
                self.document_ids[i],
                self.corpus[self.document_ids[i]],
                float(scores[i]),
            )
            for i in positions
        ]

    @classmethod
    def load(cls, path: str | Path, corpus: dict[str, str]) -> "BM25Index":
        """Загрузить токенизатор и рассчитанные при сборке веса BM25."""
        from transformers import AutoTokenizer

        path = Path(path)
        metadata = json.loads(
            (path / "metadata.json").read_text(encoding="utf-8"))
        if metadata["corpus_sha256"] != corpus_hash(corpus):
            raise ValueError("Saved BM25 index belongs to a different corpus")
        if sha256_file(path / "postings.npz") != metadata["postings_sha256"]:
            raise ValueError("Saved BM25 postings SHA-256 mismatch")
        if (
            sha256_file(path / "tokenizer/tokenizer.json")
            != metadata["tokenizer_sha256"]
        ):
            raise ValueError("Saved BM25 tokenizer SHA-256 mismatch")
        tokenizer = AutoTokenizer.from_pretrained(
            path / "tokenizer", local_files_only=True)
        with np.load(path / "postings.npz", allow_pickle=False) as data:
            document_ids = data["document_ids"].tolist()
            positions, weights, offsets = (
                data["positions"],
                data["weights"],
                data["offsets"],
            )
            postings = {
                int(token): (
                    positions[offsets[i]: offsets[i + 1]],
                    weights[offsets[i]: offsets[i + 1]],
                )
                for i, token in enumerate(data["tokens"])
            }
        return cls(corpus, document_ids, tokenizer, postings)
