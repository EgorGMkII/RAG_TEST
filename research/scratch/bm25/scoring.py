"""Тот же BM25Okapi score, вычисленный по спискам документов каждого токена."""

import numpy as np
from rank_bm25 import BM25Okapi


class PostingScorer:
    def __init__(self, index: BM25Okapi):
        self.index = index
        postings = {}
        for position, frequencies in enumerate(index.doc_freqs):
            for token, count in frequencies.items():
                postings.setdefault(token, []).append((position, count))
        self.postings = {token: (np.array([p for p, count in rows], dtype=np.int32),
                                 np.array([count for p, count in rows], dtype=np.float64))
                         for token, rows in postings.items()}
        self.length_norm = index.k1 * (1-index.b + index.b*np.array(index.doc_len)/index.avgdl)

    def score(self, query):
        scores = np.zeros(self.index.corpus_size)
        matched = np.zeros(self.index.corpus_size, dtype=bool)
        for token in query:
            if token not in self.postings:
                continue
            positions, counts = self.postings[token]
            scores[positions] += self.index.idf[token] * counts * (self.index.k1+1) / (counts+self.length_norm[positions])
            matched[positions] = True
        return scores, np.flatnonzero(matched)

    def search(self, query, k=100):
        scores, positions = self.score(query)
        # То же правило равенства, что в retrieval.bm25: порядок корпуса.
        ordered = positions[np.lexsort((positions, -scores[positions]))][:k]
        return ordered, scores[ordered]
