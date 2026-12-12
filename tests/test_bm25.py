from unittest.mock import patch

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from indexing.bm25 import build_bm25, save_bm25
from retrieval.bm25 import BM25Index

pytestmark = pytest.mark.usefixtures("bm25_tokenizer")


CORPUS = {"a": "мост мост река", "b": "мост река", "c": "мост", "d": "песок"}


def test_precomputed_weights_equal_direct_bm25():
    actual = build_bm25(CORPUS)
    tokens = actual.tokenize(list(CORPUS.values()))
    direct = BM25Okapi(tokens, k1=1.5, b=.75, epsilon=.25)
    for question in ["МОСТ река", "мост мост", "песок", "несуществующий", ""]:
        query = actual.tokenize([question])[0]
        scores = direct.get_scores(query)
        positions = [i for i, freq in enumerate(direct.doc_freqs) if any(t in freq for t in query)]
        positions.sort(key=lambda i: (-scores[i], i))
        hits = actual.search(question, 100)
        assert [h.document_id for h in hits] == [list(CORPUS)[i] for i in positions]
        np.testing.assert_allclose([h.score for h in hits], scores[positions], rtol=1e-12, atol=1e-12)


def test_bm25_load_does_not_tokenize_corpus(tmp_path):
    original = build_bm25(CORPUS)
    path = tmp_path / "бм25"
    save_bm25(original, path)
    with patch.object(BM25Index, "tokenize", side_effect=AssertionError("Must load ready postings")):
        restored = BM25Index.load(path, CORPUS)
    assert restored.search("река мост", 10) == original.search("река мост", 10)
    with pytest.raises(ValueError, match="different corpus"):
        BM25Index.load(path, {**CORPUS, "a": "другой текст"})
    with (path / "postings.npz").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="postings SHA"):
        BM25Index.load(path, CORPUS)
