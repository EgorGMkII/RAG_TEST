import numpy as np
from rank_bm25 import BM25Okapi

from scoring import PostingScorer


def test_postings_match_library_including_repeated_common_and_missing_tokens():
    index = BM25Okapi([['common','a','a'],['common','b'],['common'],['c']])
    scorer = PostingScorer(index)
    for query in [['common'],['a','a','common'],['missing'],[]]:
        scores, positions = scorer.score(query)
        np.testing.assert_allclose(scores,index.get_scores(query),rtol=1e-12,atol=1e-12)
        expected = [i for i,freq in enumerate(index.doc_freqs) if any(t in freq for t in query)]
        expected = sorted(expected,key=lambda i:(-scores[i],i))
        actual, _ = scorer.search(query)
        assert actual.tolist()==expected
