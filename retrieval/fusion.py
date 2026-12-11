"""RRF объединяет позиции документов, а не несовместимые cosine и BM25 score."""

from .types import SearchHit


def reciprocal_rank_fusion(rankings: list[list[SearchHit]], *, constant: int = 60) -> list[SearchHit]:
    scores: dict[str, float] = {}
    texts: dict[str, str] = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, start=1):
            if hit.document_id in seen:
                continue
            seen.add(hit.document_id)
            texts[hit.document_id] = hit.text
            scores[hit.document_id] = scores.get(hit.document_id, 0.0) + 1.0 / (constant + rank)
    # При равенстве сохраняется порядок первого появления: dense, затем BM25.
    ids = sorted(scores, key=lambda uid: -scores[uid])
    return [SearchHit(uid, texts[uid], scores[uid]) for uid in ids]
