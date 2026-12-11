import json
import subprocess
import sys

import numpy as np
import pytest

from retrieval.bm25 import BM25Index
from retrieval.build import build_retriever, load_retriever, save_retriever
from retrieval.config import EncoderConfig
from retrieval.encoder import Encoder
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.types import SearchHit

pytestmark = pytest.mark.usefixtures("bm25_tokenizer")


CORPUS = {"a": "кот спит дома", "b": "собака бежит", "c": "редкий мост", "d": "пустыня песок"}


class LocalEncoder:
    """Проверяем механику поиска, а не качество реальной модели."""
    max_seq_length = 32

    def __init__(self):
        self.document_calls = 0
        self.query_batches = []

    def encode_document(self, texts, **kwargs):
        self.document_calls += 1
        return np.array([[1, 0], [.7, .7], [0, 1], [-1, 0]], dtype=np.float32)

    def encode_query(self, texts, **kwargs):
        self.query_batches.append(list(texts))
        return np.tile([1., 0.], (len(texts), 1))


def encoder():
    return Encoder(LocalEncoder(), EncoderConfig("local", query_kwargs={"prompt": "q: "},
                                                document_kwargs={"prompt": "d: "}))


def test_rrf_formula_deduplication_and_ties():
    hit = lambda uid: SearchHit(uid, uid, 100.)
    results = reciprocal_rank_fusion([[hit("a"), hit("b")], [hit("b"), hit("c")]])
    assert [r.document_id for r in results] == ["b", "a", "c"]
    assert results[0].score == pytest.approx(1/62 + 1/61)
    duplicate = reciprocal_rank_fusion([[hit("a"), hit("a")]])
    assert len(duplicate) == 1 and duplicate[0].score == pytest.approx(1/61)
    assert reciprocal_rank_fusion([]) == []


def test_bm25_tokenization_no_matches_and_common_terms():
    index = BM25Index(CORPUS)
    assert index.search("РЕДКИЙ МОСТ!", 10)[0].document_id == "c"
    # Subword-токены незнакомого слова могут совпадать с частями других слов.
    assert index.search("", 10) == []
    # При нулевом IDF совпадения сохраняются; посторонние документы не добавляются.
    common = BM25Index({"a": "мост", "b": "мост", "c": "мост", "d": "песок"})
    assert {h.document_id for h in common.search("мост", 10)} == {"a", "b", "c"}
    with pytest.raises(ValueError, match="token"):
        BM25Index({"a": "  "})


def test_dense_batch_and_hybrid_use_same_pipeline():
    dense = build_retriever(CORPUS, encoder())
    hits = dense.search_many(["кот", "редкий мост"], top_k=2)
    assert dense.encoder.model.query_batches == [["кот", "редкий мост"]]
    assert [[h.document_id for h in row] for row in hits] == [["a", "b"], ["a", "b"]]
    assert dense.search_many([]) == []
    hybrid = build_retriever(CORPUS, encoder(), hybrid=True, candidate_k=4)
    result = hybrid.search("редкий мост", top_k=1)
    assert result[0].document_id == "c"
    assert result[0].text == CORPUS["c"]
    assert result[0].score == pytest.approx(1/63 + 1/61)


def test_reranker_receives_candidates_before_final_truncation():
    calls = []

    def rerank(question, hits):
        calls.append((question, [h.document_id for h in hits]))
        return [SearchHit(h.document_id, h.text, float(len(hits)-i)) for i, h in enumerate(reversed(hits))]

    search = build_retriever(CORPUS, encoder(), reranker=rerank, candidate_k=3)
    assert search.search("кот", top_k=1)[0].document_id == "c"
    assert calls == [("кот", ["a", "b", "c"])]


def test_saved_search_loads_without_document_encoding(tmp_path):
    original = build_retriever(CORPUS, encoder(), hybrid=True)
    before = original.search("редкий мост", top_k=4)
    path = save_retriever(original, tmp_path / "индексы")
    restored_encoder = encoder()
    restored = load_retriever(path, restored_encoder)
    assert restored.search("редкий мост", top_k=4) == before
    assert restored_encoder.model.document_calls == 0
    assert restored_encoder.model.query_batches == [["редкий мост"]]
    restored_encoder.config.query_kwargs["prompt"] = "wrong: "
    with pytest.raises(ValueError, match="settings differ"):
        load_retriever(path, restored_encoder)
    restored_encoder.config.query_kwargs["prompt"] = "q: "
    (path / "corpus.json").write_text("{}")
    with pytest.raises(ValueError, match="corpus SHA"):
        load_retriever(path, restored_encoder)


def test_index_id_mapping_cannot_be_swapped_inside_bundle(tmp_path):
    path = save_retriever(build_retriever(CORPUS, encoder()), tmp_path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    metadata["paragraph_ids"].reverse()
    (path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="metadata SHA"):
        load_retriever(path, encoder())


def test_load_does_not_silently_drop_reranker(tmp_path):
    def rerank(question, hits):
        return list(reversed(hits))

    original = build_retriever(CORPUS, encoder(), reranker=rerank)
    path = save_retriever(original, tmp_path)
    with pytest.raises(ValueError, match="requires a reranker"):
        load_retriever(path, encoder())
    restored = load_retriever(path, encoder(), reranker=rerank)
    assert restored.search("кот", top_k=2) == original.search("кот", top_k=2)


def test_eval_measures_runtime_hybrid_results():
    from rubq_eval import evaluate_retriever, prepare_rubq
    dataset = prepare_rubq([{"uid": uid, "text": text} for uid, text in CORPUS.items()], [
        {"uid": "q", "question_text": "редкий мост", "paragraphs_uids": {"with_answer": ["c"]}}])
    dense = build_retriever(CORPUS, encoder())
    hybrid = build_retriever(CORPUS, encoder(), hybrid=True)
    assert evaluate_retriever(retriever=dense, dataset=dataset, run_name="dense").metrics["Recall@1"] == 0
    result = evaluate_retriever(retriever=hybrid, dataset=dataset, run_name="hybrid")
    assert result.metrics["Recall@1"] == 1
    assert result.rankings["q"] == [h.document_id for h in hybrid.search("редкий мост", top_k=50)]
    assert result.metadata["search_mode"] == "hybrid"


def test_retrieval_imports_neither_train_nor_eval():
    subprocess.run([sys.executable, "-c", """
import sys
from retrieval.build import build_retriever, load_retriever
assert not any(n.startswith(('rubq_train', 'rubq_eval', 'datasets', 'peft')) for n in sys.modules)
"""], check=True)
