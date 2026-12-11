import csv
import json

import numpy as np
import pytest

from rubq_eval import evaluate_biencoder, prepare_rubq, save_results_csv, save_results_json
from rubq_eval.embeddings import encode_texts, normalize_embeddings
from rubq_eval.index import build_index, load_index, save_index, search_index


class TinyEncoder:
    """Deterministic fixture; scores are NOT real bi-encoder quality measurements."""
    max_seq_length = 17

    def __init__(self):
        self.calls = []

    def encode_document(self, texts, **kwargs):
        self.calls.append(("document", texts, kwargs))
        return np.array([[0, 3], [4, 0], [1, 1]], dtype=np.float64)

    def encode_query(self, texts, **kwargs):
        self.calls.append(("query", texts, kwargs))
        return np.array([[2, 0]], dtype=np.float64)


def tiny_dataset():
    return prepare_rubq(
        [{"uid": 900, "text": "First"}, {"uid": 42, "text": "Target"}, {"uid": 71, "text": "Distractor"}],
        [{"uid": 88, "question_text": "Question", "paragraphs_uids": {"with_answer": [42]}},
         {"uid": 2, "question_text": "Unlabeled", "paragraphs_uids": {"with_answer": []}}],
    )


def test_full_smoke_with_routed_encoder_and_original_ids(tmp_path, capsys):
    model = TinyEncoder()
    result = evaluate_biencoder(model=model, dataset=tiny_dataset(), run_name="fixture/model",
                                k_values=(1, 5), query_encode_kwargs={"prompt": "query: "},
                                document_encode_kwargs={"prompt_name": "passage"}, batch_size=2,
                                show_progress_bar=True)
    assert all(call[2]["show_progress_bar"] for call in model.calls)
    progress = capsys.readouterr().out
    assert "3 абзацев" in progress and "1 вопросов" in progress
    assert "FAISS" in progress and "поиск кандидатов" in progress
    assert result.rankings == {"88": ["42", "71", "900"]}
    assert result.scores["88"][0] == pytest.approx(1)
    assert result.metrics["Recall@1"] == 1
    assert result.statistics["documents"] == result.index.index.ntotal == 3
    assert result.statistics["evaluated_queries"] == 1
    assert result.statistics["excluded_queries"] == 1
    assert model.calls[0][1] == ["First", "Target", "Distractor"]
    assert model.calls[1][1] == ["Question"]  # raw strings, no manual prefix
    assert model.calls[0][2]["prompt_name"] == "passage"
    assert model.calls[1][2]["prompt"] == "query: "
    assert result.metadata["max_seq_length"] == 17
    assert result.metadata["embedding_dimension"] == 2
    assert result.metadata["query_encoding"]["method"] == "encode_query"
    assert set(result.metadata["timings_seconds"]) == {"document_encoding", "query_encoding", "index_build", "search"}
    save_results_json(result, tmp_path / "report.json")
    payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert payload["rankings"] == result.rankings
    save_results_csv(result, tmp_path / "csv")
    with (tmp_path / "csv" / "rankings.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream))[0]["paragraph_id"] == "42"
    path = save_index(result.index, tmp_path / "индексы")
    assert save_index(result.index, tmp_path / "индексы") != path
    restored = load_index(path, expected_model_key="fixture/model")
    ranking, scores = search_index(restored, np.array([[1, 0]], dtype=np.float32), ["q"], k=10)
    assert ranking["q"] == ["42", "71", "900"]
    assert scores["q"][0] == pytest.approx(1)
    with pytest.raises(ValueError, match="different model"):
        load_index(path, expected_model_key="other-model")
    (path / "index.faiss").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_index(path, expected_model_key="fixture/model")


@pytest.mark.parametrize("vectors", [np.zeros((2, 3)), np.array([[np.nan]]), np.array([[np.inf]]), np.ones(3)])
def test_invalid_vectors(vectors):
    with pytest.raises(ValueError):
        normalize_embeddings(vectors)


def test_encode_document_and_normalization():
    class DocumentEncoder:
        def encode_document(self, texts, **kwargs):
            assert texts == ["Raw"]
            return [[3, 4]]

    vectors, settings = encode_texts(DocumentEncoder(), ["Raw"], role="document", encode_kwargs={"prompt": ""})
    assert vectors.dtype == np.float32 and vectors.flags.c_contiguous
    np.testing.assert_allclose(vectors, [[0.6, 0.8]])
    assert settings["method"] == "encode_document"


def test_fixed_baseline_parameters():
    model = TinyEncoder()
    _, settings = encode_texts(
        model, ["Question"], role="query", batch_size=32,
        encode_kwargs={
            "prompt": "query: ", "batch_size": 4, "precision": "int8",
            "convert_to_numpy": False, "convert_to_tensor": True,
            "normalize_embeddings": False, "output_value": "token_embeddings",
        },
    )
    kwargs = model.calls[0][2]
    assert kwargs == {
        "prompt": "query: ", "batch_size": 4, "precision": "float32",
        "convert_to_numpy": True, "convert_to_tensor": False,
        "normalize_embeddings": True, "output_value": "sentence_embedding",
    }
    assert settings["kwargs"] == kwargs


def test_incompatible_encoder_dimensions():
    dataset = tiny_dataset()

    class BadEncoder(TinyEncoder):
        def encode_query(self, texts, **kwargs):
            return [[1, 0, 0]]

    with pytest.raises(ValueError, match="dimensions differ"):
        evaluate_biencoder(model=BadEncoder(), dataset=dataset, run_name="bad")


def test_encoder_output_row_count():
    class BadEncoder(TinyEncoder):
        def encode_query(self, texts, **kwargs):
            return [[1, 0], [0, 1]]

    with pytest.raises(ValueError, match="2 vectors for 1 texts"):
        evaluate_biencoder(model=BadEncoder(), dataset=tiny_dataset(), run_name="bad")


def test_index_document_count_matches_id_mapping():
    with pytest.raises(ValueError, match="One paragraph_id"):
        build_index(np.eye(2, dtype=np.float32), ["7"], model_key="bad")


@pytest.mark.parametrize("ids", [["900", "42"], ["900", "900", "71"]])
def test_loading_inconsistent_id_mapping(tmp_path, ids):
    index = build_index(np.eye(3, dtype=np.float32), ["900", "42", "71"], model_key="fixture")
    path = save_index(index, tmp_path)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["paragraph_ids"] = ids
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="mapping|unique"):
        load_index(path, expected_model_key="fixture")


def test_installed_sentence_transformer_prompt_api_without_weights():
    from sentence_transformers import SentenceTransformer, models

    # A local BoW module exercises the real ST API, including prompt application.
    # Cumulative counts distinguish one prefix from an accidentally doubled prefix.
    model = SentenceTransformer(
        modules=[models.BoW(["question", "passage", "alpha"])],
        prompts={"query": "question ", "document": "passage "}, device="cpu",
    )
    query, _ = encode_texts(model, ["alpha"], role="query")
    document, _ = encode_texts(model, ["alpha"], role="document", encode_kwargs={"prompt_name": "document"})
    explicit, _ = encode_texts(model, ["alpha"], role="query", encode_kwargs={"prompt": "question "})
    without_prompt, _ = encode_texts(model, ["alpha"], role="query", encode_kwargs={"prompt": ""})
    np.testing.assert_allclose(query, [[2 ** -0.5, 0, 2 ** -0.5]], atol=1e-6)
    np.testing.assert_allclose(document, [[0, 2 ** -0.5, 2 ** -0.5]], atol=1e-6)
    np.testing.assert_allclose(query, explicit)
    np.testing.assert_allclose(without_prompt, [[0, 0, 1]])
