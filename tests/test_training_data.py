import json
import random

import pytest

from rubq_eval import prepare_rubq
from rubq_train import (
    build_triplets, sample_random_negative,
    save_prepared_data, split_questions, to_training_dataset,
)


def fixture_dataset():
    return prepare_rubq(
        [{"uid": 42, "text": " Позитив! "}, {"uid": 91, "text": "Другой позитив"},
         {"uid": 100, "text": " Позитив! "}, {"uid": 7, "text": "Негатив"}],
        [{"uid": 2, "question_text": "Вопрос?", "paragraphs_uids": {"with_answer": [42, 91]}},
         {"uid": 3, "question_text": "Ещё вопрос?", "paragraphs_uids": {"with_answer": [91]}},
         {"uid": 4, "question_text": "Без разметки?", "paragraphs_uids": {"with_answer": []}}],
        split="test",
    )


def test_split_is_reproducible_disjoint_and_excludes_unlabeled():
    dataset = fixture_dataset()
    split = split_questions(dataset, validation_fraction=0.5)
    assert split == split_questions(dataset, validation_fraction=0.5)
    assert len(split["train"]) == len(split["validation"]) == 1
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["train"] + split["validation"]) == {"2", "3"}
    assert {dataset.queries[q] for q in split["train"]}.isdisjoint(
        dataset.queries[q] for q in split["validation"])


def test_all_positives_and_negative_text_duplicates_excluded():
    dataset = fixture_dataset()
    rows = build_triplets(dataset, ["2"])
    assert rows == build_triplets(dataset, ["2"])
    assert {(r["question_id"], r["positive_id"], r["negative_id"]) for r in rows} == {
        ("2", "42", "7"), ("2", "91", "7"),
    }
    calls = []

    def replacement(question_id, dataset, rng):
        calls.append(question_id)
        return "7"

    assert build_triplets(dataset, ["2"], negative_sampler=replacement) == rows
    assert calls == ["2", "2"]


def test_no_eligible_negative():
    dataset = fixture_dataset()
    dataset.corpus.pop("7")
    with pytest.raises(ValueError, match="Question 2.*no eligible"):
        sample_random_negative("2", dataset, random.Random(42))


def test_random_negatives_reproduce_with_multiple_candidates():
    dataset = fixture_dataset()
    dataset.corpus["500"] = "Второй допустимый негатив"
    first = build_triplets(dataset, ["2"] * 10, seed=42)
    assert first == build_triplets(dataset, ["2"] * 10, seed=42)
    assert first != build_triplets(dataset, ["2"] * 10, seed=43)
    assert {row["negative_id"] for row in first} == {"7", "500"}


def test_hf_columns_and_json_roundtrip(tmp_path):
    dataset = fixture_dataset()
    rows = build_triplets(dataset, ["2"])
    hf = to_training_dataset(dataset, rows)
    assert hf.column_names == ["anchor", "positive", "negative"]
    assert hf[0] == {"anchor": "Вопрос?", "positive": " Позитив! ", "negative": "Негатив"}
    assert len(to_training_dataset(dataset, [])) == 0
    prepared = {"metadata": {"seed": 42},
                "train": {"question_ids": ["2"], "triplets": rows}}
    path = tmp_path / "prepared.json"
    save_prepared_data(prepared, path)
    assert json.loads(path.read_text(encoding="utf-8")) == prepared
