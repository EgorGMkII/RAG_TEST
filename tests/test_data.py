import copy
import json

import pytest

from rubq_eval import DataValidationError, load_rubq, prepare_rubq


@pytest.fixture
def records():
    return (
        [{"uid": 91, "text": " Текст! "}, {"uid": 7, "text": " Текст! "}],
        [{"uid": 40, "question_text": "Вопрос?", "tags": ["no_answer"],
          "paragraphs_uids": {"with_answer": [7], "value": [999], "all_related": [999]}},
         {"uid": 12, "question_text": "Без разметки?", "paragraphs_uids": {"with_answer": []}}],
    )


def test_original_ids_texts_annotations_and_no_answer_tag(records):
    original = copy.deepcopy(records)
    dataset = prepare_rubq(*records)
    assert dataset.corpus == {"91": " Текст! ", "7": " Текст! "}
    assert dataset.queries == {"40": "Вопрос?", "12": "Без разметки?"}
    assert dataset.qrels == {"40": {"7"}, "12": set()}
    assert dataset.statistics["labeled_queries"] == 1
    assert dataset.statistics["corpus"]["identical_text_groups"] == [["91", "7"]]
    assert records == original


def test_missing_relevant_id_raises(records):
    records[1][0]["paragraphs_uids"]["with_answer"].append(800)
    with pytest.raises(DataValidationError, match="Question 40.*800"):
        prepare_rubq(*records)


@pytest.mark.parametrize("kind", ["empty_document", "empty_query", "duplicate_document", "duplicate_query"])
def test_invalid_texts_and_ids_stop_with_report(records, kind):
    if kind == "empty_document":
        records[0][0]["text"] = "  "
    elif kind == "empty_query":
        records[1][0]["question_text"] = "\n"
    elif kind == "duplicate_document":
        records[0][1]["uid"] = "91"
    else:
        records[1][1]["uid"] = 40
    with pytest.raises(DataValidationError) as error:
        prepare_rubq(*records)
    assert "corpus" in error.value.report
    assert "queries" in error.value.report


def test_load_is_local_and_hashes_source_bytes(records, tmp_path, monkeypatch):
    import rubq_eval.download as download

    def no_network(*args, **kwargs):
        pytest.fail("Loading must not access the network")

    monkeypatch.setattr(download, "urlopen", no_network)
    for name, rows in zip(("paragraphs", "dev"), records):
        (tmp_path / f"RuBQ_2.0_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    dataset = load_rubq(tmp_path)
    assert all(len(value) == 64 for value in dataset.data_hashes.values())
    assert dataset.split == "dev"
