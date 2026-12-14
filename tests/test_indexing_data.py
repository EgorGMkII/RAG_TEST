import json
import subprocess
import sys

import pytest

from indexing.data import DataValidationError, load_corpus
from retrieval.files import sha256_file


def test_corpus_loads_without_questions_and_preserves_duplicate_texts(tmp_path):
    path = tmp_path / "paragraphs.json"
    path.write_text(json.dumps([
        {"uid": 8, "text": " Один текст "},
        {"uid": 17, "text": " Один текст "},
        {"uid": 25, "text": "А"},
    ]), encoding="utf-8")
    assert load_corpus(path) == {"8": " Один текст ", "17": " Один текст ", "25": "А"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("rows, report_key", [
    ([{"uid": 8, "text": "\n "}], "empty_text_ids"),
    ([{"uid": 8, "text": "Первый"}, {"uid": "8", "text": "Второй"}], "duplicate_ids"),
])
def test_corpus_rejects_bad_records_before_ids_can_be_overwritten(tmp_path, rows, report_key):
    path = tmp_path / "paragraphs.json"
    original = json.dumps(rows)
    path.write_text(original, encoding="utf-8")
    with pytest.raises(DataValidationError) as error:
        load_corpus(path)
    assert error.value.report["corpus"][report_key]
    assert path.read_text(encoding="utf-8") == original


def test_corpus_checks_manifest_without_requiring_other_source_files(tmp_path):
    path = tmp_path / "paragraphs.json"
    path.write_text('[{"uid": 1, "text": "original"}]', encoding="utf-8")
    manifest = {"files": {path.name: {"sha256": sha256_file(path)}, "dev.json": {"sha256": "unused"}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert load_corpus(path) == {"1": "original"}
    path.write_text('[{"uid": 1, "text": "changed"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_corpus(path)


def test_broken_characters_report_only_affected_documents(tmp_path):
    path = tmp_path / "paragraphs.json"
    rows = [
        {"uid": 1, "text": "Ёж\tи яблоко\r\n🍎"},
        {"uid": 2, "text": "те\ufffdст\ufffd"},
        {"uid": 3, "text": "a\x00b"},
        {"uid": 4, "text": "a\ud800b"},
        {"uid": 5, "text": "a\x81b"},
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(DataValidationError) as error:
        load_corpus(path)
    assert error.value.report["corpus"]["broken_character_ids"] == ["2", "3", "4", "5"]


def test_indexing_import_does_not_load_benchmark_or_model_dependencies():
    subprocess.run([sys.executable, "-c", "\n".join([
        "import sys",
        "from indexing.data import load_corpus",
        "assert not {'rubq_eval', 'rubq_train', 'datasets', 'peft', 'sentence_transformers', 'faiss'} & sys.modules.keys()",
    ])], check=True)
