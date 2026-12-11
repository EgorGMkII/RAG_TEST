import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer import modules as models
from transformers import BertConfig, BertModel, BertTokenizerFast, TrainerControl

from rubq_eval import prepare_rubq
from rubq_train import to_training_dataset
from rubq_train.config import TrainConfig
from rubq_train.lora import add_lora
from rubq_train.trainer import (
    TrainingLogCallback, build_trainer, finish_training, load_training_data,
)


def tiny_encoder(path):
    vocab = {token: i for i, token in enumerate(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":", "cat", "dog", "fish"])}
    BertTokenizerFast(vocab=vocab).save_pretrained(path)
    BertModel(BertConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0,
    )).save_pretrained(path)
    return SentenceTransformer(modules=[models.Transformer(str(path), max_seq_length=16),
                                        models.Pooling(16)], device="cpu")


def toy_data():
    return prepare_rubq(
        [{"uid": 42, "text": "cat cat"}, {"uid": 91, "text": "dog dog"},
         {"uid": 7, "text": "fish"}],
        [{"uid": 2, "question_text": "cat", "paragraphs_uids": {"with_answer": [42]}},
         {"uid": 3, "question_text": "dog", "paragraphs_uids": {"with_answer": [91]}}],
    )


def test_epoch_schedule(tmp_path):
    callback = TrainingLogCallback(tmp_path / "history.jsonl", 2)
    actual = []
    for epoch in range(1, 8):
        control = callback.on_epoch_end(
            SimpleNamespace(num_train_epochs=7), SimpleNamespace(epoch=float(epoch)), TrainerControl())
        if control.should_evaluate:
            actual.append(epoch)
        assert control.should_save == control.should_evaluate
    assert actual == [2, 4, 6, 7]


def test_prepared_data_restores_qrels_without_deduplication(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "RuBQ_2.0_paragraphs.json").write_text(json.dumps([
        {"uid": 42, "text": "cat"}, {"uid": 91, "text": "dog"}, {"uid": 7, "text": "fish"}]))
    (raw / "RuBQ_2.0_test.json").write_text(json.dumps([
        {"uid": 2, "question_text": "cat?", "paragraphs_uids": {"with_answer": [42]}},
        {"uid": 3, "question_text": "dog?", "paragraphs_uids": {"with_answer": [91]}}]))
    from rubq_eval import load_rubq
    source = load_rubq(raw, split="test")
    prepared = {
        "metadata": {"source_split": "test", "data_hashes": source.data_hashes},
        "train": {"question_ids": ["2"], "triplets": [
            {"question_id": "2", "positive_id": "42", "negative_id": "7"}]},
        "validation": {"question_ids": ["3"], "triplets": [
            {"question_id": "3", "positive_id": pid, "negative_id": "7"} for pid in ("91", "42")]},
    }
    path = tmp_path / "prepared.json"
    path.write_text(json.dumps(prepared))
    config = TrainConfig(data_dir=str(raw), prepared_path=str(path))
    train, val, retrieval = load_training_data(config)
    assert train.column_names == ["anchor", "positive", "negative"]
    assert len(train) == 1 and len(val) == 2
    assert retrieval.queries == {"3": "dog?"}
    assert retrieval.qrels == {"3": {"42", "91"}}
    assert len(retrieval.corpus) == 3
    assert retrieval.statistics["total_queries"] == 1
    prepared["metadata"]["data_hashes"] = {}
    path.write_text(json.dumps(prepared))
    with pytest.raises(ValueError, match="different data hashes"):
        load_training_data(config)


def test_lora_training_evaluation_and_reload(tmp_path, monkeypatch):
    # Только локальная случайная BERT, без Hub; это не метрики E5.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch.manual_seed(42)
    model = add_lora(tiny_encoder(tmp_path / "base"), rank=2, alpha=4, dropout=0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    assert all("lora_" in name for name, p in model.named_parameters() if p.requires_grad)
    dataset = toy_data()
    triplets = [{"question_id": uid, "positive_id": pid, "negative_id": "7"}
                for uid, pid in [("2", "42"), ("3", "91")]]
    hf = to_training_dataset(dataset, triplets)
    config = TrainConfig(
        device="cpu", bf16=False, epochs=3, train_batch_size=1,
        gradient_accumulation_steps=1, eval_batch_size=2, logging_steps=1,
        learning_rate=0.01, triplet_margin=3.0, lora_rank=2, lora_alpha=4,
        lora_dropout=0, report_to="tensorboard", max_seq_length=16,
    )
    trainer = build_trainer(model, hf, hf, dataset, config, tmp_path / "run")
    assert model[0].auto_model.is_gradient_checkpointing
    baseline = trainer.evaluate()
    assert "eval_recall_at_10" in baseline
    trainer.train()
    report = finish_training(trainer)
    assert [r["epoch"] for r in report["validation_history"]] == [0, 2, 3]
    assert report["best_metric"] == max(r["metrics"]["recall_at_10"] for r in report["validation_history"][1:])
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters() if "lora_" in name)
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters() if "lora_" not in name)
    logs = [json.loads(line) for line in (tmp_path / "run/history.jsonl").read_text().splitlines()]
    assert any("loss" in row for row in logs)
    assert any("eval_loss" in row and "eval_recall_at_10" in row for row in logs)
    assert all("step" in row and "epoch" in row for row in logs)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(tmp_path / "run/tensorboard")).Reload()
    assert {"train/loss", "eval/loss", "eval/recall_at_10"} <= set(events.Tags()["scalars"])
    assert events.Scalars("eval/recall_at_10")[-1].value == pytest.approx(
        report["validation_history"][-1]["metrics"]["recall_at_10"])
    # Checkpoint выбран по retrieval, и загрузка действительно восстановила его веса.
    best = SentenceTransformer(report["best_checkpoint"], device="cpu")
    restored = SentenceTransformer(str(tmp_path / "run/best_model"), device="cpu")
    values = model.encode_query(["cat", "dog"], prompt="query: ")
    np.testing.assert_allclose(values, best.encode_query(["cat", "dog"], prompt="query: "), atol=1e-6)
    np.testing.assert_allclose(values, restored.encode_query(["cat", "dog"], prompt="query: "), atol=1e-6)
    assert restored.active_adapters()
    assert json.loads((tmp_path / "run/report.json").read_text())["config"] == config.to_dict()
    features = trainer.data_collator([hf[0]])
    decoded = model.tokenizer.batch_decode(features["anchor_input_ids"], skip_special_tokens=True)[0]
    assert decoded.count("query") == 1
