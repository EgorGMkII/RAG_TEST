"""Готовый Trainer + наш retrieval-eval; собственного цикла оптимизации нет."""

import json
import math
from importlib.metadata import version
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.evaluation import SentenceEvaluator
from sentence_transformers.sentence_transformer.losses.triplet import TripletDistanceMetric
from transformers import TrainerCallback
from transformers.integrations import TensorBoardCallback

from rubq_eval import RuBQDataset, evaluate_biencoder, load_rubq, save_results_json
from rubq_eval.download import atomic_write
from .config import TrainConfig
from .data import to_training_dataset


def load_training_data(
    config: TrainConfig, root: str | Path = ".",
) -> tuple[Dataset, Dataset, RuBQDataset]:
    """Прочитать фиксированные тройки. Не выбирать негативы и не исправлять дубли заново."""
    root = Path(root)
    prepared = json.loads((root / config.prepared_path).read_text(encoding="utf-8"))
    source = load_rubq(root / config.data_dir, split=prepared["metadata"]["source_split"])
    if source.data_hashes != prepared["metadata"]["data_hashes"]:
        raise ValueError("Prepared triplets and raw RuBQ files have different data hashes")

    train_ids = prepared["train"]["question_ids"]
    validation_ids = prepared["validation"]["question_ids"]
    if set(train_ids) & set(validation_ids):
        raise ValueError("Train and validation question IDs overlap")

    train = to_training_dataset(source, prepared["train"]["triplets"])
    validation = to_training_dataset(source, prepared["validation"]["triplets"])
    # Все позитивы уже записаны в тройках, включая два вручную исправленных вопроса.
    qrels = {uid: set() for uid in validation_ids}
    for row in prepared["validation"]["triplets"]:
        qrels[row["question_id"]].add(row["positive_id"])
    retrieval = RuBQDataset(
        corpus=source.corpus,
        queries={uid: source.queries[uid] for uid in validation_ids},
        qrels=qrels,
        split=source.split,
        statistics={
            "documents": len(source.corpus),
            "total_queries": len(validation_ids),
            "labeled_queries": len(validation_ids),
            "excluded_queries": 0,
        },
        data_hashes=source.data_hashes,
    )
    return train, validation, retrieval


class RetrievalEvaluator(SentenceEvaluator):
    """Держит тексты validation в RAM; индекс каждого checkpoint создаётся заново."""

    def __init__(self, dataset: RuBQDataset, config: TrainConfig, output_dir: Path):
        self.dataset = dataset
        self.config = config
        self.output_dir = output_dir
        self.primary_metric = "recall_at_10"
        self.greater_is_better = True
        self.reports: list[dict] = []

    def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
        epoch = max(epoch or 0, 0)
        steps = max(steps, 0)
        result = evaluate_biencoder(
            model=model,
            dataset=self.dataset,
            run_name=self.config.run_name,
            batch_size=self.config.eval_batch_size,
            show_progress_bar=True,
            query_encode_kwargs={"prompt": "query: "},
            document_encode_kwargs={"prompt": "passage: "},
        )
        result.metadata.update(evaluation_role="validation", epoch=epoch, global_step=steps)
        path = self.output_dir / "validation" / f"epoch-{epoch:g}_step-{steps}.json"
        save_results_json(result, path)
        metrics = {name.lower().replace("@", "_at_"): value for name, value in result.metrics.items()}
        metrics.update({f"retrieval_{name}_seconds": value
                        for name, value in result.metadata["timings_seconds"].items()})
        # Trainer добавляет eval_ к ключам возвращённого словаря на месте.
        self.reports.append({"epoch": epoch, "step": steps, "path": str(path), "metrics": dict(metrics)})
        # В reports остаются только числа и путь. result с FAISS-индексом освобождается.
        return metrics


class TrainingLogCallback(TrainerCallback):
    """Общая периодичность eval/save и локальная копия логов Trainer для графиков."""

    def __init__(self, path: Path, eval_every_epochs: int):
        self.path = path
        self.eval_every_epochs = eval_every_epochs

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = round(state.epoch)
        scheduled = epoch % self.eval_every_epochs == 0 or epoch >= math.ceil(args.num_train_epochs)
        control.should_evaluate = scheduled
        control.should_save = scheduled
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        row = {**(logs or {}), "step": state.global_step, "epoch": state.epoch or 0}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_trainer(
    model: SentenceTransformer,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    retrieval_dataset: RuBQDataset,
    config: TrainConfig,
    output_dir: str | Path,
) -> SentenceTransformerTrainer:
    """Подготовить новый запуск. model уже создана и содержит активную LoRA."""
    output_dir = Path(output_dir).resolve()
    # Случайный повторный запуск не должен смешать историю и checkpoints.
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "config": config.to_dict(), "output_dir": str(output_dir),
        "data_hashes": retrieval_dataset.data_hashes,
        "validation_question_ids": list(retrieval_dataset.queries),
        "train_triplets": len(train_dataset), "validation_triplets": len(validation_dataset),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "model_max_seq_length": model.max_seq_length,
        "model_device": str(model.device),
        "loss": "TripletLoss", "distance": "cosine", "lora_target_modules": ["query", "value"],
        "versions": {name: version(name) for name in (
            "torch", "sentence-transformers", "transformers", "peft", "datasets", "accelerate", "tensorboard",
        )},
    }
    atomic_write(output_dir / "config.json", json.dumps(config.to_dict(), indent=2).encode())
    # Целое число warmup_steps поддерживается установленными версиями Trainer.
    batches_per_epoch = math.ceil(len(train_dataset) / config.train_batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.gradient_accumulation_steps)
    # Включаем через API ST: Transformers 5.19 передаёт своей обёртке дополнительные
    # аргументы, которых метод SentenceTransformer пока не принимает.
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    metadata["gradient_checkpointing_enabled"] = model[0].auto_model.is_gradient_checkpointing
    atomic_write(output_dir / "run.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir), run_name=config.run_name,
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate, optim="adamw_torch", lr_scheduler_type="linear",
        warmup_steps=math.ceil(steps_per_epoch * config.epochs * config.warmup_ratio),
        weight_decay=config.weight_decay,
        bf16=config.bf16, fp16=False, use_cpu=config.device == "cpu",
        gradient_checkpointing=False,
        seed=config.seed, data_seed=config.seed, dataloader_num_workers=0,
        logging_strategy="steps", logging_steps=config.logging_steps, logging_first_step=True,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_recall_at_10", greater_is_better=True,
        report_to=config.report_to,
        prompts={"anchor": "query: ", "positive": "passage: ", "negative": "passage: "},
    )
    loss = losses.TripletLoss(
        model, distance_metric=TripletDistanceMetric.COSINE, triplet_margin=config.triplet_margin,
    )
    atomic_write(output_dir / "training_args.json", args.to_json_string().encode("utf-8"))
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_dataset, eval_dataset=validation_dataset,
        loss=loss, evaluator=RetrievalEvaluator(retrieval_dataset, config, output_dir),
        callbacks=[TrainingLogCallback(output_dir / "history.jsonl", config.eval_every_epochs)],
    )
    # В Transformers 5.19 каталог логов задаётся в callback, не в TrainingArguments.
    for callback in trainer.callback_handler.callbacks:
        if isinstance(callback, TensorBoardCallback):
            callback.logging_dir = str(output_dir / "tensorboard")
    return trainer


def finish_training(trainer: SentenceTransformerTrainer) -> dict:
    """Сохранить выбранную Trainer модель и отчёт с фактическим конфигом и метриками."""
    output_dir = Path(trainer.args.output_dir)
    trainer.save_model(str(output_dir / "best_model"))
    reports = trainer.evaluator.reports
    best_step = int(Path(trainer.state.best_model_checkpoint).name.split("-")[-1])
    best = next(row for row in reports if row["step"] == best_step)
    report = {
        "config": json.loads((output_dir / "config.json").read_text()),
        "run": json.loads((output_dir / "run.json").read_text(encoding="utf-8")),
        "baseline": reports[0], "best_validation": best,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric, "validation_history": reports,
        "train_summary": trainer.state.log_history[-1],
    }
    atomic_write(output_dir / "report.json", json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
    return report
