"""Один конфиг запуска: JSON на входе, dataclass в коде."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    model_name: str = "intfloat/multilingual-e5-base"
    run_name: str = "e5-base-lora-r8-triplet-seed42-tb-01"
    data_dir: str = "data/raw/rubq"
    prepared_path: str = "data/processed/rubq/triplets_seed42.json"
    output_dir: str = "artifacts/training/e5-base-lora-r8-triplet-seed42-tb-01"
    device: str = "cuda"
    max_seq_length: int = 512
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    triplet_margin: float = 0.2
    epochs: int = 6
    train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    eval_batch_size: int = 8
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    bf16: bool = True
    gradient_checkpointing: bool = True
    eval_every_epochs: int = 2
    logging_steps: int = 10
    seed: int = 42
    report_to: str = "tensorboard"

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)
