"""LoRA для encoder: интерфейс SentenceTransformer остаётся прежним."""

from peft import LoraConfig, TaskType
from sentence_transformers import SentenceTransformer


def add_lora(
    model: SentenceTransformer, rank: int = 8, alpha: int = 16, dropout: float = 0.05,
) -> SentenceTransformer:
    model.add_adapter(LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["query", "value"],
        bias="none",
    ))
    return model
