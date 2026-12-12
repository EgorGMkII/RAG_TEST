import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveInt


class InferenceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search_url: str = "http://127.0.0.1:8001"
    llm_backend: Literal["local", "http"] = "local"
    llm_url: str = "http://localhost:8080/v1"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    device: str | None = None
    top_k: PositiveInt = 4
    context_chars: PositiveInt = 6000
    max_new_tokens: PositiveInt = 128
    timeout: PositiveInt = 60

    @classmethod
    def load(cls):
        path = Path(os.getenv("INFERENCE_CONFIG", "configs/inference.json"))
        config = cls.model_validate_json(path.read_bytes()).model_dump()
        for field, env in (
            ("search_url", "SEARCH_URL"), ("llm_backend", "LLM_BACKEND"),
            ("llm_url", "LLM_URL"), ("model", "LLM_MODEL"),
        ):
            if env in os.environ:
                config[field] = os.environ[env]
        return cls.model_validate(config)
