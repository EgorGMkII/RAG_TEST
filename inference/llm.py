"""Local Hugging Face model and compatible remote chat endpoint."""
from threading import Lock
from typing import Protocol

from openai import AsyncOpenAI
from starlette.concurrency import run_in_threadpool

from .settings import InferenceSettings


class LanguageModel(Protocol):
    """Асинхронная генерация ответа по готовому промпту."""

    async def generate(self, prompt: str) -> str: ...


class LocalLLM:
    """Запускать локальную модель Transformers в рабочем потоке."""

    def __init__(self, settings: InferenceSettings):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = settings.device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model)
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model, dtype="auto").to(device).eval()
        self.limit = settings.max_new_tokens
        self.lock = Lock()

    async def generate(self, prompt: str) -> str:
        return await run_in_threadpool(self._generate, prompt)

    def _generate(self, prompt: str) -> str:
        import torch

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        tokens = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.model.device)
        if (
            tokens.input_ids.shape[1] + self.limit
            > self.model.config.max_position_embeddings
        ):
            raise ValueError(
                "Question and context exceed the model token limit")
        with self.lock, torch.inference_mode():
            output = self.model.generate(
                **tokens, max_new_tokens=self.limit, do_sample=False)
        return self.tokenizer.decode(
            output[0, tokens.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()


class RemoteLLM:
    """Отправлять промпты в OpenAI-совместимый API генерации."""

    def __init__(self, settings: InferenceSettings, client: AsyncOpenAI):
        self.settings = settings
        self.client = client

    async def generate(self, prompt: str) -> str:
        response = await self.client.chat.completions.create(
            model=self.settings.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.settings.max_new_tokens,
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()

# class FakeLLM:
#     async def generate(self, prompt: str) -> str:
#         return "Москва"
