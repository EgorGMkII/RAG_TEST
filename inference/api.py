"""Public Q&A API. The index service is accessed exclusively over HTTP."""
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from .llm import LocalLLM, RemoteLLM
from .pipeline import answer_question
from .settings import InferenceSettings


class Query(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


def create_app(settings: InferenceSettings | None = None, *, transport=None, llm=None):
    settings = settings or InferenceSettings.load()

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            app.state.client = await stack.enter_async_context(
                httpx.AsyncClient(timeout=settings.timeout, transport=transport)
            )
            if llm is not None:
                app.state.llm = llm
            elif settings.llm_backend == "http":
                generation_client = stack.enter_context(
                    httpx.Client(timeout=settings.timeout, transport=transport)
                )
                app.state.llm = RemoteLLM(settings, generation_client)
            else:
                app.state.llm = LocalLLM(settings)
            yield

    app = FastAPI(title="Question answering", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/ready")
    async def ready():
        try:
            response = await app.state.client.get(settings.search_url.rstrip("/") + "/ready")
            response.raise_for_status()
            if settings.llm_backend == "http":
                models = await app.state.client.get(settings.llm_url.rstrip("/") + "/models")
                models.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Upstream service unavailable") from exc
        return {"index_id": response.json()["index_id"], "model": settings.model}

    @app.post("/query")
    async def query(body: Query):
        try:
            return await answer_question(body.question, settings, app.state.client, app.state.llm)
        except httpx.TimeoutException as exc:
            raise HTTPException(504, "Upstream timeout") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Search or generation service unavailable") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app
