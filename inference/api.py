"""Public Q&A API. The index service is accessed exclusively over HTTP."""
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException
from openai import APIError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, StringConstraints

from request_logging import log_request

from .llm import LocalLLM, RemoteLLM
from .pipeline import answer_question
from .settings import InferenceSettings

logger = logging.getLogger("uvicorn.error")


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
            if settings.llm_backend == "http":
                app.state.llm_client = await stack.enter_async_context(AsyncOpenAI(
                    base_url=settings.llm_url,
                    api_key=os.getenv("LLM_API_KEY") or "EMPTY",
                    timeout=settings.timeout,
                    max_retries=0,
                    http_client=httpx.AsyncClient(transport=transport) if transport is not None else None,
                ))
            if llm is not None:
                app.state.llm = llm
            elif settings.llm_backend == "http":
                app.state.llm = RemoteLLM(settings, app.state.llm_client)
            else:
                app.state.llm = LocalLLM(settings)
                logger.info("Loaded local LLM %s", settings.model)
            yield

    app = FastAPI(title="Question answering", lifespan=lifespan)
    app.middleware("http")(log_request)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/ready")
    async def ready():
        try:
            response = await app.state.client.get(settings.search_url.rstrip("/") + "/ready")
            response.raise_for_status()
            if settings.llm_backend == "http":
                await app.state.llm_client.models.list()
        except (httpx.HTTPError, APIError) as exc:
            raise HTTPException(503, "Upstream service unavailable") from exc
        return {"index_id": response.json()["index_id"], "model": settings.model}

    @app.post("/query")
    async def query(body: Query):
        try:
            return await answer_question(body.question, settings, app.state.client, app.state.llm)
        except (httpx.TimeoutException, APITimeoutError) as exc:
            raise HTTPException(504, "Upstream timeout") from exc
        except (httpx.HTTPError, APIError) as exc:
            raise HTTPException(503, "Search or generation service unavailable") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app
