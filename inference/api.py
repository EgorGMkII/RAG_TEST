"""Public Q&A API with HTTP or gRPC search."""
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated

import grpc
import httpx
from fastapi import FastAPI, HTTPException
from openai import APIError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, StringConstraints

from request_logging import log_request

from .llm import LocalLLM, RemoteLLM
from .search_client import GrpcSearchClient, HttpSearchClient
from .pipeline import answer_question
from .settings import InferenceSettings

logger = logging.getLogger("uvicorn.error")


class Query(BaseModel):
    question: Annotated[str, StringConstraints(
        strip_whitespace=True, min_length=1, max_length=4000)]


def create_app(settings: InferenceSettings |
               None = None, *, transport=None, llm=None):
    settings = settings or InferenceSettings.load()

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            if settings.search_url.startswith("grpc://"):
                target = settings.search_url.removeprefix("grpc://")
                channel = await stack.enter_async_context(
                    grpc.aio.insecure_channel(target)
                )
                app.state.client = GrpcSearchClient(channel, settings.timeout)
            else:
                http_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url=settings.search_url,
                        timeout=settings.timeout,
                        transport=transport,
                    )
                )
                app.state.client = HttpSearchClient(http_client)

            if settings.llm_backend == "http":
                app.state.llm_client = await stack.enter_async_context(
                    AsyncOpenAI(
                        base_url=settings.llm_url,
                        api_key=os.getenv("LLM_API_KEY") or "EMPTY",
                        timeout=settings.timeout,
                        max_retries=0,
                        http_client=(
                            httpx.AsyncClient(transport=transport)
                            if transport is not None
                            else None
                        ),
                    )
                )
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
            status = await app.state.client.ready()
            if settings.llm_backend == "http":
                await app.state.llm_client.models.list()
        except (httpx.HTTPError, grpc.aio.AioRpcError, APIError) as exc:
            raise HTTPException(503, "Upstream service unavailable") from exc
        return {"index_id": status["index_id"], "model": settings.model}

    @app.post("/query")
    async def query(body: Query):
        try:
            return await answer_question(
                body.question, settings, app.state.client, app.state.llm
            )
        except (httpx.TimeoutException, APITimeoutError) as exc:
            raise HTTPException(504, "Upstream timeout") from exc
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise HTTPException(504, "Upstream timeout") from exc
            raise HTTPException(503, "Search service unavailable") from exc
        except (httpx.HTTPError, APIError) as exc:
            raise HTTPException(
                503, "Search or generation service unavailable") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app
