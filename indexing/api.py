"""Index administration and single/batch retrieval HTTP API."""
import asyncio
from contextlib import asynccontextmanager, suppress
from typing import Annotated
from uuid import UUID

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from request_logging import log_request

from .service import IndexService
from .settings import IndexSettings

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MAX_BATCH_QUESTIONS = 16


class Build(BaseModel):
    path: str


class Search(BaseModel, extra="forbid"):
    question: Question


class Batch(BaseModel, extra="forbid"):
    questions: list[Question] = Field(min_length=1, max_length=512)


def create_app(service: IndexService | None = None):
    service = service or IndexService(IndexSettings.load())

    @asynccontextmanager
    async def lifespan(app):
        service.start()
        app.state.queue = asyncio.Queue(maxsize=256)
        worker = asyncio.create_task(search_worker(app.state.queue))
        try:
            yield
        finally:
            await app.state.queue.join()
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    app = FastAPI(title="Index service", lifespan=lifespan)
    app.middleware("http")(log_request)

    @app.get("/health")
    def health():
        return {"ok": True}

    def active():
        try:
            current = service.current()
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(503, "Cannot load active index") from exc
        if current is None:
            raise HTTPException(503, "No active index")
        return current

    @app.get("/ready")
    def ready():
        status, _ = active()
        return {**status, "mode": service.settings.mode}

    @app.post("/indexes/build", status_code=202)
    def build(body: Build, tasks: BackgroundTasks):
        if service.settings.read_only:
            raise HTTPException(403, "Read-only replica")
        root = service.settings.data_dir.resolve()
        path = (root / body.path).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".json":
            raise HTTPException(422, "Expected a JSON file inside data_dir")
        if not path.is_file():
            raise HTTPException(404, "Corpus not found")
        try:
            version = service.reserve()
        except BlockingIOError as exc:
            raise HTTPException(409, str(exc)) from exc
        tasks.add_task(service.build, version, path)
        return {"index_id": version.name}

    @app.get("/indexes/{index_id}")
    def status(index_id: UUID):
        try:
            return service.status(index_id.hex)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Unknown version") from exc

    @app.post("/indexes/{index_id}/activate")
    def activate(index_id: UUID):
        if service.settings.read_only:
            raise HTTPException(403, "Read-only replica")
        status(index_id)
        try:
            service.activate(index_id.hex)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"index_id": index_id.hex}

    def find(questions):
        status, retriever = active()
        rows = retriever.search_many(questions, service.settings.top_k)
        return {"index_id": status["index_id"], "source_sha256": status["source_sha256"],
                "top_k": service.settings.top_k,
                "results": [[{"id": h.document_id, "text": h.text, "score": h.score} for h in hits]
                            for hits in rows]}

    async def batches(queue: asyncio.Queue):
        """Объединять запросы до 16 вопросов, сохраняя явные пакеты целиком."""
        questions, requests = [], []
        while True:
            body, reply = await queue.get()
            if reply.cancelled():
                queue.task_done()
            else:
                if questions and len(questions) + len(body.questions) > MAX_BATCH_QUESTIONS:
                    yield questions, requests
                    questions, requests = [], []
                start = len(questions)
                questions.extend(body.questions)
                requests.append((reply, slice(start, len(questions))))
            if questions and (queue.empty() or len(questions) >= MAX_BATCH_QUESTIONS):
                yield questions, requests
                questions, requests = [], []

    async def search_worker(queue: asyncio.Queue):
        async for questions, requests in batches(queue):
            try:
                result = await asyncio.to_thread(find, questions)
                for reply, section in requests:
                    if not reply.cancelled():
                        reply.set_result({**result, "results": result["results"][section]})
            except Exception as exc:
                for reply, _ in requests:
                    if not reply.done():
                        reply.set_exception(exc)
            finally:
                for _ in requests:
                    queue.task_done()

    @app.post("/search/batch")
    async def batch(body: Batch):
        future = asyncio.get_running_loop().create_future()
        try:
            # body - что обработать, future - куда положить потом
            app.state.queue.put_nowait((body, future))
        except asyncio.QueueFull as exc:
            raise HTTPException(503, "Search queue full") from exc
        return await future

    @app.post("/search")
    async def search(body: Search):
        result = await batch(Batch(questions=[body.question]))
        result["results"] = result["results"][0]
        return result

    return app
