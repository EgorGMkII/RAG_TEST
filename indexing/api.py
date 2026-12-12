"""Index administration and single/batch retrieval HTTP API."""
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from .service import IndexService
from .settings import IndexSettings

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TopK = Annotated[int, Field(gt=0, le=1000)]


class Build(BaseModel):
    path: str


class Search(BaseModel):
    question: Question
    top_k: TopK = 10


class Batch(BaseModel):
    questions: list[Question] = Field(min_length=1, max_length=512)
    top_k: TopK = 10


def create_app(service: IndexService | None = None):
    service = service or IndexService(IndexSettings.load())

    @asynccontextmanager
    async def lifespan(app):
        service.start()
        yield

    app = FastAPI(title="Index service", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"ok": True}

    def active():
        current = service.active
        if current is None:
            raise HTTPException(503, "No active index")
        return current

    @app.get("/ready")
    def ready():
        status, _ = active()
        return {**status, "mode": service.settings.mode}

    @app.post("/indexes/build", status_code=202)
    def build(body: Build, tasks: BackgroundTasks):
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
        status(index_id)
        try:
            service.activate(index_id.hex)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"index_id": index_id.hex}

    def find(questions, top_k):
        status, retriever = active()
        with service.search_lock:
            rows = retriever.search_many(questions, top_k)
        return {"index_id": status["index_id"], "source_sha256": status["source_sha256"],
                "results": [[{"id": h.document_id, "text": h.text, "score": h.score} for h in hits]
                            for hits in rows]}

    @app.post("/search/batch")
    def batch(body: Batch):
        return find(body.questions, body.top_k)

    @app.post("/search")
    def search(body: Search):
        result = find([body.question], body.top_k)
        result["results"] = result["results"][0]
        return result

    return app
