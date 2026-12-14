import asyncio
from unittest.mock import AsyncMock

import httpx

from indexing.api import create_app as index_app
from indexing.service import IndexService
from indexing.settings import IndexSettings
from inference.api import create_app as inference_app
from inference.settings import InferenceSettings
from retrieval.types import SearchHit


def test_query_through_grpc(tmp_path):
    class Retriever:
        def search_many(self, questions, top_k):
            hits = [SearchHit("a", "first", 0.9), SearchHit("b", "second", 0.8)]
            return [hits if q == "match" else [] for q in questions]

    async def run():
        service = IndexService(IndexSettings(index_dir=tmp_path, grpc_bind="127.0.0.1:0"))
        index = index_app(service)
        async with index.router.lifespan_context(index):
            settings = InferenceSettings(search_url=f"grpc://127.0.0.1:{index.state.grpc_port}")
            llm = AsyncMock()
            llm.generate.return_value = "answer"
            app = inference_app(settings, llm=llm)
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://inference"
            ) as client:
                assert (await client.get("/ready")).status_code == 503
                assert (await client.post("/query", json={"question": "match"})).status_code == 503

                service.current = lambda: ({"index_id": "v1", "source_sha256": "hash"}, Retriever())
                assert (await client.get("/ready")).json()["index_id"] == "v1"
                result = await client.post("/query", json={"question": "match"})
                assert result.json() == {
                    "answer": "answer", "index_id": "v1",
                    "sources": [{"id": "a", "text": "first"}, {"id": "b", "text": "second"}],
                }
                empty = await client.post("/query", json={"question": "missing"})
                assert empty.json()["sources"] == []
                llm.generate.assert_awaited_once()

    asyncio.run(asyncio.wait_for(run(), timeout=10))
