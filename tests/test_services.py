import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from indexing.api import create_app as index_app
from indexing.service import IndexService
from indexing.settings import IndexSettings
from inference.api import create_app as inference_app
from inference.pipeline import prepare_prompt
from inference.settings import InferenceSettings
from retrieval.preprocessing import Preprocessing


def test_preprocessing_is_configurable():
    text = "  е\u0308\t   мост "
    assert Preprocessing().apply(text) == text
    assert Preprocessing(True, True).apply(text) == "ё мост"


def test_index_lifecycle_bm25(tmp_path, bm25_tokenizer):
    settings = IndexSettings(data_dir=tmp_path, index_dir=tmp_path / "versions", mode="bm25")
    corpus = tmp_path / "docs.json"
    corpus.write_text(json.dumps([{"uid": 1, "text": " мост   река "},
                                  {"uid": 2, "text": "песок"}, {"uid": 3, "text": "кот"}]))
    service = IndexService(settings, encoder_factory=lambda _: 1 / 0)
    with TestClient(index_app(service)) as client:
        assert client.get("/ready").status_code == 503
        assert client.post("/indexes/build", json={"path": "../bad.json"}).status_code == 422
        def build():
            response = client.post("/indexes/build", json={"path": "docs.json"})
            assert response.status_code == 202
            return response.json()["index_id"]
        version = build()
        assert client.get(f"/indexes/{version}").json()["documents"] == 3
        assert client.post(f"/indexes/{version}/activate").is_success
        hits = client.post("/search", json={"question": "мост"}).json()["results"]
        assert hits[0]["text"] == " мост   река "
        batch = client.post("/search/batch", json={"questions": ["мост", "кот"]}).json()["results"]
        assert batch[0] == hits and batch[1][0]["id"] == "3"
        second = build()
        assert second != version and client.get("/ready").json()["index_id"] == version
        assert client.post(f"/indexes/{second}/activate").is_success
        assert client.post(f"/indexes/{version}/activate").is_success
        corpus.write_text('[{"uid":1,"text":""}]')
        failed = build()
        assert client.get(f"/indexes/{failed}").json()["state"] == "failed"
        assert client.post(f"/indexes/{failed}/activate").status_code == 409
        assert client.get("/ready").json()["index_id"] == version
    with TestClient(index_app(IndexService(settings))) as restarted:
        assert restarted.get("/ready").json()["index_id"] == version


def test_prompt_and_sources_obey_same_budget():
    prompt, sources = prepare_prompt("Вопрос?", [{"id": "a", "text": "ежи"},
                                                 {"id": "b", "text": "мосты"}], 15)
    assert sources == [{"id": "a", "text": "ежи"}, {"id": "b", "text": "мо"}]
    assert "[b] мо" in prompt and "мосты" not in prompt and "Вопрос?" in prompt


def test_query_uses_http_and_reports_missing_evidence():
    class LLM:
        async def generate(self, prompt):
            assert "Москва" in prompt
            return "Москва"

    def search(request):
        question = json.loads(request.content)["question"]
        if question == "ошибка":
            return httpx.Response(503)
        hits = [{"id": "7", "text": "Москва", "score": .9}] if question == "город?" else []
        return httpx.Response(200, json={"index_id": "v", "results": hits})

    app = inference_app(InferenceSettings(), transport=httpx.MockTransport(search), llm=LLM())
    with TestClient(app) as client:
        result = client.post("/query", json={"question": "город?"}).json()
        assert result == {"answer": "Москва", "sources": [{"id": "7", "text": "Москва"}], "index_id": "v"}
        assert client.post("/query", json={"question": "?"}).json()["sources"] == []
        assert client.post("/query", json={"question": "ошибка"}).status_code == 503


def test_query_can_generate_while_another_search_waits():
    async def scenario():
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()

        async def search(request):
            question = json.loads(request.content)["question"]
            if question == "slow":
                slow_started.set()
                await release_slow.wait()
            return httpx.Response(200, json={
                "index_id": "v", "results": [{"id": question, "text": question}],
            })

        class LLM:
            async def generate(self, prompt):
                return "fast" if "[fast]" in prompt else "slow"

        app = inference_app(InferenceSettings(), transport=httpx.MockTransport(search), llm=LLM())
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://inference",
        ) as client:
            slow = asyncio.create_task(client.post("/query", json={"question": "slow"}))
            try:
                await asyncio.wait_for(slow_started.wait(), timeout=5)
                fast = await asyncio.wait_for(
                    client.post("/query", json={"question": "fast"}), timeout=5,
                )
                assert fast.json()["answer"] == "fast" and not slow.done()
            finally:
                release_slow.set()
                assert (await asyncio.wait_for(slow, timeout=5)).json()["answer"] == "slow"

    asyncio.run(scenario())


def test_remote_llm_accepts_concurrent_http_requests():
    async def scenario():
        arrived = set()
        both_arrived = asyncio.Event()

        async def upstream(request):
            if request.url.path == "/search":
                question = json.loads(request.content)["question"]
                return httpx.Response(200, json={
                    "index_id": "v", "results": [{"id": question, "text": question}],
                })
            assert request.url.path == "/v1/chat/completions"
            body = json.loads(request.content)
            assert body["model"] == "test-model"
            assert body["max_tokens"] == 16
            [message] = body["messages"]
            question = message["content"].rsplit(" ", 1)[-1]
            assert f"[{question}] {question}" in message["content"]
            arrived.add(question)
            if len(arrived) == 2:
                both_arrived.set()
            await both_arrived.wait()
            return httpx.Response(200, json={"choices": [{"message": {"content": question}}]})

        settings = InferenceSettings(llm_backend="http", llm_url="http://llm/v1",
                                     model="test-model", max_new_tokens=16)
        app = inference_app(settings, transport=httpx.MockTransport(upstream))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://inference",
        ) as client:
            responses = await asyncio.wait_for(asyncio.gather(
                client.post("/query", json={"question": "first"}),
                client.post("/query", json={"question": "second"}),
            ), timeout=5)
        assert [response.json()["answer"] for response in responses] == ["first", "second"]

    asyncio.run(scenario())


@pytest.mark.parametrize(("failure", "status"), [("timeout", 504), ("unavailable", 503)])
def test_remote_llm_maps_sdk_errors_without_retry(failure, status, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-token")
    generation_calls = 0

    def upstream(request):
        nonlocal generation_calls
        if request.url.path == "/search":
            return httpx.Response(200, json={
                "index_id": "v", "results": [{"id": "1", "text": "source"}],
            })
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-token"
        generation_calls += 1
        if failure == "timeout":
            raise httpx.ReadTimeout("Request timed out")
        return httpx.Response(503, json={"error": {"message": "Unavailable"}})

    settings = InferenceSettings(llm_backend="http", llm_url="http://llm/v1")
    with TestClient(inference_app(settings, transport=httpx.MockTransport(upstream))) as client:
        assert client.post("/query", json={"question": "test"}).status_code == status
    assert generation_calls == 1
