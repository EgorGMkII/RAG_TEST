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
from retrieval.types import SearchHit


def test_request_logs_status_latency_and_omits_input(tmp_path, caplog):
    caplog.set_level("INFO", logger="uvicorn.error")
    service = IndexService(IndexSettings(index_dir=tmp_path))
    with TestClient(index_app(service)) as client:
        assert client.post("/search?token=private", json={"question": "secret"}).status_code == 503
    with TestClient(inference_app(InferenceSettings(), llm=object())) as client:
        assert client.get("/health").status_code == 200

    logs = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "uvicorn.error"]
    (error_level, error), (ok_level, ok) = logs
    assert error_level == "ERROR" and error.startswith("POST /search status=503 duration=")
    assert ok_level == "INFO" and ok.startswith("GET /health status=200 duration=")
    assert float(ok.split("duration=")[1].removesuffix("ms")) >= 0
    assert "private" not in error and "secret" not in error


def test_preprocessing_is_configurable():
    text = "  е\u0308\t   мост "
    assert Preprocessing().apply(text) == text
    assert Preprocessing(True, True).apply(text) == "ё мост"


def test_index_lifecycle_bm25(tmp_path, bm25_tokenizer):
    settings = IndexSettings(data_dir=tmp_path, index_dir=tmp_path / "versions", mode="bm25", min_chars=3)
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


def test_incremental_build_filters_and_reuses_by_id(tmp_path):
    import torch
    from retrieval.config import EncoderConfig
    from retrieval.encoder import Encoder

    calls = []

    class Model:
        def state_dict(self):
            return {"weight": torch.tensor(weight)}

        def encode_document(self, texts, **kwargs):
            calls.append(texts)
            return [[len(text), weight] for text in texts]

    weight = 1
    settings = IndexSettings(index_dir=tmp_path / "versions", min_chars=3)
    service = IndexService(settings, encoder_factory=lambda _: Encoder(Model(), EncoderConfig("test")))
    source = tmp_path / "docs.json"

    def build(documents):
        source.write_text(json.dumps([{"uid": k, "text": v} for k, v in documents.items()]))
        version = service.reserve()
        service.build(version, source)
        assert service.status(version.name)["state"] == "ready"
        return version

    first = build({"a": "aaa", "b": "bbbb", "c": "ccccc", "d": "aaa",
                   "short": "a", "empty": " ", "broken": "a\ufffdb"})
    assert calls == [["aaa", "bbbb", "ccccc", "aaa"]]
    report = json.loads((first / "quality.json").read_bytes())
    assert report["broken_character_ids"] == ["broken"]
    assert report["short_ids"] == ["short", "empty"]
    service.activate(first.name)
    updated = {"c": "ccccc", "b": "changed", "e": "added!", "a": "aaa"}
    second = build(updated)
    assert calls[1:] == [["changed", "added!"]]
    assert service.current()[0]["index_id"] == first.name
    service.activate(second.name)
    retriever = service.current()[1]
    assert retriever.corpus == updated
    assert retriever.index.paragraph_ids == list(updated)
    vectors = retriever.index.get_vectors(list(updated))
    assert vectors[:, 0] / vectors[:, 1] == pytest.approx([5, 7, 6, 3])
    build({"a": "aaa", "c": "ccccc"})
    assert len(calls) == 2
    weight = 2
    build(updated)
    assert calls[2:] == [list(updated.values())]


def test_writer_marks_interrupted_build_failed_on_restart(tmp_path):
    settings = IndexSettings(index_dir=tmp_path)
    index_id = IndexService(settings).reserve().name

    restarted = IndexService(settings)
    restarted.start()

    assert restarted.status(index_id) == {
        "index_id": index_id, "state": "failed", "error": "Build interrupted",
    }


def test_replica_tracks_publication_and_rollback(tmp_path, bm25_tokenizer):
    settings = IndexSettings(data_dir=tmp_path, index_dir=tmp_path / "versions", mode="bm25", min_chars=3)
    writer = IndexService(settings)
    writer.start()
    replica = IndexService(settings.model_copy(update={"read_only": True}))
    source = tmp_path / "docs.json"
    first = writer.reserve()
    with TestClient(index_app(replica)) as client:
        assert writer.status(first.name)["state"] == "building"
        assert client.get("/ready").status_code == 503
        assert client.post("/indexes/build", json={"path": source.name}).status_code == 403
        assert client.post(f"/indexes/{first.name}/activate").status_code == 403

        source.write_text(json.dumps([{"uid": 1, "text": "мост"}]))
        writer.build(first, source)
        writer.activate(first.name)
        assert client.get("/ready").json()["index_id"] == first.name
        cached = replica.active
        assert client.post("/search", json={"question": "мост"}).json()["results"][0]["id"] == "1"
        assert replica.active is cached

        second = writer.reserve()
        source.write_text(json.dumps([{"uid": 2, "text": "мост"}]))
        writer.build(second, source)
        writer.activate(second.name)
        result = client.post("/search/batch", json={"questions": ["мост"]}).json()
        assert result["index_id"] == second.name
        assert result["results"][0][0]["id"] == "2"
        writer.activate(first.name)
        assert client.post("/search", json={"question": "мост"}).json()["index_id"] == first.name


def test_search_worker_batches_and_routes_results(tmp_path):
    calls = []

    class Retriever:
        def search_many(self, questions, top_k):
            calls.append((questions, top_k))
            if "fail" in questions:
                raise RuntimeError("Search failed")
            return [[SearchHit(q, q, 1.0)] for q in questions]

    service = IndexService(IndexSettings(index_dir=tmp_path, top_k=3))
    status = {"index_id": "v1", "source_sha256": "hash"}
    service.current = lambda: (status, Retriever())
    app = index_app(service)

    async def run():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=transport, base_url="http://index", timeout=5
        ) as client:
            def search(q):
                return client.post("/search", json={"question": q})

            override = await client.post("/search", json={"question": "a", "top_k": 1})
            assert override.status_code == 422
            first, pair, last = await asyncio.gather(
                search("a"),
                client.post("/search/batch", json={"questions": ["b", "c"]}),
                search("d"),
            )
            assert calls == [(["a", "b", "c", "d"], 3)]
            assert pair.json()["top_k"] == 3
            assert first.json()["results"][0]["id"] == "a"
            assert [row[0]["id"] for row in pair.json()["results"]] == ["b", "c"]
            assert last.json()["results"][0]["id"] == "d"
            large = [str(i) for i in range(40)]
            _, response = await asyncio.gather(search("x"), client.post("/search/batch", json={"questions": large}))
            assert calls[-2:] == [(["x"], 3), (large, 3)]
            assert [row[0]["id"] for row in response.json()["results"]] == large
            failed = await asyncio.gather(search("fail"), search("e"))
            assert [r.status_code for r in failed] == [500, 500]
            assert (await search("f")).json()["index_id"] == "v1"

    asyncio.run(asyncio.wait_for(run(), timeout=10))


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
