from typing import Protocol
import httpx

from search_rpc import search_pb2, search_pb2_grpc


class SearchClient(Protocol):
    """Контракт поиска и проверки готовности для сервиса инференса."""

    async def search(self, question: str) -> dict: ...
    async def ready(self) -> dict: ...


class HttpSearchClient:
    """Вызвать HTTP API индексатора и вернуть его JSON-ответы."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def search(self, question: str) -> dict:
        response = await self.client.post(
            '/search',
            json={'question': question}
        )
        response.raise_for_status()
        found = response.json()
        return found

    async def ready(self):
        response = await self.client.get('/ready')
        response.raise_for_status()
        return response.json()


class GrpcSearchClient:
    """Вызвать RPC индексатора и вернуть результат в формате SearchClient."""

    def __init__(self, channel, timeout: float):
        self.stub = search_pb2_grpc.SearchServiceStub(channel)
        self.timeout = timeout

    async def search(self, question: str) -> dict:
        request = search_pb2.SearchRequest(question=question)
        response = await self.stub.Search(request, timeout=self.timeout)
        return {
            "index_id": response.index_id,
            "results": [
                {"id": hit.id, "text": hit.text, "score": hit.score}
                for hit in response.results
            ],
        }

    async def ready(self) -> dict:
        status = await self.stub.Ready(
            search_pb2.ReadyRequest(), timeout=self.timeout
        )
        return {"index_id": status.index_id}

# class FakeSearchClient:
#     def __init__(self, results: list[dict]):
#         self.results = results

#     async def search(self, question: str) -> dict:
#         return {
#             "index_id": "test",
#             "results": self.results
#         }

#     async def ready(self) -> dict:
#         return {"index_id": "test"}
