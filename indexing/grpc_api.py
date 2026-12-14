import asyncio

import grpc
from fastapi import HTTPException

from search_rpc import search_pb2, search_pb2_grpc


class SearchService(search_pb2_grpc.SearchServiceServicer):
    """Передать RPC в общую очередь и проверку готовности индексатора."""

    def __init__(self, search_one, ready):
        self.search_one = search_one
        self.ready = ready

    async def Search(self, request, context):
        if not request.question.strip():
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "Empty question"
            )
        try:
            result = await self.search_one(request.question)
        except HTTPException as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, exc.detail)
        return search_pb2.SearchResult(
            index_id=result["index_id"],
            results=result["results"],
        )

    async def Ready(self, request, context):
        try:
            status = await asyncio.to_thread(self.ready)
        except HTTPException as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, exc.detail)
        return search_pb2.Status(index_id=status["index_id"])
