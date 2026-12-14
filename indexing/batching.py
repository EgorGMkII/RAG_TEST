"""Сборка поисковых батчей и распределение результатов запросам."""
import asyncio
from collections.abc import Callable

MAX_BATCH_QUESTIONS = 16


async def batches(queue: asyncio.Queue):
    """Объединять запросы до 16 вопросов, сохраняя явные пакеты целиком."""
    questions, requests = [], []
    while True:
        body, reply = await queue.get()  # один элемент из начала
        if reply.cancelled():
            queue.task_done()
        else:
            if questions and len(questions) + \
                                 len(body.questions) > MAX_BATCH_QUESTIONS:
                yield questions, requests
                questions, requests = [], []
            start = len(questions)
            questions.extend(body.questions)
            requests.append((reply, slice(start, len(questions))))
        if questions and (
            queue.empty() or len(questions) >= MAX_BATCH_QUESTIONS
        ):
            yield questions, requests
            questions, requests = [], []


async def search_worker(
    queue: asyncio.Queue, find: Callable[[list[str]], dict]
) -> None:
    """Выполнить поиск в потоке и вернуть результаты через Future."""
    async for questions, requests in batches(queue):
        try:
            result = await asyncio.to_thread(find, questions)
            for reply, section in requests:
                if not reply.cancelled():
                    reply.set_result(
                        {**result, "results": result["results"][section]})
        except Exception as exc:
            for reply, _ in requests:
                if not reply.done():
                    reply.set_exception(exc)
        finally:
            for _ in requests:
                queue.task_done()
