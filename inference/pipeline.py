"""Retrieve once, select context and return the evidence used for generation."""
import httpx
from starlette.concurrency import run_in_threadpool

from .llm import LanguageModel
from .settings import InferenceSettings


def prepare_prompt(question: str, hits: list[dict], budget: int) -> tuple[str, list[dict]]:
    sources = []
    fragments = []
    for hit in hits:
        label = f"[{hit['id']}] "
        available = budget - len(label) - 1
        if available <= 0:
            break
        excerpt = hit["text"][:available]
        sources.append({"id": hit["id"], "text": excerpt})
        fragments.append(label + excerpt)
        budget -= len(label) + len(excerpt) + 1
    context = "\n".join(fragments)
    prompt = (f"Ответь по-русски на вопрос, используя только факты из фрагментов. "
              f"Если сведений недостаточно, скажи об этом.\n\nФрагменты:\n{context}\n\nВопрос: {question}")
    return prompt, sources


async def answer_question(
    question: str, settings: InferenceSettings, client: httpx.AsyncClient, llm: LanguageModel,
):
    response = await client.post(settings.search_url.rstrip("/") + "/search",
                                 json={"question": question, "top_k": settings.top_k})
    response.raise_for_status()
    found = response.json()
    prompt, sources = prepare_prompt(question, found["results"], settings.context_chars)
    answer = await run_in_threadpool(llm.generate, prompt) if sources else "В найденных фрагментах недостаточно данных."
    if not answer:
        raise RuntimeError("LLM returned an empty answer")
    return {"answer": answer, "sources": sources, "index_id": found["index_id"]}
