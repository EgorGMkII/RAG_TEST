"""Retrieve sources and generate an answer from selected excerpts."""
from .llm import LanguageModel
from .search_client import SearchClient
from .settings import InferenceSettings


def prepare_prompt(
    question: str, hits: list[dict], budget: int
) -> tuple[str, list[dict]]:
    """Собрать промпт и вернуть выдержки, вошедшие в бюджет символов."""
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
    prompt = (
        f"Ответь по-русски на вопрос, используя только факты из фрагментов. "
        "Если сведений недостаточно, скажи об этом.\n\n"
        f"Фрагменты:\n{context}\n\nВопрос: {question}"
    )
    return prompt, sources


async def answer_question(
    question: str,
    settings: InferenceSettings,
    client: SearchClient,
    llm: LanguageModel,
):
    """Найти источники и сгенерировать ответ при наличии контекста."""
    found = await client.search(question)

    prompt, sources = prepare_prompt(
        question,
        found["results"],
        settings.context_chars
    )

    answer = (
        await llm.generate(prompt)
        if sources
        else "В найденных фрагментах недостаточно данных."
    )
    if not answer:
        raise RuntimeError("LLM returned an empty answer")

    return {"answer": answer, "sources": sources,
            "index_id": found["index_id"]}
