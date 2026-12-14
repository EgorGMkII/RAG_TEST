import asyncio
from unittest.mock import AsyncMock

import pytest

from inference.llm import LanguageModel
from inference.pipeline import answer_question
from inference.search_client import SearchClient
from inference.settings import InferenceSettings


@pytest.fixture
def search_client():
    return AsyncMock(spec=SearchClient)


@pytest.fixture
def llm():
    return AsyncMock(spec=LanguageModel)


def test_answer_uses_found_excerpt_and_returns_its_source(search_client, llm):
    question = "What is the capital of Russia?"
    search_client.search.return_value = {
        "index_id": "test-version",
        "results": [{"id": "1", "text": "Moscow. Unused details."}],
    }
    llm.generate.return_value = "Moscow."

    answer = asyncio.run(
        answer_question(question, InferenceSettings(context_chars=12), search_client, llm)
    )

    search_client.search.assert_awaited_once_with(question)
    llm.generate.assert_awaited_once()
    prompt = llm.generate.await_args.args[0]
    assert question in prompt
    assert "[1] Moscow." in prompt
    assert "Unused details." not in prompt
    assert answer == {
        "answer": "Moscow.",
        "sources": [{"id": "1", "text": "Moscow."}],
        "index_id": "test-version",
    }


def test_empty_search_skips_generation(search_client, llm):
    search_client.search.return_value = {"index_id": "test-version", "results": []}

    answer = asyncio.run(
        answer_question("Unknown question", InferenceSettings(), search_client, llm)
    )

    llm.generate.assert_not_awaited()
    assert answer == {
        "answer": "В найденных фрагментах недостаточно данных.",
        "sources": [],
        "index_id": "test-version",
    }


def test_empty_llm_answer_raises_error(search_client, llm):
    search_client.search.return_value = {
        "index_id": "test-version",
        "results": [{"id": "1", "text": "Available evidence."}],
    }
    llm.generate.return_value = ""

    with pytest.raises(RuntimeError, match="LLM returned an empty answer"):
        asyncio.run(answer_question("Question", InferenceSettings(), search_client, llm))
