import pytest


@pytest.fixture
def bm25_tokenizer(monkeypatch):
    """Unit-тестам BM25 не нужен HF-кеш: подставляем маленький локальный tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    words = ["[UNK]", "кот", "спит", "дома", "собака", "бежит", "редкий", "мост", "пустыня", "песок", "река"]
    backend = Tokenizer(models.WordPiece({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    original = AutoTokenizer.from_pretrained

    def load(name, *args, **kwargs):
        if str(name) == "intfloat/multilingual-e5-base":
            return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", model_max_length=10**9)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
