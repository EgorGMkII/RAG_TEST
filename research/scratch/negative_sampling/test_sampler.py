import random

from sampler import answer_pattern, related_candidates, sample_related_negative


def test_aliases_word_boundaries_and_numeric_variants():
    q = {"answer_text": "5.45", "answers": [
        {"type": "uri", "label": "Тоёда", "wd_names": {"ru": ["Киитиро Тоёда"]}, "wp_names": ["Брюсселе"]},
        {"type": "literal", "value": "7.62"}]}
    pattern = answer_pattern(q)
    from sampler import normalize
    for text in ["Киитиро Тоеда — основатель", "в Брюсселе.", "патрон 7,62 мм", "5.45×39"]:
        assert pattern.search(normalize(text))
    assert not pattern.search(normalize("75.45 17.62 Брюсселем"))


def test_exclusions_and_empty_pool():
    q = {"answer_text": "Лувр", "answers": [], "paragraphs_uids": {"all_related": [1, 2, 3, 4]}}
    corpus = {"1": "Правильный текст", "2": " ПРАВИЛЬНЫЙ   ТЕКСТ ", "3": "В Лувр привезли картину.", "4": "Другая картина"}
    assert related_candidates(q, corpus, {"1"}) == ["4"]
    assert sample_related_negative(q, corpus, {"1"}, random.Random(42)) == "4"
    assert sample_related_negative(q, corpus, {"1", "4"}, random.Random(42)) is None


def test_lemma_excludes_answer_in_different_case():
    from sampler_morph import related_candidates_morph
    q = {"answer_text": "Тюрингия", "answers": [], "paragraphs_uids": {"all_related": [1, 2, 3]}}
    corpus = {"1": "Позитив", "2": "Один из музеев Тюрингии.", "3": "Описание соседнего города."}
    assert related_candidates(q, corpus, {"1"}) == ["2", "3"]
    assert related_candidates_morph(q, corpus, {"1"}) == ["3"]


def test_scored_sampling_and_skip():
    from sampler_morph import sample_scored_negative
    scores = {str(i): float(i) for i in range(10)}
    assert sample_scored_negative(list(scores), scores, random.Random(42), method="top1") == "9"
    rng = random.Random(42)
    assert {sample_scored_negative(list(scores), scores, rng) for _ in range(50)} == {"5", "6", "7", "8", "9"}
    assert sample_scored_negative([], {}, rng) is None


def test_weighted_sampling_follows_scores_without_top_k():
    from sampler_morph import sample_weighted_negative
    rng = random.Random(42)
    scores = {"a": .1, "b": .9, "c": -.2}
    draws = [sample_weighted_negative(list(scores), scores, rng) for _ in range(10_000)]
    assert .88 < draws.count("b") / len(draws) < .92
    assert "a" in draws and "c" not in draws
    assert sample_weighted_negative([], {}, rng) is None
    assert sample_weighted_negative(["c"], scores, rng) is None
