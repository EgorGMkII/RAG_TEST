"""Сохранить примеры для 20 случайных train-вопросов без запуска модели."""

import json
import random
from pathlib import Path

from sampler import related_candidates, sample_related_negative


def main():
    out = Path(__file__).resolve().parent
    root = out.parents[2]
    prepared = json.loads((root / "data/processed/rubq/triplets_seed42.json").read_text(encoding="utf-8"))
    questions = {str(q["uid"]): q for q in json.loads(
        (root / "data/raw/rubq/RuBQ_2.0_test.json").read_text(encoding="utf-8"))}
    corpus = {str(p["uid"]): p["text"] for p in json.loads(
        (root / "data/raw/rubq/RuBQ_2.0_paragraphs.json").read_text(encoding="utf-8"))}
    positives = {q: set() for q in prepared["train"]["question_ids"]}
    for t in prepared["train"]["triplets"]:
        positives[t["question_id"]].add(t["positive_id"])
    qids = random.Random(2026).sample(list(positives), 20)
    rng = random.Random(42)
    rows = []
    for qid in qids:
        q = questions[qid]
        candidates = related_candidates(q, corpus, positives[qid])
        negative = sample_related_negative(q, corpus, positives[qid], rng)
        rows.append({"question_id": qid, "question": q["question_text"], "answer": q["answer_text"],
                     "related_count": len(set(q["paragraphs_uids"]["all_related"])),
                     "eligible_count": len(candidates), "negative_id": negative,
                     "negative_text": corpus[negative] if negative is not None else None,
                     "positives": {p: corpus[p] for p in sorted(positives[qid])}})
    (out / "sampler_examples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Отфильтрованные related: 20 случайных train-вопросов\n",
             "Seed вопросов 2026, seed семплирования 42. Примеры не являются подтверждённой отрицательной разметкой. "
             "None означает пропуск, без fallback. Основные данные не изменены.\n"]
    for r in rows:
        lines.append(f"## {r['question_id']}: {r['question']}\n\nОтвет: {r['answer']}\n\n"
                     f"Related: {r['related_count']}; после фильтра: {r['eligible_count']}.\n\n"
                     f"**Кандидат {r['negative_id']}:**\n\n{r['negative_text'] or 'Нет кандидата — пропуск.'}\n\n"
                     + "\n\n".join(f"**Позитив {p}:**\n\n{text}" for p, text in r['positives'].items()) + "\n")
    (out / "sampler_examples.md").write_text("\n".join(lines), encoding="utf-8")
    for r in rows:
        print(r['question_id'],r['eligible_count'],r['negative_id'],r['question'])


if __name__ == "__main__":
    main()
