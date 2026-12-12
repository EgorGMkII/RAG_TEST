"""Следующие 20 вопросов из сохранённого пула, без нового поиска."""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREVIOUS = HERE.parent / "top50_twenty"
POOL = ROOT / "data/processed/rubq/sub_dev_seed42"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    assert not (HERE / "manifest.json").exists(), "Входы уже подготовлены"
    source = read(POOL / "sub_dev.json")
    rankings = read(POOL / "rankings.json")
    corpus = {str(r["uid"]): r["text"] for r in read(ROOT / source["corpus_path"])}
    excluded = {q["question_id"] for q in read(PREVIOUS / "manifest.json")["questions"]} | {"2075", "6197"}
    qids = random.Random(45).sample([qid for qid in source["queries"] if qid not in excluded], 20)
    questions = []
    for qid in qids:
        positives = source["original_qrels"][qid]
        candidates = [r for r in rankings[qid] if r["rank"] <= 50 and r["paragraph_id"] not in positives]
        random.Random(43).shuffle(candidates)
        chunks = [f"ВОПРОС: {source['queries'][qid]}", "ИЗВЕСТНЫЕ ПОЗИТИВЫ (сохраняются, не классифицировать):"]
        chunks.extend(f"Эталон {i}:\n{corpus[pid]}" for i, pid in enumerate(positives, 1))
        chunks.append("КАНДИДАТЫ:")
        chunks.extend(f"Кандидат {i}:\n{corpus[r['paragraph_id']]}" for i, r in enumerate(candidates, 1))
        text = "\n\n".join(chunks) + "\n"
        (HERE / f"{qid}.txt").write_text(text, encoding="utf-8")
        save(HERE / f"{qid}_mapping.json", {str(i): {k: r[k] for k in ("paragraph_id", "rank")} for i, r in enumerate(candidates, 1)})
        questions.append({"question_id": qid, "question": source["queries"][qid], "candidates": len(candidates),
                          "original_positives": len(positives), "input_characters": len(text)})
    save(HERE / "manifest.json", {"selection_seed": 45, "excluded_previous_questions": sorted(excluded),
                                  "top_k": 50, "judge": "GPT-6 Luna", "questions": questions})
    for name in ("prompt.md", "collect.py"):
        (HERE / name).write_text((PREVIOUS / name).read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps(questions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
