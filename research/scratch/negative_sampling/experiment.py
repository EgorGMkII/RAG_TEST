"""Read-only pilot: compare negative selection on 64 train questions.

Run with myenv: python research/scratch/negative_sampling/experiment.py
All generated files stay beside this script; no training or annotation edits.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SEED = 42


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    prepared = json.loads((ROOT / "data/processed/rubq/triplets_seed42.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "data/raw/rubq/RuBQ_2.0_test.json").read_text(encoding="utf-8"))
    corpus = {str(p["uid"]): p["text"] for p in json.loads(
        (ROOT / "data/raw/rubq/RuBQ_2.0_paragraphs.json").read_text(encoding="utf-8"))}
    questions = {str(q["uid"]): q for q in raw}
    # Saved triples include the manually corrected union of positives.
    positives = {q: set() for q in prepared["train"]["question_ids"]}
    for row in prepared["train"]["triplets"]:
        positives[row["question_id"]].add(row["positive_id"])
    related = {}
    for q, ids in positives.items():
        texts = {corpus[p] for p in ids}
        related[q] = sorted(p for p in map(str, questions[q]["paragraphs_uids"]["all_related"])
                            if p not in ids and corpus[p] not in texts)
    eligible = [q for q in positives if related[q]]
    qids = random.Random(SEED).sample(eligible, min(64, len(eligible)))
    triples = [r for r in prepared["train"]["triplets"] if r["question_id"] in qids]
    document_ids = sorted({p for q in qids for p in related[q] + sorted(positives[q])}
                          | {r["negative_id"] for r in triples})
    assert set(qids).isdisjoint(prepared["validation"]["question_ids"])
    assert all(not (set(related[q]) & positives[q]) for q in qids)
    print(f"Pilot: {len(qids)} train queries, {len(triples)} positive pairs, {len(document_ids)} documents", flush=True)
    model = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda", local_files_only=True)
    model.max_seq_length = 512
    with torch.inference_mode():
        dv = model.encode_document([corpus[p] for p in document_ids], prompt="passage: ", batch_size=8,
                                   normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        qv = model.encode_query([questions[q]["question_text"] for q in qids], prompt="query: ", batch_size=8,
                               normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    scores = qv @ dv.T
    qi = {q: i for i, q in enumerate(qids)}
    di = {p: i for i, p in enumerate(document_ids)}
    rng = random.Random(SEED)
    rows = []
    for t in triples:
        q, p = t["question_id"], t["positive_id"]
        s = scores[qi[q]]
        ranked = sorted(related[q], key=lambda n: (-float(s[di[n]]), n))
        pos_score = float(s[di[p]])
        # A conservative candidate rule, not a guarantee of true negatives.
        below = [n for n in ranked if s[di[n]] < pos_score - 0.02]
        selections = {"corpus_random": t["negative_id"], "related_random": rng.choice(related[q]),
                      "related_top1": ranked[0],
                      "related_below_positive": rng.choice(below[:5]) if below else None}
        for method, n in selections.items():
            if n is None:
                continue
            negative_score = float(s[di[n]])
            gap = pos_score - negative_score
            rows.append({"method": method, "question_id": q, "positive_id": p, "negative_id": n,
                         "positive_score": pos_score, "negative_score": negative_score, "gap": gap,
                         "loss_020": max(0, 0.2-gap), "loss_005": max(0, 0.05-gap)})
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        summary[method] = {
            "pairs": len(group), "coverage": len(group)/len(triples),
            "mean_positive_score": float(np.mean([r["positive_score"] for r in group])),
            "mean_negative_score": float(np.mean([r["negative_score"] for r in group])),
            "median_gap": float(np.median([r["gap"] for r in group])),
            "negative_above_positive_fraction": float(np.mean([r["gap"] < 0 for r in group])),
            "active_margin_020": float(np.mean([r["loss_020"] > 0 for r in group])),
            "active_margin_005": float(np.mean([r["loss_005"] > 0 for r in group])),
            "mean_loss_020": float(np.mean([r["loss_020"] for r in group])),
        }
    metadata = {"model": "intfloat/multilingual-e5-base", "device": str(model.device),
                "max_seq_length": 512, "seed": SEED, "precision": str(next(model.parameters()).dtype),
                "data_hashes": prepared["metadata"]["data_hashes"], "train_only": True,
                "train_questions": len(positives), "eligible_related_questions": len(eligible),
                "related_candidates": sum(map(len, related.values())),
                "sample_question_ids": qids, "positive_pairs": len(triples),
                "encoded_documents": len(document_ids), "versions": {"torch": torch.__version__}}
    write_json("results.json", {"metadata": metadata, "summary": summary, "rows": rows})
    # Review the highest-risk candidates, with complete text and no automatic labels.
    review = sorted([r for r in rows if r["method"] == "related_top1"], key=lambda r: r["gap"])
    seen = set()
    examples = []
    for r in review:
        q = r["question_id"]
        if q in seen:
            continue
        seen.add(q)
        examples.append({**r, "question": questions[q]["question_text"],
                         "answer_text": questions[q]["answer_text"],
                         "positive_text": corpus[r["positive_id"]], "negative_text": corpus[r["negative_id"]]})
        if len(examples) == 20:
            break
    write_json("review_examples.json", examples)
    parts = ["# Кандидаты для ручного разбора\n\nЭто не подтверждённые негативы. Сортировка по наименьшему positive-minus-negative score.\n"]
    for r in examples:
        parts.append(f"## Вопрос {r['question_id']}: {r['question']}\n\nОтвет: {r['answer_text']}\n\n"
                     f"Позитив {r['positive_id']} ({r['positive_score']:.4f}):\n\n{r['positive_text']}\n\n"
                     f"Кандидат {r['negative_id']} ({r['negative_score']:.4f}):\n\n{r['negative_text']}\n")
    (OUT / "review_examples.md").write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
