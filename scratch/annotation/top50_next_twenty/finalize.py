"""Собрать проверенную партию, черновик на 40 вопросов и расход 20 агентов."""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    manifest = read(HERE / "manifest.json")
    rows = read(HERE / "labels_merged.json")
    decisions = read(HERE / "parent_decisions.json")
    qids = [q["question_id"] for q in manifest["questions"]]
    assert set(decisions["reviewed_questions"]) == set(qids)
    assert read(HERE / "summary.json")["completed_questions"] == len(qids)
    assert not read(HERE / "summary.json")["format_issues"]
    assert len(rows) == sum(q["candidates"] for q in manifest["questions"])
    assert len({(r["question_id"], r["paragraph_id"]) for r in rows}) == len(rows)
    assert all(r["label"] in (0, 1, None) for r in rows)
    overrides = {(r["question_id"], r["paragraph_id"]): r for r in decisions["overrides"]}
    audited = {
        (r["question_id"], r["paragraph_id"])
        for qid in qids
        for r in [min((r for r in rows if r["question_id"] == qid and r["label"] == 0), key=lambda r: r["rank"])]
    }
    audited |= {(r["question_id"], r["paragraph_id"]) for r in rows
                if r["question_id"] in decisions["fully_reviewed_questions"] and r["label"] == 0}
    reviewed = []
    for row in rows:
        key = row["question_id"], row["paragraph_id"]
        if row["label"] != 0 or key in audited:
            decision = overrides.get(key, {"reviewed_label": row["label"], "review_reason": "Подтверждено при чтении абзаца и вопроса."})
            assert not decision.get("review_evidence") or decision["review_evidence"] in row["text"]
            reviewed.append({**row, **decision})
    assert set(overrides) <= {(r["question_id"], r["paragraph_id"]) for r in reviewed}
    save("parent_review.json", reviewed)
    positives = [r for r in reviewed if r["reviewed_label"] == 1]
    source = read(ROOT / "data/processed/rubq/sub_dev_seed42/sub_dev.json")
    original = {qid: source["original_qrels"][qid] for qid in qids}
    qrels = {qid: sorted(set(original[qid]) | {r["paragraph_id"] for r in positives if r["question_id"] == qid}) for qid in qids}
    draft = {k: source[k] for k in ("source_split", "corpus_path", "corpus_documents", "data_hashes")}
    draft.update({"annotation_status": "draft_top50_pool_not_exhaustive_reference_issues_pending",
                  "selection_seed": manifest["selection_seed"], "reference_issues": decisions["reference_issues"],
                  "queries": {qid: source["queries"][qid] for qid in qids},
                  "reference_answers": {qid: source["reference_answers"][qid] for qid in qids},
                  "original_qrels": original, "qrels": qrels})
    assert all(set(ids) <= set(qrels[qid]) for qid, ids in original.items())
    assert sum(map(len, qrels.values())) == sum(map(len, original.values())) + len(positives)
    save("sub_dev_draft.json", draft)
    previous = read(HERE.parent / "top50_twenty/sub_dev_draft.json")
    assert not set(previous["queries"]) & set(qids)
    combined = {k: v for k, v in draft.items() if k != "selection_seed"}
    for key in ("queries", "reference_answers", "original_qrels", "qrels"):
        combined[key] = {**previous[key], **draft[key]}
    combined["source_batches"] = ["top50_twenty", "top50_next_twenty"]
    save("sub_dev_40_draft.json", combined)
    quality = {
        "questions": len(qids), "candidate_pairs": len(rows),
        "model_proposed_positives": sum(r["label"] == 1 for r in rows),
        "model_positives_confirmed": sum(r["label"] == 1 and r["reviewed_label"] == 1 for r in reviewed),
        "model_positives_rejected": sum(r["label"] == 1 and r["reviewed_label"] == 0 for r in reviewed),
        "model_positives_pending": sum(r["label"] == 1 and r["reviewed_label"] is None for r in reviewed),
        "negative_audit_size": len(audited),
        "negative_audit_missed_positives": sum(r["label"] == 0 and r["reviewed_label"] == 1 for r in reviewed),
        "new_confirmed_positives": len(positives),
        "original_positive_pairs": sum(map(len, original.values())),
        "draft_positive_pairs": sum(map(len, qrels.values())),
        "new_positive_ranks": dict(Counter("1-10" if r["rank"] <= 10 else "11-25" if r["rank"] <= 25 else "26-50" for r in positives)),
        "questions_with_new_positives": len({r["question_id"] for r in positives}),
        "pending_pairs": [{"question_id": r["question_id"], "paragraph_id": r["paragraph_id"]} for r in reviewed if r["reviewed_label"] is None],
        "reference_issues": decisions["reference_issues"],
        "limitation": "Все предложенные позитивы прочитаны родителем. Из отрицательных — первый по рангу на вопрос и все отрицательные вопроса 6815. Проверка не случайная; полнота не установлена. Проблемные исходные позитивы сохранены и отмечены, а не исправлены.",
    }
    save("quality_summary.json", quality)
    expected = {f"/root/next50_{qid}" for qid in qids}
    agents = {}
    for path in (Path.home() / ".codex/sessions/2026/12/11").glob("*.jsonl"):
        agent = usage = None
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                event = json.loads(line)
                payload = event.get("payload", {})
                if event.get("type") == "session_meta":
                    source_info = payload.get("source")
                    if isinstance(source_info, dict):
                        agent = source_info.get("subagent", {}).get("thread_spawn", {}).get("agent_path")
                    if agent not in expected:
                        break
                if event.get("type") == "event_msg" and payload.get("type") == "token_count":
                    usage = payload.get("info", {}).get("total_token_usage", usage)
        if agent in expected and usage:
            assert agent not in agents
            agents[agent] = usage
    assert set(agents) == expected, expected - set(agents)
    total = {k: sum(a.get(k, 0) for a in agents.values()) for k in next(iter(agents.values()))}
    total["fresh_input_tokens"] = total["input_tokens"] - total["cached_input_tokens"]
    save("usage.json", {"agents": agents, "total": total,
                        "scope": "Только 20 subagents next50; проверка и оркестрация родителя не включены. Reasoning входит в output."})
    print(json.dumps({"quality": quality, "tokens": total}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
