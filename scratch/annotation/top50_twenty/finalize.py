"""Сохранить ручную проверку пилота и статистику расхода его 20 агентов."""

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
    assert len(rows) == 974
    assert not read(HERE / "summary.json")["format_issues"]
    overrides = {
        ("335", "53976"): (None, "Другая подпольная группа Краснодона; связь именно с Молодой гвардией недостаточна."),
        ("256", "1787"): (None, "Плеяды названы представителем класса скоплений, но определение класса осталось за границей абзаца."),
        ("7171", "31053"): (0, "Обмеление и экология Балхаша; ответа о глубине нет."),
        ("552", "49839"): (1, "Роман и его театральная переработка связаны с Дюма-сыном через связное повествование."),
        ("552", "54654"): (1, "Прямо назван роман Александра Дюма-сына «Дама с камелиями»."),
    }
    # Родитель прочитал все предложенные позитивы и null; из отрицательных —
    # ближайший по рангу для каждого вопроса. Остальные отрицательные не проверены.
    negative_audit = {
        min((r for r in rows if r["question_id"] == q["question_id"] and r["label"] == 0),
            key=lambda r: r["rank"])["paragraph_id"]
        for q in manifest["questions"]
    }
    reviewed = []
    for row in rows:
        key = row["question_id"], row["paragraph_id"]
        if row["label"] != 0 or row["paragraph_id"] in negative_audit:
            label, reason = overrides.get(key, (row["label"], "Подтверждено при чтении абзаца и вопроса."))
            reviewed.append({**row, "reviewed_label": label, "review_reason": reason})
    save("parent_review.json", reviewed)

    source = read(ROOT / "data/processed/rubq/sub_dev_seed42/sub_dev.json")
    qids = [q["question_id"] for q in manifest["questions"]]
    positives = [r for r in reviewed if r["reviewed_label"] == 1]
    original = {qid: source["original_qrels"][qid] for qid in qids}
    qrels = {qid: sorted(set(original[qid]) | {r["paragraph_id"] for r in positives if r["question_id"] == qid}) for qid in qids}
    draft = {k: source[k] for k in ("source_split", "corpus_path", "corpus_documents", "data_hashes")}
    draft.update({"annotation_status": "draft_top50_pool_not_exhaustive",
                  "selection_seed": manifest["selection_seed"],
                  "queries": {qid: source["queries"][qid] for qid in qids},
                  "reference_answers": {qid: source["reference_answers"][qid] for qid in qids},
                  "original_qrels": original, "qrels": qrels})
    save("sub_dev_draft.json", draft)
    ranks = Counter("1-10" if r["rank"] <= 10 else "11-25" if r["rank"] <= 25 else "26-50" for r in positives)
    quality = {
        "questions": len(qids), "candidate_pairs": len(rows),
        "model_proposed_positives": 65, "model_positives_confirmed": 62,
        "model_positives_rejected": 1, "model_positives_pending": 2,
        "model_uncertain_promoted": 1, "negative_audit_size": 20,
        "negative_audit_missed_positives": 1,
        "new_confirmed_positives": len(positives),
        "original_positive_pairs": sum(map(len, original.values())),
        "draft_positive_pairs": sum(map(len, qrels.values())),
        "new_positive_ranks": dict(ranks),
        "questions_with_new_positives": len({r["question_id"] for r in positives}),
        "pending_pairs": [{"question_id": r["question_id"], "paragraph_id": r["paragraph_id"]} for r in reviewed if r["reviewed_label"] is None],
        "limitation": "Все новые позитивы проверены родительским агентом. Из отрицательных проверены 20, выбранных по рангу, не случайно. Полнота позитивов в пуле и тем более в корпусе не установлена.",
    }
    assert quality["draft_positive_pairs"] == quality["original_positive_pairs"] + len(positives)
    save("quality_summary.json", quality)

    expected = {f"/root/top50_{qid}" for qid in qids}
    agents = {}
    for path in (Path.home() / ".codex/sessions/2026/12/11").glob("*.jsonl"):
        agent = None
        usage = None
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
            assert agent not in agents, agent
            agents[agent] = usage
    assert set(agents) == expected, expected - set(agents)
    total = {key: sum(a.get(key, 0) for a in agents.values()) for key in next(iter(agents.values()))}
    total["fresh_input_tokens"] = total["input_tokens"] - total["cached_input_tokens"]
    save("usage.json", {"agents": agents, "total": total,
                        "scope": "Только 20 subagents top50; проверка и оркестрация родительского агента не включены. Reasoning входит в output."})
    print(json.dumps({"quality": quality, "tokens": total}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
