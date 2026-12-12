"""Evaluate the active HTTP index on the fixed benchmark."""
import argparse
import json
from pathlib import Path

import httpx

from .metrics import compute_retrieval_metrics


def evaluate(url: str, benchmark: Path) -> dict:
    data = json.loads(benchmark.read_bytes())
    response = httpx.post(url.rstrip("/") + "/search/batch", timeout=120,
                          json={"questions": list(data["queries"].values())})
    response.raise_for_status()
    found = response.json()
    if found["source_sha256"] != data["data_hashes"][Path(data["corpus_path"]).name]:
        raise ValueError("Benchmark and active corpus differ")
    rankings = {qid: [hit["id"] for hit in hits]
                for qid, hits in zip(data["queries"], found["results"], strict=True)}
    top_k = found["top_k"]
    k_values = tuple(k for k in (1, 5, 10, 20, 50) if k < top_k) + (top_k,)
    metrics = compute_retrieval_metrics(rankings, {q: set(ids) for q, ids in data["qrels"].items()}, k_values)
    return {"index_id": found["index_id"], "metrics": metrics.metrics, "rankings": rankings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--benchmark", type=Path, default=Path("data/processed/rubq/sub_dev_40/dataset.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.url, args.benchmark)
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
