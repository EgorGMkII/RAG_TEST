"""Сравнить retrieval на 40 вопросах и полном сохранённом корпусе."""

import json
import sys
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer

from retrieval.bm25 import BM25Index
from retrieval.config import EncoderConfig
from retrieval.encoder import Encoder
from retrieval.faiss import load_index
from retrieval.retriever import Retriever
from rubq_eval.data import RuBQDataset
from rubq_eval.experiment import evaluate_retriever
from rubq_eval.metrics import compute_retrieval_metrics


def main():
    source = json.loads((HERE / "sub_dev_40_draft.json").read_text(encoding="utf-8"))
    corpus = {str(r["uid"]): r["text"] for r in json.loads((ROOT / source["corpus_path"]).read_text(encoding="utf-8"))}
    dataset = RuBQDataset(corpus=corpus, queries=source["queries"],
                          qrels={qid: set(ids) for qid, ids in source["qrels"].items()},
                          split="dev", statistics={}, data_hashes=source["data_hashes"])
    assert len(corpus) == source["corpus_documents"] == 56952
    assert len(dataset.queries) == 40
    assert all(ids <= corpus.keys() for ids in dataset.qrels.values())
    config = EncoderConfig("intfloat/multilingual-e5-base", max_seq_length=512,
                           query_kwargs={"prompt": "query: "}, document_kwargs={"prompt": "passage: "})
    print("Loading cached E5-base on CUDA and saved full-corpus indexes", flush=True)
    model = SentenceTransformer(config.model_name, device="cuda", local_files_only=True)
    encoder = Encoder(model, config, batch_size=32, show_progress_bar=True)
    index = load_index(ROOT / "artifacts/indexes/intfloat-multilingual-e5-base-c9429912a2034fd38434c17bbe4e41aa",
                       expected_model_key=config.model_name)
    bm25 = BM25Index.load(ROOT / "artifacts/indexes/bm25-e5-tokenizer", corpus)
    assert index.index.ntotal == len(corpus)
    original = {qid: set(ids) for qid, ids in source["original_qrels"].items()}
    reference_issues = {r["question_id"] for r in source["reference_issues"]}
    clean_qrels = {qid: ids for qid, ids in dataset.qrels.items() if qid not in reference_issues}
    runs = {}
    for mode in ("dense", "bm25", "hybrid"):
        print(f"Evaluating {mode}: 40 queries against {len(corpus)} documents", flush=True)
        start = perf_counter()
        if mode == "bm25":
            hits = {qid: bm25.search(text, 50) for qid, text in dataset.queries.items()}
            rankings = {qid: [hit.document_id for hit in values] for qid, values in hits.items()}
            payload = {"rankings": rankings, "scores": {qid: [hit.score for hit in values] for qid, values in hits.items()}}
        else:
            retriever = Retriever(encoder, index, corpus, bm25=bm25 if mode == "hybrid" else None,
                                  candidate_k=100, rrf_constant=60)
            result = evaluate_retriever(retriever=retriever, dataset=dataset, run_name=f"e5-base-subdev40-{mode}")
            payload = result.to_dict()
            rankings = result.rankings
        elapsed = perf_counter() - start
        assert all(len(r) == 50 and len(set(r)) == 50 for r in rankings.values())
        measured = compute_retrieval_metrics(rankings, dataset.qrels)
        old = compute_retrieval_metrics(rankings, original)
        sensitivity = compute_retrieval_metrics(rankings, clean_qrels)
        runs[mode] = {"seconds": elapsed, "expanded_qrels_40": measured.metrics,
                      "original_qrels_40": old.metrics, "expanded_qrels_38_reference_issues_excluded": sensitivity.metrics}
        payload.update({"comparison": runs[mode], "expanded_per_query": measured.per_query,
                        "original_per_query": old.per_query})
        (HERE / f"retrieval_{mode}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({mode: runs[mode]}, indent=2), flush=True)
    report = {"dataset": str((HERE / "sub_dev_40_draft.json").relative_to(ROOT)),
              "queries": 40, "corpus_documents": len(corpus), "indexed_documents": index.index.ntotal,
              "original_positive_pairs": sum(map(len, original.values())),
              "expanded_positive_pairs": sum(map(len, dataset.qrels.values())),
              "reference_issue_question_ids": sorted(reference_issues),
              "model": config.model_name, "device": str(model.device), "max_seq_length": 512,
              "candidate_k": 100, "rrf_constant": 60,
              "bm25_tokenizer": "saved E5 SentencePiece/Unigram",
              "limitations": ["Additional positives were mined from hybrid top-50; annotation pool favors hybrid.",
                              "Relevance is incomplete outside that pool; recall is against known positives, not all real positives.",
                              "Original positives retained, including two flagged reference issues.",
                              "Search times exclude model/index loading; dense timing includes first GPU batch warmup."],
              "runs": runs}
    (HERE / "retrieval_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
