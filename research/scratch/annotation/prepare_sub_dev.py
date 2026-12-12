"""50 случайных dev-вопросов и top-100 hybrid-кандидатов для дополнительной разметки."""

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer

from retrieval.bm25 import BM25Index
from retrieval.config import EncoderConfig
from retrieval.encoder import Encoder
from retrieval.faiss import load_index
from retrieval.retriever import Retriever
from rubq_eval import load_rubq


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    out = ROOT / "data/processed/rubq/sub_dev_seed42"
    out.mkdir(parents=True, exist_ok=False)
    dataset = load_rubq(ROOT / "data/raw/rubq", split="dev")
    raw = json.loads((ROOT / "data/raw/rubq/RuBQ_2.0_dev.json").read_text(encoding="utf-8"))
    questions = {str(q["uid"]): q for q in raw}
    qids = random.Random(42).sample([q for q in dataset.queries if dataset.qrels[q]], 50)
    config = EncoderConfig("intfloat/multilingual-e5-base", max_seq_length=512,
                           query_kwargs={"prompt": "query: "}, document_kwargs={"prompt": "passage: "})
    model = SentenceTransformer(config.model_name, device="cuda", local_files_only=True)
    encoder = Encoder(model, config, batch_size=32, show_progress_bar=True)
    index = load_index(ROOT / "artifacts/indexes/intfloat-multilingual-e5-base-c9429912a2034fd38434c17bbe4e41aa",
                       expected_model_key=config.model_name)
    bm25 = BM25Index.load(ROOT / "artifacts/indexes/bm25-e5-tokenizer", dataset.corpus)
    retriever = Retriever(encoder, index, dataset.corpus, bm25=bm25, candidate_k=100, rrf_constant=60)
    results = retriever.search_many([dataset.queries[q] for q in qids], top_k=100)
    assert len(results) == 50 and all(len(hits) == 100 for hits in results)
    assert all(len({hit.document_id for hit in hits}) == 100 for hits in results)
    write_json(out / "sub_dev.json", {
        "source_split": "dev", "question_seed": 42,
        "corpus_path": "data/raw/rubq/RuBQ_2.0_paragraphs.json",
        "corpus_documents": len(dataset.corpus), "data_hashes": dataset.data_hashes,
        "queries": {q: dataset.queries[q] for q in qids},
        "reference_answers": {q: questions[q]["answer_text"] for q in qids},
        "original_qrels": {q: sorted(dataset.qrels[q]) for q in qids},
    })
    # Ранги и score отделены от файла разметчика.
    write_json(out / "rankings.json", {
        q: [{"paragraph_id": hit.document_id, "rank": rank, "score": hit.score}
            for rank, hit in enumerate(hits, 1)] for q, hits in zip(qids, results)
    })
    rows = [{"question_id": q, "question": dataset.queries[q],
             "reference_answer": questions[q]["answer_text"],
             "paragraph_id": hit.document_id, "text": hit.text, "label": None, "comment": ""}
            for q, hits in zip(qids, results) for hit in hits]
    random.Random(43).shuffle(rows)
    with (out / "annotation.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    found = {q: {hit.document_id for hit in hits} for q, hits in zip(qids, results)}
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "questions": 50, "corpus_documents": len(dataset.corpus), "pairs_to_judge": len(rows),
        "unique_paragraphs": len({r["paragraph_id"] for r in rows}),
        "model": config.model_name, "max_seq_length": 512, "query_prompt": "query: ",
        "document_prompt": "passage: ", "bm25_tokenizer": "E5 SentencePiece/Unigram",
        "candidate_k_per_branch": 100, "hybrid_top_k": 100, "rrf_constant": 60,
        "question_seed": 42, "annotation_shuffle_seed": 43,
        "original_positive_pairs": sum(len(dataset.qrels[q]) for q in qids),
        "original_positive_pairs_in_pool": sum(len(dataset.qrels[q] & found[q]) for q in qids),
        "all_candidates_unjudged": True, "global_relevance_complete": False,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
