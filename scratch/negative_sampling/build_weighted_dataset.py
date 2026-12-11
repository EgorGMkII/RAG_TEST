"""Создать отдельный train с filtered-related weighted negatives. Validation не меняется."""

import copy
import json
import random
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer

from sampler_morph import related_candidates_morph, sample_weighted_negative


def dump(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    out = here / "weighted_v1"
    out.mkdir(exist_ok=False)
    started = perf_counter()
    config = {"model": "intfloat/multilingual-e5-base", "device": "cuda", "batch_size": 8,
              "max_seq_length": 512, "seed": 42, "review_seed": 2026,
              "weights": "max(cosine(query, candidate), 0)", "top_k": None,
              "query_prompt": "query: ", "document_prompt": "passage: ",
              "source": "data/processed/rubq/triplets_seed42.json", "validation": "unchanged",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "versions": {p: version(p) for p in ['torch','sentence-transformers','pymorphy3']}}
    dump(out / 'config.json', config)
    original = json.loads((root / config['source']).read_text(encoding='utf-8'))
    raw = json.loads((root / 'data/raw/rubq/RuBQ_2.0_test.json').read_text(encoding='utf-8'))
    questions = {str(q['uid']): q for q in raw}
    corpus = {str(p['uid']): p['text'] for p in json.loads(
        (root / 'data/raw/rubq/RuBQ_2.0_paragraphs.json').read_text(encoding='utf-8'))}
    positives = {q: set() for q in original['train']['question_ids']}
    for r in original['train']['triplets']:
        positives[r['question_id']].add(r['positive_id'])
    candidates = {}
    for i, q in enumerate(positives):
        candidates[q] = related_candidates_morph(questions[q], corpus, positives[q])
        if (i+1) % 100 == 0:
            print(f'Filtered {i+1}/{len(positives)} questions', flush=True)
    dump(out / 'candidates.json', candidates)
    qids = [q for q in positives if candidates[q]]
    docs = sorted({p for q in qids for p in set(candidates[q]) | positives[q]})
    filtering_seconds = perf_counter()-started
    print(f'Encoding {len(docs)} documents and {len(qids)} queries', flush=True)
    model = SentenceTransformer(config['model'], device=config['device'], local_files_only=True)
    model.max_seq_length = config['max_seq_length']
    dv = model.encode_document([corpus[p] for p in docs], prompt=config['document_prompt'],
                              batch_size=config['batch_size'], normalize_embeddings=True, show_progress_bar=True)
    qv = model.encode_query([questions[q]['question_text'] for q in qids], prompt=config['query_prompt'],
                           batch_size=config['batch_size'], normalize_embeddings=True, show_progress_bar=True)
    di = {p: i for i, p in enumerate(docs)}
    qi = {q: i for i, q in enumerate(qids)}
    scores = {q: {p: float(qv[qi[q]] @ dv[di[p]]) for p in candidates[q]} for q in qids}
    dump(out / 'candidate_scores.json', scores)
    rng = random.Random(config['seed'])
    triplets, diagnostics = [], []
    for old in original['train']['triplets']:
        q, pos = old['question_id'], old['positive_id']
        neg = sample_weighted_negative(candidates[q], scores.get(q, {}), rng)
        if neg is None:
            continue
        triplets.append({**old, 'negative_id': neg})
        assert neg not in positives[q]
        ordered = sorted(scores[q], key=lambda p: (-scores[q][p], p))
        s_pos = float(qv[qi[q]] @ dv[di[pos]])
        mean_random_score = float(np.mean(list(scores[q].values())))
        weights = np.maximum(np.array(list(scores[q].values())), 0)
        probs = weights/weights.sum()
        diagnostics.append({'question_id': q, 'positive_id': pos, 'negative_id': neg,
                            'positive_score': s_pos, 'negative_score': scores[q][neg],
                            'gap': s_pos-scores[q][neg], 'rank_in_pool': ordered.index(neg)+1,
                            'pool_size': len(ordered), 'selection_probability': max(scores[q][neg],0)/float(weights.sum()),
                            'expected_uniform_score': mean_random_score,
                            'expected_weighted_score': float(probs @ np.array(list(scores[q].values())))})
    kept = {t['question_id'] for t in triplets}
    prepared = copy.deepcopy(original)
    prepared['train'] = {'question_ids': [q for q in positives if q in kept], 'triplets': triplets}
    skipped = [q for q in positives if q not in kept]
    prepared['metadata']['negative_sampler'] = 'sample_weighted_negative (train only; original validation negatives)'
    prepared['metadata']['train_preparation'] = {
        'config': config, 'skipped_question_ids': skipped,
        'skipped_positive_pairs': len(original['train']['triplets'])-len(triplets)}
    assert prepared['validation'] == original['validation']
    assert not kept & set(original['validation']['question_ids'])
    dump(out / 'triplets.json', prepared)
    summary = {'train_questions': len(kept), 'train_triplets': len(triplets),
               'skipped_questions': len(skipped), 'skipped_pairs': len(original['train']['triplets'])-len(triplets),
               'validation_questions': len(original['validation']['question_ids']),
               'validation_triplets': len(original['validation']['triplets']),
               'validation_unchanged': True, 'encoded_documents': len(docs),
               'candidate_pairs': sum(map(len,candidates.values())),
               'mean_negative_score': float(np.mean([d['negative_score'] for d in diagnostics])),
               'expected_uniform_score': float(np.mean([d['expected_uniform_score'] for d in diagnostics])),
               'expected_weighted_score': float(np.mean([d['expected_weighted_score'] for d in diagnostics])),
               'mean_rank_in_pool': float(np.mean([d['rank_in_pool'] for d in diagnostics])),
               'active_margin_005': float(np.mean([d['gap'] < .05 for d in diagnostics])),
               'active_margin_020': float(np.mean([d['gap'] < .2 for d in diagnostics])),
               'filtering_seconds': filtering_seconds, 'total_seconds': perf_counter()-started}
    dump(out / 'summary.json', summary)
    dump(out / 'selected_scores.json', diagnostics)
    # Unbiased question sample; one of its generated triples selected at random.
    review_rng = random.Random(config['review_seed'])
    review_qids = review_rng.sample(prepared['train']['question_ids'], 30)
    review = []
    for q in review_qids:
        t = review_rng.choice([t for t in triplets if t['question_id']==q])
        d = next(d for d in diagnostics if all(d[k]==t[k] for k in ['question_id','positive_id','negative_id']))
        review.append({**d, 'question': questions[q]['question_text'], 'answer': questions[q]['answer_text'],
                       'positive_text': corpus[t['positive_id']], 'negative_text': corpus[t['negative_id']]})
    dump(out / 'review.json', review)
    lines = ['# Случайные 30 вопросов нового train\n\nSeed 2026. По одному реально сгенерированному триплету на вопрос.\n']
    for r in review:
        lines.append(f"## {r['question_id']}: {r['question']}\n\nОтвет: {r['answer']}\n\n"
                     f"Позитив {r['positive_id']}:\n\n{r['positive_text']}\n\n"
                     f"Кандидат {r['negative_id']} (cosine {r['negative_score']:.4f}, место {r['rank_in_pool']}/{r['pool_size']}):\n\n{r['negative_text']}\n")
    (out/'review.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
