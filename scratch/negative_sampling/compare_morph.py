"""Те же 20 train-вопросов: exact/morph и random/query/positive выбор. Без обучения."""

import json
import random
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from sampler import related_candidates
from sampler_morph import related_candidates_morph, sample_scored_negative


def main():
    out = Path(__file__).resolve().parent
    root = out.parents[1]
    prepared = json.loads((root / "data/processed/rubq/triplets_seed42.json").read_text(encoding="utf-8"))
    questions = {str(q['uid']): q for q in json.loads((root / 'data/raw/rubq/RuBQ_2.0_test.json').read_text(encoding='utf-8'))}
    corpus = {str(p['uid']): p['text'] for p in json.loads((root / 'data/raw/rubq/RuBQ_2.0_paragraphs.json').read_text(encoding='utf-8'))}
    positives = {q: set() for q in prepared['train']['question_ids']}
    for r in prepared['train']['triplets']:
        positives[r['question_id']].add(r['positive_id'])
    qids = random.Random(2026).sample(list(positives), 20)
    exact = {q: related_candidates(questions[q], corpus, positives[q]) for q in qids}
    morph = {q: related_candidates_morph(questions[q], corpus, positives[q]) for q in qids}
    docs = sorted({p for q in qids for p in set(exact[q]) | set(morph[q]) | positives[q]})
    print(f'{len(qids)} queries, {len(docs)} documents', flush=True)
    model = SentenceTransformer('intfloat/multilingual-e5-base', device='cuda', local_files_only=True)
    model.max_seq_length = 512
    dv = model.encode_document([corpus[p] for p in docs], prompt='passage: ', batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    qv = model.encode_query([questions[q]['question_text'] for q in qids], prompt='query: ', batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    di = {p: i for i, p in enumerate(docs)}
    rngs = {m: random.Random(42) for m in ['random', 'query_top1', 'query_top5', 'positive_top1', 'positive_top5']}
    rows = []
    for i, q in enumerate(qids):
        qs = {p: float(qv[i] @ dv[di[p]]) for p in morph[q]}
        ps = {p: max(float(dv[di[pos]] @ dv[di[p]]) for pos in positives[q]) for p in morph[q]}
        positive_query_scores = [float(qv[i] @ dv[di[p]]) for p in positives[q]]
        selections = {}
        for method, rng in rngs.items():
            scores = ps if method.startswith('positive') else qs
            n = sample_scored_negative(morph[q], scores, rng, method=method.split('_')[-1])
            selections[method] = None if n is None else {
                'id': n, 'text': corpus[n], 'query_score': qs[n], 'positive_score': ps[n],
                'query_rank_in_pool': sorted(qs, key=lambda p: (-qs[p], p)).index(n)+1,
                'mean_gap': float(np.mean(positive_query_scores))-qs[n],
                'active_fraction_margin_005': float(np.mean([s-qs[n] < .05 for s in positive_query_scores]))}
        rows.append({'question_id': q, 'question': questions[q]['question_text'], 'answer': questions[q]['answer_text'],
                     'exact_count': len(exact[q]), 'morph_count': len(morph[q]),
                     'removed_by_morph': sorted(set(exact[q])-set(morph[q])),
                     'added_by_morph': sorted(set(morph[q])-set(exact[q])),
                     'positives': {p: corpus[p] for p in sorted(positives[q])}, 'selections': selections})
    summary = {}
    for method in rngs:
        selected = [r['selections'][method] for r in rows if r['selections'][method] is not None]
        summary[method] = {'selected_questions': len(selected), 'skipped_questions': len(rows)-len(selected),
                           **{key: float(np.mean([s[key] for s in selected])) for key in
                              ['query_score','positive_score','query_rank_in_pool','mean_gap','active_fraction_margin_005']}}
    result = {'model': 'intfloat/multilingual-e5-base', 'query_seed': 2026, 'sampler_seed': 42,
              'max_seq_length': 512, 'train_only': True, 'summary': summary, 'rows': rows}
    (out/'morph_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines = ['# Лемматизация и отбор по сходству: 20 train-вопросов\n\nЭто кандидаты, не подтверждённые негативы. Без обучения.\n']
    for r in rows:
        lines.append(f"## {r['question_id']}: {r['question']}\n\nОтвет: {r['answer']}\n\nExact: {r['exact_count']}, morph: {r['morph_count']}.\n")
        for method, s in r['selections'].items():
            lines.append(f"### {method}\n\n" + ('Нет кандидата — пропуск.\n' if s is None else
                         f"ID {s['id']}, cosine к вопросу {s['query_score']:.4f}, к позитиву {s['positive_score']:.4f}.\n\n{s['text']}\n"))
    (out/'morph_examples.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
