"""Чистый BM25 на полном RuBQ dev: шесть токенизаций, без dense и обучения."""

import csv
import gc
import json
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from pymorphy3 import MorphAnalyzer
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, BertTokenizerFast

from scoring import PostingScorer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rubq_eval import load_rubq, compute_retrieval_metrics

OUT = Path(__file__).resolve().parent
MODES = ['words', 'words_stop', 'lemmas', 'lemmas_stop', 'wordpiece_mbert', 'sentencepiece_e5']


def tokenize(text):
    # Снимок прежней токенизации для воспроизводимости этого эксперимента.
    return re.findall(r"\w+", text.casefold().replace("ё", "е"))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


@lru_cache(maxsize=300_000)
def lemma(word):
    if not re.search('[а-я]', word):
        return word
    return MORPH.parse(word)[0].normal_form.replace('ё','е')


def tokenize_many(texts, mode, stops):
    if mode.startswith('wordpiece'):
        vocab = {token: i for i, token in enumerate((OUT/'assets/mbert_vocab.txt').read_text(encoding='utf-8').splitlines())}
        tokenizer = BertTokenizerFast(vocab=vocab, do_lower_case=False, model_max_length=10**9)
        assert type(tokenizer.backend_tokenizer.model).__name__ == 'WordPiece'
    elif mode.startswith('sentencepiece'):
        tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-base', local_files_only=True, model_max_length=10**9)
    else:
        result = []
        lemma_stops = {lemma(s) for s in stops} if mode=='lemmas_stop' else set()
        for text in texts:
            tokens = tokenize(text)
            if mode.endswith('_stop'):
                tokens = [t for t in tokens if t not in stops]
            if mode.startswith('lemmas'):
                tokens = [lemma(t) for t in tokens]
                tokens = [t for t in tokens if t not in lemma_stops]
            result.append(tokens)
        return result, {'algorithm': mode}
    result = []
    for start in range(0,len(texts),256):
        batch = [' '.join(t.casefold().replace('ё','е').split()) for t in texts[start:start+256]]
        result.extend(tokenizer(batch, add_special_tokens=False, truncation=False,
                                return_attention_mask=False, return_token_type_ids=False)['input_ids'])
    token_count = sum(map(len,result))
    return result, {'algorithm': type(tokenizer.backend_tokenizer.model).__name__,
                    'unknown_fraction': sum(row.count(tokenizer.unk_token_id) for row in result)/max(token_count,1)}


def main():
    data = load_rubq(ROOT/'data/raw/rubq',split='dev')
    ids = list(data.corpus)
    qids = [q for q in data.queries if data.qrels[q]]
    stops = set((OUT/'assets/russian_stopwords.txt').read_text(encoding='utf-8').splitlines())
    config = {'modes': MODES, 'corpus_documents': len(ids), 'queries':len(qids), 'split':'dev',
              'data_hashes':data.data_hashes, 'k1':1.5,'b':.75,'epsilon':.25,'top_k':100,
              'normalization':'casefold, ё→е; subwords: collapse whitespace; no truncation or prompts',
              'stopwords':'NLTK russian; lemmas_stop removes surface and lemmatized stopwords',
              'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'versions':{p:version(p) for p in ['rank-bm25','numpy','pymorphy3','transformers']}}
    dump(OUT/'config.json',config)
    summaries = []
    for mode in MODES:
        print('START',mode,flush=True)
        start = perf_counter()
        tokens, token_info = tokenize_many(list(data.corpus.values()),mode,stops)
        query_tokens, _ = tokenize_many([data.queries[q] for q in qids],mode,stops)
        tokenize_seconds = perf_counter()-start
        start = perf_counter()
        index = BM25Okapi(tokens,k1=1.5,b=.75,epsilon=.25)
        scorer = PostingScorer(index)
        build_seconds = perf_counter()-start
        # Проверяем ускоренный расчёт против библиотеки на полном корпусе.
        for query in query_tokens[:3]:
            scores, _ = scorer.score(query)
            np.testing.assert_allclose(scores,index.get_scores(query),atol=1e-12,rtol=1e-12)
        start = perf_counter()
        rankings, scores = {}, {}
        for q, query in zip(qids,query_tokens):
            positions, values = scorer.search(query,k=100)
            rankings[q] = [ids[i] for i in positions]
            scores[q] = values.tolist()
        search_seconds = perf_counter()-start
        measured = compute_retrieval_metrics(rankings,data.qrels)
        summary = {'mode':mode,**measured.metrics,'tokenize_seconds':tokenize_seconds,
                   'build_seconds':build_seconds,'search_seconds':search_seconds,
                   'vocabulary':len(index.idf),'average_doc_tokens':index.avgdl,
                   'empty_queries':sum(not t for t in query_tokens),**token_info}
        dump(OUT/f'{mode}.json',{'summary':summary,'rankings':rankings,'scores':scores,
                               'per_query':measured.per_query})
        summaries.append(summary)
        dump(OUT/'summary.json',summaries)
        print(json.dumps(summary),flush=True)
        del tokens,query_tokens,index,scorer,rankings,scores
        gc.collect()
    with (OUT/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
        fields = list(dict.fromkeys(k for row in summaries for k in row))
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(summaries)
    # Примеры, где леммы помогают/мешают по сравнению с текущей токенизацией.
    baseline=json.loads((OUT/'words.json').read_text(encoding='utf-8'))
    lemmatized=json.loads((OUT/'lemmas.json').read_text(encoding='utf-8'))
    changes=sorted(qids,key=lambda q:lemmatized['per_query'][q]['Recall@10']-baseline['per_query'][q]['Recall@10'])
    review=[]
    for q in changes[:5]+changes[-5:]:
        review.append({'question_id':q,'question':data.queries[q],
                       'delta_recall_at_10':lemmatized['per_query'][q]['Recall@10']-baseline['per_query'][q]['Recall@10'],
                       'positives':{p:data.corpus[p] for p in data.qrels[q]},
                       'words_top3':{p:data.corpus[p] for p in baseline['rankings'][q][:3]},
                       'lemmas_top3':{p:data.corpus[p] for p in lemmatized['rankings'][q][:3]}})
    dump(OUT/'review.json',review)
    print('COMPLETED',flush=True)


if __name__=='__main__':
    MORPH=MorphAnalyzer()
    main()
