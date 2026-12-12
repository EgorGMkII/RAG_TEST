"""Проверить формат/цитаты и собрать оценки. Смысловую проверку не заменяет."""

import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def main():
    manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf-8-sig'))
    pool=ROOT/'data/processed/rubq/sub_dev_seed42'
    source={(r['question_id'],r['paragraph_id']):r for r in map(json.loads,(pool/'annotation.jsonl').read_text(encoding='utf-8-sig').splitlines())}
    rows=[];issues=[];completed=[]
    for q in manifest['questions']:
        qid=q['question_id'];path=HERE/f'{qid}_result.json'
        if not path.exists():continue
        result=json.loads(path.read_text(encoding='utf-8-sig'))
        mapping=json.loads((HERE/f'{qid}_mapping.json').read_text(encoding='utf-8-sig'))
        if len(result['labels'])!=len(mapping):
            issues.append({'question_id':qid,'issue':'label count mismatch','actual':len(result['labels']),'expected':len(mapping)})
            continue
        completed.append(qid)
        for i,label in enumerate(result['labels'],1):
            m=mapping[str(i)];text=source[qid,m['paragraph_id']]['text']
            evidence=result.get('positive_evidence',{}).get(str(i),'')
            if label==1 and (not evidence or evidence not in text):
                issues.append({'question_id':qid,'candidate':i,'issue':'quote is not exact substring','evidence':evidence})
            rows.append({'question_id':qid,**m,'label':label,'evidence':evidence,
                         'reason':result.get('uncertain_reasons',{}).get(str(i),''),'text':text})
    summary={'completed_questions':len(completed),'total_questions':20,'judged_candidates':len(rows),
             'expected_candidates':sum(q['candidates'] for q in manifest['questions']),
             'positive_candidates':sum(r['label']==1 for r in rows),
             'negative_candidates':sum(r['label']==0 for r in rows),
             'uncertain_candidates':sum(r['label'] is None for r in rows),'format_issues':issues}
    for name,value in [('labels_merged.json',rows),('summary.json',summary)]:
        (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
