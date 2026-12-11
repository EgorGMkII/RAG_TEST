# sub_dev_40 — фиксированный набор для быстрых оценок retrieval

`dataset.json`: **40 вопросов, 178 позитивных пар**, полный корпус RuBQ из
**56 952 абзацев**. Корпус не копируется: `corpus_path` задан относительно корня
проекта. Все ID — строки, `qrels` содержит списки ID релевантных абзацев.

Это зафиксированная версия набора, на которой получены последние результаты:
Recall@10 E5-base dense — 0.8192, BM25 — 0.5179, гибрид RRF — 0.7765.
Вопросы и qrels при сохранении не менялись. В JSON оставлены только данные
оценки, путь к корпусу и его исходные хеши; старые qrels, подсказки ответов,
служебные статусы и история экспериментов находятся в архивных материалах scratch.

## Использование

Из корня проекта, с уже созданным `retriever`, работающим по полному корпусу:

```python
import json
from pathlib import Path
from rubq_eval.data import RuBQDataset
from rubq_eval.experiment import evaluate_retriever

saved = json.loads(Path("data/processed/rubq/sub_dev_40/dataset.json").read_text(encoding="utf-8"))
paragraphs = json.loads(Path(saved["corpus_path"]).read_text(encoding="utf-8"))
dataset = RuBQDataset(
    corpus={str(row["uid"]): row["text"] for row in paragraphs},
    queries=saved["queries"],
    qrels={qid: set(ids) for qid, ids in saved["qrels"].items()},
    split=saved["source_split"],
    statistics={},
    data_hashes=saved["data_hashes"],
)
result = evaluate_retriever(retriever=retriever, dataset=dataset, run_name="sub-dev-40")
result.metrics
```

## Происхождение и границы оценки

Из исходных dev-вопросов RuBQ сохранены 66 позитивных пар, добавлены 112.
Дополнения найдены GPT-6 Luna в top-50 гибрида E5-base + BM25, затем проверены
родительским агентом. Спорные новые пары не включены.

- Разметка модельная и неполная за пределами проверенного пула. Его формирование
  по гибридной выдаче даёт гибриду преимущество при сравнении.
- Исходные позитивы сохранены, в том числе два проблемных эталона: вопрос 6815
  о Нобелевской премии размечен абзацем о премии по экономике; вопрос 6652 об
  изобретении электрогенератора — описанием демонстрации машины Грамма. Эти
  вопросы входят в основные метрики, как и в предыдущем сравнении.
- Для стабильного сравнения запусков используйте эти же 40 вопросов и qrels.
  Изменение разметки потребует отдельной версии набора.

Материалы разметки: `scratch/annotation/top50_twenty` и
`scratch/annotation/top50_next_twenty`. Подробный результат оценки:
`scratch/annotation/top50_next_twenty/retrieval_report.md`.
