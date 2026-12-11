# Оценка bi-encoder на RuBQ 2.0

## Рабочий поиск: начните отсюда

Пакет `retrieval` — контур инференса. Он не импортирует `rubq_eval`/`rubq_train`,
не загружает RuBQ и не требует разметки. Входной корпус — `dict[str, str]`:
стабильный ID документа → текст. Сейчас хранилище — локальный FAISS IndexFlatIP.

```python
from sentence_transformers import SentenceTransformer
from retrieval.config import EncoderConfig
from retrieval.encoder import Encoder
from retrieval.build import build_retriever, save_retriever, load_retriever

config = EncoderConfig(
    model_name="intfloat/multilingual-e5-base",
    max_seq_length=512,
    query_kwargs={"prompt": "query: "},
    document_kwargs={"prompt": "passage: "},
)
model = SentenceTransformer(config.model_name, device="cuda")
encoder = Encoder(model, config, batch_size=8, show_progress_bar=True)

# Отдельный этап подготовки: один раз закодировать документы и сохранить индекс.
corpus = {"p1": "Текст первого абзаца", "p2": "Текст второго абзаца"}
retriever = build_retriever(corpus, encoder, hybrid=False)
index_path = save_retriever(retriever)

# При старте сервиса загрузить индекс. Документы повторно не кодируются.
retriever = load_retriever(index_path, encoder)
hits = retriever.search("Вопрос пользователя", top_k=10)
for hit in hits:
    print(hit.document_id, hit.score, hit.text)
```

Модель, encoder и retriever создаются один раз при старте будущего API. При каждом
запросе вызывается только `search`. HTTP-эндпойнт пока не реализован. Выдача —
абзацы с ID и score, без генерации ответа.

Для гибридного поиска установите `python -m pip install -e ".[hybrid]"` и передайте
`hybrid=True` в `build_retriever`. BM25 использует ту же коллекцию ID и текстов.
Токенизация: SentencePiece/Unigram из локального кеша E5-base, нижний регистр,
ё→е, единые пробелы; без префиксов, специальных токенов и обрезания текста.
При построении BM25 частоты преобразуются в готовые веса обратного индекса.
На запросе остаются токенизация вопроса и сложение весов найденных документов.
Индексы dense/BM25 запрашивают по `candidate_k` документов (по умолчанию 100).
Затем выдачи объединяются через **RRF** с константой 60, повторы ID удаляются,
объединённый список ограничивается до `candidate_k`. Если `top_k` больше,
пул расширяется до `top_k`. Итоговая выдача обрезается только после реранкера.
Формула RRF: сумма `1 / (60 + rank)` по спискам, позиции начинаются с 1.
Основание: [описание RRF](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion).
Для BM25 используется [rank-bm25](https://github.com/dorianbrown/rank_bm25).

Необязательный реранкер передаётся как `reranker=rerank`, где
`rerank(question: str, hits: list[SearchHit]) -> list[SearchHit]` возвращает
кандидатов в новом порядке с новыми score. Подходит функция либо метод
`reranker.rerank`. Отдельной модели реранкера и её скачивания в проекте пока нет.
Score в dense — cosine, в hybrid — RRF, после реранкера определяется им;
это разные шкалы, не вероятность правильного ответа.

Сохранённый каталог содержит FAISS, отображение позиций в ID, тексты и настройки
encoder. При загрузке проверяются целостность и совместимость настроек: модель,
префиксы, max_seq_length, автоматические prompts. BM25 сохраняется в подкаталоге
`bm25` вместе со своим токенизатором; загружаются готовые веса, без повторного
разбора корпуса. Отдельно: `bm25.save(path)` и `BM25Index.load(path, corpus)`.
Реранкер и веса encoder не сериализуются:
их нужно явно передать при запуске. Каталог индекса всегда новый; существующий
не перезаписывается.

Оценка использует тот же пакетный поиск:

```python
from rubq_eval import evaluate_retriever

result = evaluate_retriever(
    retriever=retriever, dataset=dataset, run_name="e5-base-hybrid",
)
print(result.metrics)
```

Внутри `retriever.search_many(questions, top_k=50)` вызывается один раз, а метрики
считаются по ID выдачи и qrels. Это оценивает весь подключённый поиск, включая
BM25/RRF и реранкер. Прежний `evaluate_biencoder` сохранён для ноутбуков/train:
он строит dense Retriever и вызывает эту же оценку.

Код читать в порядке `retriever.py` → `build.py` → `encoder.py`/`index.py`.
Готовый пример оценки существующего E5-base индекса: `notebooks/04_retriever_evaluation.ipynb`.
`bm25.py` и `fusion.py` содержат отдельные короткие стадии гибридного поиска;
`types.py` — формат выдачи, `config.py` — настройки encoder, `files.py` — запись файлов.
В `rubq_eval` остались данные RuBQ, метрики, отчёты и запуск оценки.
Старые `rubq_eval.embeddings`/`rubq_eval.index` только переэкспортируют функции:
дублирующихся реализаций нет. `datasets`, PEFT, Trainer-логирование устанавливаются
через extra `training`; зависимость `datasets` убрана из обязательного инференса.

## Подготовка к дообучению

Отдельный пакет `rubq_train` собирает триплеты без обучения и без скачивания моделей.
Запустите `notebooks/02_prepare_training_data.ipynb` в ядре **myenv**. Пакеты
`rubq_eval` и `rubq_train` устанавливаются вместе, зависимость `datasets` указана
в `pyproject.toml`.

```python
import json
from pathlib import Path
from rubq_eval import load_rubq
from rubq_train import to_training_dataset

source = load_rubq("data/raw/rubq", split="test")
prepared = json.loads(Path("data/processed/rubq/triplets_seed42.json").read_text(encoding="utf-8"))
train_dataset = to_training_dataset(source, prepared["train"]["triplets"])
```

Два известных повтора явно исправлены в ноутбуке подготовки с сохранением первого ID
и объединением позитивов; универсального дедупликатора нет, исходные JSON не изменяются.
В подготовленных данных удалены
`6512 → 274` и `6236 → 433`: остаются 1692 размеченных вопроса и 2845 позитивных пар.
636 вопросов без разметки не участвуют в split. С seed=42 получаем 1353 вопроса /
2273 тройки в train и 339 вопросов / 572 тройки в validation. Исходный dev используем
для итоговой оценки; он уже использовался при сравнении исходных моделей и не является
ранее не просмотренным тестом.

Sampler — обычная функция `(question_id, dataset, rng) -> paragraph_id`.
Начальный вариант равномерно выбирает из корпуса, исключая все известные позитивы
и их точные текстовые дубликаты. Это не гарантирует отсутствия ложных негативов.
Все позитивы используются, один негатив выбирается на пару; порядок и результат
воспроизводятся при неизменных данных и seed.

HF Dataset содержит только `anchor`, `positive`, `negative` именно в этом порядке,
без ID и префиксов E5. При обучении префиксы нужно будет задать через Trainer.
Отдельная ячейка сохраняет `data/processed/rubq/triplets_seed42.json`: настройки,
хеши исходников, удалённые дубли, статистику, ID вопросов и тройки для обоих split.
Для другой стратегии/seed используйте отдельное имя файла. Загрузка сохранённых
троек: `json.loads(path.read_text(encoding="utf-8"))`; для восстановления текстов
загрузите тот же исходный корпус и примените `to_training_dataset`.

## Обучение с LoRA

Запускайте `notebooks/03_biencoder_training.ipynb` в **myenv**. Все настройки —
в `configs/train_e5_base_lora.json`, типизированное представление — `TrainConfig`.
Для установки зависимостей в активированном окружении:

```powershell
conda activate myenv
python -m pip install -e ".[training,notebook,test]"
```

Требуется sentence-transformers **5.7+**: установленная ранее 5.1.2 несовместима
с Transformers 5.19 при логировании Trainer. Проверено в myenv с 5.7.0; PyTorch
с CUDA не заменяется. Остальные версии фиксируются в отчёте каждого запуска.
Gradient checkpointing включается напрямую через API SentenceTransformer для
совместимости с Transformers 5.19; его фактическое состояние есть в `run.json`.
Поэтому флаг автоматического включения в `training_args.json` остаётся false.

По умолчанию: E5-base на CUDA, 512 токенов, LoRA r=8 / alpha=16 / dropout=0.05
для query/value, cosine TripletLoss с margin=0.2, 6 эпох, batch 2 с накоплением 8,
learning rate 1e-4, BF16, gradient checkpointing. Для E5-large измените модель,
имя и каталог запуска; batch подбирается отдельно по памяти.

`load_training_data` читает сохранённые тройки и проверяет хеши исходников.
Негативы и split повторно не выбираются. Validation-qrels собираются из сохранённых
позитивных ID, поэтому разовые исправления дублей не нужно повторять при обучении.
Validation-объект содержит только 339 вопросов и общий полный корпус в RAM.

`add_lora` в отдельном модуле добавляет PEFT-адаптер в созданный SentenceTransformer.
`build_trainer` создаёт готовый SentenceTransformerTrainer, `finish_training`
сохраняет выбранный им лучший checkpoint. Своего цикла оптимизации и DataLoader нет.
Префиксы E5 назначаются один раз через training arguments по колонкам.

До обучения выполняется baseline validation. Полная validation loss и retrieval-оценка —
на эпохах 2, 4, 6 и на последней при изменении длительности. Каждый раз заново
кодируется весь корпус и строится временный FAISS; старые индексы не накапливаются.
Лучший обученный checkpoint выбирается по **validation Recall@10**, затем загружается
в модель. Baseline служит сравнением и не участвует в выборе обученного checkpoint.
Исходный dev оценивается только отдельной финальной ячейкой.

TensorBoard записывает loss, learning rate, gradient norm и validation-метрики
локально в `output_dir/tensorboard`. Ключи и авторизация не нужны.
В терминале VS Code с активным **myenv**, из корня проекта:

```powershell
python -m tensorboard.main --logdir artifacts/training --host 127.0.0.1 --port 6006
```

Откройте http://localhost:6006 для просмотра графиков во время обучения.
`train/loss` записывается каждые `logging_steps` шагов; `eval/loss` и
`eval/recall_at_10` — при валидации. Локальный `history.jsonl` сохраняется всегда.
Для отключения TensorBoard установите `report_to="none"`.

Выбирайте новый `output_dir` для каждого запуска: существующий каталог обучения
не перезаписывается. В нём сохраняются:

- `config.json`, `training_args.json`, `run.json`: использованный конфиг, фактические
  аргументы Trainer, версии, хеши данных и количество обучаемых параметров;
- `history.jsonl`: loss, learning rate, gradient norm каждые 10 шагов оптимизатора
  и validation-метрики с epoch/global step;
- `validation/`: подробные отчёты baseline и последующих retrieval-проверок;
- checkpoints с состоянием обучения и `best_model/` с адаптером и конфигурацией ST;
- `report.json`: baseline, выбранный checkpoint, история валидации и итог обучения.

Модель восстанавливается через `SentenceTransformer(".../best_model", device="cuda")`.
Адаптер требует исходную базовую модель, которая должна быть доступна в HF-кэше
или загружаться из Hub. Отчёт итоговой оценки сохраняется отдельно в `final_dev.json`.
Полноценное обучение E5 при разработке не запускается: тесты используют маленькую
локальную BERT без скачивания весов и проверяет запись TensorBoard-метрик.
Графики из `history.jsonl` также есть в ноутбуке.

Контур принимает **созданный пользователем SentenceTransformer**, кодирует исходные
абзацы и размеченные вопросы, строит точный локальный `faiss.IndexFlatIP` по **всему
корпусу**, возвращает Recall@k, HitRate@k, MRR@k и результаты отдельных запросов.
Скачивание данных и сохранение результатов выполняются только по явному вызову.

## Установка и запуск

Python 3.10+; в PowerShell из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook,test]"
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3 --display-name "Python (RuBQ .venv)"
.\.venv\Scripts\python.exe -m jupyterlab
```

Откройте `notebooks/01_biencoder_evaluation.ipynb` и последовательно выполните
ячейки. Используйте ядро из того же окружения. Ноутбук можно запускать из корня
проекта или `notebooks/`: первая ячейка находит корень по `pyproject.toml` и пакету.
Существующий `explore.ipynb` сохранён без изменений.

```python
from sentence_transformers import SentenceTransformer
from rubq_eval import download_rubq, load_rubq, evaluate_biencoder

# Отдельный явный шаг; корректные локальные файлы не скачиваются повторно.
download_rubq("data/raw/rubq")
dataset = load_rubq("data/raw/rubq", split="dev")

model_name = "intfloat/multilingual-e5-base"
device = "cuda"  # Для запуска на CPU явно укажите "cpu"
model = SentenceTransformer(model_name, device=device)
result = evaluate_biencoder(
    model=model,
    dataset=dataset,
    run_name=model_name,
    k_values=(1, 5, 10, 20, 50),
    batch_size=32,
    query_encode_kwargs={"prompt": "query: "},
    document_encode_kwargs={"prompt": "passage: "},
)
print(result.metrics)
print(result.per_query)  # вопрос, релевантные ID, метрики
print(result.rankings)   # question_id -> упорядоченные paragraph_id
print(result.scores)     # question_id -> scores в том же порядке
print(result.statistics)
print(result.metadata)
```

В ноутбуке модель по умолчанию создаётся на NVIDIA GPU (`device="cuda"`).
Кодирование запросов и документов выполняется на устройстве переданной модели.
Нужен PyTorch с поддержкой CUDA; автоматического перехода на CPU нет.
Для CPU задайте `device="cpu"`. NumPy-эмбеддинги и локальный FAISS-индекс остаются в RAM.

Параметры prompt в примере относятся к E5. Для другой модели выберите их по её
model card. Передавайте либо `prompt`, либо `prompt_name`. Тексты вручную не меняются:
SentenceTransformer добавляет prompt один раз. Для запросов явно вызывается
`model.encode_query`, для документов — `model.encode_document`; эти методы
доступны в используемой sentence-transformers 5.x и выбирают маршруты Router.
`{}` оставляет автоматический выбор prompt модели; `{"prompt": ""}` отключает
добавление prompt. По имени модели префиксы не определяются.
Общий `batch_size` относится только к инференсу; в kwargs его можно задать отдельно
для запросов и документов. Параметры baseline фиксированы в `embeddings.py`:
`convert_to_numpy=True`, `convert_to_tensor=False`, `normalize_embeddings=True`,
`precision="float32"`, `output_value="sentence_embedding"`. Эти значения имеют
приоритет над одноимёнными ключами в kwargs, без дополнительных проверок.

`prompt` здесь — текстовый префикс перед входом encoder, а не диалог с LLM.
Например, для E5 вызов `encode_query(["Как вернуть товар?"], prompt="query: ")`
передаёт tokenizer строку `"query: Как вернуть товар?"`. `prompt_name` выбирает
готовый префикс из `model.prompts`. Для другой модели префикс может быть иным
или не требоваться вовсе.

`document_vectors` — матрица всего корпуса формы `(число_абзацев, размерность)`.
Для текущего корпуса и E5-base это `(56952, 768)`. Порции `batch_size` используются
при кодировании, затем векторы всех абзацев находятся в одной матрице и индексе.

## Данные и разметка

Источник — [RuBQ 2.0](https://github.com/vladislavneon/RuBQ/tree/master/RuBQ_2.0),
поля разметки описаны в
[спецификации](https://github.com/vladislavneon/RuBQ/blob/master/RuBQ_2.0/specification_v2.0.md).
Загруженные оригиналы находятся в `data/raw/rubq/`; URL, размер и SHA-256 — в
`manifest.json`. Скачивание использует timeout, HTTP-проверку, проверку JSON и
атомарную замену файла. Можно также вызвать `python -m rubq_eval.download`;
`--force` явно обновляет файлы. При загрузке dataset проверяется manifest.

Фактическая структура: корпус — массив `{uid, ru_wiki_pageid, text}`, dev/test —
массивы с `uid`, `question_text`, `paragraphs_uids.with_answer` и `all_related`.
В qrels попадает **только with_answer**, поля `value`/`all_related` не используются.
ID приводятся к `str`, исходные значения сохраняются; позиции в FAISS служат
только внутренними адресами и переводятся обратно через упорядоченный список ID.
Тег `no_answer` не влияет на отбор запросов.

Проверенный локальный снимок:

| Показатель | Значение |
| --- | ---: |
| Абзацев | 56 952 |
| Размер исходного корпуса, байт | 51 158 366 |
| Всего dev-вопросов | 580 |
| Dev с непустым with_answer | 444 |
| Исключены из метрик | 136 |
| Пустых текстов / дубликатов ID в корпусе и dev | 0 / 0 |
| Групп одинаковых текстов корпуса | 86 |
| Дополнительных записей в этих группах | 126 |

Длины абзацев в символах: min=1, p50=343, p90=924, p95=1173, p99=1877,
max=11010. Полная диагностика символов, слов и повторов — `dataset.statistics`.
Короткие тексты и одинаковые тексты с разными ID сохранены. Пустые тексты,
дубликаты ID или отсутствующие релевантные ID останавливают подготовку с
`DataValidationError`; подробности доступны в `exception.report`.

Test скачан (2330 вопросов), но ноутбук и проверка качества используют dev.
Не используйте test для выбора моделей и параметров.

## Метрики без модели и индекса

```python
from rubq_eval import compute_retrieval_metrics

measured = compute_retrieval_metrics(
    rankings={"q1": ["other", "p42", "p9"], "q2": []},
    qrels={"q1": {"p42", "p9"}, "q2": {"p9"}, "q3": set()},
    k_values=(1, 5, 10, 20, 50),
)
print(measured.metrics, measured.per_query, measured.statistics)
```

Модуль метрик использует только стандартную библиотеку. Входные ID — строки,
rankings — уникальные ID в порядке выдачи. Среднее считается по всем непустым
qrels; отсутствующая или пустая выдача даёт нули. Пустая разметка исключается
и учитывается в статистике. Если размеченных запросов нет, функция выдаёт ошибку,
поскольку среднее не определено. Recall делит число попаданий на **все** релевантные
ID, HitRate проверяет хотя бы одно попадание, MRR использует обратный ранг первого
попадания (с 1). Все функции поддерживают несколько релевантных документов.
`k_values: tuple[int, ...]` — непустой кортеж положительных целых чисел;
это условие вызова, отдельной runtime-проверки `k` нет. Аннотации типов помогают
редактору и статическому анализатору, но не проверяют значения при исполнении.

## Сохранение и отдельные компоненты

```python
from rubq_eval import save_results_json, save_results_csv
from rubq_eval.index import save_index, load_index

save_results_json(result, "artifacts/runs/e5-dev-01/result.json")
save_results_csv(result, "artifacts/runs/e5-dev-01")
index_dir = save_index(result.index, "artifacts/indexes")
restored = load_index(index_dir, expected_model_key=result.metadata["run_name"])
```

JSON содержит метрики, выдачу, scores, статистику и метаданные: имя запуска,
класс модели, split, параметры и методы кодирования, prompt-конфигурацию модели,
размерность, фактическую max_seq_length, хеши исходников, версии библиотек и время
кодирования документов/запросов, построения индекса и поиска. CSV создаёт
`summary.csv`, `per_query.csv`, `rankings.csv`; полные метаданные сохраняются в JSON.
Каталог результатов выбирайте отдельный для каждого запуска: повторное сохранение
в тот же каталог заменяет файлы отчёта. Индекс сохраняется в **новый уникальный**
каталог с именем запуска и UUID, бинарным FAISS и metadata с упорядоченными ID;
загрузка проверяет модель, SHA-256, тип, размер и размерность индекса.
`run_name` должен однозначно обозначать модель и её конфигурацию.

Ответственность модулей:

- `download.py`, `data.py`: исходники, manifest, валидация и подготовка RuBQ;
- `embeddings.py`: переданная модель, параметры кодирования, проверка и нормализация;
- `index.py`: `build_index`, `search_index`, `save_index`, `load_index`;
- `metrics.py`: только вычисления по готовым ID;
- `experiment.py`: связанный запуск и явный экспорт;
- ноутбук: выбор модели, отображение ошибок, таблица нескольких запусков.

Для чтения кода начните с `evaluate_biencoder` в `experiment.py`: получение
эмбеддингов → построение индекса → поиск → расчёт метрик → оформление отчёта.
Публичный сценарий из ноутбука не изменён.

Проверки выполняются там, где появляются данные: `load_rubq`/`prepare_rubq`
проверяют исходники, `encode_texts` проверяет и нормализует выход модели,
`load_index` проверяет файлы сохранённого индекса. Внутренние шаги доверяют
результатам предыдущих шагов. При отдельном вызове `build_index`/`search_index`
передавайте подготовленные эмбеддинги из `encode_texts` и ID в том же порядке;
они повторно не проверяют типы, конечность и нормы всех векторов.

В штатном запуске ID не расходятся: индекс и список сохраняются вместе.
Загрузка обнаруживает другой model_key, изменённый бинарный файл, повторные ID
и несовпадение числа записей. Произвольную перестановку ID в metadata при той же
длине списка она не обнаруживает; содержимое metadata вручную менять не следует.

## Проверки и ограничения

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Тесты используют вручную проверяемые rankings, временные файлы, подставной encoder
и настоящий FAISS; веса не скачиваются. Проверяются множественные релевантные ID,
нули при отсутствии выдачи, исключение пустых qrels, `no_answer`, ошибки данных,
исходные ID вместо позиций, нормализация, разделение query/document, сохранение
и загрузка, атомарность скачивания. Метрики подставной модели служат только тестом
корректности контура и не являются результатом оценки реального bi-encoder.

API проверяется на установленной версии sentence-transformers без загрузки модели.
Локально проверены sentence-transformers 5.7.0 и faiss-cpu 1.16.1;
валидированы структура/синтаксис ноутбука и его ячейки с тестовым encoder.
Полноценная оценка реальной модели выполняется отдельно в ноутбуке. Все эмбеддинги
и индекс находятся в памяти; используется точный поиск без ANN и без порционного
умножения матриц. Модель может обрезать длинные тексты по max_seq_length (в токенах);
статистика длины в символах/словах не измеряет число обрезанных текстов.
Равные scores упорядочивает FAISS. Релевантность ограничена исходной with_answer;
одинаковый текст под другим ID не добавляется в qrels автоматически.

## Быстрая оценка на 40 вопросах

Фиксированный [sub_dev_40](data/processed/rubq/sub_dev_40/README.md) содержит
40 dev-вопросов и дополненную разметку из 178 позитивных пар. Поиск выполняется
по полному корпусу RuBQ. Данные: `data/processed/rubq/sub_dev_40/dataset.json`;
пример загрузки и ограничения описаны в README набора.
