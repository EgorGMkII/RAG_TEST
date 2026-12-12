# Экспериментальный контур обучения

`rubq_train` отделён от рабочего поиска. Он использует `rubq_eval` для загрузки
benchmark и оценки, а `indexing` — для построения индекса текущей модели.
Inference не требует PEFT, `datasets`, Trainer и TensorBoard.
Испытанное обучение уступило предобученной E5-base; результаты и ограничения
описаны в [исследовании данных](data_research.md#7-попытки-дообучения).

## Установка и данные

В рабочем `myenv` с PyTorch/CUDA:

```powershell
conda activate myenv
python -m pip install -e ".[training,notebook,test]"
python -m rubq_eval.download
```

Ноутбук `02_prepare_training_data.ipynb` собирает
`data/processed/rubq/triplets_seed42.json`. Исходный test служит источником
train/validation, dev используется для оценки. Все примеры одного вопроса
относятся к одному split. Два известных повтора вопросов объединены явно
в ноутбуке: `6512 → 274`, `6236 → 433`, с сохранением всех позитивов.

Подготовленные данные содержат ID, seed, хеши, списки вопросов и триплеты.
HF Dataset получается из них через `to_training_dataset` и содержит три
колонки в порядке `anchor`, `positive`, `negative`. Тексты хранятся без
префиксов E5; Trainer добавляет `query: ` и `passage: ` по колонкам.
Sampler — обычная заменяемая функция `(question_id, dataset, rng) -> paragraph_id`.
Исследовательский related-sampler остаётся в `research/scratch/negative_sampling`.

## Запуск

Откройте `research/notebooks/03_biencoder_training.ipynb` с ядром `myenv`. Конфиг:
`configs/train_e5_base_lora.json`, представление в коде — `TrainConfig`.
Используется `SentenceTransformerTrainer`, отдельного цикла оптимизации нет.

Настройки сохранённого запуска: E5-base на CUDA, 512 токенов, LoRA r=8 /
alpha=16 / dropout=0.05 для query/value, TripletLoss cosine margin=0.2,
6 эпох, batch=2, gradient accumulation=8, LR=1e-4, warmup=0.1,
weight decay=0.01, BF16 и gradient checkpointing.

Validation loss и полный retrieval-eval считаются на эпохах 0, 2, 4, 6.
На каждом retrieval-eval заново кодируется полный корпус текущими весами;
старый индекс для обновлённого encoder не используется.
Лучший обученный checkpoint выбирается по Recall@10, но может уступать
предобученному baseline — это нужно проверять отдельно.

Задавайте новый `run_name` и `output_dir` для следующего запуска: существующий
каталог не перезаписывается. Загрузка подготовленных данных сверяет хеши
исходников и отсутствие пересечения train/validation по вопросам.

## Логи и результаты

```powershell
tensorboard --logdir artifacts/training --port 6006
```

TensorBoard показывает training loss, learning rate, gradient norm,
validation loss и retrieval-метрики. Отключение: `report_to="none"`.
Локальный `history.jsonl` сохраняется независимо от TensorBoard.

В каталоге запуска: `config.json`, `training_args.json`, `run.json`,
`history.jsonl`, `validation/`, `report.json`, checkpoints и `best_model/`.
В Git включены JSON-отчёты; веса и события TensorBoard остаются локально.
Итоговая оценка на dev сохраняется отдельно в `final_dev.json`.

Сохранённая модель загружается через
`SentenceTransformer(".../best_model", device="cuda")`. LoRA-адаптер требует
исходную базовую модель в кеше или доступ к Hub. В рабочем retrieval сейчас
используется предобученная E5, а не эти адаптеры.
