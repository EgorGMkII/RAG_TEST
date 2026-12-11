"""Запуск согласованного эксперимента из myenv, без изменения основного конфига."""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer
from transformers import set_seed

from rubq_train.config import TrainConfig
from rubq_train.lora import add_lora
from rubq_train.trainer import build_trainer, finish_training, load_training_data


def main():
    experiment = Path(__file__).resolve().parent / "weighted_v1"
    config = TrainConfig.from_json(experiment / "train_config.json")
    started = perf_counter()

    def status(phase, **extra):
        value = {"phase": phase, "pid": os.getpid(), "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                 "elapsed_seconds": perf_counter()-started, "output_dir": config.output_dir, **extra}
        (experiment / 'training_status.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
        print(json.dumps(value), flush=True)

    try:
        status('loading')
        train, validation, retrieval = load_training_data(config, ROOT)
        set_seed(config.seed)
        model = SentenceTransformer(config.model_name, device=config.device, local_files_only=True)
        model.max_seq_length = config.max_seq_length
        add_lora(model, rank=config.lora_rank, alpha=config.lora_alpha, dropout=config.lora_dropout)
        trainer = build_trainer(model, train, validation, retrieval, config, ROOT / config.output_dir)
        status('baseline')
        baseline = trainer.evaluate()
        print('BASELINE', json.dumps(baseline), flush=True)
        status('training', baseline_recall_at_10=baseline['eval_recall_at_10'])
        trainer.train()
        report = finish_training(trainer)
        previous = json.loads((ROOT / 'artifacts/training/e5-base-lora-r8-triplet-seed42-tb-01/report.json').read_text(encoding='utf-8'))
        comparison = {
            'baseline_recall_at_10': report['baseline']['metrics']['recall_at_10'],
            'new_best_recall_at_10': report['best_metric'],
            'previous_best_recall_at_10': previous['best_metric'],
            'new_best_epoch': report['best_validation']['epoch'],
            'new_best_mrr_at_10': report['best_validation']['metrics']['mrr_at_10'],
            'elapsed_seconds_including_baseline': perf_counter()-started,
            'validation_history': [{"epoch": r['epoch'], "recall_at_10": r['metrics']['recall_at_10'],
                                    "mrr_at_10": r['metrics']['mrr_at_10']} for r in report['validation_history']],
        }
        comparison['delta_vs_baseline'] = comparison['new_best_recall_at_10']-comparison['baseline_recall_at_10']
        comparison['delta_vs_previous_training'] = comparison['new_best_recall_at_10']-comparison['previous_best_recall_at_10']
        (ROOT / config.output_dir / 'comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
        status('completed', **comparison)
    except Exception as error:
        status('failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
