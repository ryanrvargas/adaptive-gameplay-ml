"""Run the four quickplay baselines on the earlier data only (E05)."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean, stdev
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from gameplay_ml.prepare_quickplay import (AUDIT_PATH, HOUR_US, LEVEL_FEATURES, TARGET,
                                           digest, fold_details, load_split, summarize)
from gameplay_ml.train_baselines import METRICS, SEED, models, score_predictions


def check_training(split_dir, audit_path=AUDIT_PATH):
    # Never open test.csv during model selection.
    expected = json.loads(audit_path.read_text(encoding='utf-8'))
    summary = json.loads((split_dir / 'split_summary.json').read_text(encoding='utf-8'))
    train_path = split_dir / 'train.csv'
    if (summary['source_sha256'] != expected['export_sha256'] or
            summary['test_boundary_us'] != expected['quickplay']['split']['boundary_us'] or
            summary['train_csv_sha256'] != digest(train_path) or
            summary['features'] != LEVEL_FEATURES or summary['target'] != TARGET or
            summary['label_window_us'] != HOUR_US):
        raise ValueError('Training split does not match our audit or summary.')
    train = load_split(train_path)
    boundary = summary['test_boundary_us']
    if (not train or train[-1]['start_us'] + HOUR_US > boundary or
            summary['train'] != summarize(train)):
        raise ValueError('Training labels overlap the test period or counts changed.')
    folds = fold_details(train, boundary)
    if folds != summary['folds']:
        raise ValueError('Validation folds changed.')
    for fold, archived in zip(folds, expected['quickplay']['proposed_validation_folds'], strict=True):
        if any(fold[key] != value for key, value in archived.items()):
            raise ValueError('Fold no longer matches the audited protocol.')
    return train, summary


def compare_models(train, folds):
    # Reuse E01's four fixed model settings and the same threshold and metrics.
    X = np.array([[row[name] for name in LEVEL_FEATURES] for row in train], dtype=float)
    y = np.array([row[TARGET] for row in train], dtype=int)
    results = []
    for fold in folds:
        end, start, stop = (fold[key] for key in ('train_end', 'validation_start', 'validation_end'))
        for name, model, _ in models():
            # A fresh model (and scaler for LR) for each chronological fold.
            with threadpool_limits(limits=1):
                began = perf_counter()
                model.fit(X[:end], y[:end])
                fit_seconds = perf_counter() - began
                began = perf_counter()
                probabilities = model.predict_proba(X[start:stop])[:, 1]
                predict_seconds = perf_counter() - began
            scores = score_predictions(y[start:stop], probabilities)
            results.append({'model': name, 'fold': fold['fold'], 'train_rows': end,
                            'validation_rows': stop - start, 'validation_loss_rate': float(y[start:stop].mean()),
                            'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds, **scores})
            print(f"{name:20s} fold {fold['fold']}: AP={scores['average_precision']:.4f} "
                  f"fit={fit_seconds:.2f}s", flush=True)
    comparisons = []
    for name, _, _ in models():
        item = {'model': name}
        model_rows = [row for row in results if row['model'] == name]
        for metric in [*METRICS, 'fit_seconds', 'predict_seconds']:
            values = [row[metric] for row in model_rows]
            item[metric + '_mean'] = mean(values)
            item[metric + '_std'] = stdev(values) if len(values) > 1 else 0.0
        comparisons.append(item)
    comparisons.sort(key=lambda row: row['average_precision_mean'], reverse=True)
    return results, comparisons


def run_baselines(split_dir, output, audit_path=AUDIT_PATH):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    began = perf_counter()
    train, summary = check_training(split_dir, audit_path)
    results, comparisons = compare_models(train, summary['folds'])
    elapsed = perf_counter() - began
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in [('fold_metrics.csv', results), ('model_comparison.csv', comparisons)]:
        with (output / filename).open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    metadata = {'experiment': 'E05_quickplay_untuned_baselines',
                'run_utc': datetime.now(timezone.utc).isoformat(),
                'python': platform.python_version(), 'platform': platform.platform(),
                'packages': {name: version(name) for name in
                             ['numpy', 'scipy', 'scikit-learn', 'xgboost', 'threadpoolctl']},
                'seed': SEED, 'cpu_threads': 1, 'source_sha256': summary['source_sha256'],
                'train_csv_sha256': summary['train_csv_sha256'], 'features': LEVEL_FEATURES,
                'target': TARGET, 'positive_label': 'matched quickplay loss', 'folds': summary['folds'],
                'label_window_us': HOUR_US, 'test_boundary_us': summary['test_boundary_us'],
                'primary_metric': 'average_precision', 'classification_threshold': 0.5,
                'model_settings': {name: settings for name, _, settings in models()},
                'test_used': False, 'fit_count': len(results), 'total_wall_seconds': elapsed}
    (output / 'experiment.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    for row in comparisons:
        print(f"{row['model']:20s} mean AP={row['average_precision_mean']:.4f} "
              f"(SD={row['average_precision_std']:.4f})")
    print(f'Finished {len(results)} fits in {elapsed:.1f}s. Results saved to {output}.')
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/processed/quickplay_split'))
    parser.add_argument('--output', type=Path, default=Path('results/quickplay_baselines'))
    args = parser.parse_args()
    run_baselines(args.split_dir, args.output)


if __name__ == '__main__':
    main()
