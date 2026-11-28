"""Tune the quickplay models on the five E05 folds, using one CPU thread."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from sklearn.model_selection import ParameterGrid

from gameplay_ml.prepare_quickplay import LEVEL_FEATURES, TARGET
from gameplay_ml.train_baselines import METRICS, SEED, models
from gameplay_ml.train_quickplay import check_training
from gameplay_ml.tune_retention import search_model, write_csv


# Keep the grids small enough to run on a laptop. Include the E05 settings.
GRIDS = {
    'Logistic Regression': {
        'logisticregression__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        'logisticregression__class_weight': [None, 'balanced'],
    },
    'Random Forest': [
        {'n_estimators': [100], 'max_depth': [None], 'min_samples_leaf': [1]},
        {'n_estimators': [100], 'max_depth': [3, 6, 10], 'min_samples_leaf': [5, 15]},
    ],
    'XGBoost': {
        'n_estimators': [100], 'max_depth': [2, 3, 6],
        'learning_rate': [0.03, 0.1, 0.3], 'min_child_weight': [1, 5],
    },
}

BASELINE_PARAMS = {
    'Logistic Regression': {'logisticregression__C': 1.0, 'logisticregression__class_weight': None},
    'Random Forest': {'n_estimators': 100, 'max_depth': None, 'min_samples_leaf': 1},
    'XGBoost': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.3, 'min_child_weight': 1},
}


def original_candidate(name, candidates):
    matches = [row for row in candidates if json.loads(row['parameters']) == BASELINE_PARAMS[name]]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one original candidate for {name}.')
    return matches[0]


def verify_baseline(summary, baseline):
    settings = {name: params for name, _, params in models()}
    if (baseline['experiment'] != 'E05_quickplay_untuned_baselines' or
            baseline['test_used'] is not False or baseline['primary_metric'] != 'average_precision' or
            baseline['classification_threshold'] != 0.5 or baseline['seed'] != SEED or
            baseline['model_settings'] != settings):
        raise ValueError('The E05 baseline settings do not match.')
    for name in ('source_sha256', 'train_csv_sha256', 'features', 'target', 'folds', 'test_boundary_us'):
        if summary[name] != baseline[name]:
            raise ValueError(f'E06 must use the E05 split: {name} differs.')


def run_tuning(split_dir, baseline_dir, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    began = perf_counter()
    # This check reads only train.csv and the archived audit/summary, not test.csv.
    train, summary = check_training(split_dir)
    baseline = json.loads((baseline_dir / 'experiment.json').read_text(encoding='utf-8'))
    verify_baseline(summary, baseline)
    packages = {name: version(name) for name in baseline['packages']}
    if packages != baseline['packages']:
        raise ValueError('Install requirements-quickplay.txt to match the E05 package versions.')
    with (baseline_dir / 'model_comparison.csv').open(newline='', encoding='utf-8') as file:
        archived = {row['model']: row for row in csv.DictReader(file)}

    X = np.array([[row[name] for name in LEVEL_FEATURES] for row in train], dtype=float)
    y = np.array([row[TARGET] for row in train], dtype=int)
    folds = [(f['train_end'], f['validation_start'], f['validation_end']) for f in summary['folds']]
    candidates, scores, comparison, best_parameters, times = [], [], [], {}, {}
    for name, model, _ in models():
        if name not in GRIDS:
            continue
        count = len(ParameterGrid(GRIDS[name]))
        print(f'{name}: {count} configurations x {len(folds)} folds', flush=True)
        rows, fold_rows, best, seconds = search_model(name, model, GRIDS[name], X, y, folds)
        original = original_candidate(name, rows)
        candidates.extend(rows)
        scores.extend(fold_rows)
        best_parameters[name] = json.loads(best['parameters'])
        times[name] = seconds
        item = {'model': name, 'candidate': best['candidate'], 'parameters': best['parameters'],
                'original_candidate': original['candidate'], 'search_seconds': seconds}
        for metric in METRICS:
            before = original[metric + '_mean']
            after = best[metric + '_mean']
            # Compare to the local reproduction, and retain E05 for cross-platform checks.
            item[metric + '_e05'] = float(archived[name][metric + '_mean'])
            item[metric + '_baseline'] = before
            item[metric + '_tuned'] = after
            item[metric + '_delta'] = after - before
            item[metric + '_tuned_std'] = best[metric + '_std']
        comparison.append(item)
        print(f"  AP: {item['average_precision_baseline']:.4f} -> "
              f"{item['average_precision_tuned']:.4f} ({seconds:.1f}s search)", flush=True)
        if abs(item['average_precision_baseline'] - item['average_precision_e05']) > 0.0001:
            print('  Note: local baseline differs from E05; both values are saved.', flush=True)

    comparison.sort(key=lambda row: row['average_precision_tuned'], reverse=True)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'candidate_metrics.csv', candidates)
    write_csv(output / 'fold_metrics.csv', scores)
    write_csv(output / 'tuned_comparison.csv', comparison)
    metadata = {'experiment': 'E06_quickplay_grid_search',
                'run_utc': datetime.now(timezone.utc).isoformat(),
                'python': platform.python_version(), 'platform': platform.platform(),
                'packages': packages, 'seed': SEED, 'cpu_threads': 1,
                'source_sha256': summary['source_sha256'], 'train_csv_sha256': summary['train_csv_sha256'],
                'features': LEVEL_FEATURES, 'target': TARGET, 'folds': summary['folds'],
                'primary_metric': 'average_precision', 'classification_threshold': 0.5,
                'search_grids': GRIDS, 'baseline_params': BASELINE_PARAMS,
                'base_settings': baseline['model_settings'], 'candidate_count': len(candidates),
                'fold_fit_count': len(scores), 'best_parameters': best_parameters,
                'search_seconds': times, 'total_wall_seconds': perf_counter() - began,
                'test_used': False}
    (output / 'experiment.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Finished {len(scores)} fits. Results saved to {output}.')
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/processed/quickplay_split'))
    parser.add_argument('--baseline-dir', type=Path, default=Path('docs/experiments/E05'))
    parser.add_argument('--output', type=Path, default=Path('results/quickplay_tuning'))
    args = parser.parse_args()
    run_tuning(args.split_dir, args.baseline_dir, args.output)


if __name__ == '__main__':
    main()
