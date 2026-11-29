"""Compare a smaller CPU AutoGluon portfolio on the E05/E06 folds (E07)."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from threadpoolctl import threadpool_limits

from gameplay_ml.prepare_quickplay import HOUR_US, LEVEL_FEATURES, TARGET, split_attempts, summarize
from gameplay_ml.train_baselines import METRICS, SEED, score_predictions
from gameplay_ml.train_quickplay import check_training
from gameplay_ml.tune_retention import write_csv


# Smaller than E03's six-family portfolio to limit laptop memory and time.
PORTFOLIO = {'LR': {}, 'GBM': {'num_boost_round': 100},
             'XGB': {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1}}
EXPECTED_MODELS = {'LinearModel', 'LightGBM', 'XGBoost'}
PACKAGE_NAMES = ['autogluon.tabular', 'numpy', 'pandas', 'scipy', 'scikit-learn',
                 'xgboost', 'lightgbm', 'threadpoolctl', 'typing_extensions']


def frame(rows):
    return pd.DataFrame(rows, columns=[*LEVEL_FEATURES, TARGET])


def fit_automl(rows, path, portfolio=PORTFOLIO, expected_models=EXPECTED_MODELS):
    # The inner holdout is the last 20% of the earlier outer training rows.
    # The outer validation rows must never be passed to fit or refit.
    fit, gap, tune = split_attempts(rows)
    random.seed(SEED)
    np.random.seed(SEED)
    predictor = TabularPredictor(label=TARGET, problem_type='binary', eval_metric='average_precision',
                                 path=str(path), verbosity=2)
    began = perf_counter()
    with threadpool_limits(limits=1):
        predictor.fit(train_data=frame(fit), tuning_data=frame(tune), hyperparameters=portfolio,
                      num_bag_folds=0, num_stack_levels=0, dynamic_stacking=False,
                      fit_weighted_ensemble=True, calibrate_decision_threshold=False,
                      num_cpus=1, num_gpus=0)
        selected = predictor.model_best
        base_names = set(predictor.model_names()) & expected_models
        missing = sorted(expected_models - base_names)
        if missing:
            print(f'AutoGluon skipped portfolio models: {missing}', flush=True)
        if len(base_names) < 2:
            raise RuntimeError('Fewer than two portfolio models trained; stop and review memory/errors.')
        board = predictor.leaderboard(silent=True)
        leaderboard = board.astype(object).where(pd.notna(board), None).to_dict(orient='records')
        refit = predictor.refit_full(model='best', set_best_to_refit_full=True, num_cpus=1, num_gpus=0)
    if selected not in refit or predictor.model_best != refit[selected]:
        raise RuntimeError('AutoGluon did not refit the selected model.')
    infos = predictor.info()['model_info']
    counts = {name: int(infos[name]['num_samples']) for name in refit.values()
              if name in infos and infos[name].get('num_samples') is not None}
    for name in refit.values():
        if not name.startswith('WeightedEnsemble') and counts.get(name) != len(fit) + len(tune):
            raise RuntimeError(f'Refit row count could not be verified for {name}.')
    return predictor, {'inner_fit': summarize(fit), 'inner_gap': summarize(gap),
                       'inner_tune': summarize(tune), 'outer_train': summarize(rows),
                       'selected_model': selected, 'refit_model': predictor.model_best,
                       'trained_portfolio_models': sorted(base_names), 'missing_portfolio_models': missing,
                       'refit_mapping': refit, 'refit_samples': counts, 'inner_leaderboard': leaderboard,
                       'fit_seconds': perf_counter() - began}


def run_automl(split_dir, reference_dir, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    train, summary = check_training(split_dir)
    reference = json.loads((reference_dir / 'experiment.json').read_text(encoding='utf-8'))
    if (reference['experiment'] != 'E06_quickplay_grid_search' or reference['test_used'] is not False or
            reference['primary_metric'] != 'average_precision' or reference['seed'] != SEED):
        raise ValueError('Expected verified E06 results.')
    for key in ('source_sha256', 'train_csv_sha256', 'features', 'target', 'folds'):
        if reference[key] != summary[key]:
            raise ValueError(f'E07 input differs from E06: {key}')
    output.mkdir(parents=True, exist_ok=False)
    scores, details = [], []
    began = perf_counter()
    for fold in summary['folds']:
        number = fold['fold']
        end, start, stop = (fold[key] for key in ('train_end', 'validation_start', 'validation_end'))
        print(f'AutoGluon fold {number}: {end} train, {stop-start} validation', flush=True)
        predictor, info = fit_automl(train[:end], output / 'models' / f'fold_{number}')
        val = frame(train[start:stop])
        probabilities = predictor.predict_proba(val[LEVEL_FEATURES])[1].to_numpy()
        row = {'model': 'AutoGluon', 'fold': number, 'train_rows': end, 'validation_rows': stop-start,
               'fit_seconds': info['fit_seconds'], **score_predictions(val[TARGET].to_numpy(), probabilities)}
        scores.append(row)
        details.append({'fold': number, **info})
        print(f"Fold {number}: {info['selected_model']} AP={row['average_precision']:.4f}", flush=True)
        del predictor, val, probabilities
    comparison = {'model': 'AutoGluon'}
    for metric in [*METRICS, 'fit_seconds']:
        values = [r[metric] for r in scores]
        comparison[metric + '_mean'] = mean(values)
        comparison[metric + '_std'] = stdev(values)
    write_csv(output / 'fold_metrics.csv', scores)
    write_csv(output / 'model_comparison.csv', [comparison])
    metadata = {'experiment': 'E07_quickplay_automl', 'run_utc': datetime.now(timezone.utc).isoformat(),
                'python': platform.python_version(), 'platform': platform.platform(),
                'packages': {name: version(name) for name in PACKAGE_NAMES}, 'seed': SEED, 'cpu_threads': 1,
                'source_sha256': summary['source_sha256'], 'train_csv_sha256': summary['train_csv_sha256'],
                'features': LEVEL_FEATURES, 'target': TARGET, 'folds': summary['folds'],
                'primary_metric': 'average_precision', 'classification_threshold': 0.5,
                'portfolio': PORTFOLIO, 'inner_holdout_fraction': 0.2, 'inner_gap_us': HOUR_US,
                'bagging': False, 'stacking': False, 'weighted_ensemble': True,
                'refit_on_inner_train_and_tune': True, 'inner_gap_excluded_from_refit': True,
                'full_portfolio_all_folds': not any(d['missing_portfolio_models'] for d in details),
                'per_fold_details': details, 'test_used': False, 'total_wall_seconds': perf_counter()-began}
    (output / 'experiment.json').write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False)+'\n', encoding='utf-8')
    print(f"Mean validation AP: {comparison['average_precision_mean']:.4f}")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/processed/quickplay_split'))
    parser.add_argument('--reference-dir', type=Path, default=Path('docs/experiments/E06'))
    parser.add_argument('--output', type=Path, default=Path('results/quickplay_automl'))
    args = parser.parse_args()
    run_automl(args.split_dir, args.reference_dir, args.output)


if __name__ == '__main__':
    main()
