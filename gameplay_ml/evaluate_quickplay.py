"""Evaluate the frozen quickplay models on the final chronological split (E08)."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from gameplay_ml.prepare_quickplay import HOUR_US, LEVEL_FEATURES, TARGET, digest, load_split, summarize
from gameplay_ml.train_baselines import SEED, models, score_predictions
from gameplay_ml.train_quickplay import check_training
from gameplay_ml.tune_retention import write_csv


def arrays(rows):
    return np.array([[row[name] for name in LEVEL_FEATURES] for row in rows], dtype=float), np.array([row[TARGET] for row in rows])


def test_groups(train, test):
    known = {row['user_pseudo_id'] for row in train}
    seen = np.array([row['user_pseudo_id'] in known for row in test], dtype=bool)
    return {'all': np.ones(len(test), dtype=bool), 'seen_in_training': seen, 'not_seen_in_training': ~seen}


def group_counts(train, test):
    return {name: summarize([row for row, keep in zip(test, mask, strict=True) if keep])
            for name, mask in test_groups(train, test).items()}


def score_groups(name, train, test, probabilities, seconds, fitted_rows):
    # Predict on the same holdout once. Then report its three predeclared groups.
    _, labels = arrays(test)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != labels.shape or not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Invalid loss probabilities.')
    results = []
    for group, mask in test_groups(train, test).items():
        y, p = labels[mask], probabilities[mask]
        if set(y) != {0, 1}:
            raise ValueError(f'Both outcomes are needed in {group}.')
        tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
        counts = summarize([row for row, keep in zip(test, mask, strict=True) if keep])
        results.append({'model': name, 'group': group, 'train_rows': fitted_rows,
                        'test_rows': counts['rows'], 'test_players': counts['unique_players'],
                        'wins': counts['wins'], 'losses': counts['losses'], 'fit_seconds': seconds,
                        **score_predictions(y, p), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)})
    print(f"{name}: AP={results[0]['average_precision']:.4f}", flush=True)
    return results


def check_inputs(split_dir, source, protocol, group):
    if (protocol['experiment'] != 'E08_quickplay_final_holdout' or protocol['features'] != LEVEL_FEATURES or
            protocol['target'] != TARGET or protocol['seed'] != SEED or protocol['classification_threshold'] != 0.5 or
            protocol['validation_selected_model'] != 'XGBoost (tuned)'):
        raise ValueError('Unexpected final evaluation protocol.')
    if digest(source) != protocol['split']['source_sha256']:
        raise ValueError('Source ZIP differs from the frozen protocol.')
    packages = {name: version(name) for name in protocol[group]['packages']}
    if packages != protocol[group]['packages']:
        raise ValueError(f'Use the pinned {group} environment.')
    train, summary = check_training(split_dir)
    if summary != protocol['split'] or digest(split_dir / 'test.csv') != summary['test_csv_sha256']:
        raise ValueError('Split files differ from the frozen E05 split.')
    test = load_split(split_dir / 'test.csv')
    if train[-1]['start_us'] + HOUR_US > test[0]['start_us'] or test[0]['start_us'] != summary['test_boundary_us']:
        raise ValueError('Training and test windows overlap.')
    if group_counts(train, test) != protocol['test_groups']:
        raise ValueError('Test group counts differ from the archived audit.')
    return train, test, packages


def evaluate(split_dir, source, protocol_path, output, group):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    train, test, packages = check_inputs(split_dir, source, protocol, group)
    X, y = arrays(train)
    X_test, _ = arrays(test)
    output.mkdir(parents=True, exist_ok=False)
    rows, details = [], {}
    began = perf_counter()
    if group == 'manual':
        import joblib

        if {name: settings for name, _, settings in models()} != protocol['manual']['baseline_settings']:
            raise ValueError('Base model settings changed.')
        for name, model, settings in models():
            variants = [('baseline', {})] if name == 'Dummy' else [('untuned', {}), ('tuned', protocol['manual']['best_parameters'][name])]
            for variant, params in variants:
                label = name if name == 'Dummy' else f'{name} ({variant})'
                estimator = clone(model).set_params(**params)
                with threadpool_limits(limits=1):
                    started = perf_counter()
                    estimator.fit(X, y)
                    seconds = perf_counter() - started
                    probabilities = estimator.predict_proba(X_test)[:, 1]
                rows.extend(score_groups(label, train, test, probabilities, seconds, len(train)))
                details[label] = {'base_settings': settings, 'overrides': params}
                if label == protocol['validation_selected_model']:
                    joblib.dump(estimator, output / 'selected_model.joblib')
    else:
        from gameplay_ml.train_quickplay_automl import fit_automl, frame

        # E07 only trained LR and XGB in all five folds. Freeze that effective portfolio.
        portfolio = protocol['automl']['portfolio']
        expected = set(protocol['automl']['expected_models'])
        predictor, details = fit_automl(train, output / 'models', portfolio, expected)
        if details['missing_portfolio_models'] or set(details['trained_portfolio_models']) != expected:
            raise RuntimeError('Final AutoGluon run did not train both frozen models.')
        for key, counts in protocol['automl']['expected_inner_split'].items():
            if details[key] != counts:
                raise ValueError('Inner split differs from the frozen protocol.')
        probabilities = predictor.predict_proba(frame(test)[LEVEL_FEATURES])[1].to_numpy()
        fitted = details['inner_fit']['rows'] + details['inner_tune']['rows']
        rows.extend(score_groups('AutoGluon (two families)', train, test, probabilities, details['fit_seconds'], fitted))
    write_csv(output / 'test_metrics.csv', rows)
    metadata = {'experiment': 'E08_quickplay_final_holdout', 'group': group,
                'run_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                'platform': platform.platform(), 'packages': packages, 'protocol_sha256': digest(protocol_path),
                'source_sha256': digest(source), 'train_csv_sha256': digest(split_dir / 'train.csv'),
                'test_csv_sha256': digest(split_dir / 'test.csv'), 'validation_selected_model': protocol['validation_selected_model'],
                'train': summarize(train), 'test_groups': group_counts(train, test), 'details': details,
                'test_used': True, 'test_used_for_selection': False, 'total_wall_seconds': perf_counter()-began}
    (output / 'experiment.json').write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Finished final {group} evaluation. Results saved to {output}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['manual', 'automl'])
    parser.add_argument('source', type=Path)
    parser.add_argument('--split-dir', type=Path, default=Path('data/processed/quickplay_split'))
    parser.add_argument('--protocol', type=Path, default=Path('docs/experiments/E08/protocol.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    evaluate(args.split_dir, args.source, args.protocol,
             args.output or Path('results/quickplay_final') / args.group, args.group)


if __name__ == '__main__':
    main()
