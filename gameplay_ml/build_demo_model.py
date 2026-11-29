"""Rebuild the frozen E08 demo model using training data only."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from gameplay_ml.prepare_quickplay import LEVEL_FEATURES, TARGET
from gameplay_ml.train_quickplay import check_training


def build(split_dir, output, protocol_path=Path('docs/experiments/E08/protocol.json')):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    if (protocol['validation_selected_model'] != 'XGBoost (tuned)' or
            protocol['features'] != LEVEL_FEATURES or protocol['target'] != TARGET):
        raise ValueError('Unexpected frozen demo protocol.')
    expected = protocol['manual']['packages']
    packages = {name: version(name) for name in expected}
    if packages != expected:
        raise ValueError('Use requirements-quickplay.txt.')
    train, summary = check_training(split_dir)
    if summary != protocol['split']:
        raise ValueError('Training split does not match E08.')
    settings = protocol['manual']['baseline_settings']['XGBoost']
    tuned = protocol['manual']['best_parameters']['XGBoost']
    X = np.array([[row[name] for name in LEVEL_FEATURES] for row in train], dtype=float)
    y = np.array([row[TARGET] for row in train])
    model = XGBClassifier(**{**settings, **tuned})
    with threadpool_limits(limits=1):
        model.fit(X, y)
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, output/'selected_model.joblib')
    metadata = {'experiment': 'E08_training_only_demo_rebuild', 'source_protocol': protocol['experiment'],
                'group': 'manual', 'source_sha256': summary['source_sha256'],
                'train_csv_sha256': summary['train_csv_sha256'], 'train_rows': len(train),
                'packages': packages, 'validation_selected_model': protocol['validation_selected_model'],
                'details': {'XGBoost (tuned)': {'base_settings': settings, 'overrides': tuned}},
                'test_used': False, 'test_used_for_selection': False}
    (output/'experiment.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(f'Rebuilt the frozen model from {len(train):,} training rows; no holdout scoring. Saved to {output}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/processed/quickplay_split'))
    parser.add_argument('--output', type=Path, default=Path('results/demo_model'))
    args = parser.parse_args()
    build(args.split_dir, args.output)


if __name__ == '__main__':
    main()
