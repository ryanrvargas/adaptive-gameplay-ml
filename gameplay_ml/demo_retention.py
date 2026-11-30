"""Frozen retention-model inference and local first-day demo telemetry."""

import argparse
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from gameplay_ml.prepare_retention import load_players
from gameplay_ml.prepare_quickplay import digest
from gameplay_ml.retention_audit import FEATURES, TARGET
from gameplay_ml.train_baselines import models


MODEL_DIR = Path('results/retention_demo_model')
PROTOCOL = Path('docs/experiments/E04/protocol.json')
PROFILE_PATH = Path('results/retention_profile.json')
EVENT_FEATURES = {'session_start': 'early_sessions', 'level_start': 'early_level_starts',
                  'level_end': 'early_level_ends', 'post_score': 'early_scores_posted'}


def settings(protocol):
    name = 'Logistic Regression'
    if (protocol['validation_selected_model'] != name + ' (tuned)' or
            protocol['features'] != FEATURES or protocol['target'] != TARGET):
        raise ValueError('Unexpected E04 retention protocol.')
    model, original = next((m, s) for n, m, s in models() if n == name)
    if original != protocol['manual']['baseline_settings'][name]:
        raise ValueError('Retention baseline settings changed.')
    params = protocol['manual']['best_parameters'][name]
    return clone(model).set_params(**params), original, params


def build(split_dir, output, protocol_path=PROTOCOL):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    summary = json.loads((split_dir/'split_summary.json').read_text(encoding='utf-8'))
    train_file = split_dir/'train.csv'
    if (digest(train_file) != protocol['train_csv_sha256'] or
            summary['source_sha256'] != protocol['source_sha256'] or summary['features'] != FEATURES):
        raise ValueError('Retention training data differs from E04.')
    expected = protocol['manual']['packages']
    if {name: version(name) for name in expected} != expected:
        raise ValueError('Use requirements-quickplay.txt.')
    train = load_players(train_file)
    if len(train) != protocol['train_players']:
        raise ValueError('Wrong training row count.')
    model, base, tuned = settings(protocol)
    X = np.array([[row[k] for k in FEATURES] for row in train], dtype=float)
    y = np.array([row[TARGET] for row in train])
    with threadpool_limits(limits=1):
        model.fit(X,y)
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, output/'selected_model.joblib')
    meta = {'experiment': 'E04_training_only_retention_demo', 'source_protocol': protocol['experiment'],
            'train_csv_sha256': digest(train_file), 'features': FEATURES, 'target': TARGET,
            'base_settings': base, 'overrides': tuned, 'training_rows': len(train), 'test_used': False}
    (output/'experiment.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    print(f'Rebuilt the frozen retention model from {len(train):,} training players. No holdout scoring.')


def load_predictor(folder=MODEL_DIR, protocol_path=PROTOCOL):
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    meta = json.loads((folder/'experiment.json').read_text(encoding='utf-8'))
    template, base, tuned = settings(protocol)
    if (meta['experiment'] != 'E04_training_only_retention_demo' or meta['test_used'] is not False or
            meta['source_protocol'] != protocol['experiment'] or meta['train_csv_sha256'] != protocol['train_csv_sha256'] or
            meta['features'] != FEATURES or meta['target'] != TARGET or
            meta['base_settings'] != base or meta['overrides'] != tuned):
        raise ValueError('Retention artifact metadata does not match E04.')
    # Only load the artifact we built locally; do not load an unfamiliar pickle.
    model = joblib.load(folder/'selected_model.joblib')
    if (type(model) is not type(template) or model.n_features_in_ != len(FEATURES) or
            list(model.classes_) != [0,1] or any(model.get_params()[k] != v for k,v in tuned.items())):
        raise ValueError('Unexpected retention classifier.')
    def predict(counts):
        return float(model.predict_proba(np.array([[counts[k] for k in FEATURES]], dtype=float))[0,1])
    return predict


class Profile:
    """One anonymous local player; freeze model inputs 24h after first open."""

    def __init__(self, predict, path=None, clock=None):
        self.predict = predict
        self.path = Path(path) if path else None
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.storage_error = False
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding='utf-8'))
            self.first = datetime.fromisoformat(self.data['first_open_utc'])
            if (self.first.tzinfo is None or set(self.data['counts']) != set(FEATURES) or
                    any(type(v) is not int or v < 0 for v in self.data['counts'].values())):
                raise ValueError('Invalid local retention profile.')
        else:
            self.first = self.clock()
            self.data = {'player_id': uuid4().hex, 'first_open_utc': self.first.isoformat(),
                         'counts': dict.fromkeys(FEATURES,0), 'return_observed': False}
            self.event('first_open')
        self.event('session_start')

    def save(self):
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix+'.tmp')
            temporary.write_text(json.dumps(self.data,indent=2)+'\n', encoding='utf-8')
            temporary.replace(self.path)
        except OSError as exc:
            self.storage_error = True
            print(f'Warning: could not persist retention profile: {exc}', flush=True)

    def event(self, name):
        now = self.clock()
        cutoff = self.first+timedelta(days=1)
        if now < cutoff:
            self.data['counts']['early_events'] += 1
            if name in EVENT_FEATURES:
                self.data['counts'][EVENT_FEATURES[name]] += 1
            self.save()
        elif name == 'session_start' and now < cutoff+timedelta(days=7):
            self.data['return_observed'] = True
            self.save()

    def state(self):
        cutoff = self.first+timedelta(days=1)
        counts = self.data['counts'].copy()
        score = self.predict(counts)
        if not 0 <= score <= 1:
            raise ValueError('Invalid retention score.')
        now = self.clock()
        status = 'provisional' if now < cutoff else 'frozen'
        outcome = 'returned' if self.data['return_observed'] else 'not_returned' if now >= cutoff+timedelta(days=7) else 'pending'
        return {'score': score, 'status': status, 'inputs': counts, 'first_open_utc': self.first.isoformat(),
                'cutoff_utc': cutoff.isoformat(), 'return_observation': outcome, 'storage_error': self.storage_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=Path('data/processed/retention_split'))
    parser.add_argument('--output', type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    build(args.split_dir,args.output)


if __name__ == '__main__':
    main()
