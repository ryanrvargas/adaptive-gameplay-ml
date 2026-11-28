import copy
import json
import unittest

import numpy as np
from sklearn.model_selection import ParameterGrid

from gameplay_ml.train_baselines import models
from gameplay_ml.tune_quickplay import BASELINE_PARAMS, GRIDS, original_candidate, verify_baseline
from gameplay_ml.tune_retention import search_model


class QuickplayTuningTests(unittest.TestCase):
    def test_grid_sizes_and_original_settings(self):
        self.assertEqual([len(ParameterGrid(GRIDS[name])) for name in GRIDS], [12, 7, 18])
        for name, grid in GRIDS.items():
            rows = [{'candidate': i, 'parameters': json.dumps(p)}
                    for i, p in enumerate(ParameterGrid(grid), 1)]
            self.assertEqual(json.loads(original_candidate(name, rows)['parameters']), BASELINE_PARAMS[name])

    def test_reject_changed_baseline_protocol(self):
        summary = {'source_sha256': 'a', 'train_csv_sha256': 'b', 'features': ['example'],
                   'target': 'lost_attempt', 'folds': [], 'test_boundary_us': 100}
        baseline = {**summary, 'experiment': 'E05_quickplay_untuned_baselines',
                    'test_used': False, 'primary_metric': 'average_precision',
                    'classification_threshold': 0.5, 'seed': 42,
                    'model_settings': {name: settings for name, _, settings in models()}}
        verify_baseline(summary, baseline)
        changed = copy.deepcopy(baseline)
        changed['train_csv_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'E05 split'):
            verify_baseline(summary, changed)
        changed = {**baseline, 'test_used': True}
        with self.assertRaisesRegex(ValueError, 'settings'):
            verify_baseline(summary, changed)

    def test_search_uses_given_folds(self):
        X = np.arange(100, dtype=float).reshape(-1, 1)
        y = np.arange(100) % 2
        folds = [(18, 20, 40), (38, 40, 60), (58, 60, 80)]
        for name, model, _ in models():
            if name not in GRIDS:
                continue
            grid = {key: [value] for key, value in BASELINE_PARAMS[name].items()}
            candidates, fold_rows, best, _ = search_model(name, model, grid, X, y, folds)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(len(fold_rows), len(folds))
            self.assertEqual([r['train_rows'] for r in fold_rows], [18, 38, 58])
            self.assertEqual([r['validation_rows'] for r in fold_rows], [20, 20, 20])
            self.assertEqual(best, original_candidate(name, candidates))


if __name__ == '__main__':
    unittest.main()
