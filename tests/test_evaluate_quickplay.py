import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from gameplay_ml.evaluate_quickplay import arrays, group_counts, score_groups
from gameplay_ml.prepare_quickplay import HOUR_US, LEVEL_FEATURES, TARGET


def row(player, time, loss):
    return {'user_pseudo_id': player, 'start_us': time, TARGET: loss,
            **{name: time % (i+5) for i, name in enumerate(LEVEL_FEATURES)}}


class FinalQuickplayTests(unittest.TestCase):
    def test_groups_and_confusion_counts(self):
        train = [row('seen', 1, 0)]
        test = [row('seen', 2, 0), row('seen', 3, 1), row('new', 4, 0), row('new', 5, 1)]
        counts = group_counts(train, test)
        self.assertEqual(counts['all']['rows'], 4)
        self.assertEqual(counts['seen_in_training']['rows'], 2)
        self.assertEqual(counts['not_seen_in_training']['rows'], 2)
        X, y = arrays(test)
        self.assertEqual(X.shape, (4, 5))
        self.assertEqual(y.tolist(), [0, 1, 0, 1])
        metrics = score_groups('model', train, test, np.array([0.1, 0.9, 0.7, 0.4]), 1.0, 1)
        self.assertEqual([(r['tn'], r['fp'], r['fn'], r['tp']) for r in metrics],
                         [(1, 1, 1, 1), (1, 0, 0, 1), (0, 1, 1, 0)])
        with self.assertRaisesRegex(ValueError, 'Invalid loss probabilities'):
            score_groups('model', train, test, np.array([0.1, 0.9]), 1.0, 1)

    @unittest.skipUnless(importlib.util.find_spec('autogluon'), 'AutoGluon environment not installed')
    def test_reduced_automl_portfolio(self):
        from gameplay_ml.train_quickplay_automl import PORTFOLIO, fit_automl, frame
        rows = [row(str(i % 50), (i+1)*HOUR_US, int(i % 9 > 4)) for i in range(600)]
        portfolio = {k: v for k, v in PORTFOLIO.items() if k != 'GBM'}
        expected = {'LinearModel', 'XGBoost'}
        with TemporaryDirectory() as temp:
            predictor, info = fit_automl(rows[:500], Path(temp)/'model', portfolio, expected)
            self.assertEqual(set(info['trained_portfolio_models']), expected)
            self.assertFalse(info['missing_portfolio_models'])
            self.assertEqual(len(predictor.predict_proba(frame(rows[500:])[LEVEL_FEATURES])), 100)


if __name__ == '__main__':
    unittest.main()
