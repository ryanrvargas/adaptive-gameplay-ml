import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gameplay_ml.prepare_quickplay import HOUR_US, LEVEL_FEATURES, TARGET, split_attempts


@unittest.skipUnless(importlib.util.find_spec('autogluon'), 'AutoGluon environment not installed')
class QuickplayAutoMLTests(unittest.TestCase):
    def rows(self):
        return [{'user_pseudo_id': str(i % 50), 'start_us': (i+1)*HOUR_US,
                 **{feature: (i % (j+5)) for j, feature in enumerate(LEVEL_FEATURES)},
                 TARGET: (i % 9 > 4) * 1} for i in range(600)]

    def test_inner_split_and_features(self):
        from gameplay_ml.train_quickplay_automl import frame
        rows = self.rows()
        fit, gap, tune = split_attempts(rows)
        self.assertEqual(len(fit)+len(gap)+len(tune), len(rows))
        self.assertLessEqual(fit[-1]['start_us']+HOUR_US, tune[0]['start_us'])
        self.assertEqual(list(frame(rows).columns), [*LEVEL_FEATURES, TARGET])

    def test_small_portfolio_and_refit(self):
        from gameplay_ml.train_quickplay_automl import EXPECTED_MODELS, fit_automl, frame
        rows = self.rows()
        with TemporaryDirectory() as temp:
            predictor, info = fit_automl(rows[:500], Path(temp) / 'model')
            self.assertEqual(set(info['trained_portfolio_models']), EXPECTED_MODELS)
            self.assertEqual(info['missing_portfolio_models'], [])
            self.assertEqual(len(predictor.predict_proba(frame(rows[500:])[LEVEL_FEATURES])), 100)
            self.assertEqual(info['inner_fit']['rows'] + info['inner_gap']['rows'] +
                             info['inner_tune']['rows'], 500)


if __name__ == '__main__':
    unittest.main()
