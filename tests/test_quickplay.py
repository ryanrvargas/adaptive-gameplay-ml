import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gameplay_ml.prepare_quickplay import (COLUMNS, HOUR_US, LEVEL_FEATURES, TARGET,
                                           digest, fold_details, matched_rows, split_attempts,
                                           summarize, validation_folds)
from gameplay_ml.train_quickplay import check_training, compare_models


def example_rows():
    return [{'user_pseudo_id': str(i % 9), 'start_us': i * HOUR_US,
             **{name: i for name in LEVEL_FEATURES}, TARGET: i % 2}
            for i in range(1, 121)]


class QuickplayTests(unittest.TestCase):
    def test_label_and_unmatched(self):
        base = {'user_pseudo_id': 'p', 'start_us': '1',
                **{name: '0' for name in LEVEL_FEATURES}}
        rows = matched_rows([{**base, 'match_status': 'win', 'won_attempt': '1'},
                             {**base, 'start_us': '2', 'match_status': 'loss', 'won_attempt': '0'},
                             {**base, 'start_us': '3', 'match_status': 'board_mismatch', 'won_attempt': ''}])
        self.assertEqual([row[TARGET] for row in rows], [0, 1])
        self.assertEqual(set(rows[0]), set(COLUMNS))

    def test_chronological_gap_and_ties(self):
        rows = example_rows()
        # A timestamp tie at the test boundary and a start in the preceding hour.
        rows[95]['start_us'] = rows[96]['start_us']
        rows[94]['start_us'] = rows[96]['start_us'] - 1
        train, gap, test = split_attempts(rows)
        self.assertEqual(len(gap), 1)
        self.assertEqual(test[0]['start_us'], test[1]['start_us'])
        self.assertEqual(len(train) + len(gap) + len(test), len(rows))
        self.assertLessEqual(train[-1]['start_us'] + HOUR_US, test[0]['start_us'])
        for end, start, stop in validation_folds(train):
            self.assertLessEqual(train[end - 1]['start_us'] + HOUR_US, train[start]['start_us'])
            self.assertLess(start, stop)

    def test_check_train_without_test_file(self):
        train, gap, test = split_attempts(example_rows())
        boundary = test[0]['start_us']
        folds = fold_details(train, boundary)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / 'train.csv'
            with path.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(train)
            audit = folder / 'audit.json'
            audit.write_text(json.dumps({'export_sha256': 'synthetic', 'quickplay': {
                'split': {'boundary_us': boundary}, 'proposed_validation_folds': folds}}))
            summary = {'source_sha256': 'synthetic', 'test_boundary_us': boundary,
                       'train_csv_sha256': digest(path), 'features': LEVEL_FEATURES,
                       'target': TARGET, 'label_window_us': HOUR_US,
                       'train': summarize(train), 'folds': folds}
            (folder / 'split_summary.json').write_text(json.dumps(summary))
            checked, _ = check_training(folder, audit)
            self.assertEqual(checked, train)
            self.assertFalse((folder / 'test.csv').exists())
            with path.open('a', encoding='utf-8') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                check_training(folder, audit)

    def test_baselines_on_synthetic_rows(self):
        train, _, test = split_attempts(example_rows())
        folds = fold_details(train, test[0]['start_us'])
        metrics, comparison = compare_models(train, folds[:1])
        self.assertEqual(len(metrics), 4)
        self.assertEqual(len(comparison), 4)
        dummy = next(row for row in metrics if row['model'] == 'Dummy')
        self.assertAlmostEqual(dummy['average_precision'], dummy['validation_loss_rate'])


if __name__ == '__main__':
    unittest.main()
