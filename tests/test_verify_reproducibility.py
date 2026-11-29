import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gameplay_ml.train_baselines import METRICS
from gameplay_ml.verify_reproducibility import compare_folds


class ReproducibilityTests(unittest.TestCase):
    def test_compare_fold_metrics(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            ref, new = root/'reference.csv', root/'reproduced.csv'
            rows = [{'model': model, 'fold': fold, **dict.fromkeys(METRICS, 0.5)}
                    for model in ['Dummy', 'LR', 'RF', 'XGB'] for fold in range(1, 6)]
            def write(path, records):
                with path.open('w', encoding='utf-8', newline='') as file:
                    writer = csv.DictWriter(file, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            write(ref, rows)
            write(new, rows)
            self.assertEqual(compare_folds(ref, new)['fold_records'], 20)
            rows[0]['average_precision'] = 0.6
            write(new, rows)
            with self.assertRaisesRegex(ValueError, 'beyond'):
                compare_folds(ref, new)


if __name__ == '__main__':
    unittest.main()
