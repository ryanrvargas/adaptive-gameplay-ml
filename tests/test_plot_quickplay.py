import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Plotting dependencies not installed')
class QuickplayPlotTests(unittest.TestCase):
    def test_archived_cohort_and_figures(self):
        from gameplay_ml.plot_quickplay import load_metrics, tuning_plot, holdout_plot, subgroup_plot, SELECTED
        root = Path(__file__).resolve().parents[1] / 'docs' / 'experiments'
        baseline, tuned, auto, test = load_metrics(root)
        self.assertEqual(len(test), 24)
        self.assertAlmostEqual(float(test[(SELECTED, 'all')]['average_precision']), 0.7011500314311433)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            tuning_plot(baseline, tuned, output)
            holdout_plot(baseline, tuned, auto, test, output)
            subgroup_plot(test, output)
            self.assertEqual(len(list(output.glob('*.png'))), 3)
            self.assertEqual(len(list(output.glob('*.svg'))), 3)


if __name__ == '__main__':
    unittest.main()
