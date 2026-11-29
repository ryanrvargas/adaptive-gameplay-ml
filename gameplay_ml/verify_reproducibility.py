"""Rebuild both frozen splits and repeat validation without scoring the holdouts."""

import argparse
import csv
from contextlib import redirect_stdout
import io
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from gameplay_ml.prepare_retention import prepare as prepare_retention
from gameplay_ml.prepare_quickplay import digest, prepare as prepare_quickplay
from gameplay_ml.train_baselines import METRICS, run_baselines


ARCHIVE = Path('docs/experiments')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare_folds(reference, reproduced):
    def load(path):
        with path.open(encoding='utf-8-sig', newline='') as file:
            return {(r['model'], r['fold']): r for r in csv.DictReader(file)}
    original, new = load(reference), load(reproduced)
    if original.keys() != new.keys() or len(original) != 20:
        raise ValueError('Baseline folds do not match the archived experiment.')
    differences = {}
    for metric in METRICS:
        differences[metric] = max(abs(float(original[key][metric]) - float(new[key][metric])) for key in original)
    if any(delta > 1e-6 for delta in differences.values()):
        raise ValueError(f'Baseline metrics differ beyond 1e-6: {differences}')
    return {'fold_records': len(original), 'max_absolute_metric_differences': differences}


def verify(retention_source, quickplay_source, quickplay_baselines=False):
    r_protocol = read_json(ARCHIVE / 'E04/protocol.json')
    r_holdout = read_json(ARCHIVE / 'E04/manual/experiment.json')
    q_protocol = read_json(ARCHIVE / 'E08/protocol.json')['split']
    r_baseline = read_json(ARCHIVE / 'E01/experiment.json')
    expected = r_protocol['manual']['packages']
    packages = {name: version(name) for name in expected}
    if packages != expected:
        raise ValueError('Use requirements-quickplay.txt in the manual environment.')
    if digest(retention_source) != r_protocol['source_sha256'] or digest(quickplay_source) != q_protocol['source_sha256']:
        raise ValueError('Use the exact original export ZIPs, not a new export.')

    # Temporary split/output directories avoid overwriting any existing data or results.
    with TemporaryDirectory(prefix='gameplay_repro_') as temp:
        folder = Path(temp)
        r_dir, q_dir = folder/'retention', folder/'quickplay'
        with redirect_stdout(io.StringIO()):
            prepare_retention(retention_source, r_dir)
            prepare_quickplay(quickplay_source, q_dir)
        r_summary = read_json(r_dir/'split_summary.json')
        q_summary = read_json(q_dir/'split_summary.json')
        if r_summary['folds'] != r_baseline['folds'] or q_summary != q_protocol:
            raise ValueError('Recreated split summary or chronological folds differ.')
        groups = {}
        for name, split_dir, ref, summary in [('retention', r_dir, r_holdout, r_summary),
                                                ('quickplay', q_dir, q_protocol, q_summary)]:
            hashes = {key+'_csv_sha256': digest(split_dir/(key+'.csv')) for key in ('train','test')}
            if any(hashes[k] != ref[k] for k in hashes):
                raise ValueError(f'{name} recreated CSV hashes differ.')
            groups[name] = {'source_sha256': summary['source_sha256'], **hashes,
                            'train': summary['train'], 'gap': summary['gap'], 'test': summary['test'],
                            'fold_count': len(summary['folds'])}
        # E01 only trains and evaluates its five earlier validation folds.
        with redirect_stdout(io.StringIO()):
            run_baselines(r_dir, folder/'E01')
        comparisons = {'E01': compare_folds(ARCHIVE/'E01/fold_metrics.csv', folder/'E01/fold_metrics.csv')}
        if quickplay_baselines:
            from gameplay_ml.train_quickplay import run_baselines as run_quickplay
            with redirect_stdout(io.StringIO()):
                run_quickplay(q_dir, folder/'E05')
            comparisons['E05'] = compare_folds(ARCHIVE/'E05/fold_metrics.csv', folder/'E05/fold_metrics.csv')
    return {'status': 'passed', 'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {**packages, 'joblib': version('joblib')},
            'splits': groups, 'validation_reproduction': comparisons,
            'holdout_predictions_generated': False, 'existing_results_overwritten': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retention', type=Path, default=Path('data/raw/flood_it_audit.zip'))
    parser.add_argument('--quickplay', type=Path, default=Path('data/raw/flood_it_extended.zip'))
    parser.add_argument('--quickplay-baselines', action='store_true', help='Also reproduce E05; takes longer.')
    args = parser.parse_args()
    print(json.dumps(verify(args.retention, args.quickplay, args.quickplay_baselines), indent=2))


if __name__ == '__main__':
    main()
