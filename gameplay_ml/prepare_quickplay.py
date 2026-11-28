"""Make the time-ordered quickplay training and test sets from our audited ZIP."""

import argparse
from bisect import bisect_left, bisect_right
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from gameplay_ml.audit_extended import HOUR_US, LEVEL_FEATURES, audit, read_rows


TARGET = 'lost_attempt'
COLUMNS = ['user_pseudo_id', 'start_us', *LEVEL_FEATURES, TARGET]
AUDIT_PATH = Path('docs/experiments/extended_data_audit.json')


def matched_rows(rows):
    # The export audit checks the matching rules. Unmatched starts have no label.
    matched = []
    for raw in rows:
        if raw['match_status'] not in ('win', 'loss'):
            continue
        row = {'user_pseudo_id': raw['user_pseudo_id'], 'start_us': int(raw['start_us'])}
        row.update({name: int(raw[name]) for name in LEVEL_FEATURES})
        row[TARGET] = 1 - int(raw['won_attempt'])
        matched.append(row)
    return sorted(matched, key=lambda row: (row['start_us'], row['user_pseudo_id']))


def summarize(rows):
    losses = sum(row[TARGET] for row in rows)
    return {'rows': len(rows), 'unique_players': len({row['user_pseudo_id'] for row in rows}),
            'wins': len(rows) - losses, 'losses': losses}


def require_both_classes(rows, name):
    if {row[TARGET] for row in rows} != {0, 1}:
        raise ValueError(f'{name} must have both wins and losses.')


def split_attempts(rows):
    if len(rows) < 2:
        raise ValueError('Not enough matched attempts.')
    times = [row['start_us'] for row in rows]
    start = bisect_left(times, times[len(times) * 4 // 5])
    end = bisect_right(times, times[start] - HOUR_US, hi=start)
    train, gap, test = rows[:end], rows[end:start], rows[start:]
    require_both_classes(train, 'Training set')
    require_both_classes(test, 'Test set')
    return train, gap, test


def validation_folds(train, n_folds=5):
    times = [row['start_us'] for row in train]
    if n_folds < 1 or len(times) <= n_folds:
        raise ValueError('Not enough rows for validation.')
    bounds = [0] + [bisect_left(times, times[len(times) * i // (n_folds + 1)])
                    for i in range(1, n_folds + 1)] + [len(times)]
    folds = []
    for start, stop in zip(bounds[1:-1], bounds[2:]):
        end = bisect_right(times, times[start] - HOUR_US, hi=start)
        require_both_classes(train[:end], 'Fold training')
        require_both_classes(train[start:stop], 'Fold validation')
        folds.append((end, start, stop))
    return folds


def fold_details(train, test_boundary):
    details = []
    for number, (end, start, stop) in enumerate(validation_folds(train), 1):
        fit, val = train[:end], train[start:stop]
        details.append({'fold': number, 'train_end': end, 'validation_start': start,
                        'validation_end': stop, 'validation_start_us': val[0]['start_us'],
                        'validation_end_exclusive_us': train[stop]['start_us'] if stop < len(train) else test_boundary,
                        'train': summarize(fit), 'validation': summarize(val),
                        'overlapping_players': len({r['user_pseudo_id'] for r in fit} &
                                                   {r['user_pseudo_id'] for r in val})})
    return details


def load_split(path):
    # Reload a local split, checking types and unique (player, start) keys.
    with path.open(encoding='utf-8', newline='') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != COLUMNS:
            raise ValueError('Unexpected quickplay columns.')
        rows, seen = [], set()
        previous = None
        for raw in reader:
            row = {'user_pseudo_id': raw['user_pseudo_id']}
            row.update({name: int(raw[name]) for name in COLUMNS[1:]})
            key = (row['start_us'], row['user_pseudo_id'])
            if (not row['user_pseudo_id'].strip() or row['start_us'] <= 0 or
                    row[TARGET] not in (0, 1) or any(row[name] < 0 for name in LEVEL_FEATURES) or
                    key in seen or (previous is not None and key < previous)):
                raise ValueError('Invalid, duplicate or unordered quickplay row.')
            seen.add(key)
            previous = key
            rows.append(row)
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, output, audit_path=AUDIT_PATH):
    # Only use the exact export that was audited before training.
    expected = json.loads(audit_path.read_text(encoding='utf-8'))
    source_hash = digest(source)
    if source_hash != expected['export_sha256']:
        raise ValueError('Export does not match the archived audit.')
    actual = audit(source)
    for target in ('ad_reward', 'quickplay'):
        for key, value in actual[target].items():
            if value != expected[target][key]:
                raise ValueError('Audit counts changed.')
    with ZipFile(source) as archive:
        rows = matched_rows(read_rows(archive, 'quickplay_candidates'))
    train, gap, test = split_attempts(rows)
    boundary = test[0]['start_us']
    folds = fold_details(train, boundary)
    if boundary != expected['quickplay']['split']['boundary_us']:
        raise ValueError('Test boundary changed.')
    for actual_fold, expected_fold in zip(folds, expected['quickplay']['proposed_validation_folds'], strict=True):
        if any(actual_fold[key] != value for key, value in expected_fold.items()):
            raise ValueError('Validation boundary or count changed.')
    for name, split in [('train', train), ('excluded_gap', gap), ('test', test)]:
        counts = summarize(split)
        expected_counts = expected['quickplay']['split'][name]
        if counts != {'rows': expected_counts['rows'], 'unique_players': expected_counts['unique_players'],
                      'wins': expected_counts['positive'], 'losses': expected_counts['negative']}:
            raise ValueError('Split counts changed.')
    output.mkdir(parents=True, exist_ok=False)
    for name, split in [('train', train), ('test', test)]:
        with (output / f'{name}.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(split)
    summary = {'source_sha256': source_hash, 'features': LEVEL_FEATURES, 'target': TARGET,
               'label_window_us': HOUR_US, 'test_boundary_us': boundary,
               'train': summarize(train), 'gap': summarize(gap), 'test': summarize(test),
               'train_csv_sha256': digest(output / 'train.csv'), 'test_csv_sha256': digest(output / 'test.csv'),
               'folds': folds}
    (output / 'split_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/processed/quickplay_split'))
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == '__main__':
    main()
