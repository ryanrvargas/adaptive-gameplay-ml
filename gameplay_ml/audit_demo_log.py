"""Check local Color Shift round records and print only aggregate pilot results."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from gameplay_ml.audit_extended import LEVEL_FEATURES


LIMITS = {'standard': 12, 'practice': 18}
OUTCOMES = ('win', 'loss', 'reset', 'abandoned')
REQUIRED = {'session_id', 'round_number', 'board_id', 'started_utc', 'ended_utc',
            'duration_seconds', 'model', 'loss_score', 'recommended_mode', 'selected_mode',
            'accepted_recommendation', 'moves_allowed', 'moves_used', 'tiles_owned',
            *LEVEL_FEATURES, 'outcome', 'lost_attempt'}
V2_FIELDS = {'base_moves_allowed', 'extra_moves_granted', 'round_points_before_bonus', 'player_id'}


def read_records(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if set(reader.fieldnames or []) not in (REQUIRED, REQUIRED | V2_FIELDS):
            raise ValueError('Unexpected gameplay log columns.')
        rows = list(reader)
    if not rows:
        raise ValueError('No finished rounds in the log.')
    return rows


def validate(rows):
    sessions = {}
    for r in rows:
        sid, board = r['session_id'], r['board_id']
        n = int(r['round_number'])
        counts = [int(r[k]) for k in LEVEL_FEATURES]
        if not sid or not board or n < 1 or any(c < 0 for c in counts):
            raise ValueError('Missing session/board or invalid history.')
        previous = sessions.get(sid, [])
        outcomes = Counter(p['outcome'] for p in previous)
        # Each saved round should contain only earlier start/outcome counts.
        if counts[:4] != [len(previous), outcomes['win'], outcomes['loss'], outcomes['reset']] or n != len(previous)+1:
            raise ValueError('Missing/duplicate round or inconsistent pre-attempt history.')
        last_retries = int(previous[-1]['prior_retries']) if previous else 0
        max_extra = int(bool(previous) and previous[-1]['outcome'] == 'loss')
        if not last_retries <= counts[4] <= last_retries + max_extra:
            raise ValueError('Inconsistent retry count.')
        if previous and previous[-1]['outcome'] == 'abandoned':
            raise ValueError('A session cannot continue after abandonment.')
        started = datetime.fromisoformat(r['started_utc'])
        ended = datetime.fromisoformat(r['ended_utc'])
        duration = float(r['duration_seconds'])
        if (started.tzinfo is None or ended.tzinfo is None or ended < started or
                not math.isfinite(duration) or duration < 0 or
                (previous and started < datetime.fromisoformat(previous[-1]['ended_utc']))):
            raise ValueError('Invalid round timestamps.')
        score = float(r['loss_score'])
        recommended, selected = r['recommended_mode'], r['selected_mode']
        if (r['model'] != 'E08_XGBoost_tuned' or not 0 <= score <= 1 or
                recommended != ('practice' if score >= 0.5 else 'standard') or selected not in LIMITS or
                int(r['accepted_recommendation']) != int(recommended == selected)):
            raise ValueError('Inconsistent prediction or difficulty choice.')
        budget, moves, tiles = (int(r[k]) for k in ['moves_allowed', 'moves_used', 'tiles_owned'])
        outcome = r['outcome']
        expanded = 'base_moves_allowed' in r
        base = int(r['base_moves_allowed']) if expanded else LIMITS[selected]
        extra = int(r['extra_moves_granted']) if expanded else 0
        if (outcome not in OUTCOMES or base != LIMITS[selected] or extra not in (0,3) or
                budget != base+extra or not 0 <= moves <= budget or not 1 <= tiles <= 64):
            raise ValueError('Invalid move budget, tile count or outcome.')
        if expanded and int(r['round_points_before_bonus']) != (100 if outcome=='win' else 0):
            raise ValueError('Invalid round points.')
        label = '1' if outcome == 'loss' else '0' if outcome == 'win' else ''
        if (r['lost_attempt'] != label or (outcome == 'win' and tiles != 64) or
                (outcome == 'loss' and (moves != budget or tiles == 64)) or
                (outcome in ('reset', 'abandoned') and (tiles == 64 or
                  (moves == budget and not (expanded and outcome=='abandoned' and extra==0))))):
            raise ValueError('Outcome does not match board or loss label.')
        previous.append(r)
        sessions[sid] = previous
    return sessions


def summary(rows):
    sessions = validate(rows)
    outcomes = Counter(r['outcome'] for r in rows)
    matched = [r for r in rows if r['outcome'] in ('win', 'loss')]
    by_mode = {}
    for mode in LIMITS:
        subset = [r for r in matched if r['selected_mode'] == mode]
        wins = sum(r['outcome'] == 'win' for r in subset)
        by_mode[mode] = {'completed': len(subset), 'wins': wins, 'losses': len(subset)-wins,
                         'win_rate': wins/len(subset) if subset else None,
                         'mean_loss_score': mean(float(r['loss_score']) for r in subset) if subset else None}
    scores = [float(r['loss_score']) for r in matched]
    labels = [int(r['lost_attempt']) for r in matched]
    # Descriptive only: the player's selected move budget depends on the score.
    return {'records': len(rows), 'sessions': len(sessions),
            'unique_boards': len({r['board_id'] for r in rows}),
            'outcomes': {k: outcomes[k] for k in OUTCOMES}, 'completed': len(matched),
            'followed_recommendation': sum(int(r['accepted_recommendation']) for r in rows),
            'recommendations': {k: sum(r['recommended_mode'] == k for r in rows) for k in LIMITS},
            'by_selected_mode': by_mode,
            'practice_wins_over_standard_budget': sum(r['selected_mode'] == 'practice' and r['outcome'] == 'win' and int(r['moves_used']) > LIMITS['standard'] for r in rows),
            'observed_loss_rate': mean(labels) if labels else None,
            'mean_loss_score': mean(scores) if scores else None,
            'score_min': min(scores) if scores else None, 'score_max': max(scores) if scores else None,
            'threshold_agreements': sum(int(score >= .5) == y for score,y in zip(scores,labels)),
            'duration_seconds': round(sum(float(r['duration_seconds']) for r in rows),3),
            'interpretation': 'Single-player/session pilot, self-selected mode; not a holdout or a causal evaluation.'}


def audit(path):
    return {'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), **summary(read_records(path))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source), indent=2))


if __name__ == '__main__':
    main()
