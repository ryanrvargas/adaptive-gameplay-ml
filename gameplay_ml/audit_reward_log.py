"""Summarize explicit reward-offer choices without treating abandoned offers as declines."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def audit(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    offers={}
    for row in rows:
        offers.setdefault(row['offer_id'],[]).append(row)
    by_type={}
    allowed=[['offered'],['offered','accepted'],['offered','declined'],['offered','abandoned'],
             ['offered','accepted','completed'],['offered','accepted','cancelled'],['offered','accepted','abandoned']]
    for group in offers.values():
        events=[r['event'] for r in group]
        if events not in allowed:
            raise ValueError('Invalid offer event sequence.')
        first=group[0]
        kind=first['offer_type']
        if kind not in ('extra_moves','bonus_points'):
            raise ValueError('Unknown reward type.')
        context=set(first)-{'event','event_utc','granted_moves','granted_points'}
        for row in group:
            if any(row[k]!=first[k] for k in context):
                raise ValueError('Offer context changed after it was presented.')
            expected=(3,0) if kind=='extra_moves' else (0,50)
            if (int(row['offered_moves']),int(row['offered_points']))!=expected:
                raise ValueError('Unexpected reward amount.')
            granted=(int(row['granted_moves']),int(row['granted_points']))
            if granted!=(expected if row['event']=='completed' else (0,0)):
                raise ValueError('Reward credited without a completed simulation.')
        counter=by_type.setdefault(kind,Counter())
        counter.update(events)
        if events[-1] in ('offered','accepted'):
            counter['unfinished']+=1
    report={}
    for kind,c in by_type.items():
        decided=c['accepted']+c['declined']
        report[kind]={**{k:c[k] for k in ['offered','accepted','declined','completed','cancelled','abandoned','unfinished']},
                      'explicit_decisions':decided,'acceptance_rate':c['accepted']/decided if decided else None}
    return {'offers':len(offers),'events':len(rows),'by_type':report,
            'interpretation':'Descriptive simulated choices only; no trained ad acceptance or revenue model.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,default=Path('results/reward_offer_log.csv'),nargs='?')
    args=parser.parse_args()
    print(json.dumps(audit(args.source),indent=2))


if __name__=='__main__':main()
