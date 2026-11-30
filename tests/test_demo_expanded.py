import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gameplay_ml.demo import Game, RoundLog, LOG_V2_FIELDS, OFFER_FIELDS, SIZE
from gameplay_ml.demo_retention import Profile, FEATURES
from gameplay_ml.audit_reward_log import audit


class ExpandedDemoTests(unittest.TestCase):
    def test_first_day_window_and_return(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'profile.json'
            now = [datetime(2026,1,1,tzinfo=timezone.utc)]
            profile = Profile(lambda counts: counts['early_events']/100, path, lambda: now[0])
            self.assertEqual(profile.state()['inputs']['early_events'],2)
            profile.event('level_start'); profile.event('color_move'); profile.event('level_end'); profile.event('post_score')
            self.assertEqual(profile.state()['inputs'], dict(zip(FEATURES,[6,1,1,1,1])))
            original = profile.state()['inputs']
            now[0] += timedelta(days=1)
            later = Profile(profile.predict,path,lambda:now[0])
            self.assertEqual(later.state()['status'],'frozen')
            self.assertEqual(later.state()['return_observation'],'returned')
            self.assertEqual(later.state()['inputs'],original)
            later.event('level_start')
            self.assertEqual(later.state()['inputs'],original)

    def test_optional_rescue_and_bonus(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); ticks=[0]
            round_path, offer_path = root/'rounds.csv', root/'offers.csv'
            game = Game(lambda _: .75, seed=2, logger=RoundLog(round_path,LOG_V2_FIELDS),
                        profile=Profile(lambda _: .4), offer_logger=RoundLog(offer_path,OFFER_FIELDS),
                        enable_rewards=True, clock=lambda:ticks[0])
            game.start('standard'); game.moves=game.limit-1
            game.color((game.board[0][0]+1)%5)
            self.assertEqual(game.phase,'offer')
            self.assertEqual(game.history.prior_failures,0)
            oid=game.offer['id']; game.act('ad_accept',oid)
            with self.assertRaisesRegex(ValueError,'not finished'):
                game.act('ad_complete',oid)
            ticks[0]+=3;game.act('ad_complete',oid)
            self.assertEqual((game.phase,game.limit,game.extra_moves),('playing',15,3))
            with self.assertRaisesRegex(ValueError,'no longer available'):
                game.act('ad_complete',oid)
            game.board=[[1]*SIZE for _ in range(SIZE)];game.board[0][0]=0
            game.color(1)
            self.assertEqual((game.phase,game.points),('won',100))
            bonus=game.offer['id'];game.act('ad_accept',bonus);ticks[0]+=3;game.act('ad_complete',bonus)
            self.assertEqual(game.points,150)
            self.assertEqual(game.state()['offer_counts']['completed'],2)
            with round_path.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['moves_allowed'],'15');self.assertEqual(rows[0]['extra_moves_granted'],'3')
            from gameplay_ml.audit_demo_log import audit as audit_rounds
            self.assertEqual(audit_rounds(round_path)['outcomes']['win'],1)
            with offer_path.open(newline='',encoding='utf-8') as f: offers=list(csv.DictReader(f))
            self.assertEqual([r['event'] for r in offers],['offered','accepted','completed']*2)
            self.assertEqual([r['granted_moves'] for r in offers],['0','0','3','0','0','0'])
            self.assertEqual([r['granted_points'] for r in offers],['0','0','0','0','0','50'])
            self.assertEqual(len({r['early_events'] for r in offers[:3]}),1)
            report=audit(offer_path)
            self.assertEqual(report['offers'],2)
            self.assertEqual(report['by_type']['extra_moves']['acceptance_rate'],1.0)

    def test_decline_cancel_abandon(self):
        for action in ['ad_decline','ad_cancel','abandoned']:
            game=Game(lambda _: .2,seed=2,enable_rewards=True)
            game.start('standard');game.moves=game.limit-1;game.color((game.board[0][0]+1)%5)
            oid=game.offer['id']
            if action=='abandoned':game.abandon();self.assertEqual(game.phase,'abandoned')
            else:
                if action=='ad_cancel':game.act('ad_accept',oid)
                game.act(action,oid);self.assertEqual(game.phase,'lost')
            self.assertEqual(game.points,0);self.assertEqual(game.extra_moves,0)


if __name__=='__main__':unittest.main()
