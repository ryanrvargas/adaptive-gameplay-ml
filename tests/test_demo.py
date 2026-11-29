import json
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib
import numpy as np
from xgboost import XGBClassifier

from gameplay_ml.demo import Game, LEVEL_FEATURES, SIZE, RoundLog, load_predictor, make_server, region


class DemoTests(unittest.TestCase):
    def test_persistent_round_logs(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'gameplay_log.csv'
            game = Game(lambda _: 0.75, seed=2, logger=RoundLog(path))
            game.start('standard')
            game.moves = game.limit - 1
            game.color((game.board[0][0] + 1) % 5)
            self.assertEqual(game.phase, 'lost')
            game.retry()
            game.start('practice')
            game.reset()
            game.start('practice')
            game.abandon()
            game.abandon()  # A second shutdown call must not duplicate the row.
            self.assertEqual(game.state()['logged_rounds'], 3)

            # A later session appends a win without replacing the initial rows.
            later = Game(lambda _: 0.25, seed=1, logger=RoundLog(path))
            later.original = [[1] * SIZE for _ in range(SIZE)]
            later.original[0][0] = 0
            later.prepare()
            later.start('standard')
            later.color(1)
            with path.open(encoding='utf-8', newline='') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r['outcome'] for r in rows], ['loss', 'reset', 'abandoned', 'win'])
            self.assertEqual([r['lost_attempt'] for r in rows], ['1', '', '', '0'])
            self.assertEqual([r['round_number'] for r in rows], ['1', '2', '3', '1'])
            self.assertEqual([r['session_id'] for r in rows[:3]], [game.session_id]*3)
            self.assertNotEqual(rows[3]['session_id'], game.session_id)
            self.assertEqual(rows[0]['board_id'], rows[1]['board_id'])
            self.assertEqual(rows[0]['accepted_recommendation'], '0')
            self.assertEqual(rows[1]['accepted_recommendation'], '1')
            self.assertEqual(rows[0]['prior_starts'], '0')
            self.assertEqual(rows[1]['prior_failures'], '1')
            self.assertEqual(rows[1]['prior_retries'], '1')
            self.assertEqual(rows[2]['prior_resets'], '1')
            self.assertEqual(rows[3]['tiles_owned'], '64')
            self.assertEqual(rows[3]['moves_used'], '1')

    def test_log_header_mismatch(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'gameplay_log.csv'
            path.write_text('unknown,columns\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different header'):
                RoundLog(path)
            self.assertEqual(path.read_text(), 'unknown,columns\n')

    def test_flood_and_win_at_move_limit(self):
        game = Game(lambda _: 0.6, seed=1)
        game.original = [[1] * SIZE for _ in range(SIZE)]
        game.original[0][0] = 0
        game.prepare()
        game.start('standard')
        game.moves = game.limit - 1
        self.assertEqual(game.snapshot['prior_starts'], 0)
        self.assertEqual(game.history.prior_starts, 1)
        game.color(0)  # Same color is not a move.
        self.assertEqual(game.moves, game.limit - 1)
        game.color(1)
        self.assertEqual(game.phase, 'won')
        self.assertEqual(len(region(game.board)), SIZE * SIZE)
        self.assertEqual(game.history.prior_wins, 1)
        self.assertEqual(game.history.prior_failures, 0)
        self.assertEqual(game.snapshot['prior_wins'], 0)
        game.new_board()
        self.assertEqual(game.snapshot['prior_wins'], 1)

    def test_loss_retry_reset_and_choice(self):
        inputs = []
        def predict(history):
            inputs.append(history.copy())
            return 0.75
        game = Game(predict, seed=2)
        self.assertEqual(game.suggested, 'practice')
        original = game.original
        game.start('standard')  # Player can decline the suggestion.
        game.moves = game.limit - 1
        game.color((game.board[0][0] + 1) % 5)
        self.assertEqual(game.phase, 'lost')
        self.assertEqual(game.history.prior_failures, 1)
        self.assertEqual(len(inputs), 1)  # Do not recompute during a round.
        game.retry()
        self.assertEqual(game.board, original)
        self.assertEqual(inputs[-1]['prior_retries'], 1)
        self.assertEqual(inputs[-1]['prior_failures'], 1)
        game.start('practice')
        self.assertEqual(game.limit, 18)
        game.reset()
        self.assertEqual(game.history.prior_resets, 1)
        self.assertEqual(game.history.prior_failures, 1)
        self.assertEqual(inputs[-1]['prior_starts'], 2)

    def test_local_model_loader(self):
        # Train only a synthetic fixture to test the saved-model interface.
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            settings = {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.3, 'n_jobs': 1,
                        'random_state': 42, 'tree_method': 'hist', 'objective': 'binary:logistic', 'eval_metric': 'logloss'}
            tuned = {'max_depth': 2, 'learning_rate': 0.1, 'n_estimators': 100, 'min_child_weight': 1}
            protocol = {'experiment': 'E08_quickplay_final_holdout', 'split': {'train_csv_sha256': 'fixture'},
                        'features': LEVEL_FEATURES, 'target': 'lost_attempt',
                        'manual': {'baseline_settings': {'XGBoost': settings}, 'best_parameters': {'XGBoost': tuned}}}
            metadata = {'experiment': protocol['experiment'], 'group': 'manual', 'train_csv_sha256': 'fixture',
                        'validation_selected_model': 'XGBoost (tuned)',
                        'details': {'XGBoost (tuned)': {'base_settings': settings, 'overrides': tuned}}}
            (folder/'protocol.json').write_text(json.dumps(protocol))
            (folder/'experiment.json').write_text(json.dumps(metadata))
            model = XGBClassifier(**{**settings, **tuned})
            model.fit(np.arange(100).reshape(20,5), np.arange(20)%2)
            joblib.dump(model, folder/'selected_model.joblib')
            predict = load_predictor(folder, folder/'protocol.json')
            state = Game(predict, seed=1).state()
            self.assertGreaterEqual(state['loss_score'], 0)
            self.assertLessEqual(state['loss_score'], 1)
            # The training-only artifact has explicit provenance, not test metrics.
            metadata.update(experiment='E08_training_only_demo_rebuild',
                            source_protocol=protocol['experiment'], test_used=False)
            (folder/'experiment.json').write_text(json.dumps(metadata))
            rebuilt = load_predictor(folder, folder/'protocol.json')
            self.assertEqual(Game(rebuilt, seed=1).state()['loss_score'], state['loss_score'])

    def test_local_http_game(self):
        with make_server(Game(lambda _: 0.6, seed=1), 0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}'
                with urlopen(url+'/state', timeout=3) as response:
                    self.assertEqual(json.load(response)['phase'], 'ready')
                data = json.dumps({'action':'start','value':'standard'}).encode()
                request = Request(url+'/action', data=data, headers={'Origin':url,'Content-Type':'application/json'})
                with urlopen(request, timeout=3) as response:
                    state = json.load(response)
                    self.assertEqual(state['phase'], 'playing')
                    self.assertEqual(state['history']['prior_starts'], 1)
                with self.assertRaises(HTTPError) as error:
                    urlopen(url+'/action', data=data, timeout=3)
                self.assertEqual(error.exception.code, 403)
                with self.assertRaises(HTTPError) as error:
                    urlopen(url+'/data/processed/quickplay_split/train.csv', timeout=3)
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()
