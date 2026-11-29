import unittest

from gameplay_ml.audit_demo_log import summary


def example():
    return {'session_id': 'example', 'round_number': '1', 'board_id': 'board',
            'started_utc': '2026-01-01T00:00:00+00:00', 'ended_utc': '2026-01-01T00:00:10+00:00',
            'duration_seconds': '10', 'model': 'E08_XGBoost_tuned', 'loss_score': '0.7',
            'recommended_mode': 'practice', 'selected_mode': 'practice', 'accepted_recommendation': '1',
            'moves_allowed': '18', 'moves_used': '14', 'tiles_owned': '64', 'prior_starts': '0',
            'prior_wins': '0', 'prior_failures': '0', 'prior_resets': '0', 'prior_retries': '0',
            'outcome': 'win', 'lost_attempt': '0'}


class DemoLogAuditTests(unittest.TestCase):
    def test_aggregate_and_reset(self):
        first = example()
        second = {**first, 'round_number': '2', 'prior_starts': '1', 'prior_wins': '1',
                  'started_utc': '2026-01-01T00:00:11+00:00', 'ended_utc': '2026-01-01T00:00:21+00:00',
                  'moves_used': '3', 'tiles_owned': '12', 'outcome': 'reset', 'lost_attempt': ''}
        result = summary([first, second])
        self.assertEqual(result['records'], 2)
        self.assertEqual(result['completed'], 1)
        self.assertEqual(result['outcomes']['reset'], 1)
        self.assertEqual(result['practice_wins_over_standard_budget'], 1)
        self.assertEqual(result['threshold_agreements'], 0)

    def test_reject_bad_counts_label_and_policy(self):
        with self.assertRaisesRegex(ValueError, 'pre-attempt history'):
            summary([{**example(), 'prior_wins': '1'}])
        with self.assertRaisesRegex(ValueError, 'loss label'):
            summary([{**example(), 'lost_attempt': '1'}])
        with self.assertRaisesRegex(ValueError, 'difficulty choice'):
            summary([{**example(), 'recommended_mode': 'standard'}])


if __name__ == '__main__':
    unittest.main()
