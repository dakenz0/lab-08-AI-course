import unittest

import numpy as np

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, Training


class TrainingTests(unittest.TestCase):
    def test_every_q_value_and_visit_matches_reference(self):
        cases = (
            (Settings(fee=0, seed=0), 1),
            (Settings(fee=200, seed=19), 101),
            (Settings(fee=45, seed=2**40, alpha=0.7, half_life=2.5, epsilon=0.9), 407),
            (Settings(fee=100, seed=1, alpha=1.0, half_life=float("inf"), epsilon=0), 219),
        )
        for settings, days in cases:
            with self.subTest(settings=settings, days=days):
                actual = Training.start(settings)
                visits = np.zeros_like(actual.visits)
                reference_q = None

                def record_update(q, state, action, reward, next_state, alpha, gamma, mask):
                    nonlocal reference_q
                    q_update(q, state, action, reward, next_state, alpha, gamma, mask)
                    visits[state, action] += 1
                    reference_q = q

                run_q_learning(
                    ShopParams(order_fixed_cost=settings.fee), GAMMA, days, settings.seed,
                    epsilon_greedy, record_update, settings.alpha, settings.half_life,
                    settings.epsilon,
                )
                actual.advance(days)
                self.assertEqual(actual.q.tobytes(), reference_q.tobytes())
                np.testing.assert_array_equal(actual.visits, visits)
                self.assertEqual(actual.days_trained, days)

    def test_calendar_resets_stock_and_day_at_the_boundary(self):
        run = Training.start(Settings(60, 2))
        run.advance(99)
        self.assertEqual(run.env.get_state()["day"], 99)
        run.advance(1)
        shop = run.env.get_state()
        self.assertEqual((shop["stock"], shop["day"]), (run.env.params.start_stock, 0))
        run.advance(1)
        self.assertEqual(run.env.get_state()["day"], 1)
