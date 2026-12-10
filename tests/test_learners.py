import unittest

import numpy as np

from lab08_core import ShopParams, check_bellman_backup, check_q_learning, legal_mask
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


class LearnerTests(unittest.TestCase):
    def test_bellman_backup_matches_shop(self):
        check_bellman_backup(bellman_backup)

    def test_choice_and_update_match_shop(self):
        check_q_learning(epsilon_greedy, q_update)

    def test_greedy_tie_goes_to_smallest_legal_order(self):
        mask = legal_mask(ShopParams())
        q = np.zeros(mask.shape)
        q[~mask] = 1000
        q[8, 1:3] = 5
        self.assertEqual(epsilon_greedy(q, 8, 0.0, mask, np.random.default_rng(7)), 1)
