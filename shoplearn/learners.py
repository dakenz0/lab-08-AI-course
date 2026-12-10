"""The three learning functions from Lab 07."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return the expected value of each legal order at each stock level."""
    # Summing over tomorrow's stock leaves one row per action and one column per state.
    future_by_action = p_next @ v
    q = reward + gamma * future_by_action.T
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Explore uniformly among legal orders, or choose the best legal order."""
    orders = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(orders))
    best_index = np.argmax(q[state, orders])
    return int(orders[best_index])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Use the observed day to update only the order the learner tried."""
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
