"""Score the saved policy and compare the three shop policies."""

import hashlib

import numpy as np

from lab08_core import (
    ShopParams, compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy,
)
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, Training


def evaluate(run: Training) -> dict:
    params = run.env.params
    policy = greedy_policy(run.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    table_bytes = np.ascontiguousarray(run.q, dtype="<f8").tobytes()
    return {
        "days_trained": run.days_trained,
        "fee": run.settings.fee,
        "seed": run.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(table_bytes).hexdigest(),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict:
    comparison = compare_strategies(
        ShopParams(order_fixed_cost=fee), GAMMA,
        backup=bellman_backup, choose_action=epsilon_greedy, update=q_update,
        q_steps=days, seeds=tuple(range(n_seeds)),
    )
    fields = ("route", "runs", "score_mean", "score_sd", "regret_mean", "env_steps")
    routes = [{key: row[key] for key in fields} for row in comparison.rows()]
    return {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": comparison.optimum,
        "routes": routes,
    }
