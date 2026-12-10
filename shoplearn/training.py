"""Train for more days using the state left by the last session."""

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self):
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"--{name} must be a non-negative integer")
        if type(self.alpha) not in (int, float) or not 0 < self.alpha <= 1:
            raise ValueError("--alpha must be greater than 0 and at most 1")
        if type(self.half_life) not in (int, float) or not self.half_life > 0:
            raise ValueError("--half-life must be positive (inf is allowed)")
        if type(self.epsilon) not in (int, float) or not 0 <= self.epsilon <= 1:
            raise ValueError("--epsilon must be between 0 and 1")


@dataclass
class Training:
    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    days_trained: int

    @classmethod
    def start(cls, settings: Settings):
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
        env.reset(seed=env_seed)
        mask = legal_mask(env.params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.int64)
        return cls(settings, q, visits, env, np.random.default_rng(agent_seed), 0)

    def advance(self, days: int) -> None:
        if type(days) is not int or days < 1:
            raise ValueError("--days must be a positive integer")
        mask = legal_mask(self.env.params)
        stock = self.env.get_state()["stock"]
        for _ in range(days):
            order = epsilon_greedy(self.q, stock, self.settings.epsilon, mask, self.agent_rng)
            next_stock, reward, terminated, truncated, _ = self.env.step(order)
            count = int(self.visits[stock, order])
            step = self.settings.alpha / (1.0 + count / self.settings.half_life)
            self.visits[stock, order] += 1
            q_update(self.q, stock, order, reward, next_stock, step, GAMMA, mask)
            stock = next_stock
            if terminated or truncated:
                # The last update uses the day's real end stock. Only then start a new episode.
                stock, _ = self.env.reset()
        self.days_trained += days
