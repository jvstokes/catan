from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import engine as E

Policy = Callable[[E.VecEnv, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def bot_policy(kind: int) -> Policy:
    def act(env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return env.bot_actions(kind)[idx]

    return act


@dataclass
class MatchResult:
    games: int
    wins_a: int
    wins_b: int
    draws: int
    wins_a_first: int
    games_a_first: int
    mean_vp_a: float
    mean_vp_b: float
    mean_turns: float

    @property
    def win_rate_a(self) -> float:
        return (self.wins_a + 0.5 * self.draws) / max(1, self.games)

    def wilson(self, z: float = 1.96) -> tuple[float, float]:
        n, p = self.games, self.win_rate_a
        if n == 0:
            return (0.0, 1.0)
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (c - h, c + h)

    def __str__(self) -> str:
        lo, hi = self.wilson()
        return (
            f"A wins {self.wins_a}/{self.games} ({100 * self.win_rate_a:.1f}%, 95% CI {100 * lo:.1f}-{100 * hi:.1f}), "
            f"draws {self.draws}, A-first {self.wins_a_first}/{self.games_a_first}, "
            f"VP A {self.mean_vp_a:.1f} B {self.mean_vp_b:.1f}, turns {self.mean_turns:.1f}"
        )


def play_match(
    policy_a: Policy,
    policy_b: Policy,
    games: int,
    num_envs: int = 256,
    seed: int = 0,
    threads: int = 8,
    config: E.Config | None = None,
    obs_version: int = 2,
) -> MatchResult:
    env = E.VecEnv(num_envs, seed=seed, threads=threads, config=config, obs_version=obs_version)
    obs, mask, player = env.reset()
    a_seat = (np.arange(num_envs) % 2).astype(np.int32)
    started = num_envs
    active = np.ones(num_envs, bool)
    wins_a = wins_b = draws = wins_a_first = games_a_first = 0
    vp_a, vp_b, turns = [], [], []
    finished = 0
    while finished < games:
        actions = np.zeros(num_envs, np.int32)
        is_a = player == a_seat
        idx_a = np.flatnonzero(is_a & active)
        idx_b = np.flatnonzero(~is_a & active)
        if len(idx_a):
            actions[idx_a] = policy_a(env, obs, mask, idx_a)
        if len(idx_b):
            actions[idx_b] = policy_b(env, obs, mask, idx_b)
        idx_off = np.flatnonzero(~active)
        if len(idx_off):
            actions[idx_off] = mask[idx_off].argmax(1)
        obs, mask, player, done, info = env.step(actions)
        for i in np.flatnonzero(done):
            if not active[i]:
                continue
            finished += 1
            w, seat_a = info[i, 0], a_seat[i]
            if seat_a == 0:
                games_a_first += 1
            if w < 0:
                draws += 1
            elif w == seat_a:
                wins_a += 1
                wins_a_first += seat_a == 0
            else:
                wins_b += 1
            vp_a.append(info[i, 1 + seat_a])
            vp_b.append(info[i, 2 - seat_a])
            turns.append(info[i, 3])
            a_seat[i] = 1 - seat_a
            if started >= games:
                active[i] = False
            else:
                started += 1
    env.close()
    return MatchResult(
        games=finished,
        wins_a=wins_a,
        wins_b=wins_b,
        draws=draws,
        wins_a_first=wins_a_first,
        games_a_first=games_a_first,
        mean_vp_a=float(np.mean(vp_a)),
        mean_vp_b=float(np.mean(vp_b)),
        mean_turns=float(np.mean(turns)),
    )


if __name__ == "__main__":
    import time

    t = time.time()
    print("greedy vs random:", play_match(bot_policy(E.BOT_GREEDY), bot_policy(E.BOT_RANDOM), 400), f"{time.time() - t:.1f}s")
    t = time.time()
    print("greedy vs greedy:", play_match(bot_policy(E.BOT_GREEDY), bot_policy(E.BOT_GREEDY), 400), f"{time.time() - t:.1f}s")
