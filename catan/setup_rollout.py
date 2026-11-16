from __future__ import annotations

import numpy as np

from . import audit as A
from . import engine as E
from .rollout import deciders, rollout_values


def search_candidates(action: int, q: np.ndarray, visits: np.ndarray, logits: np.ndarray, mask: np.ndarray,
                      k: int) -> list[int]:
    legal = np.flatnonzero(np.asarray(mask).astype(bool))
    vis = np.asarray(visits)[legal] > 0
    key = np.where(vis, np.nan_to_num(np.asarray(q, np.float64)[legal], nan=-np.inf), -np.inf)
    order = np.lexsort((-np.asarray(logits, np.float64)[legal], -key, ~vis))
    return list(dict.fromkeys([int(action)] + [int(a) for a in legal[order[:k]]]))


def after_states(states: np.ndarray, actions: np.ndarray, config: E.Config | None = None) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(states), E.STATE_SIZE), np.int32)
    movers = deciders(states)
    for j, (s, a) in enumerate(zip(states, actions)):
        g = A.game_from_state(s, config)
        g.apply(int(a))
        g.auto_forced()
        out[j] = E.encode_state(g.state())
    return out, movers


def mover_values(evaluator, states: np.ndarray, actions: np.ndarray, rollouts: int, *, seed: int,
                 num_envs: int = 2048, threads: int = 8, config: E.Config | None = None,
                 horizon: int | None = None) -> np.ndarray:
    nxt, movers = after_states(states, actions, config)
    v, _ = rollout_values(evaluator, nxt, rollouts, num_envs=num_envs, seed=seed, threads=threads, config=config,
                          observers=movers, horizon=horizon)
    return np.where(deciders(nxt) == movers, v, -v)


class SetupRollout:

    def __init__(self, evaluator, main, *, k: int = 8, rollouts: int = 256, sims: int = 1024, seed: int = 0,
                 num_envs: int = 2048, threads: int = 8, search_batch: int = 256, config: E.Config | None = None,
                 horizon: int | None = None, phases: tuple[int, ...] = (0, 1)):
        from .distill import search_config

        self.evaluator, self.main = evaluator, main
        self.k, self.rollouts, self.seed = k, rollouts, seed
        self.num_envs, self.threads, self.search_batch, self.config = num_envs, threads, search_batch, config
        self.horizon = horizon
        self.phases = tuple(phases)
        self.search_cfg = search_config(sims, seed, evaluator.obs_version, threads=2)
        self.calls = 0
        self.decisions = 0
        self.changed = 0

    def candidates(self, games: list[E.Game]) -> list[list[int]]:
        masks = np.stack([g.legal() for g in games]).astype(bool)
        obs = np.stack([g.obs(version=self.evaluator.obs_version) for g in games])
        logits, _ = A.net_forward(self.evaluator, obs)
        res = A.run_searches(self.evaluator, games, self.search_cfg, batch=self.search_batch)
        self._search_choice = [int(r["action"]) for r in res]
        return [search_candidates(r["action"], r["q"], r["visits"], lg, m, self.k)
                for r, lg, m in zip(res, logits, masks)]

    def setup_actions(self, env: E.VecEnv, idx: np.ndarray) -> np.ndarray:
        states = env.get_flat_states(idx)
        games = [A.game_from_state(s, self.config) for s in states]
        cands = self.candidates(games)
        picks = np.array(self._search_choice, np.int32)
        roll = [j for j, g in enumerate(games) if g.phase in self.phases]
        if roll:
            pair_states = np.concatenate([np.repeat(states[[j]], len(cands[j]), 0) for j in roll])
            pair_actions = np.concatenate([np.array(cands[j], np.int32) for j in roll])
            v = mover_values(self.evaluator, pair_states, pair_actions, self.rollouts,
                             seed=self.seed * 1_000_003 + self.calls, num_envs=self.num_envs, threads=self.threads,
                             config=self.config, horizon=self.horizon)
            off = np.cumsum([0] + [len(cands[j]) for j in roll])
            for i, j in enumerate(roll):
                picks[j] = cands[j][int(np.argmax(v[off[i]:off[i + 1]]))]
        self.calls += 1
        self.decisions += len(roll)
        self.changed += int((picks != np.array(self._search_choice)).sum())
        return picks

    def __call__(self, env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        from .tournament import env_phases

        in_setup = env_phases(env, idx) <= 1
        out = np.zeros(len(idx), np.int32)
        if (~in_setup).any():
            out[~in_setup] = self.main(env, obs, mask, idx[~in_setup])
        if in_setup.any():
            out[in_setup] = self.setup_actions(env, idx[in_setup])
        return out
