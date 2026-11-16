from __future__ import annotations

import time
from typing import Callable

import numpy as np

from . import audit as A
from . import engine as E

def _offset(field: str) -> int:
    off = 0
    for name, k in E.STATE_FIELDS:
        if name == field:
            return off
        off += k
    raise KeyError(field)


_DECISION_OFFSET, _TURN_OFFSET = _offset("decision"), _offset("turn")


def deciders(states: np.ndarray) -> np.ndarray:
    return np.asarray(states)[:, _DECISION_OFFSET].astype(np.int32)


def rollout_values(evaluator, states: np.ndarray, rollouts: int, **kw) -> tuple[np.ndarray, np.ndarray]:
    win_sum, _ = _rollouts(evaluator, states, rollouts, **kw)
    return 2.0 * win_sum / rollouts - 1.0, win_sum


def rollout_moments(evaluator, states: np.ndarray, rollouts: int, **kw) -> tuple[np.ndarray, np.ndarray]:
    win_sum, sq_sum = _rollouts(evaluator, states, rollouts, **kw)
    mean = 2.0 * win_sum / rollouts - 1.0
    return mean, np.maximum(0.0, sq_sum / rollouts - mean ** 2)


def _rollouts(evaluator, states: np.ndarray, rollouts: int, *, num_envs: int = 2048, seed: int = 0,
              threads: int = 8, config: E.Config | None = None, observers: np.ndarray | None = None,
              horizon: int | None = None, opponent=None, streams: np.ndarray | None = None,
              log: Callable[[str], None] | None = None, first: np.ndarray | None = None, vp_belief=None
              ) -> tuple[np.ndarray, np.ndarray]:
    states = np.ascontiguousarray(states, np.int32)
    n = len(states)
    total = n * rollouts
    dec = deciders(states)
    obs_of = dec if observers is None else np.asarray(observers, np.int32)
    stop_turn = states[:, _TURN_OFFSET].astype(np.int64) + (horizon if horizon is not None else 1 << 40)
    win_sum = np.zeros(n, np.float64)
    sq_sum = np.zeros(n, np.float64)
    done_count = np.zeros(n, np.int64)
    m = max(1, min(num_envs, total))
    env = E.VecEnv(m, seed=seed, threads=threads, config=config or E.Config(), obs_version=evaluator.obs_version)
    env.reset()
    if vp_belief is not None:
        env.set_vp_belief(vp_belief)
    job = np.full(m, -1, np.int64)
    base = np.uint64(seed) << np.uint64(32)
    first_move = None if first is None else np.asarray(first, np.int64)
    first = np.arange(n, dtype=np.int64) * rollouts if streams is None else np.asarray(streams, np.int64)

    opening = None if first_move is None else np.full(m, -1, np.int64)

    def assign(envs: np.ndarray, jobs: np.ndarray):
        job[envs] = jobs
        k = jobs // rollouts
        env.set_states(envs, states[k], base + (first[k] + jobs % rollouts).astype(np.uint64), obs_of[k])
        if opening is not None:
            opening[envs] = first_move[k]

    assign(np.arange(m), np.arange(m))
    nxt = m
    active = np.ones(m, bool)
    t0 = last = time.perf_counter()
    while active.any():
        actions = env.mask.argmax(1).astype(np.int32)
        forced = active & (opening >= 0) if opening is not None else np.zeros(m, bool)
        theirs = active & ~forced & (env.player != obs_of[job // rollouts]) if opponent is not None else np.zeros(m, bool)
        if theirs.any():
            actions[theirs] = opponent(env, env.obs, env.mask, np.flatnonzero(theirs))
        idx = np.flatnonzero(active & ~theirs & ~forced)
        if len(idx):
            obs = env.obs if len(idx) == m else env.obs[idx]
            logits, _ = A.net_forward(evaluator, obs)
            legal = env.mask[idx].astype(bool)
            actions[idx] = np.where(legal, logits, -np.inf).argmax(1)
        if forced.any():
            f = np.flatnonzero(forced)
            assert env.mask[f, opening[f]].all(), "a rollout's opening move is not legal in its position"
            actions[f] = opening[f]
            opening[f] = -1
        _, _, _, done, info = env.step(actions)
        done = done.astype(bool)
        fin = np.flatnonzero(done & active)
        if len(fin):
            k = job[fin] // rollouts
            won = (info[fin, 0] == dec[k]).astype(np.float64)
            np.add.at(win_sum, k, won)
            np.add.at(sq_sum, k, 1.0)
            np.add.at(done_count, k, 1)
        cut = np.flatnonzero(active & ~done & (env.turn >= stop_turn[job // rollouts]))
        if len(cut):
            k = job[cut] // rollouts
            _, v = A.net_forward(evaluator, env.obs[cut])
            v = np.where(env.player[cut] == dec[k], v, -v).astype(np.float64)
            np.add.at(win_sum, k, 0.5 * (v + 1))
            np.add.at(sq_sum, k, v * v)
            np.add.at(done_count, k, 1)
            fin = np.concatenate([fin, cut])
        if len(fin):
            take = min(len(fin), total - nxt)
            if take:
                assign(fin[:take], np.arange(nxt, nxt + take))
                nxt += take
            active[fin[take:]] = False
        if log and time.perf_counter() - last > 30:
            last = time.perf_counter()
            log(f"  rollouts: {int(done_count.sum())}/{total} [{last - t0:.0f}s]")
    env.close()
    assert (done_count == rollouts).all()
    return win_sum, sq_sum
