from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import rollout as R
from catan import setup_rollout as SR


class BuilderEvaluator:

    obs_version = 2

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, (E.OBS_V2.obs_dim, E.NUM_ACTIONS)).astype(np.float32)
        self.bias = np.zeros(E.NUM_ACTIONS, np.float32)
        for lo, hi, b in ((E.A_CITY, E.A_ROAD, 5), (E.A_SETTLE, E.A_CITY, 4), (E.A_BUYDEV, E.A_TRADE, 3),
                          (E.A_KNIGHT, E.A_END, 2.5), (E.A_ROAD, E.A_ROBBER, 2), (E.A_TRADE, E.A_KNIGHT, 1)):
            self.bias[lo:hi] = b

    def __call__(self, obs, mask, n):
        x = np.asarray(obs[:n], np.float32)
        return x @ self.w + self.bias, np.zeros(n, np.float32)


def positions(n: int = 24, steps: int = 150, seed: int = 3) -> tuple[E.VecEnv, np.ndarray]:
    env = E.VecEnv(n, seed=seed, threads=2)
    _, mask, _ = env.reset()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int32)
        _, mask, _, _, _ = env.step(acts)
    return env, env.get_flat_states(np.arange(n))


def field_slices() -> dict[str, slice]:
    out, off = {}, 0
    for name, k in E.STATE_FIELDS:
        out[name] = slice(off, off + k)
        off += k
    return out


def test_set_states_round_trip():
    env, states = positions()
    n = len(states)
    other = E.VecEnv(n, seed=99, threads=2)
    other.reset()
    other.set_states(np.arange(n), states, np.arange(n))
    assert (other.get_flat_states(np.arange(n)) == states).all()
    assert (other.obs == env.obs).all() and (other.mask == env.mask).all() and (other.player == env.player).all()
    before = other.get_flat_states(np.arange(n))
    other.set_states(np.array([3]), states[[0]], np.array([5]))
    after = other.get_flat_states(np.arange(n))
    assert (after[3] == states[0]).all() and (np.delete(after, 3, 0) == np.delete(before, 3, 0)).all()


def test_determinize_changes_only_hidden_information():
    env, states = positions(steps=400)
    n = len(states)
    dec = R.deciders(states)
    assert (dec == env.player).all()
    other = E.VecEnv(n, seed=1, threads=2)
    other.reset()
    other.set_states(np.arange(n), states, np.arange(n) + 11, dec)
    got = other.get_flat_states(np.arange(n))
    f = field_slices()
    hidden = {"deck"} | {f"p{p}_{k}" for p in (0, 1) for k in ("dev", "dev_new")}
    for name, s in f.items():
        if name not in hidden:
            assert (got[:, s] == states[:, s]).all(), name
    for i in range(n):
        me, op = dec[i], 1 - dec[i]
        for k in ("dev", "dev_new"):
            assert (got[i, f[f"p{me}_{k}"]] == states[i, f[f"p{me}_{k}"]]).all()
        pool = lambda row: np.bincount(np.concatenate([
            np.repeat(np.arange(5), row[f[f"p{op}_dev"]]), np.repeat(np.arange(5), row[f[f"p{op}_dev_new"]]),
            row[f["deck"]][: row[f["deck_n"]][0]]]), minlength=5)
        assert (pool(got[i]) == pool(states[i])).all()
        assert got[i, f[f"p{op}_dev"]].sum() == states[i, f[f"p{op}_dev"]].sum()


def test_rollouts_deterministic_and_seeded():
    _, states = positions(n=6, steps=60, seed=8)
    ev = BuilderEvaluator(2)
    v1, w1 = R.rollout_values(ev, states, 16, num_envs=20, seed=4, threads=2)
    v2, w2 = R.rollout_values(ev, states, 16, num_envs=33, seed=4, threads=2)
    assert (w1 == w2).all() and np.allclose(v1, v2)
    _, w3 = R.rollout_values(ev, states, 16, num_envs=20, seed=5, threads=2)
    assert (w3 != w1).any()
    assert 0 < w1.sum() < 6 * 16, "games should finish with both seats winning some"
    assert ((w1 >= 0) & (w1 <= 16)).all() and np.allclose(v1, 2 * w1 / 16 - 1)


def test_after_states_match_env_steps():
    env = E.VecEnv(12, seed=21, threads=2)
    _, mask, _ = env.reset()
    rng = np.random.default_rng(21)
    for _ in range(5):
        states = env.get_flat_states(np.arange(12))
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int32)
        nxt, movers = SR.after_states(states, acts)
        assert (movers == env.player).all()
        _, mask, _, _, _ = env.step(acts)
        assert (env.get_flat_states(np.arange(12)) == nxt).all()


def test_mover_values_sign():
    env, states = positions(n=4, steps=2, seed=30)
    ev = BuilderEvaluator(3)
    acts = np.array([np.flatnonzero(env.mask[i])[0] for i in range(4)], np.int32)
    v = SR.mover_values(ev, states, acts, 8, seed=2, num_envs=16, threads=2)
    nxt, movers = SR.after_states(states, acts)
    raw, _ = R.rollout_values(ev, nxt, 8, num_envs=16, seed=2, threads=2)
    assert np.allclose(v, np.where(R.deciders(nxt) == movers, raw, -raw))


def test_horizon():
    _, states = positions(n=5, steps=40, seed=12)
    ev = BuilderEvaluator(4)
    full, w_full = R.rollout_values(ev, states, 8, num_envs=16, seed=6, threads=2)
    far, w_far = R.rollout_values(ev, states, 8, num_envs=16, seed=6, threads=2, horizon=100_000)
    assert (w_far == w_full).all() and np.allclose(far, full)
    cut, w_cut = R.rollout_values(ev, states, 8, num_envs=16, seed=6, threads=2, horizon=0)
    assert np.allclose(cut, 0.0) and np.allclose(w_cut, 4.0)
    mean, var = R.rollout_moments(ev, states, 8, num_envs=16, seed=6, threads=2)
    assert np.allclose(mean, full) and np.allclose(var, 1 - full ** 2)


def test_opponent_plays_only_the_other_seat():
    _, states = positions(n=4, steps=40, seed=17)
    ev = BuilderEvaluator(5)
    obs_of = R.deciders(states)
    seen = []

    def same(env, obs, mask, idx):
        seen.append(env.player[idx].copy())
        logits, _ = ev(obs[idx], mask[idx], len(idx))
        return np.where(mask[idx].astype(bool), logits, -np.inf).argmax(1).astype(np.int32)

    base, w0 = R.rollout_values(ev, states, 8, num_envs=16, seed=3, threads=2)
    v, w = R.rollout_values(ev, states, 8, num_envs=16, seed=3, threads=2, opponent=same)
    assert (w == w0).all() and np.allclose(v, base)
    assert seen and all(len(p) for p in seen)
    first_legal = lambda env, obs, mask, idx: mask[idx].argmax(1).astype(np.int32)
    _, w2 = R.rollout_values(ev, states, 8, num_envs=16, seed=3, threads=2, opponent=first_legal)
    assert (w2 != w0).any()
    calls = []

    def spy(env, obs, mask, idx):
        calls.append(env.player[idx].copy())
        return first_legal(env, obs, mask, idx)

    one = np.repeat(states[:1], 2, 0)
    R.rollout_values(ev, one, 4, num_envs=8, seed=3, threads=2, opponent=spy, observers=np.full(2, obs_of[0]))
    assert all((p != obs_of[0]).all() for p in calls)


def test_streams_share_rollouts():
    _, states = positions(n=3, steps=40, seed=19)
    ev = BuilderEvaluator(6)
    twice = np.repeat(states[:1], 2, 0)
    v, w = R.rollout_values(ev, twice, 8, num_envs=16, seed=2, threads=2, streams=np.array([100, 100]))
    assert w[0] == w[1] and v[0] == v[1]
    v_def, w_def = R.rollout_values(ev, states, 8, num_envs=16, seed=2, threads=2)
    v_exp, w_exp = R.rollout_values(ev, states, 8, num_envs=16, seed=2, threads=2, streams=np.arange(3) * 8)
    assert (w_def == w_exp).all() and np.allclose(v_def, v_exp)


def test_search_candidates_rank_visited_by_q():
    mask = np.zeros(E.NUM_ACTIONS, bool)
    mask[[3, 5, 7, 9, 11]] = True
    visits = np.zeros(E.NUM_ACTIONS, np.int32)
    visits[[3, 5, 7]] = (100, 30, 30)
    q = np.full(E.NUM_ACTIONS, np.nan, np.float32)
    q[[3, 5, 7]] = (0.2, -0.3, 0.1)
    logits = np.zeros(E.NUM_ACTIONS, np.float32)
    logits[[9, 11]] = (-1.0, 2.0)
    assert SR.search_candidates(5, q, visits, logits, mask, 4) == [5, 3, 7, 11]
    assert SR.search_candidates(3, q, visits, logits, mask, 10) == [3, 7, 5, 11, 9]


def test_first_move_opens_every_rollout():
    ev = BuilderEvaluator(2)
    g = E.Game(seed=5)
    state = E.encode_state(g.state())
    moves = np.flatnonzero(g.legal())[:5]
    states = np.repeat(state[None], len(moves), 0)
    after, movers = SR.after_states(states, moves)
    streams = np.full(len(moves), 77, np.int64)
    kw = dict(num_envs=64, seed=4, threads=2, observers=movers, horizon=8, streams=streams)
    w1, q1 = R._rollouts(ev, states, 16, first=moves, **kw)
    w2, q2 = R._rollouts(ev, after, 16, **kw)
    same_seat = R.deciders(after) == movers
    assert np.allclose(w1[same_seat], w2[same_seat]) and np.allclose(q1, q2)
    assert np.allclose(w1[~same_seat], 16 - w2[~same_seat])
    mixed = moves.copy()
    mixed[::2] = -1
    w3, _ = R._rollouts(ev, states, 16, first=mixed, **kw)
    w0, _ = R._rollouts(ev, states, 16, **kw)
    assert np.allclose(w3[::2], w0[::2]) and np.allclose(w3[1::2], w1[1::2])
    env, pos = positions(n=40, steps=60, seed=9)
    rolls = np.flatnonzero(env.mask[:, E.A_ROLL].astype(bool) & (env.mask.sum(1) >= 2))
    if len(rolls):
        j = rolls[:1]
        w, q = R._rollouts(ev, pos[j], 32, num_envs=32, seed=1, threads=2, horizon=1, first=np.array([E.A_ROLL]))
        assert q[0] > 0 or w[0] >= 0
