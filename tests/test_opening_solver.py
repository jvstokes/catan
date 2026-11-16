from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import audit as A
from catan import engine as E
from catan import opening_solver as OS
from catan.search import SearchConfig, SearchPlayer
from tests.test_rollout import BuilderEvaluator


class StubPool:

    def __init__(self):
        self.rollouts = 0
        self.wall = 0.0
        self.calls = []

    def value(self, state: np.ndarray) -> float:
        return float(np.sin(np.dot(state.astype(np.float64), np.arange(len(state)) % 97)))

    def values(self, states, observers, streams, rollouts):
        self.calls.append((len(states), np.asarray(streams).copy()))
        self.rollouts += len(states) * rollouts
        return np.array([self.value(s) for s in states]), np.zeros(len(states))


def solver(kinds=OS.KINDS, k=3, k2=2):
    ev = BuilderEvaluator(1)
    cfg = SearchConfig(sims=64, seed=3, obs_version=2)
    main = SearchPlayer(ev, cfg, max_searches=8)
    return OS.OpeningSolver(ev, main, StubPool(), cfg, k=k, k2=k2, rollouts=4, kinds=kinds, search_batch=8)


def test_kinds_follow_the_snake_order():
    g = E.Game(seed=5)
    seen = []
    while g.phase <= 1:
        s = OS.flat(g)
        if g.phase == 0:
            seen.append(OS.kind_of(s))
        else:
            assert OS.kind_of(s) is None
        g.apply(int(np.flatnonzero(g.legal())[0]))
        g.auto_forced()
    assert seen == ["first1", "pair", "second2", "first2"]


def test_candidates_and_picks():
    sv = solver()
    g = E.Game(seed=7)
    states = [OS.flat(g)]
    g.apply(int(np.flatnonzero(g.legal())[3]))
    g.auto_forced()
    g.apply(int(np.flatnonzero(g.legal())[0]))
    g.auto_forced()
    states.append(OS.flat(g))
    states = np.stack(states)
    res = A.run_searches(sv.evaluator, [A.game_from_state(s) for s in states], sv.search_cfg, batch=8)
    cands = sv.candidates(states, res)
    assert [c[1] for c in cands[0]][0] == [int(res[0]["action"])]
    assert all(len(m) == 1 for _, m in cands[0]) and len(cands[0]) == sv.k + 1
    pair = [m for _, m in cands[1]]
    assert pair[0][0] == int(res[1]["action"]) and all(len(m) == 3 for m in pair)
    assert len({m[0] for m in pair}) == sv.k + 1 and len(pair) <= (sv.k + 1) * (sv.k2 + 1)
    for st, (a1, r1, a2) in cands[1]:
        h = OS.after(states[1], a1)
        if r1 >= 0:
            h = OS.after(h, r1)
        assert (OS.flat(OS.after(h, a2)) == st).all()
    picks, info = sv.pick(states, res)
    for j in range(2):
        vals = [sv.pool.value(st) for st, _ in cands[j]]
        assert picks[j] == cands[j][int(np.argmax(vals))][1]
        assert info[j]["best"] == int(np.argmax(vals))
    _, streams = sv.pool.calls[-1]
    assert len(set(streams[: len(cands[0])])) == 1 and streams[len(cands[0])] != streams[0]


def test_tails_reproduce_the_pair_played():
    sv = solver()
    g = E.Game(seed=9)
    g.apply(int(np.flatnonzero(g.legal())[5]))
    g.auto_forced()
    g.apply(int(np.flatnonzero(g.legal())[0]))
    g.auto_forced()
    s_pair = OS.flat(g)
    res = A.run_searches(sv.evaluator, [g], sv.search_cfg, batch=8)
    a1 = int(res[0]["action"])
    h = OS.after(g, a1)
    road = int(np.flatnonzero(h.legal())[-1]) if h.phase == 1 else -1
    if road >= 0:
        h = OS.after(h, road)
    res2 = A.run_searches(sv.evaluator, [h], sv.search_cfg, batch=8)
    tails = [{"state": OS.flat(h), "result": res2[0]}]
    cands = sv.candidates(s_pair[None], res, tails)
    assert cands[0][0][1] == [a1, road, int(res2[0]["action"])]
    assert (cands[0][0][0] == OS.flat(OS.after(h, int(res2[0]["action"])))).all()


def test_policy_plays_planned_pairs():
    sv = solver(kinds=("pair",))
    env = E.VecEnv(4, seed=11, threads=2, obs_version=2)
    obs, mask, player = env.reset()
    rng = np.random.default_rng(0)
    played = {i: [] for i in range(4)}
    while True:
        ph = np.array([env.get_state(i)["phase"] for i in range(4)])
        if (ph > 1).all():
            break
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int32)
        seat1 = np.flatnonzero((player == 1) & (ph <= 1))
        if len(seat1):
            acts[seat1] = sv(env, obs, mask, seat1)
            for i, a in zip(seat1, acts[seat1]):
                played[int(i)].append(int(a))
        obs, mask, player, _, _ = env.step(acts)
    assert sv.decisions["pair"] == 4 and not sv.plans
    for i in range(4):
        assert len(played[i]) >= 3


def test_successive_halving():
    sv = solver(k=7)
    sv.rollouts, sv.halving = 32, (4, 16)
    g = E.Game(seed=13)
    res = A.run_searches(sv.evaluator, [g], sv.search_cfg, batch=8)
    picks, info = sv.pick(OS.flat(g)[None], res)
    cands = sv.candidates(OS.flat(g)[None], res)[0]
    vals = np.array([sv.pool.value(st) for st, _ in cands])
    assert picks[0] == cands[int(np.argmax(vals))][1]
    r = info[0]["rollouts"]
    assert sorted(r.tolist()) == [4] * 6 + [32] * 2
    (_, s0), (_, s1), (_, s2) = sv.pool.calls[-3:]
    assert len(set(s0)) == 1 and (s1 == s0[0] + 4).all() and (s2 == s0[0] + 16).all()


class StubOpponent:

    def decide(self, states, legal):
        n = len(states)
        p = np.zeros((n, E.NUM_ACTIONS))
        for i, (s, m) in enumerate(zip(states, legal)):
            x = E.encode_state(s).astype(np.float64)
            z = np.cos(np.arange(E.NUM_ACTIONS) * (1 + x.sum() % 7)) * 6
            z = np.where(m, z, -np.inf)
            e = np.exp(z - z.max())
            p[i] = e / e.sum()
        return p.argmax(1), p, np.zeros(n), np.zeros(n, bool)


def test_reply_tree():
    sv = solver(k=3)
    sv.opponent, sv.replies, sv.first1 = StubOpponent(), 4, "minimax"
    sv.tree_levels, sv.tree_keep = (4, 8, 16), (2, 1)
    g = E.Game(seed=17)
    res = A.run_searches(sv.evaluator, [g], sv.search_cfg, batch=8)
    (t,) = sv.reply_tree(OS.flat(g)[None], res)
    assert t["moves"][0] == [int(res[0]["action"])] and len(t["moves"]) == 4
    for c in range(4):
        m = t["cand"] == c
        assert m.sum() == 4 and np.isclose(t["weight"][m].sum(), 1.0)
    for leaf, (o1, o_r1, o2, o_r2), (r1, s2), c in zip(t["leaf"], t["reply"], t["ours"], t["cand"]):
        h = OS.after(OS.flat(g), t["moves"][c][0])
        for mv in (r1, o1, o_r1, o2, o_r2, s2):
            if mv >= 0:
                h = OS.after(h, int(mv))
        assert (OS.flat(h) == leaf).all()
        d = E.decode_state(leaf)
        assert d["p0_n_settle"] == 2 and d["p1_n_settle"] == 2
    (sc,) = sv.score_tree([t])
    worst, expected = sv.tree_values(t, np.array([sv.pool.value(x) for x in t["leaf"]]))
    assert np.allclose(sc["worst"], worst) and np.allclose(sc["expected"], expected)
    final = sc["done"] == 16
    assert 1 <= final.sum() <= 2 and sc["pick_worst"] == int(np.argmax(np.where(final, worst, -np.inf)))
    picks, info = sv.pick(OS.flat(g)[None], res)
    assert picks[0] == t["moves"][info[0]["best"]] and "worst" in info[0]


def _stub_init(ckpt, worlds):
    pass


def _stub_task(states, observers, streams, rollouts, seed, horizon, threads, opp_seed):
    import time as _t
    from pathlib import Path as _P

    d = _P(os.environ["POOL_STUB_DIR"])
    for s0, what in ((0, "hang"), (1000, "die")):
        m = d / what
        if int(streams[0]) == s0 and not m.exists():
            m.touch()
            if what == "hang":
                _t.sleep(600)
            os._exit(1)
    w = (states.astype(np.int64).sum(1) + streams) % (rollouts + 1)
    return w.astype(np.float64), w.astype(np.float64)


def test_pool_watchdog_restarts_and_reproduces(tmp_path):
    os.environ["POOL_STUB_DIR"] = str(tmp_path)
    states = np.stack([OS.flat(E.Game(seed=s)) for s in range(8)])
    obs = np.zeros(8, np.int32)
    pool = OS.RolloutPool("unused", workers=2, timeout=8.0, task=_stub_task, init=_stub_init)
    try:
        streams = np.arange(8, dtype=np.int64) * 7
        v1, _ = pool.values(states, obs, streams, 16, chunk=32)
        assert pool.restarts == 1 and (tmp_path / "hang").exists()
        v2, _ = pool.values(states, obs, streams + 1000, 16, chunk=32)
        assert pool.restarts == 2 and (tmp_path / "die").exists()
        again, _ = pool.values(states, obs, streams, 16, chunk=32)
        assert pool.restarts == 2
        w = (states.astype(np.int64).sum(1) + streams) % 17
        assert np.allclose(v1, 2 * w / 16 - 1) and np.allclose(again, v1)
        w2 = (states.astype(np.int64).sum(1) + streams + 1000) % 17
        assert np.allclose(v2, 2 * w2 / 16 - 1)
    finally:
        pool.close()
