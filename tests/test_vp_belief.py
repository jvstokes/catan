from __future__ import annotations

import os
import sys
from math import comb

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import search as S
from catan import vp_belief as B


def test_card_ages():
    ev = [("buy", 1), ("end", 1), ("buy", 3), ("end", 3), ("end", 5)]
    assert B.card_ages(ev) == [2, 1]
    ev = [("buy", 1), ("end", 1), ("buy", 3), ("end", 3), ("play", 5), ("end", 5), ("end", 7)]
    assert B.card_ages(ev) == [2]
    ev = [("buy", 1), ("end", 1), ("buy", 3), ("play", 3), ("end", 3)]
    assert B.card_ages(ev) == [0]
    assert B.card_ages([]) == [] and B.card_ages([("play", 3), ("end", 3)]) == []


def test_vp_distribution():
    pool = np.array([10, 4, 2, 2, 2])
    for h in (1, 3, 5):
        p = B.vp_distribution([0] * h, pool, 0, eps=0.5)
        want = np.array([comb(4, x) * comb(16, h - x) / comb(20, h) if x <= 4 else 0.0 for x in range(h + 1)])
        assert np.allclose(p, want) and abs(p.sum() - 1) < 1e-12
    assert np.allclose(B.vp_distribution([3, 1, 0], pool, 0, eps=1.0), B.vp_distribution([0, 0, 0], pool, 0, eps=0.3))
    for a in (1, 2, 4):
        p = B.vp_distribution([a], pool, 0, eps=0.5)
        assert abs(p[1] - 0.2 / (0.2 + 0.8 * 0.5 ** a)) < 1e-12
    eps, ages = 0.4, [3, 1]
    w = np.zeros(3)
    for t0 in (0, 1):
        for t1 in (0, 1):
            x = t0 + t1
            prior = comb(4, x) * comb(16, 2 - x) / comb(20, 2) / comb(2, x)
            w[x] += prior * (1 if t0 else eps ** ages[0]) * (1 if t1 else eps ** ages[1])
    assert np.allclose(B.vp_distribution(ages, pool, 0, eps=eps), w / w.sum())
    assert B.vp_distribution([5, 5], pool, 0)[2] > B.vp_distribution([1, 1], pool, 0)[2] > B.vp_distribution([0, 0], pool, 0)[2]
    p = B.vp_distribution([6, 6, 6], pool, 13)
    assert p[2] == 0 and p[3] == 0 and abs(p.sum() - 1) < 1e-12 and p[1] > 0.5
    assert B.vp_distribution([6, 6], pool, 15) is None and B.vp_distribution([], pool, 0) is None
    p = B.vp_distribution([0, 0, 0], np.array([1, 4, 0, 0, 0]), 0)
    assert p[0] == 0 and p[1] == 0 and p[2] > 0


def _position(seed: int, opp_dev: list[int], opp_new: list[int] | None = None, my_dev: list[int] | None = None) -> E.Game:
    rng = np.random.default_rng(seed)
    g = E.Game(seed=seed)
    while True:
        legal = np.flatnonzero(g.legal())
        if g.phase >= 2 and len(legal) >= 3 and g.info()[3] >= 6:
            break
        g.apply(int(rng.choice(legal)))
        assert not g.over
    st = g.state()
    me, opp = int(st["decision"]), 1 - int(st["decision"])
    zero = [0] * 5
    st[f"p{opp}_dev"] = np.array(opp_dev, np.int32)
    st[f"p{opp}_dev_new"] = np.array(opp_new or zero, np.int32)
    st[f"p{me}_dev"] = np.array(my_dev or zero, np.int32)
    st[f"p{me}_dev_new"] = np.array(zero, np.int32)
    st[f"p{me}_played"] = np.array(zero, np.int32)
    st[f"p{opp}_played"] = np.array(zero, np.int32)
    pool = B.DECK - np.array(opp_dev) - np.array(opp_new or zero) - np.array(my_dev or zero)
    deck = [c for c in range(5) for _ in range(int(pool[c]))]
    st["deck_n"] = len(deck)
    st["deck"] = np.array(deck + [0] * (25 - len(deck)), np.int32)
    st["dev_played"] = 0
    g.set_state(st)
    return g


def _worlds(pool: S.SearchPool, i: int, opp: int) -> list[dict]:
    out = []
    for w in range(64):
        st = pool.world_state(i, w)
        if st is None:
            break
        out.append({"old": np.array(st[f"p{opp}_dev"]), "new": np.array(st[f"p{opp}_dev_new"]),
                    "deck": np.array(st["deck"][: int(st["deck_n"])])})
    return out


def test_worlds_are_dealt_from_the_belief():
    if not S.HAS_VP_BELIEF:
        print("  (library without search_set_vp_belief: skipped)")
        return
    g = _position(3, [2, 0, 1, 0, 0], opp_new=[1, 0, 0, 0, 0], my_dev=[1, 1, 0, 0, 0])
    me, opp = g.decision, 1 - g.decision
    unseen = B.DECK - np.array([1, 1, 0, 0, 0])
    cfg = S.SearchConfig(sims=16, dets=16, pending=4, threads=1)
    pool = S.SearchPool(1, cfg)
    ev = S.UniformEvaluator()

    def deal(probs, seed=0):
        pool.configure(S.SearchConfig(sims=16, dets=16, pending=4, threads=1, seed=seed))
        assert pool.set_vp_belief(0, probs)
        pool.set_root(0, g)
        pool.run(ev)
        assert g.legal()[pool.action(0)]
        ws = _worlds(pool, 0, opp)
        assert len(ws) == 16
        for w in ws:
            assert w["old"].sum() == 3 and w["new"].sum() == 1
            total = w["old"] + w["new"] + np.bincount(w["deck"], minlength=5)
            assert (total == unseen).all() and len(w["deck"]) == unseen.sum() - 4
        return ws

    for w in deal([0, 0, 0, 1.0]):
        assert w["old"][B.VP] == 3 and w["new"][B.VP] == 0
    for w in deal([1.0]):
        assert w["old"][B.VP] == 0 and w["new"][B.VP] == 0 and (w["deck"] == B.VP).sum() == 4
    for w in deal([0, 0, 0, 0, 1.0]):
        assert w["old"][B.VP] == 3 and w["new"][B.VP] == 1 and (w["deck"] == B.VP).sum() == 0
    counts = np.zeros(5)
    for seed in range(40):
        for w in deal([0.5, 0, 0, 0.5], seed=seed):
            counts[w["old"][B.VP] + w["new"][B.VP]] += 1
    assert counts[1] == counts[2] == counts[4] == 0 and abs(counts[3] / counts.sum() - 0.5) < 0.08
    vp = []
    for seed in range(60):
        vp += [w["old"][B.VP] + w["new"][B.VP] for w in deal(None, seed=seed)]
    assert abs(np.mean(vp) - 4 * 4 / 23) < 0.12 and max(vp) >= 2
    vp = []
    for seed in range(30):
        vp += [w["old"][B.VP] + w["new"][B.VP] for w in deal([0, 0, 0, 0, 0, 1.0], seed=seed)]
    assert abs(np.mean(vp) - 4 * 4 / 23) < 0.15
    kn = [w["old"][0] + w["new"][0] for seed in range(30) for w in deal([1.0], seed=seed)]
    assert abs(np.mean(kn) - 4 * 13 / 19) < 0.15


def test_game_belief_and_player():
    g = _position(5, [1, 1, 0, 0, 0])
    me = g.decision
    assert B.hidden_count(g.state(), me) == 2 and (B.unseen_pool(g.state(), me) == B.DECK).all()
    p = B.game_belief(g, me, [4, 2])
    q = B.vp_distribution([4, 2], B.DECK, g.public_vp(1 - me))
    assert np.allclose(p, q) and len(p) == 3
    assert np.allclose(B.game_belief(g, me, [9, 4, 2, 1]), B.vp_distribution([9, 4], B.DECK, g.public_vp(1 - me)))
    assert np.allclose(B.game_belief(g, me, [4]), B.vp_distribution([4, 0], B.DECK, g.public_vp(1 - me)))
    assert B.game_belief(_position(5, [0, 0, 0, 0, 0]), me, []) is None
    if not S.HAS_VP_BELIEF:
        print("  (library without search_set_vp_belief: skipped)")
        return
    player = S.SearchPlayer(S.UniformEvaluator(), S.SearchConfig(sims=16, dets=8, pending=4, threads=1), max_searches=1)
    g.vp_belief = [0, 0, 1.0]
    vp = set()
    for seed in range(12):
        player._single = None
        player.config = S.SearchConfig(sims=16, dets=8, pending=4, threads=1, seed=seed)
        player.act(g)
        vp |= {int(w["old"][B.VP]) for w in _worlds(player._single, 0, 1 - me)}
    assert 0 in vp
    player.use_belief = True
    a = player.act(g)
    assert g.legal()[a]
    assert all(w["old"][B.VP] == 2 for w in _worlds(player._single, 0, 1 - me))
    g.vp_belief = None
    seen = set()
    for seed in range(12):
        player._single.configure(S.SearchConfig(sims=16, dets=8, pending=4, threads=1, seed=seed))
        player.act(g)
        seen |= {int(w["old"][B.VP]) for w in _worlds(player._single, 0, 1 - me)}
    assert 0 in seen


def test_rollout_worlds_follow_the_belief():
    if not E.HAS_VP_BELIEF:
        print("  (library without venv_set_vp_belief: skipped)")
        return
    from catan import opening_solver as OS
    from catan.rollout import _rollouts

    g = _position(3, [2, 0, 1, 0, 0], my_dev=[1, 1, 0, 0, 0])
    me, opp = g.decision, 1 - g.decision
    unseen = B.DECK - np.array([1, 1, 0, 0, 0])
    state = OS.flat(g)
    n = 256
    env = E.VecEnv(n, seed=1, threads=2, config=E.Config(auto_forced=0))
    env.reset()

    def deal(probs, observer=None):
        assert env.set_vp_belief(probs)
        env.set_states(np.arange(n), np.repeat(state[None], n, 0), np.arange(n, dtype=np.uint64) + 5,
                       np.full(n, me if observer is None else observer, np.int32))
        sts = [E.decode_state(x) for x in env.get_flat_states(np.arange(n))]
        for st in sts[:16]:
            held = np.array(st[f"p{opp}_dev"]) + np.array(st[f"p{opp}_dev_new"])
            deck = np.bincount(np.array(st["deck"][: int(st["deck_n"])]), minlength=5)
            assert held.sum() == 3 and ((held + deck) == unseen).all()
        return np.array([st[f"p{opp}_dev"][B.VP] + st[f"p{opp}_dev_new"][B.VP] for st in sts])

    assert (deal([0, 0, 0, 1.0]) == 3).all()
    vp = deal([0.25, 0, 0.75])
    assert set(vp.tolist()) <= {0, 2} and abs((vp == 2).mean() - 0.75) < 0.08
    assert abs(deal(None).mean() - 3 * 4 / 23) < 0.12
    assert (deal([0, 0, 0, 1.0], observer=-1) == 0).all()
    env.close()
    class Ev(S.RandomEvaluator):
        obs_version, obs_dim = 2, E.OBS_DIMS[2].obs_dim

    ev = Ev(seed=2)
    kw = dict(num_envs=256, seed=3, threads=2, observers=np.array([me]), horizon=None)
    w0, _ = _rollouts(ev, state[None], 256, **kw)
    w1, _ = _rollouts(ev, state[None], 256, vp_belief=[0, 0, 0, 1.0], **kw)
    w2, _ = _rollouts(ev, state[None], 256, vp_belief=[1.0], **kw)
    assert 0 <= w1[0] <= 256 and w1[0] <= w2[0] and (w0[0], w1[0]) != (w2[0], w2[0])


def test_tracker_events():
    class M:
        def __init__(self, seat, kind):
            self.seat, self.kind = seat, kind

    moves = [M(0, "roll"), M(0, "buy_dev"), M(0, "end_turn"), M(1, "roll"), M(1, "buy_dev"), M(1, "end_turn"),
             M(0, "play_knight"), M(0, "roll"), M(0, "buy_dev"), M(0, "end_turn"), M(1, "roll"), M(1, "end_turn"),
             M(0, "roll"), M(0, "end_turn"), M(1, "play_monopoly"), M(1, "end_turn"), M(0, "roll")]
    assert B.tracker_events(moves, 0) == [("buy", 0), ("end", 0), ("play", 2), ("buy", 2), ("end", 2), ("end", 4)]
    assert B.card_ages(B.tracker_events(moves, 0)) == [1]
    assert B.card_ages(B.tracker_events(moves, 1)) == []
    moves = moves[:14]
    assert B.card_ages(B.tracker_events(moves, 1)) == [1]


def test_adapter_attaches_the_belief():
    from catan import dcog as D

    class M:
        def __init__(self, seat, kind):
            self.seat, self.kind = seat, kind

    class Tracker:
        pass

    g = _position(5, [1, 1, 0, 0, 0])
    me, opp = g.decision, 1 - g.decision
    tr = Tracker()
    tr.human, tr.vinco_seat = me, opp
    tr.moves = [M(opp, "buy_dev"), M(opp, "end_turn"), M(me, "end_turn"), M(opp, "buy_dev"), M(opp, "end_turn"),
                M(me, "end_turn"), M(opp, "end_turn")]
    ad = D.Adapter.__new__(D.Adapter)
    ad.tracker = tr
    p = ad.vp_belief(g)
    assert B.card_ages(B.tracker_events(tr.moves, opp)) == [2, 1]
    assert np.allclose(p, B.game_belief(g, me, [2, 1])) and len(p) == 3 and abs(sum(p) - 1) < 1e-9
    assert p[2] > B.vp_distribution([0, 0], B.DECK, g.public_vp(opp))[2]
    tr.moves = None
    assert ad.vp_belief(g) is None
    tr.moves = []
    assert np.allclose(ad.vp_belief(g), B.vp_distribution([0, 0], B.DECK, g.public_vp(opp)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
