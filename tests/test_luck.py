from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import luck as L
from catan import search as S
from catan.evaluate import bot_policy

G = E.LAYOUT["glob"]
OFF = E.GLOB_OFFSET
SEAT0 = E.glob_index("seat0")


class Value:

    obs_version = 2

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, obs, mask, n):
        return None, np.asarray(self.fn(np.asarray(obs[:n], np.float32)), np.float32)


def indicator(column: int):
    return Value(lambda x: (2.0 * x[:, SEAT0] - 1.0) * (x[:, column] > 0))


def public_value(x: np.ndarray) -> np.ndarray:
    vp = x[:, E.glob_index("vp_pub_me")] - x[:, E.glob_index("vp_pub_op")]
    prod = x[:, OFF + G["prod_me"].start : OFF + G["prod_me"].stop].sum(1) - x[:, OFF + G["prod_op"].start : OFF + G["prod_op"].stop].sum(1)
    hand = x[:, E.glob_index("hand_me")] - x[:, E.glob_index("hand_op")]
    return np.tanh(6.0 * vp + 1.5 * prod + 1.0 * hand)


def greedy_match(evaluator, games: int, seed: int, **kw) -> L.LuckMatch:
    return L.play_match(bot_policy(E.BOT_GREEDY), bot_policy(E.BOT_GREEDY), games, evaluator, num_envs=128, seed=seed,
                        threads=2, **kw)


def calibrated(st: dict, lo: float = 0.85, hi: float = 1.18) -> bool:
    return st["n"] > 500 and abs(st["z"]) < 4.5 and lo < st["var_ratio"] < hi


def test_roll_probabilities():
    for mode in (1, 0):
        for total in (7, 6, 11):
            m = greedy_match(indicator(OFF + G["last_roll"].start + total - 2), 150, seed=40 + total + 100 * mode,
                             config=E.Config(dice_mode=mode))
            assert m.events["unmatched"] == 0
            assert calibrated(m.events["roll"]), (mode, total, m.events["roll"])
            assert m.events["steal"]["share"] < 1e-9


def test_dev_and_steal_probabilities():
    for card in (0, 1):
        m = greedy_match(indicator(OFF + G["dev_new_me"].start + card), 300, seed=7 + card)
        assert m.events["unmatched"] == 0
        assert calibrated(m.events["dev"]), (card, m.events["dev"])
    brick = Value(lambda x: np.tanh(4.0 * (x[:, OFF + G["res_me"].start] - x[:, OFF + G["res_op"].start])))
    m = greedy_match(brick, 300, seed=11)
    assert m.events["unmatched"] == 0
    assert calibrated(m.events["steal"], 0.8, 1.25), m.events["steal"]
    assert calibrated(m.events["roll"]), m.events["roll"]


def test_adjusted_rate_is_unbiased():
    m = greedy_match(Value(public_value), 1000, seed=3)
    s = m.summary()
    assert s["games"] == 1000 and m.events["unmatched"] == 0
    assert abs(s["mean_luck"]) < 4 * s["luck_sd"] / np.sqrt(s["games"])
    assert abs(s["calibration_z"]) < 4.5
    assert 0.85 < float(m.luck.var()) / s["pred_var_per_game"] < 1.18
    assert abs(s["adjusted"] - s["raw"]) < 4 * np.hypot(s["raw_se"], s["adjusted_se"])
    assert s["efficiency_fitted"] > 1.05 and s["fitted_se"] < s["raw_se"]
    assert np.isclose(m.efficiency(s["fitted_coef"]), s["efficiency_fitted"])
    r = m.result()
    assert r.games == 1000 and r.wins_a + r.wins_b + r.draws == 1000 and abs(r.games_a_first - 500) <= 64


def test_policies_get_real_decisions_only():
    from catan.evaluate import play_match

    seen = {"calls": 0}

    def checked(kind):
        inner = bot_policy(kind)

        def act(env, obs, mask, idx):
            assert (mask[idx].sum(1) >= 2).all()
            seen["calls"] += 1
            return inner(env, obs, mask, idx)

        return act

    m = L.play_match(checked(E.BOT_GREEDY), checked(E.BOT_GREEDY), 400, Value(public_value), num_envs=128, seed=5, threads=2)
    ref = play_match(bot_policy(E.BOT_GREEDY), bot_policy(E.BOT_GREEDY), 400, num_envs=128, seed=5, threads=2)
    assert seen["calls"] > 0
    assert abs(m.turns.mean() - ref.mean_turns) < 0.08 * ref.mean_turns
    assert abs(m.vp_a.mean() + m.vp_b.mean() - ref.mean_vp_a - ref.mean_vp_b) < 1.0


def test_search_player_in_a_luck_match():
    ev = S.RandomEvaluator(seed=1)
    player = S.SearchPlayer(ev, S.SearchConfig(sims=16, seed=2), max_searches=8)
    m = L.play_match(player, bot_policy(E.BOT_RANDOM), 8, Value(public_value), num_envs=8, seed=9, threads=2)
    assert m.games == 8 and m.events["unmatched"] == 0 and player.moves > 0


def test_tracker_protocol():
    env = E.VecEnv(4, seed=1, threads=1, config=E.Config(auto_forced=0))
    tracker = L.LuckTracker(Value(public_value), env)
    try:
        L.LuckTracker(Value(public_value), E.VecEnv(2, seed=1, threads=1))
        raise RuntimeError("an auto_forced=1 env was accepted")
    except AssertionError:
        pass
    _, mask, _ = env.reset()
    rng = np.random.default_rng(0)
    total = np.zeros(4)
    for _ in range(600):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int32)
        tracker.before(acts)
        _, mask, _, done, _ = env.step(acts)
        luck = tracker.after(done)
        kinds = L.chance_candidates(acts)
        assert (luck[kinds < 0] == 0).all() and (tracker.last_kind[kinds < 0] == -1).all()
        assert (tracker.last_var >= 0).all() and (tracker.last_var[tracker.last_kind < 0] == 0).all()
        total += luck
    assert tracker.unmatched == 0 and sum(s["n"] for s in tracker.stats.values()) > 50 and np.abs(total).sum() > 0


def closed_form(b, zz, dec, lam, luck):
    n = len(b)
    out = np.zeros(n)
    for t in range(n):
        st = 1.0 if dec[t] == 0 else -1.0
        g = lam ** (n - t) * zz[t]
        for j in range(t, n):
            same = 1.0 if dec[j] == dec[t] else -1.0
            g += (1 - lam) * lam ** (j - t) * same * b[j] - lam ** (j - t + 1) * st * luck[j]
        out[t] = g
    return out


def test_returns_closed_form():
    rng = np.random.default_rng(0)
    b, zz, dec, game, ply, luck, want = [], [], [], [], [], [], {}
    lams = (1.0, 0.9, 0.5, 0.0)
    for g in range(12):
        n = int(rng.integers(1, 30))
        d = rng.integers(0, 2, n)
        bb, lk = rng.uniform(-1, 1, n), rng.normal(0, 0.2, n)
        w = int(rng.integers(-1, 2))
        z = np.where(d == w, 1.0, -1.0)
        for lam in lams:
            want.setdefault(lam, []).append(closed_form(bb, z, d, lam, lk))
            want.setdefault((lam, "plain"), []).append(closed_form(bb, z, d, lam, np.zeros(n)))
        b.append(bb), zz.append(z), dec.append(d), luck.append(lk)
        game.append(np.full(n, 1000 - g)), ply.append(np.arange(n) * 3 + 5)
    b, zz, dec, game, ply, luck = map(np.concatenate, (b, zz, dec, game, ply, luck))
    order = rng.permutation(len(b))
    for lam in lams:
        got = L.returns(b[order], zz[order], dec[order], game[order], ply[order], lam, luck=luck[order])
        assert np.allclose(got, np.concatenate(want[lam])[order], atol=1e-9), lam
        plain = L.returns(b[order], zz[order], dec[order], game[order], ply[order], lam)
        assert np.allclose(plain, np.concatenate(want[(lam, "plain")])[order], atol=1e-9), lam
    g1 = L.returns(b, zz, dec, game, ply, 1.0, luck=luck)
    for g in np.unique(game):
        idx = np.flatnonzero(game == g)
        rest = np.cumsum(luck[idx][::-1])[::-1]
        assert np.allclose(g1[idx], zz[idx] - np.where(dec[idx] == 0, rest, -rest))
    assert np.allclose(L.returns(b, zz, dec, game, ply, 0.0, luck=luck), b)


def test_horizon_returns():
    rng = np.random.default_rng(3)
    cols = [[] for _ in range(8)]
    for g in range(40):
        n = int(rng.integers(1, 30))
        d = rng.integers(0, 2, n)
        bb, lk = rng.uniform(-1, 1, n), rng.normal(0, 0.2, n)
        z = np.where(d == int(rng.integers(-1, 2)), 1.0, -1.0)
        mark = np.zeros(n, bool)
        if rng.random() < 0.8:
            mark[int(rng.integers(0, n)):] = True
            mark &= rng.random(n) < 0.9
        want = L.returns(bb, z, d, np.zeros(n, int), np.arange(n), 0.7, luck=lk)
        if mark.any():
            h = int(np.flatnonzero(mark)[0])
            for t in range(h):
                want[t] = (1 if d[t] == d[h] else -1) * bb[h] - (1 if d[t] == 0 else -1) * lk[t:h].sum()
        for c, x in zip(cols, (bb, z, d, np.full(n, 500 - g), np.arange(n) * 2 + 1, lk, mark, want)):
            c.append(x)
    b, zz, dec, game, ply, luck, mark, want = map(np.concatenate, cols)
    o = rng.permutation(len(b))
    got = L.horizon_returns(b[o], zz[o], dec[o], game[o], ply[o], mark[o], 0.7, luck=luck[o])
    assert np.allclose(got, want[o], atol=1e-9)
    plain = L.returns(b, zz, dec, game, ply, 0.7, luck=luck)
    assert np.allclose(L.horizon_returns(b, zz, dec, game, ply, np.zeros(len(b), bool), 0.7, luck=luck), plain)
    assert np.allclose(L.horizon_returns(b, zz, dec, game, ply, np.ones(len(b), bool), 0.7, luck=luck), plain)
    n = 50
    dec = rng.integers(0, 2, n)
    lk = rng.normal(0, 0.1, n)
    v0 = 0.1 + np.r_[0.0, np.cumsum(lk)[:-1]]
    sgn = np.where(dec == 0, 1.0, -1.0)
    mark = np.arange(n) >= 30
    got = L.horizon_returns(v0 * sgn, sgn, dec, np.zeros(n, int), np.arange(n), mark, 1.0, luck=lk)
    assert np.allclose(got[:30], (v0 * sgn)[:30])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
