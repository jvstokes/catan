from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from catan import engine as E
from catan import search as S
from catan.evaluate import bot_policy, play_match
import test_engine as TE

DICE = list(range(2, 13))


def play_positions(n_games: int, seed: int, keep, auto_forced: int = 0, greedy: float = 0.7, limit: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_games):
        g = E.Game(seed=seed * 7919 + k, config=E.Config(dice_mode=k % 3, auto_forced=auto_forced))
        while not g.over:
            if keep(g):
                out.append(g.clone())
                if limit and len(out) >= limit:
                    return out
            if rng.random() < greedy:
                a = g.bot_action(E.BOT_GREEDY)
            else:
                a = int(rng.choice(g.legal_actions()))
            g.apply(a)
            if auto_forced:
                g.auto_forced()
    return out


def binomial_ok(freq: np.ndarray, p: np.ndarray, n: int, z: float = 4.5) -> bool:
    return bool(np.all(np.abs(freq - p) <= z * np.sqrt(p * (1 - p) / n) + 2.0 / n))


def same_state(a: dict, b: dict) -> bool:
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


def test_dice_outcomes():
    states = play_positions(30, 1, lambda g: g.phase == 2, limit=60)
    assert len(states) >= 40
    for i, g in enumerate(states):
        codes, probs = S.chance_outcomes(g, E.A_ROLL)
        assert abs(probs.sum() - 1) < 1e-12 and (probs > 0).all()
        st = g.state()
        dist = g.next_roll_dist(st["cur"])
        np.testing.assert_allclose(probs, dist[codes - 2], atol=1e-12)
        assert np.all(dist[np.setdiff1d(np.arange(11), codes - 2)] == 0)
        if not st["balanced"]:
            np.testing.assert_allclose(probs, np.array(TE.STANDARD_PAIRS) / 36)
        if i % 6:
            continue
        n = 6000
        counts = np.zeros(13)
        for s in range(n):
            h = g.clone()
            h.seed(1000 * i + s)
            h.apply(E.A_ROLL)
            counts[h.state()["last_roll"]] += 1
        freq = counts[codes] / n
        assert counts[np.setdiff1d(DICE, codes)].sum() == 0, "rolled a total with zero probability"
        assert binomial_ok(freq, probs, n), (freq, probs)


def test_dev_draw_outcomes():
    states = play_positions(40, 2, lambda g: g.phase == 3 and g.legal()[E.A_BUYDEV], limit=40)
    assert len(states) >= 20
    rng = np.random.default_rng(0)
    for i, g in enumerate(states):
        st = g.state()
        deck = st["deck"][: st["deck_n"]]
        codes, probs = S.chance_outcomes(g, E.A_BUYDEV)
        comp = np.bincount(deck, minlength=5)
        assert abs(probs.sum() - 1) < 1e-12
        np.testing.assert_allclose(probs, comp[codes] / st["deck_n"])
        assert set(codes.tolist()) == set(np.flatnonzero(comp).tolist())
        if i % 5:
            continue
        n, p = 3000, st["decision"]
        counts = np.zeros(5)
        for _ in range(n):
            st2 = dict(st)
            d = st["deck"].copy()
            d[: st["deck_n"]] = rng.permutation(deck)
            st2["deck"] = d
            h = g.clone()
            h.set_state(st2)
            h.apply(E.A_BUYDEV)
            counts += h.state()[f"p{p}_dev_new"] - st[f"p{p}_dev_new"]
        assert counts.sum() == n
        assert binomial_ok(counts[codes] / n, probs, n), (counts / n, probs)


def test_steal_outcomes():
    states = play_positions(60, 3, lambda g: g.phase == 5, limit=50)
    assert len(states) >= 30
    seen_steal = seen_none = 0
    for i, g in enumerate(states):
        st = g.state()
        thief, victim = st["cur"], 1 - st["cur"]
        hand = st[f"p{victim}_res"]
        protected = g.public_vp(victim) < 3
        for a in g.legal_actions():
            t = a - E.A_ROBBER
            adjacent = any(st["node_owner"][nd] == victim for nd in TE.TOPO["tile_nodes"][t])
            codes, probs = S.chance_outcomes(g, a)
            if not adjacent or protected or hand.sum() == 0:
                assert len(codes) == 0, "steal outcomes where no steal is possible"
                seen_none += 1
                continue
            seen_steal += 1
            assert set(codes.tolist()) == set(np.flatnonzero(hand).tolist())
            np.testing.assert_allclose(probs, hand[codes] / hand.sum())
            if seen_steal % 4:
                continue
            n = 3000
            counts = np.zeros(5)
            for s in range(n):
                h = g.clone()
                h.seed(77 * i + s)
                h.apply(a)
                counts += h.state()[f"p{thief}_res"] - st[f"p{thief}_res"]
            assert counts.sum() == n
            assert binomial_ok(counts[codes] / n, probs, n), (counts / n, probs)
    assert seen_steal > 10 and seen_none > 10


def test_deterministic_actions_have_no_outcomes():
    checked = 0
    for g in play_positions(10, 4, lambda g: True, limit=300):
        for a in g.legal_actions():
            codes, _ = S.chance_outcomes(g, a)
            if a == E.A_ROLL or a == E.A_BUYDEV:
                assert len(codes) >= 1
            elif not (E.A_ROBBER <= a < E.A_BUYDEV):
                assert len(codes) == 0, E.action_name(a)
            checked += 1
    assert checked > 1000


def chance_actions(g: E.Game) -> list[int]:
    return [a for a in g.legal_actions() if len(S.chance_outcomes(g, a)[0])]


def realized_outcome(g: E.Game, h: E.Game, a: int) -> int:
    st, st2 = g.state(), h.state()
    if a == E.A_ROLL:
        return int(st2["last_roll"])
    p = st["decision"]
    if a == E.A_BUYDEV:
        return int(np.flatnonzero(st2[f"p{p}_dev_new"] - st[f"p{p}_dev_new"])[0])
    return int(np.flatnonzero(st2[f"p{p}_res"] - st[f"p{p}_res"])[0])


def test_forced_outcome_matches_random_path():
    keep = lambda g: g.phase in (2, 3, 5) and len(chance_actions(g)) > 0
    states = play_positions(30, 5, keep, limit=150)
    rng = np.random.default_rng(1)
    checked = 0
    for i, g in enumerate(states):
        for a in chance_actions(g):
            for trial in range(3):
                seed = 31 * i + trial
                h1, h2 = g.clone(), g.clone()
                h1.seed(seed)
                h2.seed(seed)
                h1.apply(a)
                o = realized_outcome(g, h1, a)
                assert S.apply_outcome(h2, a, o)
                assert same_state(h1.state(), h2.state()), (E.action_name(a), o)
                for _ in range(40):
                    if h1.over:
                        break
                    b = int(rng.choice(h1.legal_actions()))
                    h1.apply(b)
                    h2.apply(b)
                    h1.auto_forced()
                    h2.auto_forced()
                assert same_state(h1.state(), h2.state())
                checked += 1
    assert checked > 200


def test_forced_roll_updates_balanced_dice():
    states = play_positions(20, 6, lambda g: g.phase == 2 and g.state()["balanced"], limit=80)
    assert len(states) >= 40
    for g in states:
        st = g.state()
        roller = st["cur"]
        codes, _ = S.chance_outcomes(g, E.A_ROLL)
        for t in DICE:
            h = g.clone()
            ok = S.apply_outcome(h, E.A_ROLL, t)
            assert ok == (t in codes)
            if not ok:
                assert same_state(h.state(), st), "rejected outcome changed the game"
                continue
            st2 = h.state()
            assert st2["last_roll"] == t
            expect = TE.py_balanced_update(st, roller, t)
            for k in TE.DICE_KEYS:
                np.testing.assert_array_equal(np.asarray(st2[k]), np.asarray(expect[k]), err_msg=k)
            TE.check_invariants(h, st2)


def test_forced_draw_and_steal():
    states = play_positions(40, 7, lambda g: (g.phase == 3 and g.legal()[E.A_BUYDEV]) or g.phase == 5, limit=80)
    draws = sum(g.phase == 3 for g in states)
    steals = sum(len(chance_actions(g)) > 0 for g in states if g.phase == 5)
    assert draws >= 10 and steals >= 10, (draws, steals)
    for g in states:
        st = g.state()
        p = st["decision"]
        if st["phase"] == 3:
            comp = np.bincount(st["deck"][: st["deck_n"]], minlength=5)
            for c in range(5):
                h = g.clone()
                ok = S.apply_outcome(h, E.A_BUYDEV, c)
                assert ok == (comp[c] > 0)
                if not ok:
                    assert same_state(h.state(), st)
                    continue
                st2 = h.state()
                assert (st2[f"p{p}_dev_new"] - st[f"p{p}_dev_new"]).tolist() == np.eye(5, dtype=int)[c].tolist()
                comp2 = np.bincount(st2["deck"][: st2["deck_n"]], minlength=5)
                assert (comp - comp2).tolist() == np.eye(5, dtype=int)[c].tolist()
                TE.check_invariants(h, st2)
        else:
            victim = 1 - p
            for a in chance_actions(g):
                for r in range(5):
                    h = g.clone()
                    ok = S.apply_outcome(h, a, r)
                    assert ok == (st[f"p{victim}_res"][r] > 0)
                    if not ok:
                        continue
                    st2 = h.state()
                    assert st2[f"p{p}_res"][r] == st[f"p{p}_res"][r] + 1
                    assert st2[f"p{victim}_res"][r] == st[f"p{victim}_res"][r] - 1
                    assert st2["robber"] == a - E.A_ROBBER


def det_actions(g: E.Game) -> list[int]:
    return [a for a in g.legal_actions() if len(S.chance_outcomes(g, a)[0]) == 0]


def wins_now(g: E.Game, p: int) -> list[int]:
    out = []
    for a in det_actions(g):
        h = g.clone()
        h.apply(a)
        if h.over and h.winner == p:
            out.append(a)
    return out


def wins_in_two(g: E.Game, p: int) -> list[int]:
    out = []
    for a in det_actions(g):
        h = g.clone()
        h.apply(a)
        if not h.over and h.decision == p and wins_now(h, p):
            out.append(a)
    return out


def endgame_positions(kind: int, n: int, max_legal: int = 24) -> list[E.Game]:

    def keep(g):
        p = g.decision
        if g.phase != 3 or g.total_vp(p) < 12 or len(g.legal_actions()) > max_legal:
            return False
        if kind == 1:
            return len(wins_now(g, p)) > 0
        return not wins_now(g, p) and len(wins_in_two(g, p)) > 0

    out = []
    seed = 0
    while len(out) < n and seed < 40:
        out += play_positions(20, 100 + seed, keep, auto_forced=1, greedy=0.9)
        seed += 1
    return out[:n]


def search_once(g: E.Game, cfg: S.SearchConfig, evaluator=None) -> tuple[dict, S.SearchPool]:
    pool = S.SearchPool(1, cfg)
    pool.set_root(0, g)
    pool.run(evaluator or S.UniformEvaluator())
    assert pool.check(0) == 0
    res = pool.result(0)
    res.update(pool.stats(0))
    return res, pool


def keeps_win(g: E.Game, p: int, depth: int) -> bool:
    if g.over:
        return g.winner == p
    if depth == 0 or g.decision != p:
        return False
    for a in det_actions(g):
        h = g.clone()
        h.apply(a)
        if keeps_win(h, p, depth - 1):
            return True
    return False


def keeps_win_after(g: E.Game, a: int, p: int, depth: int) -> bool:
    codes, _ = S.chance_outcomes(g, a)
    for o in codes if len(codes) else [-1]:
        h = g.clone()
        if o < 0:
            h.apply(a)
        else:
            assert S.apply_outcome(h, a, int(o))
        if not keeps_win(h, p, depth):
            return False
    return True


EXACT_CONFIGS = [
    S.SearchConfig(sims=64, gumbel=1, gumbel_m=64, gumbel_scale=0.0, dets=1, threads=1),
    S.SearchConfig(sims=64, gumbel=0, dets=2, threads=1),
    S.SearchConfig(sims=64, gumbel=0, dets=3, threads=1, pending=4, chance_sampled=1),
]
NOISY_CONFIGS = [
    S.SearchConfig(sims=64, gumbel=1, gumbel_m=64, dets=1, threads=1, seed=s) for s in range(3)
] + [S.SearchConfig(sims=64, gumbel=1, gumbel_m=16, dets=3, threads=1, pending=4)]


def test_search_finds_win_in_one():
    positions = endgame_positions(1, 12)
    assert len(positions) >= 8, len(positions)
    for g in positions:
        p = g.decision
        wins = wins_now(g, p)
        for cfg in EXACT_CONFIGS:
            res, _ = search_once(g, cfg)
            assert res["action"] in wins, (E.action_name(res["action"]), [E.action_name(a) for a in wins])
            assert abs(res["q"][res["action"]] - 1.0) < 1e-6
            h = g.clone()
            h.apply(res["action"])
            assert h.over and h.winner == p and h.total_vp(p) >= 15
        for cfg in NOISY_CONFIGS:
            res, _ = search_once(g, cfg)
            assert keeps_win_after(g, res["action"], p, 1), E.action_name(res["action"])


def test_search_finds_win_in_two():
    positions = endgame_positions(2, 8, max_legal=16)
    assert len(positions) >= 4, len(positions)
    exact = [
        S.SearchConfig(sims=1024, gumbel=1, gumbel_m=64, gumbel_scale=0.0, dets=1, threads=1),
        S.SearchConfig(sims=512, gumbel=0, dets=2, threads=1),
    ]
    for g in positions:
        p = g.decision
        wins = wins_in_two(g, p)
        for cfg in exact:
            res, _ = search_once(g, cfg)
            assert res["action"] in wins, (E.action_name(res["action"]), [E.action_name(a) for a in wins])
            assert res["q"][res["action"]] > 0.8
        res, _ = search_once(g, S.SearchConfig(sims=1024, gumbel=1, gumbel_m=64, dets=2, threads=1))
        assert keeps_win_after(g, res["action"], p, 2), E.action_name(res["action"])


class HashEvaluator:

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((E.OBS_DIM, E.NUM_ACTIONS)) * 0.3).astype(np.float32)
        self.w = (rng.standard_normal(E.OBS_DIM) * 0.2).astype(np.float32)

    def __call__(self, obs, mask, n):
        x = obs[:n].astype(np.float64)
        return (x @ self.W).astype(np.float32), np.tanh(x @ self.w).astype(np.float32)


def swap_hidden(g: E.Game, observer: int, rng) -> E.Game | None:
    st = g.state()
    o = 1 - observer
    deck = st["deck"][: st["deck_n"]].copy()
    for _ in range(20):
        field = "dev" if rng.random() < 0.5 else "dev_new"
        hand = st[f"p{o}_{field}"].copy()
        have = np.flatnonzero(hand)
        if len(have) == 0:
            continue
        c = int(rng.choice(have))
        others = np.flatnonzero(deck != c)
        if len(others) == 0:
            continue
        j = int(rng.choice(others))
        c2 = int(deck[j])
        hand[c] -= 1
        hand[c2] += 1
        vp_after = g.public_vp(o) + (st[f"p{o}_dev"][1] + st[f"p{o}_dev_new"][1]) + (c2 == 1) - (c == 1)
        if vp_after >= 15:
            continue
        deck2 = deck.copy()
        deck2[j] = c
        st2 = dict(st)
        st2[f"p{o}_{field}"] = hand
        full = st["deck"].copy()
        full[: st["deck_n"]] = rng.permutation(deck2)
        st2["deck"] = full
        h = g.clone()
        h.set_state(st2)
        return h
    return None


def hidden_positions(n: int) -> list[E.Game]:
    def keep(g):
        st = g.state()
        o = 1 - g.decision
        return len(g.legal_actions()) > 1 and (st[f"p{o}_dev"].sum() + st[f"p{o}_dev_new"].sum()) > 0

    out = play_positions(30, 11, keep, auto_forced=1, greedy=0.8)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(out))[:n]
    return [out[i] for i in idx]


def test_determinization_does_not_leak():
    positions = hidden_positions(12)
    assert len(positions) >= 8
    rng = np.random.default_rng(5)
    differs_oracle = 0
    for g in positions:
        observer = g.decision
        h = swap_hidden(g, observer, rng)
        if h is None:
            continue
        np.testing.assert_array_equal(g.obs(observer), h.obs(observer))
        for cfg in (
            S.SearchConfig(sims=96, dets=3, seed=9, threads=1, pending=8),
            S.SearchConfig(sims=96, dets=1, gumbel=0, seed=4, threads=1, pending=5),
        ):
            ra, pa = search_once(g, cfg, HashEvaluator())
            rb, pb = search_once(h, cfg, HashEvaluator())
            assert ra["action"] == rb["action"]
            np.testing.assert_array_equal(ra["visits"], rb["visits"])
            np.testing.assert_array_equal(ra["policy"], rb["policy"])
            np.testing.assert_array_equal(ra["q"], rb["q"])
            for d in range(int(ra["worlds"])):
                assert same_state(pa.world_state(0, d), pb.world_state(0, d))
        cfg = S.SearchConfig(sims=96, dets=0, seed=9, threads=1, pending=8)
        ra, _ = search_once(g, cfg, HashEvaluator())
        rb, _ = search_once(h, cfg, HashEvaluator())
        differs_oracle += not np.allclose(ra["q"], rb["q"], equal_nan=True)
    assert differs_oracle > 0


def test_worlds_resample_hidden_cards():
    positions = hidden_positions(6)
    for g in positions:
        st = g.state()
        observer = g.decision
        o = 1 - observer
        real = np.concatenate([st[f"p{o}_dev"], st[f"p{o}_dev_new"]])
        pool = S.SearchPool(1, S.SearchConfig(sims=1, dets=8, threads=1))
        hands = []
        for seed in range(25):
            pool.configure(S.SearchConfig(sims=1, dets=8, threads=1, seed=seed))
            pool.set_root(0, g)
            pool.run(S.UniformEvaluator())
            for d in range(8):
                w = pool.world_state(0, d)
                if w is None:
                    break
                cards = w["deck_n"] + sum(w[f"p{q}_{f}"].sum() for q in (0, 1) for f in ("dev", "dev_new", "played"))
                assert cards == 25, "dev card conservation"
                hand = np.concatenate([w[f"p{o}_dev"], w[f"p{o}_dev_new"]])
                assert hand[:5].sum() == real[:5].sum() and hand[5:].sum() == real[5:].sum()
                for k in st:
                    if k in (f"p{o}_dev", f"p{o}_dev_new", "deck"):
                        continue
                    np.testing.assert_array_equal(np.asarray(st[k]), np.asarray(w[k]), err_msg=k)
                hands.append(hand)
        hands = np.array(hands)
        pool_comp = np.array([14, 5, 2, 2, 2]) - st[f"p{observer}_dev"] - st[f"p{observer}_dev_new"] \
            - st[f"p{observer}_played"] - st[f"p{o}_played"]
        if (pool_comp > 0).sum() > 1:
            assert len({tuple(x) for x in hands}) > 1


def mctx_considered_visits(m: int, n: int) -> list[int]:
    if m <= 1:
        return list(range(n))
    log2max = int(math.ceil(math.log2(m)))
    seq, visits, c = [], [0] * m, m
    while len(seq) < n:
        extra = max(1, int(n / (log2max * c)))
        for _ in range(extra):
            seq.extend(visits[:c])
            for i in range(c):
                visits[i] += 1
        c = max(2, c // 2)
    return seq[:n]


def schedule_counts(m: int, n: int) -> list[int]:
    counts = [0] * m
    for target in mctx_considered_visits(m, n):
        counts[counts.index(target)] += 1
    return sorted(counts, reverse=True)


def test_gumbel_follows_sequential_halving():
    positions = play_positions(10, 12, lambda g: len(g.legal_actions()) >= 3, auto_forced=1, limit=30)
    for i, g in enumerate(positions):
        r = len(g.legal_actions())
        for m, n in ((16, 64), (4, 50), (8, 200), (16, 17), (2, 9)):
            cfg = S.SearchConfig(sims=n, gumbel_m=m, dets=1 + i % 3, pending=1 + i % 7, threads=1, seed=i)
            res, _ = search_once(g, cfg, HashEvaluator(i))
            v = sorted(res["visits"][res["visits"] > 0].tolist(), reverse=True)
            expect = [c for c in schedule_counts(min(m, r), n) if c > 0]
            assert v == expect, (m, n, r, v, expect)


def random_positions(n: int, seed: int) -> list[E.Game]:
    rng = np.random.default_rng(seed)
    games = play_positions(12, seed, lambda g: rng.random() < 0.04, auto_forced=int(seed % 2), greedy=0.5)
    return games[:n]


def test_search_random_positions():
    positions = random_positions(60, 21) + random_positions(60, 22)
    assert len(positions) >= 80
    phases = {g.phase for g in positions}
    assert {0, 2, 3, 5}.issubset(phases), phases
    configs = [
        S.SearchConfig(sims=1, dets=1, pending=1, threads=1),
        S.SearchConfig(sims=17, dets=3, pending=7, threads=2),
        S.SearchConfig(sims=100, dets=2, pending=32, threads=4, chance_sampled=1),
        S.SearchConfig(sims=60, gumbel=0, dets=0, pending=16, threads=3, dirichlet_alpha=0.3),
        S.SearchConfig(sims=40, gumbel=0, dets=4, pending=3, threads=1, fpu_reduction=0.2),
        S.SearchConfig(sims=33, gumbel_m=4, gumbel_scale=0.0, dets=2, pending=64, threads=2),
        S.SearchConfig(sims=0, dets=2, threads=1),
    ]
    for ci, cfg in enumerate(configs):
        pool = S.SearchPool(len(positions), cfg)
        nroot = [pool.set_root(i, g) for i, g in enumerate(positions)]
        pool.run(S.RandomEvaluator(ci))
        assert pool.running() == 0
        for i, g in enumerate(positions):
            assert pool.check(i) == 0, (ci, i, pool.check(i))
            res = pool.result(i)
            legal = g.legal()
            assert legal[res["action"]], (ci, i, E.action_name(res["action"]))
            if nroot[i] > 1:
                assert res["visits"].sum() == cfg.sims
                assert abs(res["policy"].sum() - 1) < 1e-4 and (res["policy"][legal == 0] == 0).all()
                visited = res["visits"] > 0
                assert np.isfinite(res["q"][visited]).all() and np.isnan(res["q"][~visited]).all()
                assert (np.abs(res["q"][visited]) <= 1 + 1e-6).all()
                st = pool.stats(i)
                assert st["sims"] == cfg.sims and np.isfinite(list(st.values())).all()
        pool.close()


def test_search_reuse_and_partial_pools():
    positions = random_positions(20, 31)
    pool = S.SearchPool(8, S.SearchConfig(sims=30, dets=2, pending=8, threads=2))
    ev = S.RandomEvaluator(3)
    for rnd in range(6):
        chosen = positions[rnd::3][:5]
        for i, g in enumerate(chosen):
            pool.set_root(i, g)
        for i in range(len(chosen), 8):
            pool.deactivate(i)
        pool.run(ev)
        for i, g in enumerate(chosen):
            assert pool.check(i) == 0
            assert g.legal()[pool.action(i)]


def replay_path(root: E.Game, tree: dict, leaf: int) -> None:
    path = []
    while leaf > 0:
        path.append(leaf)
        leaf = int(tree["parent"][leaf])
    g, pending = root.clone(), None
    for n in reversed(path):
        a = int(tree["action"][n])
        if tree["kind"][tree["parent"][n]] == 2:
            assert S.apply_outcome(g, pending, a)
            pending = None
            continue
        assert g.legal()[a], E.action_name(a)
        if tree["kind"][n] == 2:
            pending = a
        else:
            g.apply(a)


def test_search_trace():
    positions = [E.Game(seed=5)] + random_positions(30, 41)
    checked = 0
    configs = [
        S.SearchConfig(sims=64, dets=1, pending=1, threads=1),
        S.SearchConfig(sims=90, dets=3, pending=16, threads=2, gumbel_m=8),
        S.SearchConfig(sims=50, gumbel=0, dets=2, pending=5, threads=1),
    ]
    for ci, cfg in enumerate(configs):
        pool = S.SearchPool(len(positions), cfg)
        for i in range(0, len(positions), 2):
            pool.trace_enable(i)
        for _ in range(2):
            nroot = [pool.set_root(i, g) for i, g in enumerate(positions)]
            pool.run(HashEvaluator(ci))
            for i, g in enumerate(positions):
                tr = pool.trace(i)
                if i % 2 or nroot[i] <= 1:
                    assert len(tr["world"]) == 0
                    continue
                checked += 1
                res, root = pool.result(i), pool.root(i)
                assert root["action"].tolist() == np.flatnonzero(g.legal()).tolist()
                assert abs(root["prior"].sum() - 1) < 1e-6 and (cfg.gumbel or not root["gumbel"].any())
                assert len(tr["world"]) == cfg.sims and np.isfinite(tr["value"]).all()
                assert (np.abs(tr["value"]) <= 1 + 1e-6).all()
                visits = np.bincount(tr["edge"], minlength=len(root["action"]))
                assert (visits == res["visits"][root["action"]]).all()
                sign = 1.0 if root["player"] == 0 else -1.0
                for w in range(int(pool.stats(i)["worlds"])):
                    t = pool.tree(i, w)
                    sel = tr["world"] == w
                    counts = tr["nodes"][sel]
                    assert (np.diff(counts) >= 0).all() and (not len(counts) or counts[-1] == len(t["parent"]))
                    n = np.zeros(len(t["parent"]))
                    w0 = np.zeros(len(t["parent"]))
                    for leaf, edge, v in zip(tr["node"][sel], tr["edge"][sel], tr["value"][sel]):
                        node = int(leaf)
                        while t["parent"][node] > 0:
                            n[node] += 1
                            w0[node] += sign * v
                            node = int(t["parent"][node])
                        assert t["action"][node] == root["action"][edge]
                        n[node] += 1
                        w0[node] += sign * v
                    assert (n[1:] == t["visits"][1:]).all()
                    assert np.allclose(w0[1:], t["w0"][1:], atol=1e-3)
                    world = g.clone()
                    world.set_state(pool.world_state(i, w))
                    for leaf in tr["node"][sel][:: max(1, sel.sum() // 12)]:
                        replay_path(world, t, int(leaf))
        pool.close()
    assert checked >= 80, checked


def test_search_player_in_match():
    cfg = S.SearchConfig(sims=8, dets=2, pending=4, threads=2)
    player = S.SearchPlayer(S.RandomEvaluator(0), cfg, max_searches=16)
    res = play_match(player, bot_policy(E.BOT_RANDOM), games=8, num_envs=16, seed=3, threads=2)
    assert res.games == 8
    assert player.moves > 0 and player.summary()["mean_sims_per_move"] <= 8
    player = S.SearchPlayer(S.UniformEvaluator(), S.SearchConfig(sims=32, threads=2), max_searches=16)
    res = play_match(player, bot_policy(E.BOT_RANDOM), games=16, num_envs=16, seed=4, threads=2)
    assert res.win_rate_a > 0.5, str(res)


if __name__ == "__main__":
    import time

    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    only = sys.argv[1:]
    for name, fn in tests:
        if only and name not in only:
            continue
        t = time.time()
        fn()
        print(f"{name}: ok ({time.time() - t:.1f}s)", flush=True)
    print("all search tests passed")
