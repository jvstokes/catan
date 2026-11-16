from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E

TOPO = E.topology()
NODE_EDGES: list[list[tuple[int, int]]] = [[] for _ in range(E.NUM_NODES)]
for _e, (_a, _b) in enumerate(TOPO["edge_nodes"]):
    NODE_EDGES[_a].append((_e, _b))
    NODE_EDGES[_b].append((_e, _a))
NODE_TILES: list[list[int]] = [[] for _ in range(E.NUM_NODES)]
for _t, _ring in enumerate(TOPO["tile_nodes"]):
    for _n in _ring:
        NODE_TILES[_n].append(_t)


def test_topology():
    assert E.NUM_TILES == 19 and E.NUM_NODES == 54 and E.NUM_EDGES == 72
    degrees = [len(x) for x in NODE_EDGES]
    assert sorted(set(degrees)) == [2, 3]
    assert degrees.count(2) == 18 and degrees.count(3) == 36
    tiles_per_node = [len(x) for x in NODE_TILES]
    assert tiles_per_node.count(1) == 18 and tiles_per_node.count(2) == 12 and tiles_per_node.count(3) == 24
    coast = TOPO["coast"]
    assert len(set(coast.tolist())) == 30
    for i in range(30):
        a = set(TOPO["edge_nodes"][coast[i]].tolist())
        b = set(TOPO["edge_nodes"][coast[(i + 1) % 30]].tolist())
        assert len(a & b) == 1


def py_longest_road(st: dict, p: int) -> int:
    owner = st["edge_owner"]
    nodes = st["node_owner"]
    best = 0

    def dfs(u: int, used: set[int]) -> int:
        b = 0
        for e, v in NODE_EDGES[u]:
            if owner[e] != p or e in used:
                continue
            used.add(e)
            length = 1
            if nodes[v] < 0 or nodes[v] == p:
                length += dfs(v, used)
            used.remove(e)
            b = max(b, length)
        return b

    for n in range(E.NUM_NODES):
        if any(owner[e] == p for e, _ in NODE_EDGES[n]):
            best = max(best, dfs(n, set()))
    return best


def check_invariants(g: E.Game, st: dict):
    bank = st["bank"]
    for r in range(5):
        assert bank[r] + st["p0_res"][r] + st["p1_res"][r] == 19, ("resource conservation", r)
        assert bank[r] >= 0 and st["p0_res"][r] >= 0 and st["p1_res"][r] >= 0
    dev_total = st["deck_n"]
    for p in (0, 1):
        dev_total += st[f"p{p}_dev"].sum() + st[f"p{p}_dev_new"].sum() + st[f"p{p}_played"].sum()
    assert dev_total == 25, "dev card conservation"
    for p in (0, 1):
        n_settle = int(((st["node_owner"] == p) & (st["node_level"] == 1)).sum())
        n_city = int(((st["node_owner"] == p) & (st["node_level"] == 2)).sum())
        assert st[f"p{p}_n_settle"] == n_settle and st[f"p{p}_n_city"] == n_city
        assert st[f"p{p}_settlements_left"] + n_settle == 5
        assert st[f"p{p}_cities_left"] + n_city == 4
        assert st[f"p{p}_roads_left"] + int((st["edge_owner"] == p).sum()) == 15
        assert st[f"p{p}_road_len"] == py_longest_road(st, p), "longest road"
        vp = n_settle + 2 * n_city + 2 * (st["lr_holder"] == p) + 2 * (st["la_holder"] == p)
        assert g.public_vp(p) == vp
        assert g.total_vp(p) == vp + st[f"p{p}_dev"][1] + st[f"p{p}_dev_new"][1]
    owned = st["node_owner"] >= 0
    for a, b in TOPO["edge_nodes"]:
        assert not (owned[a] and owned[b]), "distance rule"
    h = st["lr_holder"]
    if h >= 0:
        assert st[f"p{h}_road_len"] >= 5 and st[f"p{h}_road_len"] >= st[f"p{1 - h}_road_len"]
    h = st["la_holder"]
    if h >= 0:
        assert st[f"p{h}_played"][0] >= 3 and st[f"p{h}_played"][0] >= st[f"p{1 - h}_played"][0]
    if st["phase"] == 4:
        assert st["discard_left"][st["decision"]] > 0
    for p in (0, 1):
        ratio = st[f"p{p}_ratio"]
        assert all(x in (2, 3, 4) for x in ratio)


COST = {"road": [1, 1, 0, 0, 0], "settle": [1, 1, 1, 1, 0], "city": [0, 0, 0, 2, 3], "dev": [0, 0, 1, 1, 1]}


def py_spot_free(st: dict, n: int) -> bool:
    return st["node_owner"][n] < 0 and all(st["node_owner"][v] < 0 for _, v in NODE_EDGES[n])


def py_connectable(st: dict, e: int, p: int) -> bool:
    if st["edge_owner"][e] >= 0:
        return False
    for n in TOPO["edge_nodes"][e]:
        if st["node_owner"][n] == p:
            return True
        if st["node_owner"][n] >= 0:
            continue
        if any(st["edge_owner"][e2] == p for e2, _ in NODE_EDGES[n] if e2 != e):
            return True
    return False


def py_public_vp(st: dict, p: int) -> int:
    return st[f"p{p}_n_settle"] + 2 * st[f"p{p}_n_city"] + 2 * (st["lr_holder"] == p) + 2 * (st["la_holder"] == p)


def py_legal(st: dict) -> np.ndarray:
    m = np.zeros(E.NUM_ACTIONS, bool)
    p, cur, phase = st["decision"], st["cur"], st["phase"]
    res = st[f"p{p}_res"]
    bank = st["bank"]
    afford = lambda c: all(res[r] >= c[r] for r in range(5))

    def dev_plays():
        if st["dev_played"]:
            return
        dev = st[f"p{cur}_dev"]
        if dev[0] > 0:
            m[E.A_KNIGHT] = True
        if dev[2] > 0 and st[f"p{cur}_roads_left"] > 0 and any(py_connectable(st, e, cur) for e in range(72)):
            m[E.A_ROADB] = True
        if dev[3] > 0:
            pairs = [i for i, (a, b) in enumerate(E.YOP_PAIRS) if (bank[a] >= 2 if a == b else bank[a] >= 1 and bank[b] >= 1)]
            if not pairs:
                pairs = [i for i, (a, b) in enumerate(E.YOP_PAIRS) if a == b and bank[a] >= 1]
            for i in pairs:
                m[E.A_YOP + i] = True
        if dev[4] > 0:
            m[E.A_MONO : E.A_MONO + 5] = True

    if phase == 0:
        for n in range(54):
            m[E.A_SETTLE + n] = py_spot_free(st, n)
    elif phase == 1:
        for e, _ in NODE_EDGES[st["last_settle"]]:
            m[E.A_ROAD + e] = st["edge_owner"][e] < 0
    elif phase == 2:
        m[E.A_ROLL] = True
        dev_plays()
    elif phase == 3:
        m[E.A_END] = True
        if st[f"p{p}_roads_left"] > 0 and afford(COST["road"]):
            for e in range(72):
                m[E.A_ROAD + e] = py_connectable(st, e, p)
        if st[f"p{p}_settlements_left"] > 0 and afford(COST["settle"]):
            for n in range(54):
                touches = any(st["edge_owner"][e] == p for e, _ in NODE_EDGES[n])
                m[E.A_SETTLE + n] = py_spot_free(st, n) and touches
        if st[f"p{p}_cities_left"] > 0 and afford(COST["city"]):
            for n in range(54):
                m[E.A_CITY + n] = st["node_owner"][n] == p and st["node_level"][n] == 1
        m[E.A_BUYDEV] = st["deck_n"] > 0 and afford(COST["dev"])
        ratio = st[f"p{p}_ratio"]
        for i, (gv, gt) in enumerate(E.TRADE_PAIRS):
            m[E.A_TRADE + i] = res[gv] >= ratio[gv] and bank[gt] > 0 and not st[f"p{p}_traded_for"][gv]
        dev_plays()
    elif phase == 4:
        for r in range(5):
            m[E.A_DISCARD + r] = res[r] > 0
    elif phase == 5:
        prot = [py_public_vp(st, q) < 3 for q in (0, 1)]
        for t in range(19):
            if t == st["robber"]:
                continue
            ring = TOPO["tile_nodes"][t]
            blocked = any(prot[q] and any(st["node_owner"][n] == q for n in ring) for q in (0, 1))
            m[E.A_ROBBER + t] = not blocked
        if not m[E.A_ROBBER : E.A_ROBBER + 19].any():
            for t in range(19):
                m[E.A_ROBBER + t] = t != st["robber"]
    elif phase == 6:
        for e in range(72):
            m[E.A_ROAD + e] = py_connectable(st, e, p)
    return m


STANDARD_PAIRS = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]


def py_balanced_weights(st: dict, p: int) -> np.ndarray:
    pairs = list(st["dice_pairs_left"])
    cards = st["dice_cards_left"]
    if cards < 13:
        pairs, cards = STANDARD_PAIRS[:], 36
    w = np.array([pairs[i] / cards for i in range(11)])
    for i in range(11):
        w[i] *= 1 - st["dice_recent_count"][i] * 0.34
        w[i] = max(w[i], 0.0)
    rolled = [bool(st["dice_rolled"][0]) or p == 0, bool(st["dice_rolled"][1]) or p == 1]
    size = sum(rolled)
    sevens = st["dice_sevens"]
    total = sevens[0] + sevens[1]
    imbalance = 1.0
    if total >= size:
        ideal = 1 / size
        imbalance = 1 + (ideal - sevens[p] / total) / ideal
    streak = 0.4 * st["dice_streak_count"] * (-1 if st["dice_streak_player"] == p else 1)
    w[5] *= min(max(imbalance + streak, 0.0), 2.0)
    return w


def py_balanced_update(st: dict, p: int, total: int) -> dict:
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    if out["dice_cards_left"] < 13:
        out["dice_pairs_left"] = np.array(STANDARD_PAIRS, dtype=np.int32)
        out["dice_cards_left"] = 36
    i = total - 2
    out["dice_rolled"][p] = 1
    out["dice_pairs_left"][i] -= 1
    out["dice_cards_left"] -= 1
    recent = list(out["dice_recent"][: out["dice_nrecent"]]) + [i]
    out["dice_recent_count"][i] += 1
    if len(recent) > 5:
        out["dice_recent_count"][recent[0]] -= 1
        recent = recent[1:]
    out["dice_nrecent"] = len(recent)
    rec = np.zeros(6, dtype=np.int32)
    rec[: len(recent)] = recent
    out["dice_recent"] = rec
    if i == 5:
        out["dice_sevens"][p] += 1
        if out["dice_streak_player"] == p:
            out["dice_streak_count"] += 1
        else:
            out["dice_streak_player"] = p
            out["dice_streak_count"] = 1
    return out


DICE_KEYS = [
    "dice_pairs_left",
    "dice_cards_left",
    "dice_nrecent",
    "dice_recent_count",
    "dice_streak_player",
    "dice_streak_count",
    "dice_sevens",
    "dice_rolled",
]


def play_random_game(seed: int, auto_forced: bool, dice_mode: int = 1, check_dice: bool = True):
    rng = np.random.default_rng(seed)
    g = E.Game(seed=seed, config=E.Config(dice_mode=dice_mode, auto_forced=int(auto_forced)))
    steps = 0
    while not g.over:
        st = g.state()
        check_invariants(g, st)
        mask = g.legal().astype(bool)
        expect = py_legal(st)
        if not np.array_equal(mask, expect):
            diff = np.flatnonzero(mask != expect)
            raise AssertionError(f"legal mask mismatch in phase {st['phase']}: " + ", ".join(f"{E.action_name(a)} engine={mask[a]}" for a in diff))
        legal = np.flatnonzero(mask)
        assert len(legal) > 0, "no legal actions"
        a = int(rng.choice(legal))
        roller = st["cur"]
        if a == E.A_ROLL and check_dice and st["balanced"]:
            w = py_balanced_weights(st, roller)
            dist = g.next_roll_dist(roller)
            np.testing.assert_allclose(dist, w / w.sum(), atol=1e-9)
        g.apply(a)
        if auto_forced:
            g.auto_forced()
        st2 = g.state()
        if a == E.A_ROLL and check_dice and st["balanced"]:
            assert w[st2["last_roll"] - 2] > 0, "rolled a zero-weight total"
            expect = py_balanced_update(st, roller, st2["last_roll"])
            for k in DICE_KEYS:
                np.testing.assert_array_equal(np.asarray(st2[k]), np.asarray(expect[k]), err_msg=k)
        steps += 1
    st = g.state()
    check_invariants(g, st)
    if not st["truncated"]:
        assert g.total_vp(st["winner"]) >= 15
    return g, steps


def test_random_games():
    for seed in range(60):
        play_random_game(seed, auto_forced=bool(seed % 2), dice_mode=seed % 3)


def test_state_roundtrip():
    g, _ = play_random_game(123, auto_forced=True)
    g2 = E.Game(seed=1)
    g2.set_state(g.state())
    for k, v in g.state().items():
        np.testing.assert_array_equal(np.asarray(v), np.asarray(g2.state()[k]), err_msg=k)
    rng = np.random.default_rng(0)
    g = E.Game(seed=5)
    for _ in range(200):
        g.apply(int(rng.choice(g.legal_actions())))
        if g.over:
            break
    g2.set_state(g.state())
    np.testing.assert_array_equal(g.obs(0), g2.obs(0))
    np.testing.assert_array_equal(g.legal(), g2.legal())


def test_vecenv_matches_rules():
    env = E.VecEnv(64, seed=7, threads=4)
    obs, mask, player = env.reset()
    rng = np.random.default_rng(0)
    finished = 0
    for _ in range(3000):
        scores = rng.random(mask.shape) * mask
        acts = scores.argmax(1).astype(np.int32)
        assert mask[np.arange(len(acts)), acts].all()
        obs, mask, player, done, info = env.step(acts)
        assert np.isfinite(obs).all()
        assert (mask.sum(1) >= 1).all()
        for i in np.flatnonzero(done):
            finished += 1
            w = info[i, 0]
            if not info[i, 5]:
                assert info[i, 1 + w] >= 15
    assert finished > 0
    env.close()


def test_determinize_preserves_public_info():
    rng = np.random.default_rng(3)
    for seed in range(20):
        g = E.Game(seed=seed)
        for _ in range(int(rng.integers(50, 400))):
            if g.over:
                break
            g.apply(int(rng.choice(g.legal_actions())))
        if g.over:
            continue
        before = g.state()
        obs0 = g.obs(0)
        for k in range(5):
            h = g.clone()
            h.determinize(0, seed * 10 + k)
            after = h.state()
            check_invariants(h, after)
            np.testing.assert_array_equal(h.obs(0), obs0)
            for key in before:
                if key in ("p1_dev", "p1_dev_new", "deck"):
                    continue
                np.testing.assert_array_equal(np.asarray(before[key]), np.asarray(after[key]), err_msg=key)
            assert after["p1_dev"].sum() == before["p1_dev"].sum()
            assert after["p1_dev_new"].sum() == before["p1_dev_new"].sum()
            assert after["deck_n"] == before["deck_n"]


if __name__ == "__main__":
    test_determinize_preserves_public_info()
    test_topology()
    test_state_roundtrip()
    test_vecenv_matches_rules()
    test_random_games()
    print("all engine tests passed")
