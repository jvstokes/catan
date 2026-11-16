from __future__ import annotations

import math
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from catan import engine as E
from test_engine import (
    NODE_EDGES,
    NODE_TILES,
    TOPO,
    check_invariants,
    py_connectable,
    py_longest_road,
    py_public_vp,
    py_spot_free,
)

L = E.LAYOUT
PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
COSTS = [[1, 1, 0, 0, 0], [1, 1, 1, 1, 0], [0, 0, 0, 2, 3], [0, 0, 1, 1, 1]]
EDGE_TILES = np.zeros(E.NUM_EDGES, int)
for _ring in TOPO["tile_nodes"]:
    for _k in range(6):
        _a, _b = sorted((int(_ring[_k]), int(_ring[(_k + 1) % 6])))
        for _e, (_x, _y) in enumerate(TOPO["edge_nodes"]):
            if (_x, _y) == (_a, _b) or (_y, _x) == (_a, _b):
                EDGE_TILES[_e] += 1


def split(obs: np.ndarray):
    d = E.OBS_V2
    nodes = obs[: d.node_size].reshape(E.NUM_NODES, E.F_NODE)
    edges = obs[d.node_size : d.node_size + d.edge_size].reshape(E.NUM_EDGES, E.F_EDGE)
    tiles = obs[d.node_size + d.edge_size : d.glob_offset].reshape(E.NUM_TILES, E.F_TILE)
    return nodes, edges, tiles, obs[d.glob_offset :]


def collect_positions(n_games: int, seed: int, greedy_frac: float = 0.5, every: int = 7, dice_mode: int = 1):
    rng = np.random.default_rng(seed)
    out = []
    for gi in range(n_games):
        g = E.Game(seed=seed * 1000 + gi, config=E.Config(dice_mode=dice_mode if dice_mode < 3 else gi % 2))
        greedy = rng.random() < greedy_frac
        step = 0
        while not g.over and step < 1500:
            g.auto_forced()
            if g.over:
                break
            if step % every == int(rng.integers(every)):
                out.append(g.clone())
            if greedy and rng.random() < 0.85:
                a = g.bot_action(E.BOT_GREEDY)
            else:
                a = int(rng.choice(g.legal_actions()))
            g.apply(a)
            step += 1
    return out


def touches(st, n, p):
    return any(st["edge_owner"][e] == p for e, _ in NODE_EDGES[n])


def py_dist(st, p):
    q = 1 - p
    owner, eown = st["node_owner"], st["edge_owner"]
    d = np.full(E.NUM_NODES, 99)
    for n in range(E.NUM_NODES):
        if owner[n] != q and (owner[n] == p or touches(st, n, p)):
            d[n] = 0
    changed = True
    while changed:
        changed = False
        for e, (a, b) in enumerate(TOPO["edge_nodes"]):
            if eown[e] >= 0:
                continue
            for u, v in ((a, b), (b, a)):
                if owner[u] != q and owner[v] != q and d[u] + 1 < d[v]:
                    d[v] = d[u] + 1
                    changed = True
    return d


def roller_of(st):
    before = st["phase"] == 2 or (st["phase"] in (5, 6) and st["ret_phase"] == 2)
    return st["cur"] if before else (0 if st["phase"] <= 1 else 1 - st["cur"])


def robber_targets(st):
    prot = [py_public_vp(st, q) < 3 for q in (0, 1)]
    ok = np.zeros(E.NUM_TILES, bool)
    for t in range(E.NUM_TILES):
        if t == st["robber"]:
            continue
        ring = TOPO["tile_nodes"][t]
        ok[t] = not any(prot[q] and any(st["node_owner"][n] == q for n in ring) for q in (0, 1))
    if not ok.any():
        ok[:] = True
        ok[st["robber"]] = False
    return ok, prot


def production(st, p):
    live, raw = np.zeros(5), np.zeros(5)
    for t in range(E.NUM_TILES):
        res = st["tile_res"][t]
        if res == 5:
            continue
        lv = sum(st["node_level"][n] for n in TOPO["tile_nodes"][t] if st["node_owner"][n] == p)
        raw[res] += PIPS[st["tile_num"][t]] * lv
        if t != st["robber"]:
            live[res] += PIPS[st["tile_num"][t]] * lv
    return live, raw


def after_trades(res, cost, ratio, traded):
    miss = sum(max(0, c - r) for r, c in zip(res, cost))
    trades = sum((r - c) // q for r, c, q, tr in zip(res, cost, ratio, traded) if r >= c and not tr)
    return max(0, miss - trades)


def rolls_to_afford(res, cost, ratio, traded, rate):
    if after_trades(res, cost, ratio, traded) == 0:
        return 0
    for t in range(1, 20):
        h = [r + t * x for r, x in zip(res, rate)]
        miss = sum(max(0.0, c - x) for x, c in zip(h, cost))
        trades = sum((x - c) / q for x, c, q in zip(h, cost, ratio) if x >= c)
        if miss <= trades + 1e-9:
            return t
    return 20


def py_belief(st, me, vp_to_win=15):
    op = 1 - me
    init = [14, 5, 2, 2, 2]
    pool = [init[i] - st[f"p{me}_dev"][i] - st[f"p{me}_dev_new"][i] - st[f"p{me}_played"][i] - st[f"p{op}_played"][i]
            for i in range(5)]
    h = int(st[f"p{op}_dev"].sum() + st[f"p{op}_dev_new"].sum())
    ptot, V = sum(pool), pool[1]
    NV, K = ptot - V, pool[0]
    pub = py_public_vp(st, op)
    xs = list(range(max(0, h - NV), min(h, V) + 1))
    w = {x: math.comb(V, x) * math.comb(NV, h - x) for x in xs if pub + x <= vp_to_win - 1}
    if sum(w.values()) == 0:
        w = {x: math.comb(V, x) * math.comb(NV, h - x) for x in xs}
    tot = sum(w.values())
    px = {x: v / tot for x, v in w.items()}
    ex = sum(x * p for x, p in px.items())
    opp = [0.0] * 5
    opp[1] = ex
    for i in (0, 2, 3, 4):
        opp[i] = (h - ex) * pool[i] / NV if NV > 0 else 0.0
    deck = ptot - h
    draw = [max(0.0, pool[i] - opp[i]) / deck if deck > 0 else 0.0 for i in range(5)]
    no_k = sum(p * (math.comb(NV - K, h - x) / math.comb(NV, h - x) if math.comb(NV, h - x) else 1.0)
               for x, p in px.items())
    return dict(opp=opp, draw=draw, vp=pub + ex, deck=deck, pool=pool, h=h,
                within1=sum(p for x, p in px.items() if pub + x >= vp_to_win - 1),
                within2=sum(p for x, p in px.items() if pub + x >= vp_to_win - 2), knight=1 - no_k)


def mc_belief(st, me, n=6000, seed=0, vp_to_win=15):
    rng = np.random.default_rng(seed)
    b = py_belief(st, me)
    cards = np.repeat(np.arange(5), b["pool"])
    pub = py_public_vp(st, 1 - me)
    counts = []
    for _ in range(n):
        hand = rng.choice(cards, size=b["h"], replace=False)
        if pub + int((hand == 1).sum()) <= vp_to_win - 1:
            counts.append(np.bincount(hand, minlength=5))
    return np.mean(counts, 0)


def vp_gain(st, p, dist, knight, phase):
    if phase <= 1 or phase == 7:
        return 0.0
    q = 1 - p
    res, ratio, traded = st[f"p{p}_res"], st[f"p{p}_ratio"], st[f"p{p}_traded_for"]
    spots = [n for n in range(E.NUM_NODES) if py_spot_free(st, n) and dist[n] == 0]
    spot1 = any(py_spot_free(st, n) and dist[n] == 1 for n in range(E.NUM_NODES))
    nbr = [set(v for _, v in NODE_EDGES[n]) for n in range(E.NUM_NODES)]
    s0max = min(len(spots), 1)
    if any(b not in nbr[a] for i, a in enumerate(spots) for b in spots[i + 1:]):
        s0max = 2
    lr_ok = False
    if st["lr_holder"] != p:
        base = py_longest_road(st, p)
        for e in range(E.NUM_EDGES):
            if py_connectable(st, e, p):
                st2 = dict(st, edge_owner=st["edge_owner"].copy())
                st2["edge_owner"][e] = p
                length = py_longest_road(st2, p)
                if length >= 5 and length > st[f"p{q}_road_len"] and length >= base:
                    lr_ok = True
                    break
    best = 0
    for lr in range(int(lr_ok) + 1):
        for s1 in range(int(spot1) + 1):
            for s0 in range(s0max + 1):
                for c in range(5):
                    s, roads = s0 + s1, s1 + lr
                    if (s > st[f"p{p}_settlements_left"] or roads > st[f"p{p}_roads_left"]
                            or c > st[f"p{p}_cities_left"] or c > st[f"p{p}_n_settle"] + s):
                        continue
                    cost = [c * COSTS[2][r] + s * COSTS[1][r] + roads * COSTS[0][r] for r in range(5)]
                    if after_trades(res, cost, ratio, traded) == 0:
                        best = max(best, c + s + 2 * lr)
    k = st[f"p{p}_played"][0] + 1
    la = st["la_holder"]
    la_ok = la != p and k >= 3 and (la < 0 or k > st[f"p{la}_played"][0])
    return best + (2 * knight if la_ok else 0.0)


def check_position(g: E.Game, mc: bool = False):
    st = g.state()
    me = g.decision
    op = 1 - me
    obs = g.obs()
    assert obs.shape == (E.OBS_DIM,) and np.isfinite(obs).all() and obs.min() >= 0.0
    nodes, edges, tiles, gl = split(obs)
    assert nodes.max() <= 2.0 and edges.max() <= 3.0 and tiles.max() <= 3.0, (nodes.max(), edges.max(), tiles.max())
    assert gl[123:].max() <= 4.0, gl[123:].max()
    setup = st["phase"] <= 1
    owner, level, eown = st["node_owner"], st["node_level"], st["edge_owner"]
    dist = {p: py_dist(st, p) for p in (0, 1)}
    roll = {p: g.next_roll_dist(p) for p in (0, 1)}
    roller = roller_of(st)
    nf = {k: nodes[:, s] for k, s in L["node"].items()}
    for n in range(E.NUM_NODES):
        exp_own = np.zeros(4)
        if owner[n] == me:
            exp_own[0 if level[n] == 1 else 1] = 1
        elif owner[n] == op:
            exp_own[2 if level[n] == 1 else 3] = 1
        np.testing.assert_array_equal(nodes[n, :4], exp_own)
        assert nf["open"][n, 0] == py_spot_free(st, n)
        assert nf["road_me"][n, 0] == touches(st, n, me) and nf["road_op"][n, 0] == touches(st, n, op)
        port = np.zeros(6)
        if st["node_port"][n] >= 0:
            port[st["node_port"][n]] = 1
        np.testing.assert_array_equal(nf["port"][n], port)
        for who, p in (("me", me), ("op", op)):
            ok = py_spot_free(st, n) and (setup or touches(st, n, p))
            assert nf[f"settle_ok_{who}"][n, 0] == ok, (n, who)
            oh = np.zeros(5)
            oh[min(dist[p][n], 4)] = 1
            np.testing.assert_array_equal(nf[f"dist_{who}"][n], oh, err_msg=f"dist {who} node {n}")
        land = [t for t in NODE_TILES[n] if st["tile_res"][t] != 5]
        live = [t for t in land if t != st["robber"]]
        np.testing.assert_allclose(nf["pips_total"][n, 0], sum(PIPS[st["tile_num"][t]] for t in land) / 15, atol=1e-6)
        np.testing.assert_allclose(nf["pips_live"][n, 0], sum(PIPS[st["tile_num"][t]] for t in live) / 15, atol=1e-6)
        assert nf["robber_adj"][n, 0] == (st["robber"] in NODE_TILES[n])
        np.testing.assert_allclose(nf["land_tiles"][n, 0], len(NODE_TILES[n]) / 3, atol=1e-6)
        np.testing.assert_allclose(nf["res_kinds"][n, 0], len({st["tile_res"][t] for t in land}) / 3, atol=1e-6)
        nums = {st["tile_num"][t] for t in live}
        np.testing.assert_allclose(nf["p_pay_next"][n, 0], sum(roll[roller][x - 2] for x in nums), atol=1e-6)
        for who, p in (("op", me), ("me", op)):
            q = 1 - p
            exp = 0.0
            if nf[f"settle_ok_{'me' if p == me else 'op'}"][n, 0]:
                st2 = dict(st, node_owner=owner.copy())
                st2["node_owner"][n] = p
                exp = (py_longest_road(st, q) - py_longest_road(st2, q)) / 5
            np.testing.assert_allclose(nf[f"lr_cut_{who}"][n, 0], exp, atol=1e-6, err_msg=f"lr_cut_{who} {n}")
    ef = {k: edges[:, s] for k, s in L["edge"].items()}
    base_lr = {p: py_longest_road(st, p) for p in (0, 1)}
    for e in range(E.NUM_EDGES):
        a, b = TOPO["edge_nodes"][e]
        assert ef["road_me"][e, 0] == (eown[e] == me) and ef["road_op"][e, 0] == (eown[e] == op)
        for who, p in (("me", me), ("op", op)):
            conn = py_connectable(st, e, p)
            assert ef[f"conn_{who}"][e, 0] == conn
            exp = 0.0
            if conn:
                st2 = dict(st, edge_owner=eown.copy())
                st2["edge_owner"][e] = p
                exp = (py_longest_road(st2, p) - base_lr[p]) / 5
            np.testing.assert_allclose(ef[f"dlr_{who}"][e, 0], exp, atol=1e-6, err_msg=f"dlr_{who} edge {e}")
        coastal = EDGE_TILES[e] == 1
        assert ef["coastal"][e, 0] == coastal
        assert ef["port_edge"][e, 0] == (coastal and st["node_port"][a] >= 0 and st["node_port"][b] >= 0)
    tf = {k: tiles[:, s] for k, s in L["tile"].items()}
    ok, prot = robber_targets(st)
    for t in range(E.NUM_TILES):
        res, num = st["tile_res"][t], st["tile_num"][t]
        ring = TOPO["tile_nodes"][t]
        lv = {p: sum(level[n] for n in ring if owner[n] == p) for p in (0, 1)}
        assert tf["res"][t, res] == 1 and tf["res"][t].sum() == 1
        assert tf["number"][t].sum() == (res != 5)
        pip = PIPS[num] if res != 5 else 0
        np.testing.assert_allclose(tf["pips"][t, 0], pip / 5, atol=1e-6)
        assert tf["robber"][t, 0] == (t == st["robber"])
        np.testing.assert_allclose([tf["prod_me"][t, 0], tf["prod_op"][t, 0]], [pip * lv[me] / 10, pip * lv[op] / 10], atol=1e-6)
        assert tf["robber_ok"][t, 0] == ok[t]
        assert tf["steal_me"][t, 0] == (lv[op] > 0 and not prot[op] and st[f"p{op}_res"].sum() > 0)
        assert tf["steal_op"][t, 0] == (lv[me] > 0 and not prot[me] and st[f"p{me}_res"].sum() > 0)
        assert tf["hurts_me"][t, 0] == (res != 5 and lv[me] > 0)
        exp = [roll[me][num - 2], roll[op][num - 2]] if res != 5 else [0, 0]
        np.testing.assert_allclose([tf["p_num_me"][t, 0], tf["p_num_op"][t, 0]], exp, atol=1e-6)
    gf = {k: gl[s] for k, s in L["glob"].items()}
    v1 = g.obs(version=1)[E.OBS_V1.glob_offset :]
    np.testing.assert_allclose(gl[:123], v1[:123], atol=1e-6)
    np.testing.assert_allclose(gf["roll_me"], roll[me], atol=1e-6)
    np.testing.assert_allclose(gf["roll_op"], roll[op], atol=1e-6)
    assert gf["i_roll_next"][0] == (roller == me)
    before = st["phase"] == 2 or (st["phase"] in (5, 6) and st["ret_phase"] == 2)
    assert gf["has_rolled"][0] == (not setup and not before and st["phase"] != 7)
    np.testing.assert_allclose(gf["discard_op"][0], st["discard_left"][op] / 10, atol=1e-6)
    assert gf["over_limit_me"][0] == (st[f"p{me}_res"].sum() > 9) and gf["over_limit_op"][0] == (st[f"p{op}_res"].sum() > 9)
    np.testing.assert_array_equal(gf["traded_me"], st[f"p{me}_traded_for"])
    prod = {p: production(st, p) for p in (0, 1)}
    for who, p in (("me", me), ("op", op)):
        np.testing.assert_allclose(gf[f"prod_{who}"], prod[p][0] / 20, atol=1e-5)
        np.testing.assert_allclose(gf[f"prod_raw_{who}"], prod[p][1] / 20, atol=1e-5)
        best, cnt = np.zeros(3), np.zeros(3)
        for n in range(E.NUM_NODES):
            if not py_spot_free(st, n):
                continue
            d = 0 if setup else dist[p][n]
            v = sum(PIPS[st["tile_num"][t]] for t in NODE_TILES[n] if st["tile_res"][t] != 5) / 15
            for j in range(d, 3):
                best[j] = max(best[j], v)
                cnt[j] += 1
        np.testing.assert_allclose(gf[f"spot_best_{who}"], best, atol=1e-6)
        np.testing.assert_allclose(gf[f"spot_n_{who}"], np.minimum(cnt, 10) / 10, atol=1e-6)
        res, ratio, traded = st[f"p{p}_res"], st[f"p{p}_ratio"], st[f"p{p}_traded_for"]
        rate = prod[p][0] / 36
        cards = [2, 4, 5, 3]
        np.testing.assert_allclose(gf[f"need_{who}"], [sum(max(0, c - r) for r, c in zip(res, COSTS[b])) / cards[b] for b in range(4)], atol=1e-6)
        np.testing.assert_allclose(gf[f"need_trade_{who}"], [after_trades(res, COSTS[b], ratio, traded) / cards[b] for b in range(4)], atol=1e-6)
        np.testing.assert_allclose(gf[f"eta_{who}"], [rolls_to_afford(res, COSTS[b], ratio, traded, rate) / 20 for b in range(4)], atol=1e-6)
    b = py_belief(st, me)
    assert b["deck"] == st["deck_n"]
    np.testing.assert_allclose(gf["opp_dev_exp"], np.array(b["opp"]) / 5, atol=1e-5)
    np.testing.assert_allclose(gf["draw_odds"], b["draw"], atol=1e-5)
    np.testing.assert_allclose([gf["opp_vp_exp"][0], gf["opp_win_in1"][0], gf["opp_win_in2"][0]],
                               [b["vp"] / 15, b["within1"], b["within2"]], atol=1e-5)
    if st["deck_n"] > 0:
        np.testing.assert_allclose(gf["draw_odds"].sum(), 1.0, atol=1e-5)
    if mc and b["h"] > 0:
        np.testing.assert_allclose(gf["opp_dev_exp"] * 5, mc_belief(st, me), atol=0.08)
    dev_played = st["dev_played"]
    k_me = (st[f"p{me}_dev"][0] > 0 and not dev_played) if st["cur"] == me else (st[f"p{me}_dev"][0] + st[f"p{me}_dev_new"][0] > 0)
    k_op = 0.0 if (st["cur"] == op and dev_played) else b["knight"]
    np.testing.assert_allclose(gf["vp_gain_me"][0], vp_gain(st, me, dist[me], float(k_me), st["phase"]) / 5, atol=1e-5)
    np.testing.assert_allclose(gf["vp_gain_op"][0], vp_gain(st, op, dist[op], k_op, st["phase"]) / 5, atol=1e-5)
    for who, p in (("me", me), ("op", op)):
        la, lr = st["la_holder"], st["lr_holder"]
        need = 0 if la == p else max(3, st[f"p{la}_played"][0] + 1 if la >= 0 else 3) - st[f"p{p}_played"][0]
        np.testing.assert_allclose(gf[f"army_need_{who}"][0], min(max(need, 0), 5) / 5, atol=1e-6)
        need = 0 if lr == p else max(5, st[f"p{1 - p}_road_len"] + 1) - st[f"p{p}_road_len"]
        np.testing.assert_allclose(gf[f"road_need_{who}"][0], min(max(need, 0), 10) / 10, atol=1e-6)
    pv = g.priv()
    pf = {k: pv[s] for k, s in L["priv"].items()}
    np.testing.assert_allclose(pf["opp_dev"] * 5, st[f"p{op}_dev"], atol=1e-5)
    np.testing.assert_allclose(pf["opp_dev_new"] * 5, st[f"p{op}_dev_new"], atol=1e-5)
    deck = st["deck"][: st["deck_n"]]
    np.testing.assert_allclose(pf["deck_comp"] * 5, np.bincount(deck, minlength=5), atol=1e-5)
    top = np.zeros(5)
    if st["deck_n"]:
        top[deck[-1]] = 1
    np.testing.assert_array_equal(pf["deck_top"], top)
    np.testing.assert_allclose(pf["opp_vp"][0], g.total_vp(op) / 15, atol=1e-6)


def test_layout():
    assert E.OBS_DIM == E.NUM_NODES * E.F_NODE + E.NUM_EDGES * E.F_EDGE + E.NUM_TILES * E.F_TILE + E.F_GLOB
    assert (E.F_NODE, E.F_EDGE, E.F_TILE, E.F_GLOB, E.F_PRIV) == (38, 8, 28, 230, 21)
    assert E.OBS_V1.obs_dim == 1883 and E.FINAL_DIM == E.INFO_DIM + E.NUM_NODES + E.NUM_EDGES
    assert E.glob_index("vp_me") == E.GLOB_OFFSET + 39 and E.glob_index("vp_pub_op") == E.GLOB_OFFSET + 41


def test_features_match_reference():
    positions = collect_positions(12, seed=1, dice_mode=3)
    assert len(positions) > 300
    for i, g in enumerate(positions):
        check_position(g, mc=(i % 25 == 0))


def symmetries():
    nxy, txy, en = TOPO["node_xy"], TOPO["tile_xy"], TOPO["edge_nodes"]
    edge_of = {tuple(sorted(map(int, e))): i for i, e in enumerate(en)}

    def tf(xy, k, refl):
        x, y = xy[:, 0] * (-1 if refl else 1), xy[:, 1]
        a = k * math.pi / 3
        return np.stack([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)], 1)

    def match(src, dst):
        d = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
        assert np.allclose(d.min(1), 0, atol=1e-6)
        return d.argmin(1)

    out = []
    for refl in (0, 1):
        for k in range(6):
            npm, tpm = match(tf(nxy, k, refl), nxy), match(tf(txy, k, refl), txy)
            epm = np.array([edge_of[tuple(sorted((int(npm[a]), int(npm[b]))))] for a, b in en])
            for t, ring in enumerate(TOPO["tile_nodes"]):
                assert set(npm[ring]) == set(TOPO["tile_nodes"][tpm[t]])
            out.append((npm, epm, tpm))
    return out


def map_state(st: dict, npm, epm, tpm) -> dict:
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    for key in ("tile_res", "tile_num"):
        out[key][tpm] = st[key]
    for key in ("node_port", "node_owner", "node_level"):
        out[key][npm] = st[key]
    out["edge_owner"][epm] = st["edge_owner"]
    out["robber"] = int(tpm[st["robber"]])
    if st["last_settle"] >= 0:
        out["last_settle"] = int(npm[st["last_settle"]])
    return out


def test_equivariance():
    syms = symmetries()
    assert len({tuple(s[0]) for s in syms}) == 12
    positions = collect_positions(10, seed=2)[::3]
    h = E.Game(seed=0)
    for g in positions:
        st = g.state()
        n0, e0, t0, g0 = split(g.obs())
        m0 = g.legal()
        p0 = g.priv()
        for npm, epm, tpm in syms:
            h.set_state(map_state(st, npm, epm, tpm))
            check_invariants(h, h.state())
            n1, e1, t1, g1 = split(h.obs())
            np.testing.assert_allclose(n1[npm], n0, atol=1e-5)
            np.testing.assert_allclose(e1[epm], e0, atol=1e-5)
            np.testing.assert_allclose(t1[tpm], t0, atol=1e-5)
            np.testing.assert_allclose(g1, g0, atol=1e-5)
            np.testing.assert_array_equal(h.priv(), p0)
            m1 = h.legal()
            np.testing.assert_array_equal(m1[E.A_SETTLE + npm], m0[E.A_SETTLE : E.A_CITY])
            np.testing.assert_array_equal(m1[E.A_CITY + npm], m0[E.A_CITY : E.A_ROAD])
            np.testing.assert_array_equal(m1[E.A_ROAD + epm], m0[E.A_ROAD : E.A_ROBBER])
            np.testing.assert_array_equal(m1[E.A_ROBBER + tpm], m0[E.A_ROBBER : E.A_BUYDEV])
            np.testing.assert_array_equal(m1[E.A_BUYDEV :], m0[E.A_BUYDEV :])


def test_final_record_and_targets():
    rng = np.random.default_rng(5)
    for seed in range(6):
        g = E.Game(seed=seed)
        while not g.over:
            g.apply(g.bot_action(E.BOT_GREEDY) if rng.random() < 0.9 else int(rng.choice(g.legal_actions())))
            g.auto_forced()
        st, fin = g.state(), g.final()
        np.testing.assert_array_equal(fin[: E.INFO_DIM], g.info())
        node = fin[E.INFO_DIM : E.INFO_DIM + E.NUM_NODES]
        edge = fin[E.INFO_DIM + E.NUM_NODES :]
        for p in (0, 1):
            assert ((node == 1 + 2 * p).sum(), (node == 2 + 2 * p).sum()) == (st[f"p{p}_n_settle"], st[f"p{p}_n_city"])
            assert (edge == p + 1).sum() == 15 - st[f"p{p}_roads_left"]
        tg = E.final_targets(np.stack([fin, fin]), np.array([0, 1]), np.array([3, 10]))
        assert tg["vp_margin"][0] == -tg["vp_margin"][1] == np.clip(fin[1] - fin[2], -15, 15)
        assert tg["win"][0] == (st["winner"] == 0) and tg["win"][1] == (st["winner"] == 1)
        np.testing.assert_array_equal(tg["turns_left"], [st["turn"] - 3, st["turn"] - 10])
        for n in range(E.NUM_NODES):
            for p in (0, 1):
                o = st["node_owner"][n]
                exp = 0 if o < 0 else (1 if o == p else 3) + (st["node_level"][n] - 1)
                assert tg["node"][p, n] == exp
        for e in range(E.NUM_EDGES):
            o = st["edge_owner"][e]
            assert tg["edge"][0, e] == (0 if o < 0 else 1 + (o != 0))
            assert tg["edge"][1, e] == (0 if o < 0 else 1 + (o != 1))


def test_vecenv_outputs():
    env = E.VecEnv(32, seed=11, threads=4, priv=True)
    env1 = E.VecEnv(32, seed=11, threads=4, obs_version=1)
    obs, mask, player = env.reset()
    env1.reset()
    rng = np.random.default_rng(0)
    h = E.Game(seed=0)
    finished = 0
    for step in range(1500):
        acts = (rng.random(mask.shape) * mask).argmax(1).astype(np.int32)
        obs, mask, player, done, info = env.step(acts)
        o1, m1, p1, d1, _ = env1.step(acts)
        np.testing.assert_array_equal(mask, m1)
        np.testing.assert_array_equal(done, d1)
        for i in np.flatnonzero(done):
            finished += 1
            np.testing.assert_array_equal(env.final[i, : E.INFO_DIM], info[i])
        if step % 97 == 0:
            np.testing.assert_array_equal(env.obs_for(1), o1)
            for i in range(0, 32, 5):
                h.set_state(env.get_state(i))
                np.testing.assert_array_equal(h.obs(), obs[i])
                np.testing.assert_array_equal(h.obs(version=1), o1[i])
                np.testing.assert_array_equal(h.priv(), env.priv[i])
                assert env.turn[i] == env.get_state(i)["turn"] and player[i] == h.decision
    assert finished > 0
    env.close()
    env1.close()


if __name__ == "__main__":
    test_layout()
    test_final_record_and_targets()
    test_vecenv_outputs()
    test_equivariance()
    test_features_match_reference()
    print("feature tests passed")
