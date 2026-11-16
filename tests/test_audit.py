from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import audit as A
from catan import engine as E
from catan import search as S

NAME_PREFIX = {
    "settle(": "settle", "city(": "city", "road(": "road", "robber(": "robber", "buy_dev": "buy_dev",
    "trade(": "trade", "knight": "knight", "road_building": "road_building", "yop(": "yop",
    "monopoly(": "monopoly", "roll": "roll", "end_turn": "end_turn", "discard(": "discard",
}


def family_by_name(a: int) -> str:
    name = E.action_name(a)
    hits = [f for p, f in NAME_PREFIX.items() if name == p or (p.endswith("(") and name.startswith(p))]
    assert len(hits) == 1, name
    return hits[0]


def test_action_families():
    for a in range(E.NUM_ACTIONS):
        assert A.action_family(a) == family_by_name(a), E.action_name(a)
    assert A.decision_type("main", "buy_dev") == "main:buy_dev"
    assert A.decision_type("pre_roll", "knight") == "pre_roll:knight"
    assert A.decision_type("robber", "robber") == "robber"


def played_positions(n_games: int, seed: int) -> list[E.Game]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_games):
        g = E.Game(seed=seed * 101 + k, config=E.Config(dice_mode=k % 2))
        g.auto_forced()
        while not g.over:
            if g.legal().sum() >= 2:
                out.append(g.clone())
            a = g.bot_action(E.BOT_GREEDY) if rng.random() < 0.6 else int(rng.choice(g.legal_actions()))
            g.apply(a)
            g.auto_forced()
    return out


def test_phases_and_contexts_from_masks():
    games = played_positions(12, 1)
    masks = np.array([g.legal() for g in games])
    phases = np.array([g.phase for g in games])
    inferred = A.phases_from_masks(masks)
    road_only = np.isin(phases, [1, 6])
    assert (inferred[road_only] == -1).all()
    np.testing.assert_array_equal(inferred[~road_only], phases[~road_only])
    ctx = A.decision_contexts(masks, phases)
    seen = set()
    for m, ph, c in zip(masks.astype(bool), phases, ctx):
        name = A.STRATA[c]
        seen.add(name)
        dev = m[A.DEV_PLAYS].any()
        build = m[: E.A_ROAD].any()
        if E.PHASES[ph] != "main":
            assert name == E.PHASES[ph]
        elif name == "main/dev_play":
            assert dev
        elif name == "main/settle_city":
            assert not dev and build
        elif name == "main/buy_dev":
            assert not dev and not build and m[E.A_BUYDEV]
        elif name == "main/road":
            assert not dev and not build and not m[E.A_BUYDEV] and m[E.A_ROAD : E.A_ROBBER].any()
        else:
            assert name == "main/trade_only"
            assert set(np.flatnonzero(m)) - {E.A_END} <= set(range(E.A_TRADE, E.A_KNIGHT))
    assert len(seen) >= 9, seen
    assert A.decision_context(masks[0], phases[0]) == A.STRATA[ctx[0]]


def test_allocate():
    avail = {"a": 100, "b": 5, "c": 50, "d": 0}
    alloc = A.allocate(avail, 90)
    assert alloc["b"] == 5 and alloc["d"] == 0 and sum(alloc.values()) == 90
    assert sorted([alloc["a"], alloc["c"]]) == [42, 43]
    assert A.allocate(avail, 1000) == avail
    alloc = A.allocate({"a": 10, "b": 10, "c": 10}, 9, weights={"a": 1, "b": 2, "c": 0})
    assert alloc == {"a": 3, "b": 6, "c": 0}
    alloc = A.allocate({"a": 2, "b": 100}, 50, weights={"a": 10, "b": 1})
    assert alloc == {"a": 2, "b": 48}
    for total in range(0, 40):
        alloc = A.allocate({"x": 7, "y": 3, "z": 20}, total)
        assert sum(alloc.values()) == min(total, 30)
        assert all(0 <= alloc[k] <= v for k, v in {"x": 7, "y": 3, "z": 20}.items())


def test_reservoir_is_uniform():
    rng = np.random.default_rng(0)
    counts = np.zeros(400)
    built = 0
    runs = 300
    for _ in range(runs):
        res = A.Reservoirs(["k"], 40, rng)
        for i in range(400):
            def make(i=i):
                nonlocal built
                built += 1
                return i
            res.offer("k", make)
        assert res.seen["k"] == 400 and len(res.items["k"]) == 40
        counts[res.items["k"]] += 1
    freq = counts / runs
    assert abs(freq[:100].mean() - 0.1) < 0.01 and abs(freq[-100:].mean() - 0.1) < 0.01
    assert built < runs * 400 * 0.35


class FakeEvaluator(S.RandomEvaluator):
    obs_version = 2


def test_sample_positions_stratified():
    positions, info = A.sample_positions(FakeEvaluator(1), 44, games=6, seed=3, num_envs=4, threads=1)
    strata = info["strata"]
    assert info["decisions"] == sum(s["population"] for s in strata.values())
    assert len(positions) == sum(s["selected"] for s in strata.values()) <= 44
    assert sum(s["selected"] > 0 for s in strata.values()) >= 8
    for p in positions:
        g = A.game_from_state(p["state"])
        assert g.legal().sum() >= 2 and not g.over
        assert A.decision_context(g.legal(), g.phase) == p["context"]
        s = strata[p["context"]]
        assert math.isclose(p["weight"], s["population"] / s["selected"])
        assert 0 <= p["game"] < 6 and p["seat"] == g.decision
    assert math.isclose(sum(p["weight"] for p in positions), info["decisions"])


def rec(phase, raw_f, search_f, gap, vgap, weight, context=None, agree=None, **kw):
    return {"phase": phase, "context": context or phase, "raw_family": raw_f, "search_family": search_f,
            "agree": gap == 0 if agree is None else agree, "gap": gap, "vgap": vgap, "weight": weight,
            "raw_prob": 0.5, "pi_raw": 0.4, **kw}


def synthetic_records() -> list[dict]:
    rs = [
        rec("main", "end_turn", "end_turn", 0.0, 0.0, 10, "main/road"),
        rec("main", "road", "road", 0.0, 0.0, 10, "main/road"),
        rec("main", "end_turn", "buy_dev", 0.1, 0.05, 10, "main/buy_dev"),
        rec("main", "end_turn", "road", 0.3, -0.01, 10, "main/road"),
        rec("robber", "robber", "robber", 0.2, 0.2, 1, agree=False),
        rec("robber", "robber", "robber", 0.0, 0.0, 1),
        rec("robber", "robber", "robber", 0.0, 0.0, 1),
        rec("robber", "robber", "robber", 0.1, None, 1, agree=False),
    ]
    for i, r in enumerate(rs):
        r["id"] = i
    return rs


def test_summarize_weighted():
    rs = synthetic_records()
    rows = {r["key"]: r for r in A.summarize(rs, "phase", n_games=10)}
    assert list(rows) == ["main", "robber"]
    m, rb = rows["main"], rows["robber"]
    assert m["n"] == 4 and m["n_disagree"] == 2 and rb["n_disagree"] == 2
    assert math.isclose(m["disagree"], 0.5) and math.isclose(m["gap"], 0.1)
    assert math.isclose(m["gap_dis"], 0.2) and math.isclose(m["vgap"], 0.01) and math.isclose(m["vgap_dis"], 0.02)
    assert math.isclose(m["confirm"], 0.5)
    assert math.isclose(rb["gap"], 0.075) and math.isclose(rb["gap_dis"], 0.15)
    assert math.isclose(rb["vgap"], 0.2 / 3) and math.isclose(rb["vgap_dis"], 0.2)
    assert math.isclose(rb["confirm"], 1.0)
    assert math.isclose(m["per_game"], 4.0) and math.isclose(rb["per_game"], 0.4)
    assert math.isclose(m["pop_share"], 40 / 44)
    assert math.isclose(m["loss_share"], 4.0 / 4.3) and math.isclose(rb["loss_share"], 0.3 / 4.3)
    assert math.isclose(m["vloss_share"], 0.4 / 0.6) and math.isclose(rb["vloss_share"], 0.2 / 0.6)
    assert math.isclose(m["loss_per_game"], 0.4) and math.isclose(m["vloss_per_game"], 0.04)
    o = A.overall(rs, n_games=10)
    assert math.isclose(o["disagree"], 0.5) and math.isclose(o["loss_per_seat_game"], 0.215)
    types = {r["key"]: r for r in A.summarize(rs, "raw_type", n_games=10)}
    assert set(types) == {"main:end_turn", "main:road", "robber"}
    assert math.isclose(types["main:end_turn"]["disagree"], 2 / 3)
    search = {r["key"]: r for r in A.summarize(rs, "search_type", n_games=10)}
    assert set(search) == {"main:end_turn", "main:road", "main:buy_dev", "robber"}
    assert math.isclose(search["main:road"]["gap_dis"], 0.3)
    ctx = [r["key"] for r in A.summarize(rs, "context", n_games=10)]
    assert ctx == ["main/buy_dev", "main/road", "robber"]


def test_confusion_pairs():
    rows = A.confusion(synthetic_records(), n_games=10)
    assert [r["key"] for r in rows] == ["robber: robber -> robber", "main: end_turn -> buy_dev",
                                        "main: end_turn -> road"]
    by = {r["key"]: r for r in rows}
    assert by["robber: robber -> robber"]["n"] == 2
    assert math.isclose(by["robber: robber -> robber"]["gap_dis"], 0.15)
    assert math.isclose(by["main: end_turn -> road"]["gap_dis"], 0.3)
    assert math.isclose(by["main: end_turn -> road"]["loss_share"], 3.0 / 4.3)
    assert math.isclose(by["main: end_turn -> buy_dev"]["per_game_disagree"], 1.0)
    assert math.isclose(sum(r["loss_share"] for r in rows), 1.0)


def test_top_categories_and_examples():
    rs = synthetic_records()
    rows = A.summarize(rs, "raw_type", n_games=10)
    assert A.top_categories(rows, 5) == ["main:end_turn", "robber"]
    picks = A.pick_examples(rs, "raw_type", ["main:end_turn", "robber"], k=5)
    assert picks["main:end_turn"] == [2, 3]
    assert picks["robber"] == [4, 7]
    assert A.pick_examples(rs, "raw_type", ["robber"], k=1) == {"robber": [4]}
    unverified = [{**r, "vgap": None if not r["agree"] else 0.0} for r in rs]
    rows = A.summarize(unverified, "raw_type", n_games=10)
    assert all(r["vloss_per_game"] is None and r["confirm"] is None for r in rows if r["n_disagree"])
    assert A.top_categories(rows, 5) == ["main:end_turn", "robber"]
    assert A.overall(unverified, n_games=10)["vloss_per_seat_game"] is None


def test_fit_family_bias_recovers_offsets():
    rng = np.random.default_rng(7)
    true = {"end_turn": 0.0, "road": -0.7, "buy_dev": 1.2, "trade": -1.5}
    records = []
    for i in range(1500):
        legal = [E.A_END, E.A_ROAD + 3, E.A_ROAD + 9, E.A_BUYDEV, E.A_TRADE + 2]
        lg = rng.normal(0, 1.0, len(legal))
        z = lg + np.array([true[A.action_family(a)] for a in legal])
        p = np.exp(z - z.max())
        p /= p.sum()
        y = legal[int(rng.choice(len(legal), p=p))]
        raw = legal[int(np.argmax(lg))]
        records.append({"phase": "main", "legal": legal, "logits": lg.tolist(), "search_action": y,
                        "weight": 1.0 + (i % 3), "game": int(rng.integers(100)), "agree": y == raw,
                        "raw_family": A.action_family(raw), "search_family": A.action_family(y),
                        "q": (z / 10).tolist()})
    fit = A.fit_family_bias(records, "main", l2=1e-3)
    assert fit["reference"] == "end_turn" and fit["bias"]["end_turn"] == 0.0
    for f, b in true.items():
        assert abs(fit["bias"][f] - b) < 0.3, (f, fit["bias"])
        assert abs(fit["q_bias"][f] - b) <= 0.5, (f, fit["q_bias"])
    assert fit["agree_after"] > fit["agree_before"] + 0.05
    assert fit["agree_after_cv"] > fit["agree_before"] + 0.03
    assert fit["qloss_after_cv"] < fit["qloss_before"] and fit["q_qloss_after_cv"] < 0.8 * fit["qloss_before"]
    assert 0 < fit["same_family_disagree"] < 1
    del records[0]["q"]
    assert "q_bias" not in A.fit_family_bias(records, "main", l2=1e-3)
    rates = {r["family"]: r for r in A.family_rates(
        [{**r, "improved": [1.0 / len(r["legal"])] * len(r["legal"])} for r in records], "main")}
    assert math.isclose(rates["end_turn"]["legal_share"], 1.0)
    assert rates["buy_dev"]["search_pick"] > rates["buy_dev"]["raw_pick"]
    assert math.isclose(rates["road"]["improved_mass"], 0.4)


def test_build_records_and_json():
    games = [g for g in played_positions(2, 5) if g.phase == 3][:6]
    rng = np.random.default_rng(0)
    positions = [{"state": E.encode_state(g.state()), "game": 0, "seat": g.decision, "turn": g.state()["turn"],
                  "context": A.decision_context(g.legal(), g.phase), "weight": 2.0} for g in games]
    logits = rng.normal(size=(len(games), E.NUM_ACTIONS)).astype(np.float32)
    results, duels = [], {}
    for i, g in enumerate(games):
        legal = g.legal_actions()
        raw = int(legal[np.argmax(logits[i, legal])])
        other = int(legal[0] if legal[0] != raw else legal[1])
        a = raw if i % 2 == 0 else other
        q = np.full(E.NUM_ACTIONS, np.nan, np.float32)
        q[raw], q[other] = 0.1, 0.25
        visits = np.zeros(E.NUM_ACTIONS, np.int32)
        visits[raw], visits[other] = 30, 50
        pol = np.zeros(E.NUM_ACTIONS, np.float32)
        pol[legal] = 1.0 / len(legal)
        results.append({"action": a, "q": q, "visits": visits, "policy": pol, "worlds": 1.0, "root_search_value": 0.2})
        if a != raw:
            dq = np.full(E.NUM_ACTIONS, np.nan, np.float32)
            dq[raw], dq[other] = 0.2, 0.15
            duels[i] = {"q": dq, "visits": visits}
    records = A.build_records(positions, games, logits, np.zeros(len(games)), results, duels)
    for i, r in enumerate(records):
        assert r["agree"] == (i % 2 == 0)
        if r["agree"]:
            assert r["gap"] == 0.0 and r["vgap"] == 0.0 and r["verify"] is None
        else:
            assert math.isclose(r["gap"], 0.15, abs_tol=1e-6) and math.isclose(r["vgap"], -0.05, abs_tol=1e-6)
            assert r["raw_rank_search"] >= 2
        assert r["raw_family"] == A.action_family(r["raw_action"]) and r["raw_name"] == E.action_name(r["raw_action"])
        assert len(r["legal"]) == len(r["logits"]) == len(r["improved"]) == r["n_legal"]
        g = A.game_from_state(r["state"])
        np.testing.assert_array_equal(np.flatnonzero(g.legal()), r["legal"])
        ex = A.example(r, games[i], "main:x")
        assert np.array_equal(A.game_from_state(ex["state"]).legal(), games[i].legal())
        assert ex["summary"].startswith(f"T{g.state()['turn']} seat {g.decision} main")
    json.dumps(A.jsonable({"records": records}), allow_nan=False)


def test_duels_visit_only_the_two_actions():
    games = [g for g in played_positions(3, 9) if g.legal().sum() >= 4][:24]
    assert len(games) >= 12
    pairs = []
    for g in games:
        legal = g.legal_actions()
        pairs.append((int(legal[0]), int(legal[-1])))
    cfg = S.SearchConfig(sims=64, gumbel=1, gumbel_m=2, gumbel_scale=0.0, dets=2, pending=8, threads=1,
                         chance_sampled=1)
    res = A.run_searches(S.RandomEvaluator(3), games, cfg, batch=10, restrict=pairs)
    for (a, b), r in zip(pairs, res):
        visited = set(np.flatnonzero(r["visits"]).tolist())
        assert visited == {a, b}, (visited, a, b)
        assert r["visits"][a] == r["visits"][b] == 32
        assert np.isfinite(r["q"][[a, b]]).all() and r["action"] in (a, b)
    res = A.run_searches(S.RandomEvaluator(3), games, replace_sims(cfg, 48, m=16), batch=7)
    assert all(g.legal()[r["action"]] and r["visits"].sum() == 48 for g, r in zip(games, res))


def replace_sims(cfg: S.SearchConfig, sims: int, m: int) -> S.SearchConfig:
    from dataclasses import replace

    return replace(cfg, sims=sims, gumbel_m=m)


if __name__ == "__main__":
    import time

    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
        t = time.time()
        fn()
        print(f"{name}: ok ({time.time() - t:.1f}s)", flush=True)
    print("all audit tests passed")
