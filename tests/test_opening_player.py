from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import opening_player as OP
from catan import opening_solver as OS
from catan.players import load_player
from catan.rollout import _rollouts, deciders


def _checkpoint(tmp: str, seed: int = 0) -> str:
    import mlx.core as mx

    from catan.model import HexNet, save

    mx.random.seed(seed)
    net = HexNet()
    for layer in (net.o_node, net.o_edge, net.o_tile):
        layer.weight = mx.random.normal(layer.weight.shape) * 0.3
    mx.eval(net.parameters())
    path = os.path.join(tmp, f"net{seed}.safetensors")
    save(net, path, {"iter": 0})
    return path


def test_inline_pool_shares_rollouts_between_opponents():
    from catan.search import load_evaluator

    with tempfile.TemporaryDirectory() as tmp:
        ev = load_evaluator(_checkpoint(tmp, 0))
        other = OP.net_policy(load_evaluator(_checkpoint(tmp, 1)))
        states = np.stack([OS.flat(E.Game(seed=s)) for s in range(3)])
        observers = deciders(states)
        streams = np.array([100, 200, 300], np.int64)
        pool = OP.InlinePool(ev, [("self", None, None), ("other", other, None)], horizon=3, threads=2, seed=5)
        v, var = pool.values(states, observers, streams, 7)
        w0, q0 = _rollouts(ev, states, 4, num_envs=12, seed=5, threads=2, observers=observers, horizon=3, opponent=None,
                           streams=streams)
        w1, q1 = _rollouts(ev, states, 3, num_envs=9, seed=5, threads=2, observers=observers, horizon=3, opponent=other,
                           streams=streams + 4)
        want = 2 * (w0 + w1) / 7 - 1
        assert np.allclose(v, want, atol=1e-6) and pool.rollouts == 21
        assert np.allclose(var, np.maximum(0, (q0 + q1) / 7 - want ** 2), atol=1e-6)
        again, _ = pool.values(states, observers, streams, 7)
        assert np.allclose(again, v, atol=1e-6)


def test_player_solves_every_setup_settlement():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _checkpoint(tmp, 0)
        opp = _checkpoint(tmp, 1)
        spec = f"opening:{ckpt}?sims=32&opp=self,{opp}&rollouts=8&halving=4&horizon=3&k=3&k2=2&threads=2"
        pl = load_player(spec)
        assert isinstance(pl, OP.OpeningPlayer) and pl.spec == spec and pl.solver is None
        pl.reset(0, 3)
        g = E.Game(seed=21)
        kinds = []
        while g.phase <= 1:
            state = OS.flat(g)
            a, _ = pl.act(g)
            assert g.legal()[a]
            if g.phase == 0:
                L = pl.last
                kinds.append(L["kind"])
                assert L["kind"] == OS.kind_of(state) and L["moves"][L["best"]][0] == a
                assert L["moves"][0][0] == L["search"]
                assert max(L["rollouts"]) == 8 and len(L["moves"]) == len(L["values"])
                if L["kind"] == "pair":
                    assert all(len(m) == 3 for m in L["moves"]) and len(L["moves"]) > 4
                else:
                    assert all(len(m) == 1 for m in L["moves"]) and len(L["moves"]) <= 4
            g.apply(a)
            g.auto_forced()
        assert kinds == ["first1", "pair", "second2", "first2"] and [o[0] for o in pl.opponents] == ["self", "net1"]
        a, ann = pl.act(g)
        assert g.legal()[a]


def test_sampled_setup_replies():
    from catan.search import load_evaluator

    with tempfile.TemporaryDirectory() as tmp:
        ev = load_evaluator(_checkpoint(tmp, 0))
        env = E.VecEnv(64, seed=2, threads=2)
        obs, mask, _ = env.reset()
        idx = np.arange(64)
        assert OP.setup_settlements(mask).all()
        fixed = OP.net_policy(ev)(env, obs, mask, idx)
        pol = OP.net_policy(ev, sample_setup=True, seed=3)
        a = pol(env, obs, mask, idx)
        assert mask[idx, a].all() and (a != fixed).any()
        pol.reseed(3)
        assert np.array_equal(pol(env, obs, mask, idx), a)
        rng = np.random.default_rng(0)
        for _ in range(40):
            obs, mask = env.step((mask * rng.random(mask.shape)).argmax(1).astype(np.int32))[:2]
        late = np.flatnonzero(~OP.setup_settlements(mask))
        assert len(late) > 10
        assert np.array_equal(pol(env, obs, mask, late), OP.net_policy(ev)(env, obs, mask, late))
        label, policy, reseed = OP.opponent_policy("self", ev, sample_setup=True)
        assert label == "self" and policy is not None and reseed is not None
        assert OP.opponent_policy("self", ev) == ("self", None, None)


def test_early_rollouts_keep_or_replace_the_search_move():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _checkpoint(tmp, 0)
        base = f"opening:{ckpt}?sims=32&opp=self&horizon=3&threads=2&early=30&early_level1=8&early_rollouts=40&early_batches=4"
        env = E.VecEnv(1, seed=5, threads=1)
        obs, mask, _ = env.reset()
        rng = np.random.default_rng(1)
        while not (mask[0].sum() >= 3 and env.turn[0] >= 2 and not OP.setup_settlements(mask)[0] and mask[0, E.A_END]):
            obs, mask = env.step((mask * rng.random(mask.shape)).argmax(1).astype(np.int32))[:2]
        g = E.Game(seed=0)
        g.set_state(env.get_state(0))
        never = load_player(base + "&early_z=1000000")
        never.reset(0, 2)
        a, _ = never.act(g)
        assert g.legal()[a] and never.last["kind"] == "early" and not never.last["switched"] and a == never.last["search"]
        assert len(never.last["moves"]) >= 2 and never.last["rollouts"][0] == 8 + 4 * 8
        for gain, noise, want in ((0.5, 0.0, True), (-0.5, 0.0, False), (0.05, 0.3, False)):
            pl = load_player(base)
            pl.reset(0, 2)
            pl._build()
            noise_rng = np.random.default_rng(0)

            def fake(states, observers, streams, rollouts, first=None, gain=gain, noise=noise, pl=pl):
                other = np.asarray(first) != first[0]
                v = np.full(len(states), 0.1) + other * (gain + noise * noise_rng.normal(size=len(states)))
                return v, np.zeros(len(states))

            pl.pool.values = fake
            b, _ = pl.act(g)
            L = pl.last
            assert L["switched"] == want and g.legal()[b]
            assert b == (L["moves"][L["best"]][0] if want else L["search"]) and (b != L["search"]) == want
        for gain, level, want_skip, want_switch in ((-0.5, 0.1, True, False), (0.5, 0.1, False, True), (0.03, 0.97, True, False)):
            pl = load_player(base + "&early_skip=-0.02&early_min=0.06")
            pl.reset(0, 2)
            pl._build()
            calls = []

            def fake2(states, observers, streams, rollouts, first=None, gain=gain, level=level, calls=calls):
                calls.append(len(states))
                other = np.asarray(first) != first[0]
                return np.full(len(states), level) + other * gain, np.zeros(len(states))

            pl.pool.values = fake2
            b, _ = pl.act(g)
            L = pl.last
            assert bool(L.get("skipped")) == want_skip and L["switched"] == want_switch and g.legal()[b]
            assert len(calls) == (1 if want_skip else 2) and (b != L["search"]) == want_switch
            if want_skip:
                assert L["diff_se"] is None and abs(L["diff"] - gain) < 1e-9 and set(L["rollouts"]) == {8}
        sure = load_player(base + "&early_qgap=-1")
        sure.reset(0, 2)
        a2, _ = sure.act(g)
        assert g.legal()[a2] and sure.last is None and sure.solver is None
        broken = load_player(base)
        broken.reset(0, 2)
        broken._build()

        def boom(*a, **k):
            raise RuntimeError("no rollouts today")

        broken.pool.values = boom
        a3, _ = broken.act(g)
        assert g.legal()[a3]
        late = load_player(f"opening:{ckpt}?sims=32&opp=self&threads=2&late=1&late_level1=4&late_rollouts=12&late_batches=2&late_z=1000000")
        late.reset(0, 2)
        a4, _ = late.act(g)
        assert g.legal()[a4] and late.last["kind"] == "late" and a4 == late.last["search"] and late._late.horizon is None
        kind = OP.move_kind(a4)
        other = "road" if kind != "road" else "end"
        skip = load_player(f"opening:{ckpt}?sims=32&opp=self&threads=2&late=1&late_kinds={other}")
        skip.reset(0, 2)
        skip.act(g)
        assert skip.last is None
        assert [OP.move_kind(a) for a in (0, 54, 108, 180, 199, 200, 220, 221, 222, 237, 242, 243, 244)] == [k[0] for k in OP.KINDS]
        other_opp = load_player(base + f"&early_opp={_checkpoint(tmp, 1)}&early_z=1000000")
        other_opp.reset(0, 2)
        a5, _ = other_opp.act(g)
        assert g.legal()[a5] and other_opp._early_p is not None and other_opp._early_p.horizon == other_opp.pool.horizon
        assert [o[0] for o in other_opp._early_p.opponents] == ["net1"]
        mid = load_player(f"opening:{ckpt}?sims=32&opp=self&horizon=3&threads=2&early=1&mid=500&mid_kinds={kind}&mid_level1=8&mid_rollouts=40&mid_batches=4&mid_z=1000000")
        mid.reset(0, 2)
        a6, _ = mid.act(g)
        assert g.legal()[a6] and mid.last["kind"] == "mid" and a6 == mid.last["search"]
        mid_skip = load_player(f"opening:{ckpt}?sims=32&opp=self&horizon=3&threads=2&early=1&mid=500&mid_kinds={other}")
        mid_skip.reset(0, 2)
        mid_skip.act(g)
        assert mid_skip.last is None
        off = load_player(f"opening:{ckpt}?sims=32&opp=self")
        off.reset(0, 2)
        off.act(g)
        assert off.last is None


def test_opp_model_reads_the_other_players_replies():
    from catan import oppmodel as OM

    with tempfile.TemporaryDirectory() as tmp:
        ckpt, model = _checkpoint(tmp, 0), _checkpoint(tmp, 1)
        pl = load_player(f"opening:{ckpt}?sims=64&opp=self&horizon=3&threads=2&rollouts=8&halving=4&k=3&k2=2&opp_model={model}")
        assert isinstance(pl.main.searcher, OM.OppSearchPlayer) and pl.main.searcher.evaluator.ours is pl.ev
        plain = load_player(f"opening:{ckpt}?sims=64&opp=self&horizon=3&threads=2")
        assert not isinstance(plain.main.searcher, OM.OppSearchPlayer) and plain.main.searcher.evaluator is plain.ev
        assert not plain.main.searcher.use_belief and not pl.main.searcher.use_belief
        both = load_player(f"opening:{ckpt}?sims=64&opp=self&horizon=3&threads=2&belief=1&opp_model={model}")
        assert both.main.searcher.use_belief and isinstance(both.main.searcher, OM.OppSearchPlayer)
        assert load_player(f"opening:{ckpt}?sims=64&opp=self&belief=1").main.searcher.use_belief
        pl.reset(0, 1)
        g = E.Game(seed=4)
        while g.phase <= 1:
            a, _ = pl.act(g)
            assert g.legal()[a]
            g.apply(a)
            g.auto_forced()
        ev = pl.main.searcher.evaluator
        before = ev.opp_rows
        for _ in range(6):
            a, _ = pl.act(g)
            assert g.legal()[a]
            g.apply(a)
            g.auto_forced()
        assert ev.opp_rows > before and ev.opp_rows < ev.rows


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
