from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from catan import audit as A
from catan import distill as D
from catan import engine as E
from catan import search as S


def played(n_games: int, seed: int, setup_only: bool = False, greedy: float = 0.6) -> list[E.Game]:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_games):
        g = E.Game(seed=seed * 101 + k, config=E.Config(dice_mode=k % 2))
        g.auto_forced()
        while not g.over and not (setup_only and g.phase > 1):
            if g.legal().sum() >= 2:
                out.append(g.clone())
            a = g.bot_action(E.BOT_GREEDY) if rng.random() < greedy else int(rng.choice(g.legal_actions()))
            g.apply(a)
            g.auto_forced()
    return out


def test_types_and_classify():
    games = played(6, 3)
    masks = np.array([g.legal() for g in games]).astype(bool)
    phases = np.array([g.phase for g in games])
    ctx = A.decision_contexts(masks, phases)
    tm = D.type_masks(masks, phases, ctx)
    assert set(tm) == set(D.TYPES)
    dev = masks[:, A.DEV_PLAYS].any(1)
    for name in ("setup_settle", "setup_road", "pre_roll", "main", "discard", "robber"):
        np.testing.assert_array_equal(tm[name], phases == E.PHASES.index(name))
        assert tm[name].any(), name
    np.testing.assert_array_equal(tm["main/dev_play"], ctx == A.STRATA.index("main/dev_play"))
    np.testing.assert_array_equal(tm["dev_playable"], np.isin(phases, [2, 3]) & dev)
    assert tm["dev_playable"].any() and (tm["dev_playable"] & (phases == 2)).any()
    np.testing.assert_array_equal(tm["main/dev_play"] | tm["pre_roll/dev_play"], tm["dev_playable"])
    types = ("dev_playable", "pre_roll", "setup_road")
    k = D.classify(types, masks, phases, ctx)
    np.testing.assert_array_equal(k == 0, tm["dev_playable"])
    np.testing.assert_array_equal(k == 1, tm["pre_roll"] & ~tm["dev_playable"])
    np.testing.assert_array_equal(k == 2, tm["setup_road"])
    assert (k[tm["main"] & ~dev] == -1).all()
    assert D.parse_types("setup,dev_playable,setup_road") == ("setup_settle", "setup_road", "dev_playable")
    assert D.types_tag(("setup_settle", "setup_road")) == "setup"
    assert D.types_tag(("dev_playable", "setup_road", "setup_settle")) == "dev_playable+setup"
    assert D.types_tag(("main/dev_play",)) == "main-dev_play"
    try:
        D.parse_types("setup,nonsense")
        raise AssertionError("unknown type accepted")
    except ValueError:
        pass


def test_row_reservoir_is_uniform():
    rng = np.random.default_rng(0)
    counts = np.zeros(400)
    runs = 400
    for r in range(runs):
        res = D.RowReservoir(40, rng)
        start = 0
        for k in rng.integers(1, 60, 50):
            k = int(min(k, 400 - start))
            if k <= 0:
                break
            win, slots = res.offer(k)
            assert len(set(slots.tolist())) == len(slots) and (slots < 40).all()
            res.put(slots, item=start + win)
            start += k
        assert res.seen == start == 400 and res.size == 40
        items = res.rows()["item"]
        assert len(set(items.tolist())) == 40
        counts[items] += 1
    freq = counts / runs
    for part in (freq[:100], freq[100:200], freq[-100:]):
        assert abs(part.mean() - 0.1) < 0.01, part.mean()


def test_completed_q():
    A_ = E.NUM_ACTIONS
    mask = np.zeros((3, A_), bool)
    mask[:, [3, 7, 11, 20]] = True
    logits = np.zeros((3, A_))
    logits[:, [3, 7, 11, 20]] = [1.0, 0.0, -1.0, 2.0]
    q = np.full((3, A_), np.nan)
    visits = np.zeros((3, A_), np.int32)
    q[0, [3, 7]], visits[0, [3, 7]] = [0.5, -0.2], [30, 10]
    q[1, [3, 7, 11, 20]], visits[1, [3, 7, 11, 20]] = [0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4]
    root_value = np.array([0.1, -0.3, 0.25])
    qc = D.completed_q(q, visits, logits, mask, root_value)
    assert np.isnan(qc[~mask]).all()
    p = np.exp([1.0, 0.0, -1.0, 2.0])
    p /= p.sum()
    vmix = (0.1 + 40 * (p[0] * 0.5 + p[1] * -0.2) / (p[0] + p[1])) / 41
    np.testing.assert_allclose(qc[0, [3, 7, 11, 20]], [0.5, -0.2, vmix, vmix])
    np.testing.assert_allclose(qc[1, [3, 7, 11, 20]], [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(qc[2, [3, 7, 11, 20]], 0.25)
    qv = D.completed_q(q, visits, logits, mask, root_value, fill="value")
    np.testing.assert_allclose(qv[0, [11, 20]], 0.1)
    np.testing.assert_allclose(qv[0, [3, 7]], [0.5, -0.2])
    visits[0, 0], q[0, 0] = 5, 0.9
    np.testing.assert_allclose(D.completed_q(q, visits, logits, mask, root_value)[0, [3, 7, 11, 20]],
                               qc[0, [3, 7, 11, 20]])


def random_rows(n: int, seed: int):
    rng = np.random.default_rng(seed)
    mask = rng.random((n, E.NUM_ACTIONS)) < 0.05
    mask[np.arange(n), rng.integers(0, E.NUM_ACTIONS, n)] = True
    mask[0] = False
    mask[0, 5] = True
    logits = rng.normal(0, 2, (n, E.NUM_ACTIONS))
    logits[~mask] = rng.normal(0, 50, (~mask).sum())
    qc = np.where(mask, rng.uniform(-1, 1, (n, E.NUM_ACTIONS)), np.nan)
    return mask, logits, qc


def test_soft_targets_masking_and_limits():
    mask, logits, qc = random_rows(64, 1)
    p0 = A.masked_softmax(logits, mask)
    for tau in (0.0, 1e-4, 0.04, 0.3, 10.0, math.inf):
        t = D.soft_targets(logits, qc, mask, tau)
        assert np.isfinite(t).all() and (t[~mask] == 0).all(), tau
        np.testing.assert_allclose(t.sum(1), 1.0, atol=1e-12)
        np.testing.assert_allclose(t[0, 5], 1.0)
    np.testing.assert_allclose(D.soft_targets(logits, qc, mask, math.inf), p0, atol=1e-12)
    np.testing.assert_allclose(D.soft_targets(logits, qc, mask, 1e6), p0, atol=1e-5)
    best = np.where(mask, qc, -np.inf).argmax(1)
    hard = D.soft_targets(logits, qc, mask, 0.0)
    np.testing.assert_array_equal(hard.argmax(1), best)
    np.testing.assert_allclose(hard.max(1), 1.0)
    np.testing.assert_allclose(D.soft_targets(logits, qc, mask, 1e-6), hard, atol=1e-6)
    tau = 0.04
    t = D.soft_targets(logits, qc, mask, tau)
    for i in range(1, 8):
        a, b = np.flatnonzero(mask[i])[:2] if mask[i].sum() >= 2 else (None, None)
        if a is None:
            continue
        np.testing.assert_allclose(np.log(t[i, a] / t[i, b]), np.log(p0[i, a] / p0[i, b]) + (qc[i, a] - qc[i, b]) / tau,
                                   rtol=1e-9, atol=1e-9)
    flat = np.where(mask, 0.3, np.nan)
    np.testing.assert_allclose(D.soft_targets(logits, flat, mask, tau), p0, atol=1e-12)
    tied = np.where(mask, 0.0, np.nan)
    t0 = D.soft_targets(logits, tied, mask, 0.0)
    np.testing.assert_allclose(t0, mask / mask.sum(1, keepdims=True))
    try:
        D.soft_targets(logits, np.where(mask, np.nan, 0.0), mask, tau)
        raise AssertionError("NaN Q on legal actions accepted")
    except ValueError:
        pass


def test_targets_kinds_and_gate():
    mask, logits, qc = random_rows(32, 2)
    n = len(mask)
    rng = np.random.default_rng(3)
    action = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
    raw = np.where(mask, logits, -np.inf).argmax(1)
    policy = np.where(mask, rng.random(mask.shape), 0.0)
    policy[~mask] = 0.5
    imp = D.make_targets("improved", logits, qc, mask, 0.04, policy=policy)
    np.testing.assert_allclose(imp.sum(1), 1.0)
    assert (imp[~mask] == 0).all()
    oh = D.make_targets("onehot", logits, qc, mask, 0.04, action=action)
    np.testing.assert_array_equal(oh.argmax(1), action)
    gap = D.search_gap(qc, action, raw)
    agree = action == raw
    assert (gap[agree] == 0).all()
    np.testing.assert_allclose(gap[~agree], qc[np.arange(n), action][~agree] - qc[np.arange(n), raw][~agree])
    assert D.confident(qc, action, raw, None).all()
    keep = D.confident(qc, action, raw, 0.2)
    np.testing.assert_array_equal(keep, agree | (gap >= 0.2))
    strict = D.confident(qc, action, raw, 0.2, drop_agree=True)
    np.testing.assert_array_equal(strict, ~agree & (gap >= 0.2))
    p, q = np.array([[0.5, 0.5, 0.0]]), np.array([[0.25, 0.25, 0.5]])
    np.testing.assert_allclose(D.kl_rows(p, q), [math.log(2)])
    np.testing.assert_allclose(D.kl_rows(p, p), [0.0])


class LinearEvaluator:

    obs_version = 2

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.3, (E.OBS_V2.obs_dim, E.NUM_ACTIONS)).astype(np.float32)
        self.u = rng.normal(0, 0.05, E.OBS_V2.obs_dim).astype(np.float32)

    def __call__(self, obs, mask, n):
        x = np.asarray(obs[:n], np.float32)
        return x @ self.w, np.tanh(x @ self.u)


def test_label_shards_roundtrip():
    ev = LinearEvaluator(1)
    types = ("setup_settle", "setup_road")
    rows, info = D.sample_positions(ev, types, 30, games=12, seed=5, num_envs=6, threads=1)
    assert len(rows["state"]) == 30 and sorted(set(rows["type"].tolist())) == [0, 1]
    assert info["types"]["setup_settle"]["kept"] == info["types"]["setup_road"]["kept"] == 15
    assert info["types"]["setup_settle"]["population"] <= 12 * 4
    cfg = D.search_config(48, 7, 2, dets=2, threads=1, pending=8)
    arrays, games, timing = D.label_rows(ev, rows, cfg, batch=8)
    tmp = Path(tempfile.mkdtemp())
    try:
        D.write_shard(tmp, 0, arrays, {"n": 30, "ckpt": {"sha256": "x"}})
        D.write_shard(tmp, 1, {k: v[:5] for k, v in arrays.items()}, {"n": 5})
        lab, metas = D.load_labels([tmp])
    finally:
        shutil.rmtree(tmp)
    assert len(metas) == 2 and len(lab["action"]) == 35
    assert (lab["gkey"][:30] < 1_000_000).all() and (lab["gkey"][30:] >= 1_000_000).all()
    for i, g in enumerate(games):
        assert np.array_equal(g.legal().astype(bool), lab["mask"][i])
        np.testing.assert_array_equal(A.game_from_state(lab["state"][i]).legal(), g.legal())
        np.testing.assert_allclose(lab["obs"][i], g.obs().astype(np.float16))
        assert lab["mask"][i, lab["action"][i]] and lab["mask"][i, lab["raw_action"][i]]
        assert D.TYPES[lab["type"][i]] == E.PHASES[g.phase]
    n = len(games)
    lg, v = ev(np.stack([g.obs() for g in games]), None, n)
    np.testing.assert_allclose(lab["logits"][:n], lg, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(lab["raw_action"][:n], np.where(lab["mask"][:n], lg, -np.inf).argmax(1))
    assert (lab["visits"][:n].sum(1) == 48).all() and (lab["sims"][:n] == 48).all()
    m = lab["mask"][:n]
    q = lab["q"][:n].astype(np.float64)
    assert np.isnan(q[~m]).all() and np.isfinite(q[m]).all()
    raw_q = np.where(lab["visits"][:n] > 0, q, np.nan)
    np.testing.assert_allclose(D.completed_q(raw_q, lab["visits"][:n], lab["logits"][:n], m, lab["root_value"][:n])[m],
                               q[m], rtol=1e-5, atol=1e-5)
    unvisited = m & (lab["visits"][:n] == 0)
    assert unvisited.any()
    np.testing.assert_allclose(lab["root_value"][:n], v, rtol=1e-4, atol=1e-4)
    rows_ = D.label_summary(lab, 0.04)
    assert [r["type"] for r in rows_] == list(types) and sum(r["n"] for r in rows_) == 35
    ex = D.shard_examples(games, {k: v[:n] for k, v in lab.items()}, 3)
    assert len(ex) <= 3 and all(e["gap"] > 0 for e in ex)
    for e in ex:
        g = A.game_from_state(e["state"])
        assert np.array_equal(g.legal(), games[e["index"]].legal())


def tiny_net(seed: int = 0, trunk: float = 0.25, head: float = 2.0, value: float = 0.3):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from catan.model import HexConfig, HexNet

    net = HexNet(HexConfig(d=16, dg=32, hid=16, blocks=2, head=32, aux_heads=False, priv_critic=False))
    rng = np.random.default_rng(seed)
    params = []
    for k, v in tree_flatten(net.parameters()):
        x = rng.normal(size=v.shape).astype(np.float32)
        layer = k.split(".")[-2]
        if "ln" in layer:
            x = 0.1 * x + (1.0 if k.endswith("weight") else 0.0)
        elif layer in ("o_node", "o_edge", "o_tile", "o_glob"):
            x = head * x / np.sqrt(v.shape[-1])
        elif layer == "o_value":
            x = value * x / np.sqrt(v.shape[-1])
        else:
            x = trunk * x
        params.append((k, mx.array(x.astype(np.float32))))
    net.update(tree_unflatten(params))
    mx.eval(net.parameters())
    return net


def copy_of(net):
    import mlx.core as mx

    from catan.model import HexNet

    other = HexNet(net.cfg)
    other.update(net.parameters())
    mx.eval(other.parameters())
    return other


def synthetic_sets(net, seed: int = 0):
    setup = played(60, seed + 11, setup_only=True, greedy=0.0)
    later = [g for g in played(8, seed + 12) if g.phase > 1]
    ev = D.raw_evaluator(net)
    rng = np.random.default_rng(seed)

    def arrays(games, e=ev):
        obs = np.stack([g.obs(version=2) for g in games]).astype(np.float16)
        mask = np.stack([g.legal() for g in games]).astype(bool)
        lg, v = A.net_forward(e, obs)
        return obs, mask, lg, v

    obs, mask, lg, v = arrays(setup)
    teacher_logits = arrays(setup, D.raw_evaluator(tiny_net(seed + 99)))[2]
    qc = np.where(mask, 0.25 * np.tanh(teacher_logits), np.nan)
    target = D.soft_targets(lg, qc, mask, 0.04)
    action = np.where(mask, qc, -np.inf).argmax(1)
    train = {"obs": obs, "mask": mask, "target": target.astype(np.float32), "value0": v.astype(np.float32),
             "action": action, "raw_action": np.where(mask, lg, -np.inf).argmax(1), "q": qc,
             "visits": mask.astype(np.int32)}
    rng.shuffle(later)
    cut = len(later) // 2
    o2, m2, l2, v2 = arrays(later[:cut])
    o3, m3, l3, v3 = arrays(later[cut:])
    anchor = {"obs": o2, "mask": m2, "logits0": l2.astype(np.float32), "value0": v2.astype(np.float32)}
    held = {"obs": o3, "mask": m3, "logits0": l3.astype(np.float32), "value0": v3.astype(np.float32)}
    return train, anchor, held


def test_anchor_keeps_non_target_logits():
    from mlx.utils import tree_flatten

    base = tiny_net(4)
    train, anchor, held = synthetic_sets(base)
    p0 = A.masked_softmax(held["logits0"], held["mask"])
    ent = -(np.where(p0 > 0, p0 * np.log(np.where(p0 > 0, p0, 1)), 0)).sum(1).mean()
    assert ent < 0.8 * np.log(held["mask"].sum(1)).mean(), "the random net's policy should not be near uniform"
    assert len(train["target"]) >= 300 and len(anchor["obs"]) >= 300 and len(held["obs"]) >= 300
    results = {}
    for name, coef in (("anchored", 1.0), ("free", 0.0)):
        net = copy_of(base)
        v_before = {k: np.array(v) for k, v in tree_flatten(net.heads.o_value.parameters())}
        cfg = D.FinetuneConfig(lr=1e-3, warmup=0, epochs=40, batch=64, anchor_batch=128, anchor_coef=coef,
                               value_coef=coef, val_frac=0.0, select="last", seed=1)
        res = D.finetune(net, train, anchor if coef else None, cfg)
        ev = D.raw_evaluator(net)
        results[name] = (D.fit_metrics(ev, train), D.drift_metrics(ev, held), res)
        for k, v in tree_flatten(net.heads.o_value.parameters()):
            np.testing.assert_array_equal(np.array(v), v_before[k], err_msg=k)
        assert tree_flatten(net.heads.o_value.trainable_parameters()), "value head left frozen after fine-tuning"
    fit0 = D.fit_metrics(D.raw_evaluator(base), train)
    (fa, da, ra), (ff, df, _) = results["anchored"], results["free"]
    assert ra["steps"] == 40 * ra["steps_per_epoch"]
    assert fa["kl_target"] < 0.4 * fit0["kl_target"] and ff["kl_target"] < 0.4 * fit0["kl_target"], (fit0, fa, ff)
    assert fa["agree_search"] > fit0["agree_search"] + 0.1, (fit0, fa)
    assert da["kl"] < 0.1 * df["kl"] and da["kl"] < 0.03, (da, df)
    assert da["logit_rms"] < 0.3 * df["logit_rms"], (da, df)
    assert da["changed"] < 0.5 * df["changed"], (da, df)
    assert da["value_abs"] < 0.4 * df["value_abs"], (da, df)


def test_finetune_selects_best_and_saves(tmp=None):
    from mlx.utils import tree_flatten

    base = tiny_net(5)
    train, anchor, held = synthetic_sets(base, seed=3)
    n = len(train["target"])
    val_sel = np.arange(n) % 5 == 0
    split = lambda d, s: {k: v[s] for k, v in d.items()}
    net = copy_of(base)
    cfg = D.FinetuneConfig(lr=3e-3, warmup=0, epochs=6, batch=64, anchor_batch=64, select="best", seed=2)
    res = D.finetune(net, split(train, ~val_sel), anchor, cfg, val=split(train, val_sel), anchor_val=held)
    hist = res["history"]
    assert len(hist) == 7 and hist[0]["epoch"] == 0 and "loss" not in hist[0]
    objs = [r["objective"] for r in hist]
    assert res["best_epoch"] == int(np.argmin(objs))
    ev = D.raw_evaluator(net)
    kept = D.fit_metrics(ev, split(train, val_sel))
    np.testing.assert_allclose(kept["kl_target"], hist[res["best_epoch"]]["val"]["kl_target"], rtol=1e-4, atol=1e-6)
    moved = {}
    for w in (0, 10):
        m = copy_of(base)
        before = dict(tree_flatten(m.parameters()))
        D.finetune(m, split(train, np.arange(n) < 64), None,
                   D.FinetuneConfig(lr=1e-3, warmup=w, epochs=1, batch=64, value_coef=0.0, val_frac=0.0, select="last"))
        moved[w] = max(float(np.abs(np.array(v) - np.array(before[k])).max()) for k, v in tree_flatten(m.parameters()))
    assert 0.9e-3 < moved[0] < 1.2e-3 and 0.05 < moved[10] / moved[0] < 0.15, moved
    d = Path(tmp or tempfile.mkdtemp())
    try:
        from catan.model import save

        save(base, str(d / "ckpt_000005.safetensors"), {"iter": 5})
        out = D.default_output(d / "ckpt_000005.safetensors", "setup")
        assert out.name == "ckpt_000005_ft-setup.safetensors"
        D.save_checkpoint(net, out, {"iter": 5}, {"distill": {"types": ["setup_settle"]}})
        info = json.loads(Path(str(out) + ".json").read_text())
        assert info["iter"] == 5 and info["distill"]["types"] == ["setup_settle"]
        assert info["params"] == json.loads((d / "ckpt_000005.safetensors.json").read_text())["params"]
        assert S.latest_checkpoint(str(d)).endswith("ckpt_000005.safetensors")
        loaded = S.load_evaluator(str(out))
        lg1, _ = A.net_forward(loaded, held["obs"][:50])
        lg2, _ = A.net_forward(ev, held["obs"][:50])
        np.testing.assert_allclose(lg1, lg2, rtol=1e-5, atol=1e-5)
        ident = D.checkpoint_info(out)
        assert ident["kind"] == "hex" and ident["obs_version"] == 2 and len(ident["sha256"]) == 16
    finally:
        if tmp is None:
            shutil.rmtree(d)


def test_cli_end_to_end():
    import distill as cli

    from catan.model import save

    d = Path(tempfile.mkdtemp())
    try:
        run = d / "tiny"
        run.mkdir()
        ckpt = run / "ckpt_000010.safetensors"
        save(tiny_net(6), str(ckpt), {"iter": 10})
        labels = d / "labels"
        lab_args = dict(ckpt=str(ckpt), types="setup", positions=30, sims=32, out=str(labels), shard_size=20,
                        games_per_position=0.5, alloc="equal", batch=16, threads=1, gumbel_m=8, c_puct=1.5, dets=2,
                        pending=8, dice_mode=1, num_envs=16, env_threads=2, seed=0, examples=2, tau=0.04, force=False)
        cli.cmd_label(Namespace(**lab_args))
        assert [p.name for p in D.shard_files(labels)] == ["shard_00000.npz", "shard_00001.npz"]
        cli.cmd_label(Namespace(**{**lab_args, "positions": 30}))
        assert len(D.shard_files(labels)) == 2
        cli.cmd_label(Namespace(**{**lab_args, "positions": 36}))
        files = D.shard_files(labels)
        assert len(files) == 3
        side = json.loads(files[-1].with_suffix(".json").read_text())
        assert side["n"] == 6 and side["ckpt"]["path"].endswith("ckpt_000010.safetensors")
        first = json.loads(files[0].with_suffix(".json").read_text())
        assert first["seed"] != side["seed"] and first["search"]["sims"] == 32
        lab, _ = D.load_labels([labels])
        assert len(lab["action"]) == 36
        ft_args = dict(labels=[str(labels)], ckpt="", out="", tag="", overwrite=False, force=False, tau=0.04, fill="mix",
                       target="soft", min_gap=None, drop_agree=False, anchor_coef=1.0, value_coef=1.0, freeze_value=True,
                       lr=1e-3, warmup=4, epochs=2, batch=16, anchor_batch=32, max_grad_norm=1.0, val_frac=0.2,
                       select="best", select_on="objective", seed=0, anchor_positions=256, anchor_games=4,
                       anchor_seed=0, anchor_include_targets=False, num_envs=4, env_threads=2)
        cli.cmd_finetune(Namespace(**ft_args))
        out = run / "ckpt_000010_ft-setup.safetensors"
        info = json.loads(Path(str(out) + ".json").read_text())
        dist = info["distill"]
        assert dist["base"]["path"].endswith("ckpt_000010.safetensors") and dist["types"] == ["setup_settle", "setup_road"]
        assert dist["n_train"] + dist["n_val"] == 36 and len(dist["history"]) == 3
        assert dist["anchor"]["exclude"] == ["setup_settle", "setup_road"]
        assert list(labels.glob("anchor_*.npz"))
        with np.load(next(labels.glob("anchor_*.npz"))) as z:
            ph = z["phase"]
        assert len(ph) and (ph > 1).all()
        try:
            cli.cmd_finetune(Namespace(**ft_args))
            raise AssertionError("overwrote an existing fine-tuned checkpoint")
        except SystemExit:
            pass
        cli.cmd_finetune(Namespace(**{**ft_args, "overwrite": True, "min_gap": 0.0, "drop_agree": True, "epochs": 1}))
        report = d / "eval.json"
        ev_args = dict(ckpt=str(out), base="", games=6, num_envs=6, env_threads=2, search_sims=16, search_games=2,
                       search_envs=2, search_threads=1, audit_positions=10, audit_sims=32, games_per_position=0.5,
                       judge="base", types="", batch=8, dice_mode=1, seed=0, out=str(report))
        cli.cmd_eval(Namespace(**ev_args))
        rep = json.loads(report.read_text())
        assert rep["raw"]["games"] == 6 and rep["search"]["games"] == 2 and rep["search"]["sims"] == 16
        sl = rep["slice"]
        assert sl["n"] == 10 and sum(r["n"] for r in sl["summary"] if r["type"] != "all") == 10
        for r in sl["records"]:
            assert r["agree_base"] == (r["judge"] == r["base"]) and r["changed"] == (r["base"] != r["ft"])
            if not r["changed"]:
                assert r["delta"] == 0.0
            if r["agree_base"]:
                assert r["vgap_base"] == 0.0
        assert report.with_suffix(".md").exists()
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    import time

    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
        t = time.time()
        fn()
        print(f"{name}: ok ({time.time() - t:.1f}s)", flush=True)
    print("all distill tests passed")


def test_selfplay_against_an_opponent_visits_only_the_nets_seat():
    ev = LinearEvaluator(3)
    seen: dict[int, set] = {}
    calls = []

    def visit(env, idx, obs, mask, phases, ctx, gid):
        for g, p in zip(gid, env.player[idx]):
            seen.setdefault(int(g), set()).add(int(p))

    def opponent(env, obs, mask, idx):
        calls.append(len(idx))
        return mask[idx].argmax(1).astype(np.int32)

    info = D.selfplay(ev, 8, visit, seed=4, num_envs=4, threads=1, opponent=opponent, opponent_frac=1.0)
    assert info["opponent_games"] >= 8 and sum(calls) > 0
    assert seen and all(len(seats) == 1 for seats in seen.values())
    seen.clear()
    info = D.selfplay(ev, 8, visit, seed=4, num_envs=4, threads=1)
    assert info["opponent_games"] == 0 and all(seats == {0, 1} for seats in seen.values())
