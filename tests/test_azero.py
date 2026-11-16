from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import azero as Z
from catan import engine as E


def reference_td(b, z, dec, lam):
    n = len(b)
    out = np.zeros(n)
    for i in range(n):
        for k in range(i, n):
            sign = 1.0 if dec[k] == dec[i] else -1.0
            out[i] += (1 - lam) * lam ** (k - i) * sign * b[k]
        out[i] += lam ** (n - i) * (2.0 * z[i] - 1.0)
    return out


def test_td_targets():
    rng = np.random.default_rng(0)
    games, rows = [], []
    for gi in range(5):
        n = int(rng.integers(3, 12))
        dec = rng.integers(0, 2, n)
        winner = int(rng.integers(0, 2)) if gi else -1
        rows.append({"b": rng.uniform(-1, 1, n), "dec": dec, "z": (dec == winner).astype(int), "ply": np.sort(
            rng.choice(100, n, replace=False)), "game": np.full(n, 10 + gi)})
        games.append(gi)
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    perm = rng.permutation(len(cat["b"]))
    shuf = {k: v[perm] for k, v in cat.items()}
    for lam in (0.0, 0.5, 0.97, 1.0):
        got = Z.td_targets(shuf["b"], shuf["z"], shuf["dec"], shuf["game"], shuf["ply"], lam)
        want = np.concatenate([reference_td(r["b"], r["z"], r["dec"], lam) for r in rows])[perm]
        np.testing.assert_allclose(got, want, atol=1e-12)
    np.testing.assert_allclose(Z.td_targets(shuf["b"], shuf["z"], shuf["dec"], shuf["game"], shuf["ply"], 1.0),
                               2.0 * shuf["z"] - 1.0)
    np.testing.assert_allclose(Z.td_targets(shuf["b"], shuf["z"], shuf["dec"], shuf["game"], shuf["ply"], 0.0),
                               shuf["b"])


def test_generate_load_train():
    import mlx.core as mx

    from catan import model as M
    from catan.search import load_evaluator

    d = Path(tempfile.mkdtemp())
    try:
        net = M.make("hex", d=8, dg=16, hid=8, blocks=2, head=16)
        mx.eval(net.parameters())
        ckpt = d / "tiny.safetensors"
        M.save(net, str(ckpt), {"iter": 0})
        ev = load_evaluator(str(ckpt))
        cfg = Z.GenConfig(sims=8, num_envs=4, shard_games=3, opponent="greedy", opponent_frac=0.5, env_threads=2,
                          search_threads=1)
        res = Z.generate(ev, 5, d / "games", cfg, seed=1)
        assert res["games"] == 5 and Z.games_written(d / "games") == 5
        assert Z.generate(ev, 5, d / "games", cfg, seed=1)["games"] == 0
        Z.generate(ev, 7, d / "games", cfg, seed=1)
        assert Z.games_written(d / "games") == 7
        rows = Z.load_rows([d / "games"], [1.0, 0.9])
        with np.load(Z.shard_files(d / "games")[0]) as zf:
            g_opp = dict(zip(zf["g_game"].tolist(), zf["g_opp_seat"].tolist()))
            g_win = dict(zip(zf["g_game"].tolist(), zf["g_winner"].tolist()))
        assert len(np.unique(rows["gkey"])) == 7
        assert rows["mask"][np.arange(len(rows["action"])), rows["action"]].all()
        assert (rows["mask"].sum(1) >= 2).all()
        for g, seat in g_opp.items():
            sel = rows["game"] == g
            if seat >= 0:
                assert (rows["decider"][sel] != seat).all() and rows["opp"][sel].all()
            np.testing.assert_array_equal(rows["z"][sel], rows["decider"][sel] == g_win[g])
        np.testing.assert_allclose(rows["G1"], 2.0 * rows["z"] - 1.0)
        assert np.isfinite(rows["q"]).all() and (rows["q"][~rows["mask"]] == 0).all()
        np.testing.assert_allclose(rows["b"], rows["q"][np.arange(len(rows["b"])), rows["action"]].astype(np.float32),
                                   atol=1e-6)
        held = Z.heldout_mask(rows["gkey"], 3)
        tr = {k: v[~held] for k, v in rows.items()}
        va = {k: v[held] if held.any() else v[:50] for k, v in rows.items()}
        model, _ = __import__("catan.distill", fromlist=["load_model"]).load_model(ckpt)
        out = Z.train(model, tr, va, Z.TrainConfig(lam=0.9, epochs=2, batch=32, eval_every=10, lr=1e-3, warmup=0))
        hist = out["history"]
        assert hist[0]["step"] == 0 and hist[-1]["step"] == out["steps"]
        objs = {r["step"]: r["val"]["objective"] for r in hist}
        assert out["best_step"] == min(objs, key=objs.get)
        assert hist[-1]["train"]["pol_kl"] < hist[1]["train"]["pol_kl"] + 1.0
        side = json.loads(Z.shard_files(d / "games")[0].with_suffix(".json").read_text())
        assert side["format"] == Z.FORMAT and side["games"] == 3
        summ = Z.game_summary([d / "games"])[str(d / "games")]
        assert summ["games"] == 7 and summ["selfplay"] + summ["opponent_games"] == 7
        assert E.NUM_ACTIONS == rows["mask"].shape[1]
        lcfg = Z.GenConfig(sims=8, num_envs=4, shard_games=4, opponent="greedy", opponent_frac=0.5, env_threads=2,
                           search_threads=1, luck=True, states=True)
        Z.generate(ev, 4, d / "luck", lcfg, seed=2)
        with np.load(Z.shard_files(d / "luck")[0]) as zf:
            lk, st = zf["luck"], zf["state"]
        lr = Z.load_rows([d / "luck"], [1.0, 0.9], luck=True)
        assert len(lk) == len(lr["z"]) == len(st) and np.isfinite(lk).all() and np.abs(lk).sum() > 0
        assert (lr["mask"].sum(1) >= 2).all()
        for g in np.unique(lr["game"]):
            sel = np.flatnonzero(lr["game"] == g)
            sel = sel[np.argsort(lr["ply"][sel])]
            seat0 = np.where(lr["decider"][sel] == 0, 1.0, -1.0)
            to_come = np.cumsum(lk[sel][::-1])[::-1] * seat0
            np.testing.assert_allclose(lr["G1"][sel], 2.0 * lr["z"][sel] - 1.0 - to_come, atol=1e-5)
        from catan import audit as A

        g0 = A.game_from_state(st[0])
        np.testing.assert_array_equal(g0.legal().astype(bool), lr["mask"][0])
    finally:
        shutil.rmtree(d)


if __name__ == "__main__":
    test_td_targets()
    test_generate_load_train()
    print("ok")
