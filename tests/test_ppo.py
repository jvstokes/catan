from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import model as M
from catan.ppo import LossConfig, game_end_targets, make_policy_fn, make_train_step, ppo_loss


def np_ce(logits, t):
    m = logits.max(-1, keepdims=True)
    lse = np.log(np.exp(logits - m).sum(-1)) + m[..., 0]
    return lse - np.take_along_axis(logits, t[..., None], -1)[..., 0]


def np_bce(x, t):
    p = 1 / (1 + np.exp(-x))
    return -(t * np.log(p) + (1 - t) * np.log(1 - p))


def test_loss_matches_numpy():
    rng = np.random.default_rng(0)
    B, A = 32, E.NUM_ACTIONS
    logits = rng.normal(size=(B, A)).astype(np.float32) * 2
    mask = rng.random((B, A)) < 0.1
    mask[np.arange(B), rng.integers(0, A, B)] = True
    act = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
    v, crit = rng.normal(size=B).astype(np.float32), rng.normal(size=B).astype(np.float32)
    aux = {"vp_margin": rng.normal(size=(B, 31)), "turns_left": rng.normal(size=(B, 12)),
           "own_node": rng.normal(size=(B, 54, 5)), "own_edge": rng.normal(size=(B, 72, 3)),
           "opp_dev": rng.normal(size=(B, 5, 4)), "critic": crit}
    aux = {k: np.asarray(x, np.float32) for k, x in aux.items()}
    old_logp = (np.log(np.full(B, 0.2)) + rng.normal(size=B) * 0.3).astype(np.float32)
    adv = rng.normal(size=B).astype(np.float32)
    ret = np.clip(rng.normal(size=B), -1.2, 1.2).astype(np.float32)
    t_vp, t_turns = rng.integers(0, 31, B), rng.integers(0, 12, B)
    t_node, t_edge, t_dev = rng.integers(0, 5, (B, 54)), rng.integers(0, 3, (B, 72)), rng.integers(0, 4, (B, 5))
    w_final = (rng.random(B) < 0.6).astype(np.float32)
    cfg = LossConfig()

    class Fake:
        cfg = SimpleNamespace(priv_critic=True, aux_heads=True)

        def __call__(self, obs, priv=None, aux=True):
            return mx.array(logits), mx.array(v), {k: mx.array(x) for k, x in globals_aux.items()}

    globals_aux = aux
    args = [mx.array(x) for x in (mask, act, old_logp, adv, ret, t_vp, t_turns, t_node, t_edge, t_dev, w_final)]
    t_logits = rng.normal(size=logits.shape).astype(np.float32) * 2
    loss, metrics = ppo_loss(Fake(), mx.zeros((B, 1)), mx.zeros((B, 1)), *args, mx.array(0.01),
                                mx.array(t_logits), mx.array(0.5), cfg)
    lg = np.where(mask, logits, -1e9)
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) + lg.max(1, keepdims=True)
    logp_all = lg - lse
    ratio = np.exp(logp_all[np.arange(B), act] - old_logp)
    pg = -np.minimum(ratio * adv, np.clip(ratio, 0.8, 1.2) * adv).mean()
    ent = -np.where(mask, np.exp(logp_all) * logp_all, 0).sum(1).mean()
    tgt = np.clip((ret + 1) / 2, 0, 1)
    vl, cl = np_bce(v, tgt).mean(), np_bce(crit, tgt).mean()
    nf = max(w_final.sum(), 1)
    fin = lambda x: (x * w_final).sum() / nf
    al = (cfg.w_vp * fin(np_ce(aux["vp_margin"], t_vp)) + cfg.w_turns * fin(np_ce(aux["turns_left"], t_turns))
          + cfg.w_own_node * fin(np_ce(aux["own_node"], t_node).mean(-1))
          + cfg.w_own_edge * fin(np_ce(aux["own_edge"], t_edge).mean(-1))
          + cfg.w_opp_dev * np_ce(aux["opp_dev"], t_dev).mean())
    t_lg = np.where(mask, t_logits, -1e9)
    t_logp = t_lg - (np.log(np.exp(t_lg - t_lg.max(1, keepdims=True)).sum(1, keepdims=True)) + t_lg.max(1, keepdims=True))
    kick = np.where(mask, np.exp(t_logp) * (t_logp - logp_all), 0).sum(1).mean()
    ref = pg + cfg.vf_coef * vl + cfg.critic_coef * cl - 0.01 * ent + cfg.aux_coef * al + 0.5 * kick
    np.testing.assert_allclose(float(loss), ref, rtol=1e-4)
    np.testing.assert_allclose(float(metrics[7]), kick, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose([float(metrics[i]) for i in range(5)], [pg, vl, cl, al, ent], rtol=1e-4, atol=1e-6)


def test_game_end_targets():
    rng = np.random.default_rng(1)
    T, N = 40, 6
    done = rng.random((T, N)) < 0.08
    player = rng.integers(0, 2, (T, N))
    turn = np.cumsum(rng.integers(0, 2, (T, N)), 0)
    ft, fi = np.nonzero(done)
    rows = rng.integers(0, 3, (len(ft), E.FINAL_DIM)).astype(np.int32)
    rows[:, 0] = rng.integers(-1, 2, len(ft))
    rows[:, 1:3] = rng.integers(2, 16, (len(ft), 2))
    rows[:, 3] = 200
    rows[:, E.INFO_DIM : E.INFO_DIM + E.NUM_NODES] = rng.integers(0, 5, (len(ft), E.NUM_NODES))
    out = game_end_targets(done, player, turn, ft, fi, rows)
    for i in range(N):
        ends = [t for t in range(T) if done[t, i]]
        start = 0
        for k, t_end in enumerate(ends + [None]):
            stop = T if t_end is None else t_end + 1
            for t in range(start, stop):
                if t_end is None:
                    assert out["w_final"][t, i] == 0
                    continue
                row = rows[[j for j in range(len(ft)) if ft[j] == t_end and fi[j] == i][0]]
                p = player[t, i]
                assert out["w_final"][t, i] == 1
                assert out["t_vp"][t, i] == np.clip(row[1 + p] - row[2 - p], -15, 15) + 15
                assert out["t_turns"][t, i] == M.turns_left_class(np.array([200 - turn[t, i]]))[0]
                tg = E.final_targets(row[None], np.array([p]))
                np.testing.assert_array_equal(out["t_node"][t, i], tg["node"][0])
                np.testing.assert_array_equal(out["t_edge"][t, i], tg["edge"][0])
            start = stop


def rollout(n_envs=64, steps=48, seed=0):
    env = E.VecEnv(n_envs, seed=seed, threads=4, priv=True)
    obs, mask, player = env.reset()
    rng = np.random.default_rng(seed)
    buf = {k: [] for k in ("obs", "priv", "mask", "act", "player", "turn", "done")}
    finals = []
    for t in range(steps):
        a = (rng.random(mask.shape) * mask).argmax(1).astype(np.int32)
        buf["obs"].append(obs.copy())
        buf["priv"].append(env.priv.copy())
        buf["mask"].append(mask.astype(bool))
        buf["act"].append(a)
        buf["player"].append(player.copy())
        buf["turn"].append(env.turn.copy())
        obs, mask, player, done, info = env.step(a)
        buf["done"].append(done.astype(bool))
        for i in np.flatnonzero(done):
            finals.append((t, i, env.final[i].copy()))
    env.close()
    out = {k: np.stack(v) for k, v in buf.items()}
    ft = np.array([f[0] for f in finals], np.int64)
    fi = np.array([f[1] for f in finals], np.int64)
    fr = np.stack([f[2] for f in finals]) if finals else np.zeros((0, E.FINAL_DIM), np.int32)
    return out, ft, fi, fr


def test_train_step_runs():
    buf, ft, fi, fr = rollout()
    T, N = buf["done"].shape
    tg = game_end_targets(buf["done"], buf["player"], buf["turn"], ft, fi, fr)
    flat = lambda x: x.reshape(T * N, *x.shape[2:])
    priv = flat(buf["priv"])
    rng = np.random.default_rng(0)
    for kind in M.NETS:
        model = M.make(kind)
        mx.eval(model.parameters())
        opt = optim.Adam(learning_rate=3e-4)
        opt.init(model.trainable_parameters())
        step = make_train_step(model, opt, LossConfig())
        policy = make_policy_fn(model, critic=True)
        obs16 = mx.array(flat(buf["obs"])).astype(mx.float16)
        m = mx.array(flat(buf["mask"]))
        a, logp, v = policy(obs16, mx.array(priv), m, mx.random.gumbel(shape=m.shape))
        assert np.all(np.array(m)[np.arange(T * N), np.array(a)])
        np.testing.assert_allclose(np.array(v), 0.0, atol=1e-6)
        ret = np.where(flat(buf["player"]) == 0, 0.8, -0.8).astype(np.float32)
        adv = np.zeros(T * N, np.float32)
        args = [obs16, mx.array(priv), m, a, logp, mx.array(adv), mx.array(ret), mx.array(flat(tg["t_vp"])),
                mx.array(flat(tg["t_turns"])), mx.array(flat(tg["t_node"])), mx.array(flat(tg["t_edge"])),
                mx.array(M.opp_dev_class(priv).astype(np.int32)), mx.array(flat(tg["w_final"])), mx.array(0.01),
                mx.zeros((T * N, E.NUM_ACTIONS), mx.float16), mx.array(0.0)]
        first = None
        for _ in range(40):
            out = step(*args)
            mx.eval(out)
            first = first if first is not None else [float(x) for x in out]
        last = [float(x) for x in out]
        assert np.isfinite(last).all()
        assert last[2] < 0.6 and last[3] < 0.6 and last[4] < first[4], (kind, first, last)


if __name__ == "__main__":
    test_loss_matches_numpy()
    test_game_end_targets()
    test_train_step_runs()
    print("ppo v2 tests passed")
