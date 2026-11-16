from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

from . import audit as A
from . import engine as E


@dataclass
class ValueFitConfig:
    eps: float = 0.03
    eps_setup: float = 0.25
    keep: float = 0.1
    games_per_iter: int = 4096
    buffer: int = 1_000_000
    reuse: float = 4.0
    batch: int = 512
    lr: float = 1e-4
    warmup: int = 100
    anchor_coef: float = 1.0
    max_grad_norm: float = 1.0
    num_envs: int = 2048
    threads: int = 8
    seed: int = 0


ROW_KEYS = ("obs", "mask", "logits0", "z", "decider", "turn", "setup", "game")


def selfplay_rows(evaluator, games: int, cfg: ValueFitConfig, seed: int, config: E.Config | None = None,
                  game_offset: int = 0) -> dict[str, np.ndarray]:
    from .tournament import env_phases

    rng = np.random.default_rng(seed)
    n_env = max(1, min(cfg.num_envs, games))
    env = E.VecEnv(n_env, seed=seed, threads=cfg.threads, config=config or E.Config(), obs_version=evaluator.obs_version)
    obs, mask, player = env.reset()
    game_id = np.arange(n_env) + game_offset
    started, finished = n_env, 0
    active = np.ones(n_env, bool)
    chunks: list[dict[str, np.ndarray]] = []
    pending: list[list[tuple[int, int]]] = [[] for _ in range(n_env)]
    z_parts: list[np.ndarray] = []
    while finished < games:
        idx = np.flatnonzero(active)
        logits, _ = A.net_forward(evaluator, obs if len(idx) == n_env else obs[idx])
        m = mask[idx].astype(bool)
        lg = np.where(m, logits, -np.inf)
        phases = A.phases_from_masks(m)
        unknown = np.flatnonzero(phases < 0)
        if len(unknown):
            phases[unknown] = env_phases(env, idx[unknown])
        setup = phases <= 1
        explore = rng.random(len(idx)) < np.where(setup, cfg.eps_setup, cfg.eps)
        acts = lg.argmax(1)
        if explore.any():
            g = rng.gumbel(size=(int(explore.sum()), lg.shape[1]))
            acts[explore] = (lg[explore] + g).argmax(1)
        keep = setup | (rng.random(len(idx)) < cfg.keep)
        k = np.flatnonzero(keep)
        if len(k):
            c = len(chunks)
            chunks.append({
                "obs": obs[idx[k]].astype(np.float16), "mask": m[k], "logits0": logits[k].astype(np.float16),
                "decider": player[idx[k]].astype(np.int8), "turn": env.turn[idx[k]].astype(np.int16),
                "setup": setup[k], "game": game_id[idx[k]].astype(np.int32),
            })
            z_parts.append(np.full(len(k), -1, np.int8))
            for r, e in enumerate(idx[k]):
                pending[e].append((c, r))
        actions = mask.argmax(1).astype(np.int32)
        actions[idx] = acts
        obs, mask, player, done, info = env.step(actions)
        for e in np.flatnonzero(done):
            if not active[e]:
                continue
            finished += 1
            w = info[e, 0]
            for c, r in pending[e]:
                z_parts[c][r] = 1 if w == chunks[c]["decider"][r] else 0
            pending[e] = []
            if started < games:
                game_id[e] = started + game_offset
                started += 1
            else:
                active[e] = False
    env.close()
    if not chunks:
        return {k: np.zeros(0) for k in ROW_KEYS}
    out = {k: np.concatenate([ch[k] for ch in chunks]) for k in chunks[0]}
    out["z"] = np.concatenate(z_parts)
    ok = out["z"] >= 0
    return {k: v[ok] for k, v in out.items()} | {"z": out["z"][ok].astype(np.float32)}


class Buffer:

    def __init__(self, capacity: int, example: dict[str, np.ndarray]):
        self.capacity, self.n, self.head = capacity, 0, 0
        self.data = {k: np.zeros((capacity, *v.shape[1:]), v.dtype) for k, v in example.items()}

    def add(self, rows: dict[str, np.ndarray]):
        m = len(rows["z"])
        for s in range(0, m, self.capacity):
            part = {k: v[s : s + self.capacity] for k, v in rows.items()}
            k = len(part["z"])
            pos = (self.head + np.arange(k)) % self.capacity
            for key, v in part.items():
                self.data[key][pos] = v
            self.head = (self.head + k) % self.capacity
            self.n = min(self.capacity, self.n + k)

    def sample(self, rng: np.random.Generator, size: int) -> dict[str, np.ndarray]:
        j = rng.integers(0, self.n, size)
        return {k: v[j] for k, v in self.data.items()}


def value_loss(model, x, mask, z, logits0, anchor_coef: float):
    import mlx.core as mx

    logits, v_logit, _ = model(x, None, aux=False)
    logits, v_logit = logits.astype(mx.float32), v_logit.astype(mx.float32)
    bce = (mx.maximum(v_logit, 0) - v_logit * z + mx.log1p(mx.exp(-mx.abs(v_logit)))).mean()
    neg = mx.array(-1e9, mx.float32)
    lg = mx.where(mask, logits, neg)
    logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    l0 = mx.where(mask, logits0.astype(mx.float32), neg)
    logp0 = l0 - mx.logsumexp(l0, axis=-1, keepdims=True)
    kl = mx.where(mask, mx.exp(logp0) * (logp0 - logp), 0.0).sum(-1).mean()
    return bce + anchor_coef * kl, (bce, kl)


def make_value_step(model, opt, anchor_coef: float, max_grad_norm: float):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    loss_and_grad = nn.value_and_grad(model, partial(value_loss, anchor_coef=anchor_coef))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, mask, z, logits0):
        (loss, aux), grads = loss_and_grad(model, x, mask, z, logits0)
        grads, gnorm = optim.clip_grad_norm(grads, max_grad_norm)
        opt.update(model, grads)
        return (loss, *aux, gnorm)

    return step


def outcome_metrics(ev, rows: dict[str, np.ndarray]) -> dict:
    logits, v = A.net_forward(ev, rows["obs"].astype(np.float32))
    p = np.clip(0.5 * (v.astype(np.float64) + 1), 1e-6, 1 - 1e-6)
    z = rows["z"].astype(np.float64)
    bce = -(z * np.log(p) + (1 - z) * np.log(1 - p))
    m = rows["mask"].astype(bool)
    lg = np.where(m, logits, -1e9)
    l0 = np.where(m, rows["logits0"].astype(np.float32), -1e9)
    lp = lg - np.logaddexp.reduce(lg, 1, keepdims=True)
    lp0 = l0 - np.logaddexp.reduce(l0, 1, keepdims=True)
    kl = np.where(m, np.exp(lp0) * (lp0 - lp), 0).sum(1)
    s = rows["setup"].astype(bool)
    return {"bce": float(bce.mean()), "brier": float(((p - z) ** 2).mean()),
            "bce_setup": float(bce[s].mean()) if s.any() else None, "kl": float(kl.mean()),
            "argmax_changed": float((lg.argmax(1) != l0.argmax(1)).mean())}


def mc_metrics(ev, groups: dict[str, dict[str, np.ndarray]]) -> dict:
    out = {}
    for name, g in groups.items():
        _, v = A.net_forward(ev, g["obs"].astype(np.float32))
        d = v.astype(np.float64) - g["mc"]
        noise = float(g["mc_var"].mean())
        out[name] = {"n": len(d), "bias": float(d.mean()), "err_sd": float(math.sqrt(max(0.0, d.var() - noise))),
                     "corr": float(np.corrcoef(v, g["mc"])[0, 1])}
    return out


def fit_value(model, behavior, cfg: ValueFitConfig, iters: int, val: dict[str, np.ndarray],
              mc_groups: dict[str, dict[str, np.ndarray]], *, config: E.Config | None = None,
              log: Callable[[str], None] | None = None, on_eval: Callable[[int, dict], None] | None = None) -> list[dict]:
    import mlx.core as mx
    import mlx.optimizers as optim

    from .search import MLXEvaluator

    rng = np.random.default_rng(cfg.seed + 1)
    opt = optim.Adam(learning_rate=cfg.lr, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = make_value_step(model, opt, cfg.anchor_coef, cfg.max_grad_norm)
    ev = MLXEvaluator(model)
    buf: Buffer | None = None
    history = []
    total_steps = 0
    t_start = time.perf_counter()

    def evaluate(it: int, stats: dict) -> dict:
        row = {"iter": it, **stats, "val": outcome_metrics(ev, val), "mc": mc_metrics(ev, mc_groups),
               "wall_s": round(time.perf_counter() - t_start, 1)}
        history.append(row)
        if on_eval:
            on_eval(it, row)
        return row

    evaluate(0, {})
    for it in range(1, iters + 1):
        t0 = time.perf_counter()
        rows = selfplay_rows(behavior, cfg.games_per_iter, cfg, seed=cfg.seed * 100_003 + it, config=config,
                             game_offset=it * 10_000_000)
        t_gen = time.perf_counter() - t0
        if buf is None:
            buf = Buffer(cfg.buffer, rows)
        buf.add(rows)
        n_steps = max(1, int(cfg.reuse * len(rows["z"]) / cfg.batch))
        sums = np.zeros(4)
        t1 = time.perf_counter()
        for _ in range(n_steps):
            b = buf.sample(rng, cfg.batch)
            if cfg.warmup:
                opt.learning_rate = mx.array(cfg.lr * min(1.0, (total_steps + 1) / cfg.warmup), mx.float32)
            out = step(mx.array(b["obs"]), mx.array(b["mask"]), mx.array(b["z"]), mx.array(b["logits0"]))
            sums += np.array([float(o) for o in out])
            total_steps += 1
        stats = {"rows": int(len(rows["z"])), "buffer": int(buf.n), "steps": n_steps, "total_steps": total_steps,
                 "gen_s": round(t_gen, 1), "train_s": round(time.perf_counter() - t1, 1),
                 **{k: float(v / n_steps) for k, v in zip(("loss", "bce", "kl", "grad_norm"), sums)}}
        evaluate(it, stats)
    return history
