from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import audit as A
from . import distill as D
from . import engine as E

FORMAT, VERSION = "catan-vinco/azero-games", 1
ROW_KEYS = ("obs", "mask", "logits", "value", "q", "visits", "policy", "action", "decider", "turn", "phase", "game",
            "ply", "opp", "z")
GAME_KEYS = ("game", "winner", "turns", "vp0", "vp1", "opp_seat")


def stages(phase: np.ndarray, turn: np.ndarray) -> dict[str, np.ndarray]:
    setup = np.asarray(phase) <= E.PHASES.index("setup_road")
    t = np.asarray(turn)
    return {"setup": setup, "t0-10": ~setup & (t <= 10), "t11-30": ~setup & (t > 10) & (t <= 30),
            "t31+": ~setup & (t > 30)}


@dataclass
class GenConfig:
    sims: int = 256
    gumbel_scale: float = 1.0
    dets: int = 4
    pending: int = 16
    search_threads: int = 4
    num_envs: int = 512
    env_threads: int = 8
    shard_games: int = 256
    opponent: str = ""
    opponent_frac: float = 0.0
    dice_mode: int = 1
    luck: bool = False
    states: bool = False


def shard_files(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("shard_*.npz"))


def games_written(directory: str | Path) -> int:
    return sum(json.loads(p.with_suffix(".json").read_text())["games"] for p in shard_files(directory))


def generate(evaluator, games: int, out_dir: str | Path, cfg: GenConfig, *, seed: int = 0, meta: dict | None = None,
             log: Callable[[str], None] | None = None) -> dict:
    from .search import SearchConfig, SearchPool
    from .tournament import env_phases, load_contestant

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    have, shard = games_written(out), len(shard_files(out))
    want = games - have
    if want <= 0:
        return {"games": 0, "rows": 0, "wall_s": 0.0, "sims_per_s": 0.0}
    run = shard
    rng = np.random.default_rng(D.derive_seed("azero-gen", seed, run))
    scfg = SearchConfig(sims=cfg.sims, gumbel_scale=cfg.gumbel_scale, dets=cfg.dets, pending=cfg.pending,
                        threads=cfg.search_threads, seed=D.derive_seed("azero-search", seed, run),
                        obs_version=evaluator.obs_version)
    assert cfg.sims <= np.iinfo(np.int16).max
    n = max(1, min(cfg.num_envs, want))
    env = E.VecEnv(n, seed=D.derive_seed("azero-env", seed, run), threads=cfg.env_threads,
                   config=E.Config(dice_mode=cfg.dice_mode, auto_forced=0 if cfg.luck else 1),
                   obs_version=evaluator.obs_version)
    pool = SearchPool(n, scfg)
    tracker = None
    if cfg.luck:
        from .luck import LuckTracker

        tracker = LuckTracker(evaluator, env)
    acc = np.zeros(n)
    opp = None
    if cfg.opponent and cfg.opponent_frac > 0:
        opp = load_contestant(cfg.opponent).policy(n, D.derive_seed("azero-opp", seed, run))

    def opp_seats(k: int) -> np.ndarray:
        vs = rng.random(k) < cfg.opponent_frac if opp is not None else np.zeros(k, bool)
        return np.where(vs, rng.integers(0, 2, k), -1).astype(np.int8)

    obs, mask, player = env.reset()
    gid = run * 1_000_000 + np.arange(n, dtype=np.int64)
    opp_seat = opp_seats(n)
    pend: list[list[tuple[dict, int, int]]] = [[] for _ in range(n)]
    pluck: list[list[float]] = [[] for _ in range(n)]
    active = np.ones(n, bool)
    started, finished, rows_total, sims_total, steps = n, 0, 0, 0, 0
    done_rows: list[dict[str, np.ndarray]] = []
    done_games: list[tuple] = []
    na = E.NUM_ACTIONS
    t0 = last = t_shard = time.perf_counter()

    def flush():
        nonlocal shard, t_shard, done_rows, done_games
        arrays = {k: np.concatenate([r[k] for r in done_rows]) for k in done_rows[0]}
        gt = np.array(done_games, np.int64).reshape(-1, len(GAME_KEYS))
        arrays.update({f"g_{k}": gt[:, j] for j, k in enumerate(GAME_KEYS)})
        dt = time.perf_counter() - t_shard
        vs = gt[:, 5] >= 0
        net_wins = int(((gt[:, 1] >= 0) & (gt[:, 1] != gt[:, 5]) & vs).sum())
        side = {"format": FORMAT, "version": VERSION, "shard": shard, "games": len(gt), "rows": len(arrays["z"]),
                "opponent_games": int(vs.sum()), "opponent_net_wins": net_wins, "seed": seed, "run": run,
                "gen": asdict(cfg), "search": asdict(scfg), **(meta or {}), "wall_s": round(dt, 1),
                "mean_turns": float(gt[:, 2].mean()), "created": D.now(), "commit": D.git_commit()}
        D.write_shard(out, shard, arrays, side)
        shard += 1
        done_rows, done_games, t_shard = [], [], time.perf_counter()

    while finished < want:
        live = np.flatnonzero(active)
        free = live[mask[live].sum(1) >= 2]
        theirs = free[opp_seat[free] == player[free]]
        ours = free[opp_seat[free] != player[free]]
        actions = mask.argmax(1).astype(np.int32)
        if len(ours):
            k = len(ours)
            m = mask[ours].astype(bool)
            logits, value = A.net_forward(evaluator, obs[ours])
            pool.set_roots_venv(env, ours)
            pool.run(evaluator)
            q, policy = np.empty((k, na), np.float32), np.empty((k, na), np.float32)
            visits, act, root_value = np.empty((k, na), np.int32), np.empty(k, np.int32), np.empty(k, np.float64)
            for j in range(k):
                r, st = pool.result(j), pool.stats(j)
                q[j], visits[j], policy[j], act[j] = r["q"], r["visits"], r["policy"], r["action"]
                root_value[j] = st["root_value"]
                sims_total += int(st["sims"])
            assert m[np.arange(k), act].all(), "search returned an illegal action"
            qc = D.completed_q(q, visits, logits, m, root_value)
            phases = A.phases_from_masks(m)
            unknown = np.flatnonzero(phases < 0)
            if len(unknown):
                phases[unknown] = env_phases(env, ours[unknown])
            chunk = {"obs": obs[ours].astype(np.float16), "mask": m, "logits": logits.astype(np.float16),
                     "value": value.astype(np.float16), "q": qc.astype(np.float16), "visits": visits.astype(np.int16),
                     "policy": policy.astype(np.float16), "action": act.astype(np.int16),
                     "decider": player[ours].astype(np.int8), "turn": env.turn[ours].astype(np.int16),
                     "phase": phases.astype(np.int8)}
            if cfg.states:
                chunk["state"] = env.get_flat_states(ours)
            for j, e in enumerate(ours):
                if pend[e]:
                    pluck[e][-1] = acc[e]
                pend[e].append((chunk, j, steps))
                pluck[e].append(0.0)
                acc[e] = 0.0
            actions[ours] = act
        if len(theirs):
            actions[theirs] = opp(env, obs, mask, theirs)
        if tracker is not None:
            tracker.before(actions, live)
        obs, mask, player, done, info = env.step(actions)
        if tracker is not None:
            acc += tracker.after(done)
        steps += 1
        for e in np.flatnonzero(done):
            if not active[e]:
                continue
            finished += 1
            w = int(info[e, 0])
            rows = pend[e]
            if rows:
                part = {key: np.stack([ch[key][j] for ch, j, _ in rows]) for key in rows[0][0]}
                part["game"] = np.full(len(rows), gid[e], np.int64)
                part["ply"] = np.array([s for _, _, s in rows], np.int32)
                part["opp"] = np.full(len(rows), opp_seat[e] >= 0, bool)
                part["z"] = (part["decider"] == w).astype(np.int8)
                if tracker is not None:
                    pluck[e][-1] = acc[e]
                    part["luck"] = np.array(pluck[e], np.float32)
                done_rows.append(part)
                rows_total += len(rows)
            done_games.append((gid[e], w, int(info[e, 3]), int(info[e, 1]), int(info[e, 2]), int(opp_seat[e])))
            pend[e], pluck[e], acc[e] = [], [], 0.0
            if started < want:
                gid[e] = run * 1_000_000 + started
                opp_seat[e] = opp_seats(1)[0]
                started += 1
            else:
                active[e] = False
        if len(done_games) >= cfg.shard_games or (finished >= want and done_games):
            if done_rows:
                flush()
            else:
                done_games = []
        if log and time.perf_counter() - last > 60:
            last = time.perf_counter()
            dt = last - t0
            log(f"  generate: {have + finished}/{games} games, {rows_total} rows, {sims_total / dt:.0f} sims/s "
                f"[{dt:.0f}s, eta {dt / max(finished, 1) * (want - finished):.0f}s]")
    env.close()
    pool.close()
    dt = time.perf_counter() - t0
    return {"games": finished, "rows": rows_total, "wall_s": round(dt, 1), "sims_per_s": round(sims_total / dt)}


def td_targets(b: np.ndarray, z: np.ndarray, decider: np.ndarray, game: np.ndarray, ply: np.ndarray,
               lam: float) -> np.ndarray:
    b = np.asarray(b, np.float64)
    zz = 2.0 * np.asarray(z, np.float64) - 1.0
    out = np.empty(len(b))
    order = np.lexsort((np.asarray(ply), np.asarray(game)))
    g_sorted = np.asarray(game)[order]
    ends = np.flatnonzero(np.r_[g_sorted[1:] != g_sorted[:-1], True])
    start = 0
    dec = np.asarray(decider)
    for end in ends:
        idx = order[start : end + 1]
        h, w, prev = 0.0, 1.0, dec[idx[-1]]
        for i in idx[::-1]:
            if dec[i] != prev:
                h = -h
                prev = dec[i]
            h = (1.0 - lam) * b[i] + lam * h
            w *= lam
            out[i] = h + w * zz[i]
        start = end + 1
    return out


def played_q(q: np.ndarray, action: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64)[np.arange(len(action)), np.asarray(action, np.int64)]


def load_rows(dirs: Sequence[str | Path], lams: Sequence[float], *, keep_setup: float = 1.0, keep_other: float = 1.0,
              luck: bool = False, seed: int = 0, log: Callable[[str], None] | None = None) -> dict[str, np.ndarray]:
    from .luck import returns
    parts = []
    for si, d in enumerate(dirs):
        for p in shard_files(d):
            with np.load(p) as zf:
                a = {k: zf[k] for k in ROW_KEYS}
                if luck:
                    if "luck" not in zf.files:
                        raise ValueError(f"{p} has no recorded luck")
                    lk = zf["luck"]
            b = played_q(a["q"], a["action"])
            for lam in lams:
                if luck:
                    g = returns(b, 2.0 * a["z"] - 1.0, a["decider"], a["game"], a["ply"], lam, luck=lk)
                else:
                    g = td_targets(b, a["z"], a["decider"], a["game"], a["ply"], lam)
                a[f"G{lam:g}"] = g.astype(np.float32)
            a["b"] = b.astype(np.float32)
            a["q"] = np.where(a["mask"], np.nan_to_num(a["q"]), 0).astype(np.float16)
            rng = np.random.default_rng(D.derive_seed("azero-keep", seed, si, p.name))
            setup = a["phase"] <= E.PHASES.index("setup_road")
            keep = rng.random(len(setup)) < np.where(setup, keep_setup, keep_other)
            a = {k: v[keep] for k, v in a.items() if k not in ("visits", "policy")}
            a["set"] = np.full(int(keep.sum()), si, np.int16)
            a["gkey"] = si * 1_000_000_000 + a["game"]
            parts.append(a)
            if log:
                log(f"  loaded {p} ({int(keep.sum())} rows)")
    if not parts:
        raise FileNotFoundError(f"no game shards in {', '.join(map(str, dirs))}")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def heldout_mask(gkey: np.ndarray, holdout: int) -> np.ndarray:
    return (np.asarray(gkey, np.int64) * 1_000_003 % 1_000_000_007) % holdout == 0


@dataclass
class TrainConfig:
    tau: float = 0.04
    lam: float = 1.0
    value_coef: float = 1.0
    anchor_coef: float = 0.0
    lr: float = 1e-4
    warmup: int = 200
    epochs: float = 2.0
    batch: int = 512
    max_grad_norm: float = 1.0
    eval_every: int = 1000
    luck: bool = False
    seed: int = 0


def azero_loss(model, x, mask, logits0, q, g, *, tau: float, value_coef: float, anchor_coef: float):
    import mlx.core as mx

    logits, v, _ = model(x, None, aux=False)
    logits, v = logits.astype(mx.float32), v.astype(mx.float32)
    neg = mx.array(-1e9, mx.float32)
    lg = mx.where(mask, logits, neg)
    logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    l0 = mx.where(mask, logits0.astype(mx.float32), neg)
    lp0 = l0 - mx.logsumexp(l0, axis=-1, keepdims=True)
    t = mx.where(mask, lp0 + q.astype(mx.float32) / tau, neg)
    lt = t - mx.logsumexp(t, axis=-1, keepdims=True)
    kl_t = mx.where(mask, mx.exp(lt) * (lt - logp), 0.0).sum(-1).mean()
    zt = 0.5 * (g + 1.0)
    bce = (mx.maximum(v, 0) - v * zt + mx.log1p(mx.exp(-mx.abs(v)))).mean()
    kl0 = mx.where(mask, mx.exp(lp0) * (lp0 - logp), 0.0).sum(-1).mean()
    return kl_t + value_coef * bce + anchor_coef * kl0, (kl_t, bce, kl0)


def forward(ev, obs: np.ndarray, chunk: int = 32768) -> tuple[np.ndarray, np.ndarray]:
    parts = [A.net_forward(ev, obs[s : s + chunk]) for s in range(0, len(obs), chunk)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def policy_targets(logits0: np.ndarray, q: np.ndarray, mask: np.ndarray, tau: float) -> np.ndarray:
    return D.soft_targets(np.asarray(logits0, np.float32), np.asarray(q, np.float64), mask, tau)


def metrics(ev, d: dict[str, np.ndarray], tau: float, lam: float) -> dict:
    logits, v = forward(ev, d["obs"])
    m = d["mask"]
    p = A.masked_softmax(logits, m)
    p0 = A.masked_softmax(d["logits"].astype(np.float32), m)
    tgt = policy_targets(d["logits"], d["q"], m, tau)
    am = np.where(m, logits, -np.inf).argmax(1)
    kl_t, kl0 = D.kl_rows(tgt, p), D.kl_rows(p0, p)
    pv = np.clip(0.5 * (v.astype(np.float64) + 1), 1e-6, 1 - 1e-6)
    z = d["z"].astype(np.float64)
    bce = -(z * np.log(pv) + (1 - z) * np.log(1 - pv))
    g = d[f"G{lam:g}"].astype(np.float64)
    out = {"n": int(len(v)), "pol_kl": float(kl_t.mean()), "agree_target": float((am == tgt.argmax(1)).mean()),
           "agree_gen": float((am == p0.argmax(1)).mean()), "kl_gen": float(kl0.mean()), "bce_z": float(bce.mean()),
           "rmse_g": float(np.sqrt(((v - g) ** 2).mean())), "rmse_b": float(np.sqrt(((v - d["b"]) ** 2).mean())),
           "stages": {}}
    for name, s in stages(d["phase"], d["turn"]).items():
        if s.any():
            out["stages"][name] = {"n": int(s.sum()), "bce_z": float(bce[s].mean()), "pol_kl": float(kl_t[s].mean()),
                                   "rmse_g": float(np.sqrt(((v[s] - g[s]) ** 2).mean()))}
    out["objective"] = out["pol_kl"] + out["bce_z"]
    return out


def train(model, data: dict[str, np.ndarray], val: dict[str, np.ndarray], cfg: TrainConfig, *,
          mc_groups: dict | None = None, log: Callable[[str], None] | None = None,
          on_eval: Callable[[dict], None] | None = None) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    from . import valuefit as V
    from .search import MLXEvaluator

    t0 = time.perf_counter()
    rng = np.random.default_rng(D.derive_seed("azero-train", cfg.seed))
    n = len(data["z"])
    opt = optim.Adam(learning_rate=cfg.lr, bias_correction=True)
    opt.init(model.trainable_parameters())
    loss_and_grad = nn.value_and_grad(model, partial(azero_loss, tau=cfg.tau, value_coef=cfg.value_coef,
                                                     anchor_coef=cfg.anchor_coef))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, mask, logits0, q, g):
        (loss, aux), grads = loss_and_grad(model, x, mask, logits0, q, g)
        grads, gnorm = optim.clip_grad_norm(grads, cfg.max_grad_norm)
        opt.update(model, grads)
        return (loss, *aux, gnorm)

    key = f"G{cfg.lam:g}"
    T = {"obs": mx.array(data["obs"]), "mask": mx.array(data["mask"]), "logits": mx.array(data["logits"]),
         "q": mx.array(data["q"]), "g": mx.array(data[key].astype(np.float32))}
    ev = MLXEvaluator(model)
    total = max(1, int(cfg.epochs * n / cfg.batch))
    history: list[dict] = []
    names = ("loss", "pol_kl", "bce", "kl_gen", "grad_norm")
    sums, n_sum = np.zeros(len(names)), 0

    def evaluate(s: int) -> dict:
        nonlocal sums, n_sum
        row = {"step": s, "epoch": round(s * cfg.batch / n, 3), "val": metrics(ev, val, cfg.tau, cfg.lam)}
        if n_sum:
            row["train"] = {k: float(x / n_sum) for k, x in zip(names, sums)}
            sums, n_sum = np.zeros(len(names)), 0
        if mc_groups:
            row["mc"] = V.mc_metrics(ev, mc_groups)
        row["wall_s"] = round(time.perf_counter() - t0, 1)
        history.append(row)
        if log:
            vr = row["val"]
            st = " ".join(f"{k} {r['bce_z']:.4f}" for k, r in vr["stages"].items())
            tr = row.get("train")
            msg = (f"  step {s:6d} ep {row['epoch']:.2f} | " + (f"train kl {tr['pol_kl']:.4f} bce {tr['bce']:.4f} | "
                                                              if tr else "")
                   + f"val pol kl {vr['pol_kl']:.4f} agree {100 * vr['agree_target']:.1f}% gen {100 * vr['agree_gen']:.1f}%"
                   f" kl_gen {vr['kl_gen']:.4f} | bce_z {vr['bce_z']:.4f} ({st}) rmse G {vr['rmse_g']:.4f} b "
                   f"{vr['rmse_b']:.4f} | obj {vr['objective']:.4f}")
            if "mc" in row:
                msg += " | MC err sd " + " ".join(f"{k} {r['err_sd']:.3f}" for k, r in row["mc"].items())
            log(msg + f" [{row['wall_s']:.0f}s]")
        if on_eval:
            on_eval(row)
        return row

    def snapshot():
        return list(tree_flatten(model.parameters()))

    first = evaluate(0)
    best_step, best_obj, best_params = 0, first["val"]["objective"], snapshot()
    s = 0
    while s < total:
        perm = rng.permutation(n)
        for b0 in range(0, n - cfg.batch + 1, cfg.batch):
            if s >= total:
                break
            j = mx.array(np.sort(perm[b0 : b0 + cfg.batch]))
            if cfg.warmup:
                opt.learning_rate = mx.array(cfg.lr * min(1.0, (s + 1) / cfg.warmup), mx.float32)
            out = step(T["obs"][j], T["mask"][j], T["logits"][j], T["q"][j], T["g"][j])
            sums += np.array([float(o) for o in out])
            n_sum += 1
            s += 1
            if s % cfg.eval_every == 0 or s == total:
                row = evaluate(s)
                if row["val"]["objective"] < best_obj:
                    best_step, best_obj, best_params = s, row["val"]["objective"], snapshot()
    if best_step != s:
        model.update(tree_unflatten(best_params))
        mx.eval(model.parameters())
    return {"history": history, "best_step": best_step, "steps": s, "wall_s": round(time.perf_counter() - t0, 1)}


def load_mc_groups(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(path)
    names = sorted({k.split("/")[0] for k in z.files}, key=("setup", "post_setup", "early", "mid").index)
    return {g: {k: z[f"{g}/{k}"] for k in ("obs", "mc", "mc_var")} for g in names}


def game_summary(dirs: Sequence[str | Path]) -> dict:
    out = {}
    for d in dirs:
        w, opp_seat, turns = [], [], []
        for p in shard_files(d):
            with np.load(p) as zf:
                w.append(zf["g_winner"])
                opp_seat.append(zf["g_opp_seat"])
                turns.append(zf["g_turns"])
        if not w:
            continue
        w, os_, t = np.concatenate(w), np.concatenate(opp_seat), np.concatenate(turns)
        sp, vs = os_ < 0, os_ >= 0
        net = ((w >= 0) & (w != os_))[vs]
        out[str(d)] = {"games": int(len(w)), "selfplay": int(sp.sum()), "seat0_score": float((w[sp] == 0).mean())
                       if sp.any() else None, "opponent_games": int(vs.sum()),
                       "net_score_vs_opponent": float(net.mean()) if vs.any() else None,
                       "mean_turns": float(t.mean()), "truncated": int((w < 0).sum())}
    return out

