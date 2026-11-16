from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import audit as A
from catan import distill as D
from catan import engine as E
from catan import luck as L
from catan import valuefit as V
from catan.search import MLXEvaluator, load_evaluator
from catan.tournament import env_phases

ROOT = Path("runs/luck_value")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Grow:

    def __init__(self, **dtypes):
        self.n = 0
        self.a = {k: np.zeros(1 << 16, dt) for k, dt in dtypes.items()}

    def add(self, k: int) -> np.ndarray:
        while self.n + k > len(next(iter(self.a.values()))):
            self.a = {key: np.concatenate([v, np.zeros_like(v)]) for key, v in self.a.items()}
        ids = np.arange(self.n, self.n + k)
        self.n += k
        return ids

    def done(self) -> dict[str, np.ndarray]:
        return {k: v[: self.n] for k, v in self.a.items()}


def generate(ev, games: int, *, eps: float, eps_setup: float, keep: float, num_envs: int, threads: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_env = max(1, min(num_envs, games))
    env = E.VecEnv(n_env, seed=seed, threads=threads, config=E.Config(auto_forced=0), obs_version=ev.obs_version)
    tracker = L.LuckTracker(ev, env)
    obs, mask, player = env.reset()
    gid = np.arange(n_env, dtype=np.int64)
    ply = np.zeros(n_env, np.int32)
    acc = np.zeros(n_env)
    last = np.full(n_env, -1, np.int64)
    started, finished = n_env, 0
    active = np.ones(n_env, bool)
    dec = Grow(game=np.int64, ply=np.int32, decider=np.int8, value=np.float32, luck=np.float32, turn=np.int16)
    winner: dict[int, int] = {}
    kept: list[dict[str, np.ndarray]] = []
    t0 = last_log = time.perf_counter()
    while finished < games:
        actions = mask.argmax(1).astype(np.int32)
        free = np.flatnonzero(active & (mask.sum(1) >= 2))
        if len(free):
            logits, value = A.net_forward(ev, obs[free])
            m = mask[free].astype(bool)
            lg = np.where(m, logits, -np.inf)
            phases = A.phases_from_masks(m)
            unknown = np.flatnonzero(phases < 0)
            if len(unknown):
                phases[unknown] = env_phases(env, free[unknown])
            setup = phases <= 1
            acts = lg.argmax(1)
            explore = rng.random(len(free)) < np.where(setup, eps_setup, eps)
            if explore.any():
                acts[explore] = (lg[explore] + rng.gumbel(size=(int(explore.sum()), lg.shape[1]))).argmax(1)
            ids = dec.add(len(free))
            prev = last[free]
            has = prev >= 0
            dec.a["luck"][prev[has]] = acc[free[has]]
            acc[free] = 0.0
            last[free] = ids
            dec.a["game"][ids], dec.a["ply"][ids], dec.a["decider"][ids] = gid[free], ply[free], player[free]
            dec.a["value"][ids], dec.a["turn"][ids] = value, env.turn[free]
            ply[free] += 1
            k = np.flatnonzero(setup | (rng.random(len(free)) < keep))
            if len(k):
                kept.append({"obs": obs[free[k]].astype(np.float16), "mask": m[k], "logits0": logits[k].astype(np.float16),
                             "setup": setup[k], "dec": ids[k]})
            actions[free] = acts
        tracker.before(actions, np.flatnonzero(active))
        obs, mask, player, done, info = env.step(actions)
        acc += tracker.after(done)
        for e in np.flatnonzero(done):
            if active[e]:
                finished += 1
                winner[int(gid[e])] = int(info[e, 0])
                if last[e] >= 0:
                    dec.a["luck"][last[e]] = acc[e]
                if started < games:
                    gid[e] = started
                    started += 1
                else:
                    active[e] = False
            acc[e], last[e], ply[e] = 0.0, -1, 0
        if time.perf_counter() - last_log > 60:
            last_log = time.perf_counter()
            log(f"  generate: {finished}/{games} games, {dec.n} decisions, {tracker.rows} luck rows [{last_log - t0:.0f}s]")
    env.close()
    d = dec.done()
    w = np.array([winner.get(int(g), -2) for g in d["game"]])
    ok = w > -2
    remap = np.cumsum(ok) - 1
    out = {f"d_{k}": v[ok] for k, v in d.items()}
    out["d_zz"] = np.where(w[ok] == out["d_decider"], 1.0, -1.0).astype(np.float32)
    rows = {k: np.concatenate([c[k] for c in kept]) for k in kept[0]}
    rk = ok[rows["dec"]]
    rows = {k: v[rk] for k, v in rows.items()}
    rows["dec"] = remap[rows["dec"]]
    out.update({f"r_{k}": v for k, v in rows.items()})
    stats = {"games": finished, "decisions": int(ok.sum()), "rows": int(len(rows["dec"])), "luck_rows": tracker.rows,
             "wall_s": round(time.perf_counter() - t0, 1), "events": tracker.summary()}
    return out, stats


def cmd_generate(args):
    out_dir = ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = str(D.resolve_checkpoint(args.ckpt))
    ev = load_evaluator(ckpt)
    log(f"generate: {args.games} games of {ckpt}, eps {args.eps} / {args.eps_setup}, keep {args.keep}")
    data, stats = generate(ev, args.games, eps=args.eps, eps_setup=args.eps_setup, keep=args.keep, num_envs=args.num_envs,
                           threads=args.threads, seed=args.seed)
    np.savez(out_dir / "data.npz", **data)
    stats.update(ckpt=ckpt, seed=args.seed, eps=args.eps, eps_setup=args.eps_setup, keep=args.keep, created=D.now(),
                 commit=D.git_commit())
    (out_dir / "data.json").write_text(json.dumps(stats, indent=1))
    log(f"generate: {json.dumps(stats)}")


def target(d: dict, name: str) -> np.ndarray:
    luck = name.endswith("-luck")
    base = name[:-5] if luck else name
    lk = d["d_luck"] if luck else None
    if base.startswith("h"):
        t0, _, lam = base[1:].partition("l")
        return L.horizon_returns(d["d_value"], d["d_zz"], d["d_decider"], d["d_game"], d["d_ply"],
                                 d["d_turn"] >= int(t0), float(lam or 1.0), luck=lk)
    lam = 1.0 if base == "z" else float(base[2:])
    return L.returns(d["d_value"], d["d_zz"], d["d_decider"], d["d_game"], d["d_ply"], lam, luck=lk)


STAGES = (("setup", -1, 0), ("t0-10", 0, 10), ("t11-20", 11, 20), ("t21-30", 21, 30), ("t31+", 31, 10**6))


def stage_bce(ev, val: dict) -> dict:
    _, v = A.net_forward(ev, val["obs"].astype(np.float32))
    p = np.clip(0.5 * (v.astype(np.float64) + 1), 1e-6, 1 - 1e-6)
    z = val["z"].astype(np.float64)
    bce = -(z * np.log(p) + (1 - z) * np.log(1 - p))
    out = {}
    for name, lo, hi in STAGES:
        m = val["setup"] if name == "setup" else ~val["setup"] & (val["turn"] >= lo) & (val["turn"] <= hi)
        out[name] = float(bce[m].mean()) if m.any() else None
    return out


def cmd_train(args):
    import mlx.core as mx
    import mlx.optimizers as optim

    out_dir = ROOT / args.name
    with np.load(out_dir / "data.npz") as zf:
        d = {k: zf[k] for k in zf.files}
    meta = json.loads((out_dir / "data.json").read_text())
    names = args.targets.split(",")
    base_ckpt = args.ckpt or meta["ckpt"]
    rd = d["r_dec"]
    game = d["d_game"][rd]
    held = (game * 1_000_003 % 1_000_000_007) % args.holdout == 0
    zz = d["d_zz"][rd]
    z01 = (0.5 * (zz + 1)).astype(np.float32)
    targets = {n: target(d, n)[rd].astype(np.float32) for n in names}
    log(f"train: {int((~held).sum())} rows from {len(np.unique(game[~held]))} games, {int(held.sum())} held out "
        f"({len(np.unique(game[held]))} games)")
    for n, g in targets.items():
        s = d["r_setup"]
        log(f"  target {n:14s} sd {g.std():.3f} (setup rows {g[s].std():.3f}), mean {g.mean():+.4f}, corr with z {np.corrcoef(g, zz)[0, 1]:.3f}")
    val = {"obs": d["r_obs"][held], "mask": d["r_mask"][held], "logits0": d["r_logits0"][held], "z": z01[held],
           "setup": d["r_setup"][held], "turn": d["d_turn"][rd][held]}
    if args.val_rows and int(held.sum()) > args.val_rows:
        pick = np.sort(np.random.default_rng(1).choice(int(held.sum()), args.val_rows, replace=False))
        val = {k: v[pick] for k, v in val.items()}
    groups = None
    if args.mc:
        zf = np.load(args.mc)
        gn = sorted({k.split("/")[0] for k in zf.files}, key=("setup", "post_setup", "early", "mid").index)
        groups = {g: {k: zf[f"{g}/{k}"] for k in ("obs", "mc", "mc_var")} for g in gn}
    tr = np.flatnonzero(~held & ((game * 7_919 % 1_000_003) % 1000 < round(1000 * args.games_frac)))
    if args.games_frac < 1:
        log(f"  training on {len(tr)} rows of {len(np.unique(game[tr]))} games (--games-frac {args.games_frac})")
    T = {"obs": mx.array(d["r_obs"][tr]), "mask": mx.array(d["r_mask"][tr]), "logits0": mx.array(d["r_logits0"][tr])}
    n = len(tr)
    total = args.steps or max(1, int(args.epochs * n / args.batch))
    res_path = out_dir / "results.jsonl"
    for name in names:
        model, info = D.load_model(base_ckpt)
        ev = MLXEvaluator(model)
        opt = optim.Adam(learning_rate=args.lr, bias_correction=True)
        opt.init(model.trainable_parameters())
        step = V.make_value_step(model, opt, args.anchor_coef, 1.0)
        g = mx.array(0.5 * (targets[name][tr] + 1.0))
        rng = np.random.default_rng(args.seed)
        t0 = time.perf_counter()

        def score(s: int) -> dict:
            row = {"target": name, "step": s, "val": V.outcome_metrics(ev, val), "stages": stage_bce(ev, val)}
            if groups:
                row["mc"] = V.mc_metrics(ev, groups)
            mc = " ".join(f"{k} {r['err_sd']:.3f}/{r['corr']:.3f}" for k, r in row.get("mc", {}).items())
            log(f"  {name:14s} step {s:5d} | val bce {row['val']['bce']:.4f} setup {row['val']['bce_setup']:.4f} brier "
                f"{row['val']['brier']:.4f} kl {row['val']['kl']:.4f} changed {100 * row['val']['argmax_changed']:.2f}% | "
                f"MC err sd/corr {mc} | bce " + " ".join(f"{k} {b:.4f}" for k, b in row["stages"].items() if b is not None)
                + f" [{time.perf_counter() - t0:.0f}s]")
            return row

        hist = [score(0)]
        s = 0
        while s < total:
            perm = rng.permutation(n)
            for b0 in range(0, n - args.batch + 1, args.batch):
                if s >= total:
                    break
                j = mx.array(np.sort(perm[b0 : b0 + args.batch]))
                opt.learning_rate = mx.array(args.lr * min(1.0, (s + 1) / args.warmup), mx.float32)
                out = step(T["obs"][j], T["mask"][j], g[j], T["logits0"][j])
                mx.eval(out)
                s += 1
                if s % args.eval_every == 0 or s == total:
                    hist.append(score(s))
        with open(res_path, "a") as f:
            f.write(json.dumps({"name": args.name, "target": name, "lr": args.lr, "epochs": args.epochs, "batch": args.batch,
                                "steps": total, "games_frac": args.games_frac, "base": base_ckpt,
                                "anchor_coef": args.anchor_coef, "seed": args.seed, "n_train": n, "history": hist,
                                "created": D.now()}) + "\n")
        if args.save:
            D.save_checkpoint(model, out_dir / f"{name}{args.tag}.safetensors", info, {"luck_value": {
                "base": D.checkpoint_info(meta["ckpt"]), "target": name, "lr": args.lr, "epochs": args.epochs,
                "data": str(out_dir / "data.npz"), "final": hist[-1], "commit": D.git_commit(), "created": D.now()}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--games", type=int, required=True)
    g.add_argument("--eps", type=float, default=0.03)
    g.add_argument("--eps-setup", type=float, default=0.25)
    g.add_argument("--keep", type=float, default=0.1)
    g.add_argument("--num-envs", type=int, default=1024)
    g.add_argument("--threads", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--targets", default="z,z-luck,td0.97,td0.97-luck")
    t.add_argument("--mc", default="", help="mc_groups.npz of a scripts/value_train.py run")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--anchor-coef", type=float, default=1.0)
    t.add_argument("--holdout", type=int, default=10)
    t.add_argument("--val-rows", type=int, default=60000)
    t.add_argument("--eval-every", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save", action="store_true", help="keep each variant's weights")
    t.add_argument("--tag", default="", help="suffix of the saved weights' names")
    t.add_argument("--steps", type=int, default=0, help="train this many steps whatever the epochs come to")
    t.add_argument("--games-frac", type=float, default=1.0, help="train on this share of the training games (a learning curve)")
    t.add_argument("--ckpt", default="", help="start from this checkpoint instead of the one that played the games")
    args = ap.parse_args()
    {"generate": cmd_generate, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
