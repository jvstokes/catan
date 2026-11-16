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
from catan import valuefit as V
from catan.search import MLXEvaluator, load_evaluator
from catan.tournament import env_phases

ROOT = Path("runs/opening_value")
ROW_KEYS = ("obs", "mask", "logits0", "value0", "target", "setup", "turn", "decider", "game", "explored", "ended")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fresh_states(seeds: np.ndarray) -> np.ndarray:
    out = np.zeros((len(seeds), E.STATE_SIZE), np.int32)
    for k, s in enumerate(seeds):
        g = E.Game(seed=int(s))
        E.lib.game_get_state(g._h, out[k].ctypes.data_as(E._i32p))
    return out


def top_k_draw(logits: np.ndarray, mask: np.ndarray, k: int, rng) -> np.ndarray:
    lg = np.where(mask, logits, -np.inf)
    order = np.argsort(-lg, axis=1)[:, :k]
    n_ok = np.minimum(mask.sum(1), k)
    pick = (rng.random(len(lg)) * n_ok).astype(np.int64)
    return order[np.arange(len(lg)), pick]


def generate(ev, boards: int, *, turn: int, explore: float, top_k: int, keep: float, num_envs: int, threads: int,
             seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    n = max(1, min(num_envs, boards))
    env = E.VecEnv(n, seed=seed, threads=threads, obs_version=ev.obs_version)
    obs, mask, player = env.reset()
    base = np.uint64(seed) << np.uint64(32)

    def plan(k: int) -> np.ndarray:
        ex = rng.random((k, 4)) < explore
        return np.where(ex.any(1), 3 - ex[:, ::-1].argmax(1), -1)

    game = np.arange(n, dtype=np.int64)
    started, finished = n, 0
    last_ex = plan(n)
    seen = np.zeros(n, np.int64)
    rows: list[dict] = []
    pending: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    targets: dict[tuple[int, int], tuple[float, bool]] = {}
    decisions = 0
    t0 = last_log = time.perf_counter()

    def close(e: int, seat0_value: float, ended: bool):
        for key in pending[e]:
            targets[key] = (seat0_value, ended)
        pending[e] = []

    while finished < boards:
        m = mask.astype(bool)
        logits, value = A.net_forward(ev, obs)
        decisions += n
        ph = A.phases_from_masks(m)
        unknown = np.flatnonzero(ph < 0)
        if len(unknown):
            ph[unknown] = env_phases(env, unknown)
        live = game >= 0
        stop = live & (ph >= 2) & (env.turn >= turn)
        for e in np.flatnonzero(stop):
            close(int(e), float(value[e]) * (1.0 if player[e] == 0 else -1.0), False)
        settle = ph == 0
        explored_now = live & settle & (seen <= last_ex)
        clean = live & ~stop & (seen > last_ex)
        is_setup = ph <= 1
        k = np.flatnonzero(clean & (is_setup | (rng.random(n) < keep)))
        if len(k):
            c = len(rows)
            rows.append({"obs": obs[k].astype(np.float16), "mask": m[k], "logits0": logits[k].astype(np.float16),
                         "value0": value[k].astype(np.float32), "setup": is_setup[k], "turn": env.turn[k].astype(np.int16),
                         "decider": player[k].astype(np.int8), "game": game[k].copy(), "explored": (last_ex[k] >= 0)})
            for j, e in enumerate(k):
                pending[int(e)].append((c, j))
        acts = np.where(m, logits, -np.inf).argmax(1)
        draw = np.flatnonzero(explored_now & (rng.random(n) < np.where(seen == last_ex, 1.0, explore)))
        if len(draw):
            acts[draw] = top_k_draw(logits[draw], m[draw], top_k, rng)
        seen[settle] += 1
        obs, mask, player, done, info = env.step(acts.astype(np.int32))
        for e in np.flatnonzero((done > 0) & live & ~stop):
            w = int(info[e, 0])
            close(int(e), 1.0 if w == 0 else -1.0 if w == 1 else 0.0, True)
        over = np.flatnonzero((stop | (done > 0)) & live)
        if len(over):
            finished += len(over)
            again = over[: max(0, min(len(over), boards - started))]
            idle = over[len(again):]
            if len(again):
                seeds = base + np.arange(started, started + len(again), dtype=np.uint64)
                env.set_states(again, fresh_states(seeds), seeds)
                game[again] = np.arange(started, started + len(again))
                started += len(again)
                last_ex[again] = plan(len(again))
            game[idle] = -1
            seen[over] = 0
            obs, mask, player = env.obs, env.mask, env.player
        if time.perf_counter() - last_log > 60:
            last_log = time.perf_counter()
            log(f"  generate: {finished}/{boards} boards, {sum(len(r['game']) for r in rows)} rows, "
                f"{decisions / (last_log - t0):.0f} decisions/s [{last_log - t0:.0f}s]")
    env.close()
    out = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    tgt = np.full(len(out["game"]), np.nan, np.float32)
    ended = np.zeros(len(tgt), bool)
    offs = np.r_[0, np.cumsum([len(r["game"]) for r in rows])]
    for (c, j), (v0, e) in targets.items():
        tgt[offs[c] + j], ended[offs[c] + j] = v0, e
    ok = ~np.isnan(tgt)
    out = {key: v[ok] for key, v in out.items()}
    out["target"] = (tgt[ok] * np.where(out["decider"] == 0, 1.0, -1.0)).astype(np.float32)
    out["ended"] = ended[ok]
    wall = time.perf_counter() - t0
    stats = {"boards": int(len(np.unique(out["game"]))), "rows": int(ok.sum()), "setup_rows": int(out["setup"].sum()),
             "explored_share": float(out["explored"].mean()), "ended_share": float(out["ended"].mean()),
             "decisions": decisions, "wall_s": round(wall, 1), "decisions_per_s": round(decisions / wall)}
    return out, stats


def cmd_generate(args):
    out_dir = ROOT / args.name / "games"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = str(D.resolve_checkpoint(args.ckpt))
    ev = load_evaluator(ckpt)
    shards = -(-args.boards // args.shard_boards)
    log(f"generate: {args.boards} boards of {ckpt} to turn {args.turn}, explore {args.explore} over the top {args.top_k}, "
        f"keep {args.keep}, {shards} shards")
    for s in range(shards):
        path = out_dir / f"shard_{s:05d}.npz"
        if path.exists():
            continue
        k = min(args.shard_boards, args.boards - s * args.shard_boards)
        rows, stats = generate(ev, k, turn=args.turn, explore=args.explore, top_k=args.top_k, keep=args.keep,
                               num_envs=args.num_envs, threads=args.threads, seed=args.seed * 100_003 + s)
        rows["game"] += s * 10_000_000
        tmp = out_dir / f"shard_{s:05d}.tmp.npz"
        np.savez_compressed(tmp, **rows)
        os.replace(tmp, path)
        stats.update(shard=s, ckpt=ckpt, turn=args.turn, explore=args.explore, top_k=args.top_k, keep=args.keep,
                     seed=args.seed, created=D.now(), commit=D.git_commit())
        path.with_suffix(".json").write_text(json.dumps(stats, indent=1))
        log(f"  shard {s}: {json.dumps(stats)}")


def load_shards(name: str) -> tuple[dict, dict]:
    files = sorted((ROOT / name / "games").glob("shard_*.npz"))
    files = [f for f in files if ".tmp" not in f.name]
    if not files:
        raise SystemExit(f"no shards under {ROOT / name / 'games'}")
    parts = []
    for f in files:
        with np.load(f) as zf:
            parts.append({k: zf[k] for k in zf.files})
    meta = json.loads(files[0].with_suffix(".json").read_text())
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, meta


STAGES = (("setup", -1, 0), ("t0-10", 0, 10), ("t11-49", 11, 49), ("t50-79", 50, 79), ("t80+", 80, 10**6))


def stage_scores(ev, val: dict) -> dict:
    _, v = A.net_forward(ev, val["obs"].astype(np.float32))
    v = v.astype(np.float64)
    out = {}
    for name, lo, hi in STAGES:
        m = val["setup"] if name == "setup" else ~val["setup"] & (val["turn"] >= lo) & (val["turn"] <= hi)
        if m.sum() > 10:
            y = val["target"][m].astype(np.float64)
            out[name] = {"mse": float(((y - v[m]) ** 2).mean()), "corr": float(np.corrcoef(v[m], y)[0, 1]), "n": int(m.sum())}
    return out


def cmd_train(args):
    import mlx.core as mx
    import mlx.optimizers as optim

    d, meta = load_shards(args.name)
    base_ckpt = args.ckpt or meta["ckpt"]
    held = (d["game"] * 1_000_003 % 1_000_000_007) % args.holdout == 0
    tr = np.flatnonzero(~held & ((d["game"] * 7_919 % 1_000_003) % 1000 < round(1000 * args.boards_frac)))
    log(f"train: {len(tr)} rows of {len(np.unique(d['game'][tr]))} boards ({int(d['setup'][tr].sum())} setup rows), "
        f"{int(held.sum())} rows of {len(np.unique(d['game'][held]))} boards held out; target sd {d['target'].std():.3f} "
        f"(setup rows {d['target'][d['setup']].std():.3f}), the net's own value there sd {d['value0'][d['setup']].std():.3f}")
    hv = np.flatnonzero(held)
    if args.val_rows and len(hv) > args.val_rows:
        hv = np.sort(np.random.default_rng(1).choice(hv, args.val_rows, replace=False))
    val = {k: d[k][hv] for k in ("obs", "setup", "turn", "target")}
    full = full_val = None
    H = {}
    if args.hold_data:
        with np.load(args.hold_data) as zf:
            f = {k: zf[k] for k in zf.files}
        rd = f["r_dec"]
        g, turn_f = f["d_game"][rd], f["d_turn"][rd]
        f_held = (g * 1_000_003 % 1_000_000_007) % 10 == 0
        if args.hold_before:
            late = np.flatnonzero(~f_held & (f["r_setup"] | (turn_f < meta["turn"])))
        else:
            late = np.flatnonzero(~f_held & ~f["r_setup"] & (turn_f >= meta["turn"]))
        H = {"obs": mx.array(f["r_obs"][late]), "mask": mx.array(f["r_mask"][late]), "logits0": mx.array(f["r_logits0"][late]),
             "g": mx.array(0.5 * (f["d_value"][rd][late].astype(np.float32) + 1.0))}
        fv = np.flatnonzero(f_held)
        if len(fv) > 40000:
            fv = np.sort(np.random.default_rng(2).choice(fv, 40000, replace=False))
        full_val = {"obs": f["r_obs"][fv], "mask": f["r_mask"][fv], "logits0": f["r_logits0"][fv],
                    "z": (0.5 * (f["d_zz"][rd][fv] + 1)).astype(np.float32), "setup": f["r_setup"][fv], "turn": turn_f[fv]}
        log(f"  hold: {len(late)} rows of full games {'before' if args.hold_before else 'at or after'} turn {meta['turn']} "
            f"({args.hold:.0%} of every batch); {len(fv)} held-out full-game rows score the outcome")
    groups = None
    if args.mc:
        zf = np.load(args.mc)
        gn = sorted({k.split("/")[0] for k in zf.files}, key=("setup", "post_setup", "early", "mid").index)
        groups = {g_: {k: zf[f"{g_}/{k}"] for k in ("obs", "mc", "mc_var")} for g_ in gn}
    T = {"obs": mx.array(d["obs"][tr]), "mask": mx.array(d["mask"][tr]), "logits0": mx.array(d["logits0"][tr]),
         "g": mx.array(0.5 * (d["target"][tr] + 1.0))}
    n = len(tr)
    n_hold = int(round(args.batch * args.hold)) if H else 0
    n_own = args.batch - n_hold
    total = args.steps or max(1, int(args.epochs * n / n_own))
    model, info = D.load_model(base_ckpt)
    ev = MLXEvaluator(model)
    if args.reanchor:
        def own_logits(x):
            return np.concatenate([A.net_forward(ev, np.asarray(x[i : i + 32768]))[0] for i in range(0, x.shape[0], 32768)])

        T["logits0"] = mx.array(own_logits(T["obs"]).astype(np.float16))
        if H:
            H["logits0"] = mx.array(own_logits(H["obs"]).astype(np.float16))
            H["g"] = mx.array(0.5 * (np.concatenate([A.net_forward(ev, np.asarray(H["obs"][i : i + 32768]))[1]
                                                    for i in range(0, H["obs"].shape[0], 32768)]).astype(np.float32) + 1.0))
        if full_val is not None:
            full_val["logits0"] = own_logits(full_val["obs"]).astype(np.float16)
        log("  policy anchor and held values taken from the starting net")
    opt = optim.Adam(learning_rate=args.lr, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = V.make_value_step(model, opt, args.anchor_coef, 1.0)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    def score(s: int) -> dict:
        row = {"step": s, "stages": stage_scores(ev, val)}
        txt = " ".join(f"{k} mse {r['mse']:.4f} corr {r['corr']:.3f}" for k, r in row["stages"].items())
        if groups:
            row["mc"] = V.mc_metrics(ev, groups)
            txt += " | MC err sd/corr " + " ".join(f"{k} {r['err_sd']:.3f}/{r['corr']:.3f}" for k, r in row["mc"].items())
        if full_val is not None:
            row["full"] = V.outcome_metrics(ev, full_val)
            _, v = A.net_forward(ev, full_val["obs"].astype(np.float32))
            p = np.clip(0.5 * (v.astype(np.float64) + 1), 1e-6, 1 - 1e-6)
            z = full_val["z"].astype(np.float64)
            b = -(z * np.log(p) + (1 - z) * np.log(1 - p))
            late_m = ~full_val["setup"] & (full_val["turn"] >= meta["turn"])
            row["full"]["bce_late"] = float(b[late_m].mean())
            txt += (f" | full games bce {row['full']['bce']:.4f} setup {row['full']['bce_setup']:.4f} late "
                    f"{row['full']['bce_late']:.4f} kl {row['full']['kl']:.4f} changed {100 * row['full']['argmax_changed']:.2f}%")
        log(f"  step {s:6d} | {txt} [{time.perf_counter() - t0:.0f}s]")
        return row

    hist = [score(0)]
    s = 0
    while s < total:
        perm = rng.permutation(n)
        for b0 in range(0, n - n_own + 1, n_own):
            if s >= total:
                break
            j = mx.array(np.sort(perm[b0 : b0 + n_own]))
            x, mk, g, l0 = T["obs"][j], T["mask"][j], T["g"][j], T["logits0"][j]
            if n_hold:
                h = mx.array(np.sort(rng.choice(H["g"].shape[0], n_hold, replace=False)))
                x, mk = mx.concatenate([x, H["obs"][h]]), mx.concatenate([mk, H["mask"][h]])
                g, l0 = mx.concatenate([g, H["g"][h]]), mx.concatenate([l0, H["logits0"][h]])
            warm = min(1.0, (s + 1) / args.warmup)
            decay = 0.5 * (1 + np.cos(np.pi * s / total)) if args.cosine else 1.0
            opt.learning_rate = mx.array(args.lr * warm * decay, mx.float32)
            mx.eval(step(x, mk, g, l0))
            s += 1
            if s % args.eval_every == 0 or s == total:
                hist.append(score(s))
    out = Path(args.out) if args.out else ROOT / args.name / f"{Path(base_ckpt).name.removesuffix('.safetensors')}_ov-{args.tag}.safetensors"
    D.save_checkpoint(model, out, info, {"opening_value": {
        "base": D.checkpoint_info(base_ckpt), "data": str(ROOT / args.name / "games"), "boards": int(len(np.unique(d["game"][tr]))),
        "rows": n, "lr": args.lr, "steps": total, "batch": args.batch, "hold": args.hold, "anchor_coef": args.anchor_coef,
        "cosine": bool(args.cosine), "first": hist[0], "final": hist[-1], "commit": D.git_commit(), "created": D.now()}})
    with open(ROOT / args.name / "results.jsonl", "a") as fh:
        fh.write(json.dumps({"out": str(out), "base": base_ckpt, "boards_frac": args.boards_frac, "lr": args.lr, "steps": total,
                             "batch": args.batch, "hold": args.hold, "history": hist, "created": D.now()}) + "\n")
    log(f"train: wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--boards", type=int, required=True)
    g.add_argument("--turn", type=int, default=24, help="stop a game at its first decision of this turn")
    g.add_argument("--explore", type=float, default=0.35, help="chance that a setup settlement is drawn from the top k")
    g.add_argument("--top-k", type=int, default=8)
    g.add_argument("--keep", type=float, default=0.1, help="share of the decisions after setup that are kept")
    g.add_argument("--shard-boards", type=int, default=25000)
    g.add_argument("--num-envs", type=int, default=2048)
    g.add_argument("--threads", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--tag", default="a")
    t.add_argument("--ckpt", default="", help="start from this checkpoint instead of the one that played the games")
    t.add_argument("--out", default="")
    t.add_argument("--hold-data", default="", help="data.npz of a scripts/luck_value.py generate run")
    t.add_argument("--hold", type=float, default=0.25, help="share of every batch from later positions of full games")
    t.add_argument("--reanchor", action="store_true",
                   help="anchor the policy (and hold the values) to the starting checkpoint, for a net other than the games' own")
    t.add_argument("--hold-before", action="store_true",
                   help="hold the positions before the data's turn instead of after it (late-game rows: scripts/late_values.py)")
    t.add_argument("--mc", default="", help="mc_groups.npz of a scripts/value_train.py run")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--cosine", action="store_true", help="decay the learning rate to zero along a cosine")
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--steps", type=int, default=0)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--anchor-coef", type=float, default=1.0)
    t.add_argument("--holdout", type=int, default=20)
    t.add_argument("--val-rows", type=int, default=60000)
    t.add_argument("--boards-frac", type=float, default=1.0, help="train on this share of the boards (a learning curve)")
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"generate": cmd_generate, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
