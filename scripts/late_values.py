from __future__ import annotations

import argparse
import glob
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
from catan.rollout import _rollouts
from catan.search import load_evaluator

ROOT = Path("runs/opening_value")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample(games_dir: str, n: int, turn_min: int, per_game: int, seed: int, turn_max: int = 10**6) -> dict:
    rng = np.random.default_rng(seed)
    cols: dict[str, list] = {k: [] for k in ("state", "turn", "decider", "game")}
    for si, f in enumerate(sorted(glob.glob(os.path.join(games_dir, "shard_*.npz")))):
        d = np.load(f)
        if "state" not in d.files:
            raise SystemExit(f"{f} has no states (generate with --states 1)")
        m = np.flatnonzero((d["phase"] >= 2) & (d["turn"] >= turn_min) & (d["turn"] <= turn_max) & (d["mask"].sum(1) >= 2))
        gid = si * 1_000_000 + d["game"][m]
        order = rng.permutation(len(m))
        seen: dict[int, int] = {}
        keep = []
        for i in order:
            g = int(gid[i])
            if seen.get(g, 0) < per_game:
                seen[g] = seen.get(g, 0) + 1
                keep.append(i)
        keep = np.sort(np.array(keep, np.int64))
        cols["state"].append(d["state"][m[keep]])
        cols["turn"].append(d["turn"][m[keep]])
        cols["decider"].append(d["decider"][m[keep]])
        cols["game"].append(gid[keep])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if len(out["turn"]) > n:
        pick = np.sort(rng.choice(len(out["turn"]), n, replace=False))
        out = {k: v[pick] for k, v in out.items()}
    return out


def cmd_label(args):
    out_dir = ROOT / args.name / "games"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = str(D.resolve_checkpoint(args.ckpt))
    ev = load_evaluator(ckpt)
    pos = sample(args.games, args.positions, args.turn_min, args.per_game, args.seed, args.turn_max)
    n = len(pos["turn"])
    log(f"{n} positions at turn {args.turn_min}+ from {args.games} ({len(np.unique(pos['game']))} games); {args.rollouts} playouts each")
    t0 = time.time()
    for s, start in enumerate(range(0, n, args.chunk)):
        path = out_dir / f"shard_{s:05d}.npz"
        if path.exists():
            continue
        sl = slice(start, start + args.chunk)
        states = pos["state"][sl]
        games = [A.game_from_state(x) for x in states]
        obs = np.stack([g.obs(version=ev.obs_version) for g in games]).astype(np.float16)
        mask = np.stack([g.legal() for g in games]).astype(bool)
        logits, value = A.net_forward(ev, obs)
        win, sq = _rollouts(ev, states, args.rollouts, num_envs=args.envs, seed=args.seed * 1000 + s, threads=args.threads)
        mean = 2.0 * win / args.rollouts - 1.0
        rows = {"obs": obs, "mask": mask, "logits0": logits.astype(np.float16), "value0": value.astype(np.float32),
                "target": mean.astype(np.float32), "setup": np.zeros(len(mean), bool), "turn": pos["turn"][sl].astype(np.int16),
                "decider": pos["decider"][sl].astype(np.int8), "game": pos["game"][sl].astype(np.int64),
                "explored": np.zeros(len(mean), bool), "ended": np.ones(len(mean), bool)}
        tmp = out_dir / f"shard_{s:05d}.tmp.npz"
        np.savez_compressed(tmp, **rows)
        os.replace(tmp, path)
        err = value.astype(np.float64) - mean
        stats = {"shard": s, "rows": int(len(mean)), "ckpt": ckpt, "turn": args.turn_min, "rollouts": args.rollouts,
                 "label_sd": float(mean.std()), "net_rmse": float(np.sqrt((err ** 2).mean())), "net_bias": float(err.mean()),
                 "net_corr": float(np.corrcoef(value, mean)[0, 1]), "label_noise_sd": float(np.sqrt(np.maximum(0, 1 - mean ** 2).mean() / args.rollouts)),
                 "source": args.games, "seed": args.seed, "created": D.now(), "commit": D.git_commit()}
        path.with_suffix(".json").write_text(json.dumps(stats, indent=1))
        log(f"  shard {s}: {min(n, start + args.chunk)}/{n} positions, net against the playouts rmse {stats['net_rmse']:.3f} "
            f"(label noise {stats['label_noise_sd']:.3f}) corr {stats['net_corr']:.3f} [{time.time() - t0:.0f}s]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("--games", required=True)
    lb.add_argument("--name", required=True)
    lb.add_argument("--ckpt", default="weights/catan.safetensors")
    lb.add_argument("--positions", type=int, default=40000)
    lb.add_argument("--turn-min", type=int, default=50)
    lb.add_argument("--turn-max", type=int, default=10**6)
    lb.add_argument("--per-game", type=int, default=12)
    lb.add_argument("--rollouts", type=int, default=8)
    lb.add_argument("--chunk", type=int, default=4096)
    lb.add_argument("--envs", type=int, default=2048)
    lb.add_argument("--threads", type=int, default=8)
    lb.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"label": cmd_label}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
