from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import luck as L
from catan import tournament as T


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="player A (catan.tournament spec)")
    ap.add_argument("--b", required=True, help="player B")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--value", default="weights/catan.safetensors", help="checkpoint whose value prices the luck")
    ap.add_argument("--dice-mode", type=int, default=1)
    ap.add_argument("--out", default="runs/evals/luck_matches.jsonl")
    ap.add_argument("--name", default="", help="also save the per-game arrays to runs/evals/luck/<name>.npz")
    args = ap.parse_args()

    ca, cb = T.load_contestant(args.a), T.load_contestant(args.b)
    n = min(args.envs, args.games)
    versions = [c.obs_version for c in (ca, cb) if c.obs_version]
    ev = T.evaluator(T.resolve_checkpoint(args.value))
    log(f"{ca.name} vs {cb.name}: {args.games} games on {n} envs, luck valued by {args.value}")
    t0 = time.time()
    m = L.play_match(ca.policy(n, args.seed * 2 + 1), cb.policy(n, args.seed * 2 + 2), args.games, ev, num_envs=n,
                     seed=args.seed, threads=args.threads, config=E.Config(dice_mode=args.dice_mode),
                     obs_version=versions[0] if versions else 2, log=log)
    wall = time.time() - t0
    log(str(m))
    log(f"  {m.result()}")
    s = m.summary()
    log(f"  fitted coefficient {s['fitted_coef']:.2f}: {100 * s['fitted']:.1f}% +- {100 * s['fitted_se']:.1f} "
        f"(one game = {s['efficiency_fitted']:.1f} raw); events {json.dumps({k: v['n'] for k, v in s['events'].items() if isinstance(v, dict)})}, "
        f"unmatched {s['events']['unmatched']} [{wall:.0f}s]")
    row = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "a": ca.spec, "b": cb.spec, "name": args.name,
           "value": args.value, "seed": args.seed, "envs": n, "dice_mode": args.dice_mode, "wall_s": round(wall, 1), **s}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    if args.name:
        p = out.parent / "luck" / f"{args.name}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, score=m.score, luck=m.luck, pred_var=m.pred_var, a_first=m.a_first, vp_a=m.vp_a,
                            vp_b=m.vp_b, turns=m.turns)
        log(f"  per-game arrays: {p}")


if __name__ == "__main__":
    sys.exit(main())
