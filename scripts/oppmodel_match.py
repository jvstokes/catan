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
from catan.oppmodel import OppModelEvaluator, OppSearchPlayer
from catan.search import SearchConfig, SearchPlayer


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def by_seat(m: L.LuckMatch) -> dict:
    out = {}
    for name, sel in (("first", m.a_first.astype(bool)), ("second", ~m.a_first.astype(bool))):
        if sel.sum() > 1:
            (r, rs), (a, as_) = L.mean_se(m.score[sel]), L.mean_se(m.score[sel] - m.luck[sel])
            out[name] = {"games": int(sel.sum()), "raw": r, "raw_se": rs, "adjusted": a, "adjusted_se": as_}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True, help="our checkpoint (player A searches with it)")
    ap.add_argument("--model", default="", help="checkpoint whose policy the search expects of the opponent (none: plain search)")
    ap.add_argument("--role", type=int, default=0, help="1: --ours was trained with the role bit")
    ap.add_argument("--opp-puct", type=float, default=1.0, help="scale of PUCT's exploration term at the opponent's nodes")
    ap.add_argument("--b", required=True, help="player B (catan.tournament spec)")
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--value", default="weights/catan.safetensors", help="checkpoint whose value prices the luck")
    ap.add_argument("--out", default="runs/evals/luck_matches.jsonl")
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    ours = T.resolve_checkpoint(args.ours)
    ev = T.evaluator(ours)
    cb = T.load_contestant(args.b)
    n = min(args.envs, args.games)
    cfg = SearchConfig(sims=args.sims, seed=args.seed * 2 + 1, obs_version=ev.obs_version)
    spec = f"search:{args.ours}?sims={args.sims}"
    if args.model:
        opp_ev = OppModelEvaluator(ev, T.evaluator(T.resolve_checkpoint(args.model)), role=bool(args.role))
        player = OppSearchPlayer(opp_ev, cfg, max_searches=n, opp_puct=args.opp_puct)
        spec += f"&opp_model={args.model}" + ("&role=1" if args.role else "") + (f"&opp_puct={args.opp_puct:g}" if args.opp_puct != 1 else "")
    else:
        opp_ev = None
        player = SearchPlayer(ev, cfg, max_searches=n)
    value_ev = T.evaluator(T.resolve_checkpoint(args.value))
    log(f"{spec} vs {cb.name}: {args.games} games on {n} envs, luck valued by {args.value}")
    t0 = time.time()
    m = L.play_match(player, cb.policy(n, args.seed * 2 + 2), args.games, value_ev, num_envs=n, seed=args.seed,
                     threads=args.threads, config=E.Config(dice_mode=1), obs_version=ev.obs_version, log=log)
    wall = time.time() - t0
    log(str(m))
    seats = by_seat(m)
    for k, r in seats.items():
        log(f"  moving {k}: {100 * r['raw']:.1f}% +- {100 * r['raw_se']:.1f} raw, {100 * r['adjusted']:.1f}% +- "
            f"{100 * r['adjusted_se']:.1f} luck-adjusted over {r['games']} games")
    if opp_ev is not None:
        log(f"  {100 * opp_ev.opp_rows / max(opp_ev.rows, 1):.0f}% of the search's rows were the opponent's to move [{wall:.0f}s]")
    s = m.summary()
    row = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "a": spec, "b": cb.spec, "name": args.name,
           "value": args.value, "seed": args.seed, "envs": n, "dice_mode": 1, "wall_s": round(wall, 1), "by_seat": seats, **s}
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
