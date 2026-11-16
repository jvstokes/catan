from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import azero as Z
from catan import distill as D
from catan.search import load_evaluator

T0 = time.time()


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def add_fields(ap, cls, skip=()):
    defaults = cls()
    for f in fields(cls):
        if f.name in skip:
            continue
        v = getattr(defaults, f.name)
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(v), default=v)


def cmd_generate(args):
    ckpt = D.resolve_checkpoint(args.ckpt)
    cfg = Z.GenConfig(**{f.name: getattr(args, f.name) for f in fields(Z.GenConfig)})
    ev = load_evaluator(str(ckpt))
    meta = {"ckpt": D.checkpoint_info(ckpt)}
    out = Path(args.out)
    log(f"generate: {args.games} games into {out} ({Z.games_written(out) if out.exists() else 0} written), "
        f"{cfg.sims} sims, opponent {cfg.opponent or '-'} x {cfg.opponent_frac}")
    res = Z.generate(ev, args.games, out, cfg, seed=args.seed, meta=meta, log=log)
    log(f"generate: {json.dumps(res)}")
    log(json.dumps(Z.game_summary([out]), indent=1))


def cmd_train(args):
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists (pass --overwrite)")
    ckpt = D.resolve_checkpoint(args.ckpt)
    cfg = Z.TrainConfig(**{f.name: getattr(args, f.name) for f in fields(Z.TrainConfig)})
    lams = sorted({cfg.lam, 1.0})
    rows = Z.load_rows(args.data, lams, keep_setup=args.keep_setup, keep_other=args.keep_other, luck=cfg.luck,
                       seed=args.seed)
    held = Z.heldout_mask(rows["gkey"], args.holdout)
    data = {k: v[~held] for k, v in rows.items()}
    val = {k: v[held] for k, v in rows.items()}
    del rows
    if args.val_rows and len(val["z"]) > args.val_rows:
        pick = np.sort(np.random.default_rng(1).choice(len(val["z"]), args.val_rows, replace=False))
        val = {k: v[pick] for k, v in val.items()}
    log(f"train: {len(data['z'])} rows from {len(np.unique(data['gkey']))} games, {len(val['z'])} held out "
        f"({len(np.unique(val['gkey']))} games); lam {cfg.lam}{' luck-adjusted' if cfg.luck else ''}, tau {cfg.tau}, "
        f"value_coef {cfg.value_coef}, anchor {cfg.anchor_coef}, lr {cfg.lr}, {cfg.epochs} epochs")
    model, info = D.load_model(ckpt)
    groups = Z.load_mc_groups(args.mc) if args.mc else None
    hist_path = Path(str(out) + ".history.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text("")

    def on_eval(row):
        with open(hist_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    res = Z.train(model, data, val, cfg, mc_groups=groups, log=log, on_eval=on_eval)
    best = next(r for r in res["history"] if r["step"] == res["best_step"])
    D.save_checkpoint(model, out, info, {"azero": {
        "base": D.checkpoint_info(ckpt), "data": [str(d) for d in args.data], "config": asdict(cfg),
        "keep_setup": args.keep_setup, "keep_other": args.keep_other, "holdout": args.holdout,
        "n_train": int(len(data["z"])), "n_val": int(len(val["z"])), "steps": res["steps"],
        "best_step": res["best_step"], "val": best["val"], "mc": best.get("mc"), "start_val": res["history"][0]["val"],
        "start_mc": res["history"][0].get("mc"), "commit": D.git_commit(), "created": D.now()}})
    log(f"train: kept step {res['best_step']} of {res['steps']} (objective {best['val']['objective']:.4f}, start "
        f"{res['history'][0]['val']['objective']:.4f}) -> {out} [{res['wall_s']:.0f}s]")


def cmd_summary(args):
    print(json.dumps(Z.game_summary(args.data), indent=1))
    if args.targets:
        lams = [float(x) for x in args.targets.split(",")]
        rows = Z.load_rows(args.data, lams, keep_other=args.keep_other, luck=args.luck)
        z = 2.0 * rows["z"] - 1.0
        print("target statistics (rows; corr with the outcome, sd, by stage):")
        for name, s in Z.stages(rows["phase"], rows["turn"]).items():
            parts = [f"{name:7s} n {int(s.sum()):8d}", f"value corr {np.corrcoef(rows['value'][s], z[s])[0, 1]:.3f}",
                     f"b corr {np.corrcoef(rows['b'][s], z[s])[0, 1]:.3f}"]
            for lam in lams:
                g = rows[f"G{lam:g}"][s]
                parts.append(f"G{lam:g} corr {np.corrcoef(g, z[s])[0, 1]:.3f} sd {g.std():.3f}")
            print("  " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="search games into npz shards")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--games", type=int, required=True)
    g.add_argument("--seed", type=int, default=0)
    add_fields(g, Z.GenConfig)
    t = sub.add_parser("train", help="policy and value on game shards")
    t.add_argument("--ckpt", required=True, help="starting checkpoint")
    t.add_argument("--data", nargs="+", required=True, help="game directories")
    t.add_argument("--out", required=True)
    t.add_argument("--mc", default="", help="mc_groups.npz of a scripts/value_train.py run")
    t.add_argument("--keep-setup", type=float, default=1.0)
    t.add_argument("--keep-other", type=float, default=0.5)
    t.add_argument("--holdout", type=int, default=20, help="hold out one game in this many")
    t.add_argument("--val-rows", type=int, default=60000)
    t.add_argument("--overwrite", action="store_true")
    add_fields(t, Z.TrainConfig)
    s = sub.add_parser("summary", help="game results and value-target statistics")
    s.add_argument("--data", nargs="+", required=True)
    s.add_argument("--targets", default="", help="lams to tabulate, e.g. 1,0.99,0.97")
    s.add_argument("--keep-other", type=float, default=0.25)
    s.add_argument("--luck", action="store_true", help="luck-adjusted targets")
    args = ap.parse_args()
    {"generate": cmd_generate, "train": cmd_train, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
