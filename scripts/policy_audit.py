from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from catan import audit as A
from catan import engine as E
from catan import search as S


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=7"], cwd=REPO,
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def build_report(records: list[dict], games: list[E.Game], header: dict, sampling: dict, top: int,
                 n_examples: int) -> dict:
    n_games = sampling["games"]
    tables = {by: A.summarize(records, by, n_games) for by in ("phase", "raw_type", "search_type", "context")}
    picks = A.pick_examples(records, "raw_type", A.top_categories(tables["raw_type"], top), n_examples)
    return {
        "format": "catan-vinco/policy-audit",
        "version": 1,
        "header": header,
        "sampling": sampling,
        "overall": A.overall(records, n_games),
        "tables": tables,
        "confusion": A.confusion(records, n_games, top=15),
        "families": {p: A.family_rates(records, p) for p in A.CHOICE_PHASES},
        "bias_fit": {p: A.fit_family_bias(records, p) for p in A.CHOICE_PHASES},
        "examples": {c: [A.example(records[i], games[i], c) for i in ids] for c, ids in picks.items()},
    }


def write_report(report: dict, records: list[dict] | None, out: Path):
    if records is not None:
        report["records"] = records
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(A.jsonable(report), separators=(",", ":"), allow_nan=False))
    os.replace(tmp, out)
    md = A.to_markdown(report)
    out.with_suffix(".md").write_text(md)
    print()
    print(md)
    print(f"wrote {out} and {out.with_suffix('.md')}", flush=True)


def rebuild(path: Path, args):
    report = json.loads(path.read_text())
    records = report.get("records")
    if not records:
        raise SystemExit(f"{path} has no records (written with --no-records)")
    cfg = E.Config(dice_mode=report["sampling"].get("dice_mode", 1))
    games = [A.game_from_state(r["state"], cfg) for r in records]
    new = build_report(records, games, report["header"], report["sampling"], args.top_categories, args.examples)
    write_report(new, records, Path(args.out) if args.out else path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="checkpoint file, or a run dir (its latest checkpoint)")
    ap.add_argument("--rebuild", default="", help="re-tabulate this report from its records instead of auditing")
    ap.add_argument("--sims", type=int, default=2048)
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--games", type=int, default=1000, help="self-play games the positions are drawn from")
    ap.add_argument("--alloc", choices=["equal", "sqrt", "prop"], default="equal",
                    help="positions per context: equal shares, or by sqrt of / proportional to frequency")
    ap.add_argument("--verify-sims", type=int, default=None,
                    help="duel budget per disagreement, split evenly between the two actions (default --sims; 0 skips)")
    ap.add_argument("--verify-chance-sampled", type=int, default=1,
                    help="duels sample chance outcomes (1) or use the quasi-random order of the main search (0)")
    ap.add_argument("--batch", type=int, default=128, help="searches run in lockstep")
    ap.add_argument("--threads", type=int, default=2, help="search tree threads")
    ap.add_argument("--num-envs", type=int, default=256, help="self-play envs")
    ap.add_argument("--env-threads", type=int, default=4)
    ap.add_argument("--gumbel-m", type=int, default=16)
    ap.add_argument("--gumbel-scale", type=float, default=0.0, help="root Gumbel noise (1.0 = play/training setting)")
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--dets", type=int, default=4)
    ap.add_argument("--pending", type=int, default=16)
    ap.add_argument("--dice-mode", type=int, default=1, help="0 2d6, 1 balanced (Colonist), 2 random per game")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-categories", type=int, default=5, help="categories that get examples")
    ap.add_argument("--examples", type=int, default=10, help="examples per top category")
    ap.add_argument("--out", default="", help="report path (default runs/audits/<run>_<ckpt>_<sims>.json)")
    ap.add_argument("--no-records", action="store_true", help="leave per-position records out of the JSON")
    args = ap.parse_args()
    if args.rebuild:
        return rebuild(Path(args.rebuild), args)
    if not args.ckpt:
        ap.error("--ckpt is required (or --rebuild)")

    t_start = time.perf_counter()
    ckpt = S.latest_checkpoint(args.ckpt) if os.path.isdir(args.ckpt) else args.ckpt
    with open(ckpt + ".json") as f:
        meta = json.load(f)
    path = Path(ckpt).resolve()
    name = f"{path.parent.name}_{path.name.split('.')[0]}"
    out = Path(args.out) if args.out else REPO / "runs" / "audits" / f"{name}_{args.sims}.json"
    ev = S.load_evaluator(ckpt)
    env_cfg = E.Config(dice_mode=args.dice_mode)
    verify_sims = args.sims if args.verify_sims is None else args.verify_sims
    log = lambda msg: print(msg, flush=True)
    log(f"checkpoint {ckpt} (iter {meta.get('iter')}, {meta.get('params')} params, obs v{ev.obs_version}) -> {out}")

    t = time.perf_counter()
    positions, sampling = A.sample_positions(
        ev, args.positions, args.games, seed=args.seed, config=env_cfg, num_envs=args.num_envs,
        threads=args.env_threads, alloc=args.alloc, log=log,
    )
    sampling["dice_mode"] = args.dice_mode
    t_sample = time.perf_counter() - t
    log(f"sampled {len(positions)} positions from {sampling['games']} games ({sampling['decisions']} decisions) "
        f"in {t_sample:.0f}s: " + ", ".join(f"{k} {v['selected']}/{v['population']}" for k, v in sampling["strata"].items()))
    games = [A.game_from_state(p["state"], env_cfg) for p in positions]
    logits, values = A.net_forward(ev, np.stack([g.obs(version=ev.obs_version) for g in games]))

    cfg = S.SearchConfig(
        sims=args.sims, gumbel=1, gumbel_m=args.gumbel_m, gumbel_scale=args.gumbel_scale, c_puct=args.c_puct,
        dets=args.dets, pending=args.pending, threads=args.threads, seed=args.seed, obs_version=ev.obs_version,
    )
    t = time.perf_counter()
    results = A.run_searches(ev, games, cfg, batch=args.batch, log=log)
    t_search = time.perf_counter() - t
    sims_total = sum(r["sims"] for r in results)
    log(f"searched {len(results)} positions in {t_search:.0f}s ({sims_total / max(t_search, 1e-9):.0f} sims/s)")

    raw = []
    for i, g in enumerate(games):
        legal = g.legal_actions()
        raw.append(int(legal[np.argmax(logits[i, legal])]))
    dis = [i for i, r in enumerate(results) if int(r["action"]) != raw[i]]
    duel_cfg = replace(cfg, sims=verify_sims, gumbel_m=2, gumbel_scale=0.0, seed=args.seed + 7919,
                       chance_sampled=args.verify_chance_sampled)
    duels: dict[int, dict] = {}
    t = time.perf_counter()
    if verify_sims > 0 and dis:
        pairs = [(raw[i], int(results[i]["action"])) for i in dis]
        res = A.run_searches(ev, [games[i] for i in dis], duel_cfg, batch=args.batch, restrict=pairs, log=log,
                             label="duels")
        duels = dict(zip(dis, res))
    t_verify = time.perf_counter() - t

    records = A.build_records(positions, games, logits, values, results, duels)
    moved = sum(r["context"] != A.decision_context(g.legal(), g.phase) for r, g in zip(records, games))
    assert moved == 0, f"{moved} positions changed context through the state round trip"
    header = {
        "ckpt": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
        "ckpt_name": name,
        "iter": meta.get("iter"),
        "params": meta.get("params"),
        "kind": meta.get("kind"),
        "obs_version": ev.obs_version,
        "sims": args.sims,
        "search": asdict(cfg),
        "verify": asdict(duel_cfg) if verify_sims > 0 else None,
        "search_desc": f"{args.sims} sims, Gumbel root m={args.gumbel_m} scale={args.gumbel_scale:g}, "
                       f"{args.dets} worlds, c_puct {args.c_puct:g}",
        "verify_desc": (f"{verify_sims} sims split between the two actions on {len(dis)} disagreements"
                        + (", sampled chance outcomes" if args.verify_chance_sampled else ""))
                       if verify_sims > 0 else "off",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "timing": {"sample_s": round(t_sample, 1), "search_s": round(t_search, 1), "verify_s": round(t_verify, 1),
                   "sims_per_s": round(sims_total / max(t_search, 1e-9))},
    }
    report = build_report(records, games, header, sampling, args.top_categories, args.examples)
    header["wall_s"] = round(time.perf_counter() - t_start, 1)
    write_report(report, None if args.no_records else records, out)


if __name__ == "__main__":
    main()
