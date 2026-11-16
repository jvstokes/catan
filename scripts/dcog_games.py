from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from catan import audit as A
from catan import dcog as D
from catan import dcog_games as G
from catan import engine as E
from catan import luck as L
from catan import search as S

LEDGER = "games.jsonl"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmd_index(args):
    root = Path(args.root)
    dirs = [Path(d) for d in args.dirs] or G.game_dirs(root)
    ev = None
    if not args.no_luck:
        import dcog_luck

        ev = S.load_evaluator(args.value)
    dirs = [d for d in dirs if any(d.glob("match_*.json"))]
    rows = []
    for d in dirs:
        files = sorted(d.glob("match_*.json"))
        key = {"files": len(files), "mtime": max(f.stat().st_mtime for f in files), "value": None if args.no_luck else args.value}
        cache = d / "ledger_row.json"
        row = None
        if cache.exists() and (d / "record.npz").exists() and not args.rebuild:
            saved = json.loads(cache.read_text())
            row = saved["row"] if saved.get("key") == key else None
        if row is None:
            rec = G.replay(d)
            G.save_record(rec, d)
            row = G.ledger_row(rec)
            row["dir"] = str(d)
            if ev is not None and rec.finished:
                r = dcog_luck.analyze(d, ev)
                row["dice_luck_ours"] = sum(x["luck"] for x in r["lucks"] if x["ours"]) / 2
                row["dice_luck_vinco"] = sum(x["luck"] for x in r["lucks"] if not x["ours"]) / 2
                row["dice_luck_var"] = sum(x["var"] for x in r["lucks"]) / 4
                row["rolls_priced"] = len(r["lucks"])
            cache.write_text(json.dumps({"key": key, "row": row}))
        rows.append(row)
        s = row["sync"]
        res = "unfinished" if not row["finished"] else ("won " if row["won"] else "lost")
        luck = (f" | dice luck {row['dice_luck_ours'] + row['dice_luck_vinco']:+.2f}" if "dice_luck_ours" in row else "")
        print(f"{row['game']:12s} {res} as seat {row['seat']} {row['vp_ours']}-{row['vp_vinco']} in {row['turns']} turns | decisions ours "
              f"{row['decisions_ours']:3d} VINCO {row['decisions_vinco']:3d} ({row['vinco_exact']} exact) | replayed "
              f"{s['in_sync']}/{s['batches']} batches{luck} | {row['policy'] or 'by hand'}")
    out = root / LEDGER
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(out)
    done = [r for r in rows if r["finished"]]
    if not done:
        return
    w = sum(r["won"] for r in done)
    print(f"\n{len(rows)} games in {out} ({len(done)} finished): {w}-{len(done) - w}")
    for first in (True, False):
        g = [r for r in done if r["first"] == first]
        if g:
            print(f"  moving {'first' if first else 'second'}: {sum(r['won'] for r in g)}-{len(g) - sum(r['won'] for r in g)}")
    if all("dice_luck_ours" in r for r in done) and len(done) > 1:
        score = np.array([float(r["won"]) for r in done])
        luck = np.array([r["dice_luck_ours"] + r["dice_luck_vinco"] for r in done])
        (raw, rs), (adj, as_) = L.mean_se(score), L.mean_se(score - luck)
        print(f"  win rate {100 * raw:.1f}% +- {100 * rs:.1f}; with the dice luck taken out {100 * adj:.1f}% +- {100 * as_:.1f}")
    bad = {k: sum(r["sync"]["mismatch"].get(k, 0) for r in rows) for r in rows for k in r["sync"]["mismatch"]}
    stopped: dict[str, int] = {}
    for r in rows:
        for k, v in r["sync"]["stopped"].items():
            stopped[k] = stopped.get(k, 0) + v
    print(f"  VINCO decisions recorded: {sum(r['decisions_vinco'] for r in rows)} ({sum(r['vinco_exact'] for r in rows)} with its "
          f"hand exactly known); batches cut short: {json.dumps(stopped)}; positions out of sync: {json.dumps(bad) if bad else 'none'}")


def stats(sel: np.ndarray, hit: np.ndarray, logp: np.ndarray, uniform: np.ndarray) -> dict:
    n = int(sel.sum())
    if not n:
        return {"n": 0}
    return {"n": n, "top1": float(hit[sel].mean()), "logp": float(logp[sel].mean()), "uniform_logp": float(uniform[sel].mean()),
            "prob": float(np.exp(logp[sel]).mean())}


def cmd_moves(args):
    root = Path(args.root)
    dirs = [Path(d) for d in args.dirs] or G.game_dirs(root)
    rows = G.load_rows(dirs)
    cfg = D.engine_config(D.DEFAULT_RULES, True)
    ev = S.load_evaluator(args.ckpt)
    n = len(rows["action"])
    games = [A.game_from_state(s, cfg) for s in rows["state"]]
    obs = np.stack([g.obs(version=ev.obs_version) for g in games])
    logits, values = A.net_forward(ev, obs)
    m = rows["mask"]
    p = A.masked_softmax(logits.astype(np.float64), m)
    act = rows["action"].astype(np.int64)
    idx = np.arange(n)
    raw = np.where(m, logits, -np.inf).argmax(1)
    hit = raw == act
    logp = np.log(np.clip(p[idx, act], 1e-12, 1))
    uniform = -np.log(m.sum(1))
    vin = rows["vinco"]
    good = rows["exact"] & rows["dev_known"]
    fam = np.array([A.action_family(int(a)) for a in act])
    phase = np.array([E.PHASES[int(x)] for x in rows["phase"]])
    out = {"ckpt": args.ckpt, "games": len(dirs), "sets": {}}
    print(f"{args.ckpt} on {len(dirs)} games: argmax = the move played, mean probability of the move played (uniform over legal moves)")
    for name, sel in (("VINCO (hand exactly known)", vin & good), ("VINCO (all recorded)", vin), ("ours (search 2048)", ~vin)):
        s = stats(sel, hit, logp, uniform)
        out["sets"][name] = {"all": s, "phase": {}, "family": {}}
        print(f"\n{name}: {s['n']} decisions, argmax {100 * s['top1']:.1f}%, probability {100 * s['prob']:.1f}% "
              f"(log {s['logp']:.3f}, uniform {s['uniform_logp']:.3f})")
        for key, col in (("phase", phase), ("family", fam)):
            for v in sorted(set(col[sel]), key=lambda v: -int((sel & (col == v)).sum())):
                t = stats(sel & (col == v), hit, logp, uniform)
                out["sets"][name][key][v] = t
                if t["n"] >= 15:
                    print(f"    {key:6s} {v:14s} n {t['n']:4d}  argmax {100 * t['top1']:5.1f}%  probability {100 * t['prob']:5.1f}%")
    if args.search:
        sel = np.flatnonzero(vin & good)
        scfg = S.SearchConfig(sims=args.search, seed=args.seed, obs_version=ev.obs_version)
        res = A.run_searches(ev, [games[i] for i in sel], scfg, batch=args.batch, log=log, label="search")
        best = np.array([r["action"] for r in res])
        played, rawa = act[sel], raw[sel]
        loss = {}
        for label, other in (("vinco", played), ("raw", rawa)):
            differ = np.flatnonzero(other != best)
            duel = A.run_searches(ev, [games[sel[j]] for j in differ], replace(scfg, sims=args.duel, gumbel_m=2, seed=args.seed + 1),
                                  batch=args.batch, restrict=[[int(other[j]), int(best[j])] for j in differ], log=log,
                                  label=f"duel {label}")
            gap = np.zeros(len(sel))
            for j, d in zip(differ, duel):
                q = np.asarray(d["q"], np.float64)
                gap[j] = q[best[j]] - q[other[j]]
            loss[label] = gap
        g_of = rows["game"][sel]
        ng = len(np.unique(g_of))
        ph, fm = phase[sel], fam[sel]
        print(f"\nSearch {args.search} of {args.ckpt} at {len(sel)} VINCO decisions ({ng} games), duels at {args.duel}: value given up "
              "against the search's move, in win-probability points (the net's own value judges)")
        out["search"] = {"sims": args.search, "duel": args.duel, "n": int(len(sel)), "games": int(ng), "who": {}}
        for label, other in (("vinco", played), ("raw", rawa)):
            gap = loss[label] / 2
            per_game = np.array([gap[g_of == k].sum() for k in np.unique(g_of)])
            name = "VINCO's move" if label == "vinco" else "raw argmax in VINCO's seat"
            row = {"agree": float((other == best).mean()), "per_decision": float(gap.mean()),
                   "per_decision_se": float(gap.std(ddof=1) / math.sqrt(len(gap))), "per_game": float(per_game.mean()),
                   "per_game_se": float(per_game.std(ddof=1) / math.sqrt(ng)), "phase": {}, "family": {}}
            print(f"  {name:27s}: the search's move {100 * row['agree']:.1f}% of the time; gives up {100 * row['per_decision']:.2f} +- "
                  f"{100 * row['per_decision_se']:.2f} points per decision, {100 * row['per_game']:.1f} +- {100 * row['per_game_se']:.1f} per game")
            for key, col in (("phase", ph), ("family", fm)):
                for v in sorted(set(col), key=lambda v: -float(gap[col == v].sum())):
                    s = col == v
                    row[key][v] = {"n": int(s.sum()), "agree": float((other[s] == best[s]).mean()), "per_decision": float(gap[s].mean()),
                                   "share": float(gap[s].sum() / gap.sum()) if gap.sum() else 0.0}
                    if s.sum() >= 15 and label == "vinco":
                        print(f"      {key:6s} {v:14s} n {int(s.sum()):4d}  agrees {100 * row[key][v]['agree']:5.1f}%  gives up "
                              f"{100 * row[key][v]['per_decision']:5.2f} per decision ({100 * row[key][v]['share']:4.0f}% of the total)")
            out["search"]["who"][label] = row
    path = root / "vinco_moves.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\n-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="rebuild the ledger and the per-game records")
    i.add_argument("dirs", nargs="*", help="game directories (default: every game under --root)")
    i.add_argument("--root", default="runs/dcog")
    i.add_argument("--value", default="weights/catan.safetensors", help="checkpoint whose value prices the dice luck")
    i.add_argument("--no-luck", action="store_true")
    i.add_argument("--rebuild", action="store_true", help="replay every game again (default: only new or changed ones)")
    m = sub.add_parser("moves", help="how a net reads VINCO's recorded moves")
    m.add_argument("dirs", nargs="*")
    m.add_argument("--root", default="runs/dcog")
    m.add_argument("--ckpt", default="weights/catan.safetensors")
    m.add_argument("--search", type=int, default=0, help="simulations of a search at every VINCO decision (0: skip)")
    m.add_argument("--duel", type=int, default=1024, help="simulations of each two-move duel")
    m.add_argument("--batch", type=int, default=128)
    m.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"index": cmd_index, "moves": cmd_moves}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
