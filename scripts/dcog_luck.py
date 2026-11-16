from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from catan import dcog as D
from catan.dcog_games import adapter, load_dir
from catan import engine as E
from catan import luck as L
from catan import search as S

SETUP = ("setup_settle", "setup_road")
PAD = 16


def values(ev, games: list[E.Game], us: int) -> np.ndarray:
    out = np.zeros(len(games))
    x = np.zeros((PAD, ev.obs_dim), np.float32)
    idx, sign = [], []
    for i, g in enumerate(games):
        if g.over:
            out[i] = 0.0 if g.winner < 0 else (1.0 if g.winner == us else -1.0)
            continue
        x[len(idx)] = g.obs(version=ev.obs_version)
        idx.append(i)
        sign.append(1.0 if g.decision == us else -1.0)
    if idx:
        _, v = ev(x, None, len(idx))
        out[idx] = np.array(sign) * v[: len(idx)]
    return out


def roll_table(ev, g: E.Game, us: int) -> dict | None:
    codes, probs = S.chance_outcomes(g, E.A_ROLL)
    if len(codes) < 2:
        return None
    after = []
    for c in codes:
        h = g.clone()
        if not S.apply_outcome(h, E.A_ROLL, int(c)):
            return None
        after.append(h)
    v = values(ev, after, us)
    mean = float(probs @ v)
    return {"v": {int(c): float(x) for c, x in zip(codes, v)}, "mean": mean, "var": float(probs @ (v - mean) ** 2)}


def analyze(d: Path, ev) -> dict:
    matches = load_dir(d)
    ad = adapter(d)
    dec_path = d / "decisions.json"
    dec = json.loads(dec_path.read_text()) if dec_path.exists() else {}
    rows, pending, lucks = [], [], []
    seen, us = 0, None
    for m in matches:
        ad.observe(m)
        tr = ad.tracker
        for p, total in tr.rolls[seen:]:
            for k, it in enumerate(pending):
                if it["p"] == p:
                    if total in it["v"]:
                        lucks.append({"ours": p == us, "luck": it["v"][total] - it["mean"], "var": it["var"], "turn": it["turn"]})
                    pending.pop(k)
                    break
        seen = len(tr.rolls)
        if not ad.is_my_decision():
            continue
        view = ad.view
        us = tr.eseat(tr.human)
        try:
            g = ad.game()
        except D.DcogError:
            continue
        if g.over or g.decision != us:
            continue
        act = dec.get(str(int(view["revision"]) + 1))
        kind = act["kind"] if act else None
        rows.append({"rev": int(view["revision"]), "turn": int(tr.turn), "phase": view["phase"],
                     "v": float(values(ev, [g], us)[0]), "exact": bool(tr.vinco.is_exact)})
        table = None
        if kind == "roll":
            table, roller, turn = roll_table(ev, g, us), us, int(tr.turn)
        elif kind == "end_turn":
            h = g.clone()
            h.apply(E.A_END)
            if not h.over and h.decision != us and E.PHASES[h.phase] == "pre_roll":
                table, roller, turn = roll_table(ev, h, us), 1 - us, int(tr.turn) + 1
        if table:
            pending.append({**table, "p": roller, "turn": turn})
    last = matches[-1]["view"]
    return {"name": d.name, "won": last.get("winner") is not None and last.get("winner") == last.get("human"),
            "finished": last.get("winner") is not None, "seat": us, "rows": rows, "lucks": lucks,
            "rolls": len(ad.tracker.rolls), "loglik": dict(ad.tracker.loglik), "notes": ad.tracker.summary().get("notes", [])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="saved game directories")
    ap.add_argument("--value", default="weights/catan.safetensors", help="checkpoint whose value prices the luck")
    ap.add_argument("--out", default="", help="write the per-game results as JSON")
    args = ap.parse_args()
    ev = S.load_evaluator(args.value)
    games = []
    for d in args.dirs:
        r = analyze(Path(d), ev)
        if not r["finished"] or not r["rows"]:
            print(f"{r['name']:12s} skipped (unfinished or no decisions of ours)")
            continue
        games.append(r)
        main_rows = [x for x in r["rows"] if x["phase"] not in SETUP]

        def at(turn):
            c = [x for x in main_rows if x["turn"] >= turn]
            return f"{(c[0]['v'] + 1) / 2:.2f}" if c else "  - "

        ours = sum(x["luck"] for x in r["lucks"] if x["ours"]) / 2
        theirs = sum(x["luck"] for x in r["lucks"] if not x["ours"]) / 2
        r["luck"] = ours + theirs
        r["pred_var"] = sum(x["var"] for x in r["lucks"]) / 4
        print(f"{r['name']:12s} {'won ' if r['won'] else 'lost'} seat {r['seat']} | P(win) after setup {at(0)} turn 20 {at(20)} "
              f"40 {at(40)} 60 {at(60)} | dice luck ours {ours:+.2f} VINCO's {theirs:+.2f} ({len(r['lucks'])}/{r['rolls']} rolls) "
              f"| VINCO hand inexact at {np.mean([not x['exact'] for x in r['rows']]):.0%} of decisions")
    if len(games) < 2:
        return
    score = np.array([1.0 if r["won"] else 0.0 for r in games])
    luck = np.array([r["luck"] for r in games])
    m = L.LuckMatch(score=score, luck=luck, pred_var=np.array([r["pred_var"] for r in games]),
                    a_first=np.array([r["seat"] == 0 for r in games]), vp_a=np.zeros(len(games)), vp_b=np.zeros(len(games)),
                    turns=np.zeros(len(games)), events={})
    (raw, raw_se), (adj, adj_se) = m.raw(), m.adjusted()
    per_roll = np.array([x["luck"] for r in games for x in r["lucks"]])
    var = np.array([x["var"] for r in games for x in r["lucks"]])
    print(f"\n{len(games)} games: raw {100 * raw:.1f}% +- {100 * raw_se:.1f}, dice-luck-adjusted {100 * adj:.1f}% +- {100 * adj_se:.1f} "
          f"(standard errors; mean dice luck {100 * luck.mean():+.1f} points per game)")
    print(f"rolls: {len(per_roll)} priced, observed / predicted variance {(per_roll ** 2).sum() / var.sum():.2f}, "
          f"z of the summed luck {per_roll.sum() / math.sqrt(var.sum()):+.2f}; balanced dice over 2d6 "
          f"{sum(r['loglik']['balanced'] - r['loglik']['2d6'] for r in games):+.0f} nats")
    for seat in (0, 1):
        s = m.a_first == (seat == 0)
        if s.sum() > 1:
            a, se = L.mean_se((score - luck)[s])
            print(f"  as seat {seat}: {int(s.sum())} games, raw {100 * score[s].mean():.0f}%, adjusted {100 * a:.0f}% +- {100 * se:.0f}")
    print(f"dice luck per game: wins {100 * luck[score == 1].mean():+.0f} points, losses {100 * luck[score == 0].mean():+.0f}"
          if 0 < score.sum() < len(score) else "")
    print("With this few games the standard error of the adjusted rate is itself rough: on 2,000 games against another net one "
          "luck-adjusted game was worth 1.7 raw games (se x 0.77), so read its se as no better than 0.77 x the raw one.")
    if args.out:
        Path(args.out).write_text(json.dumps([{k: v for k, v in r.items() if k != "rows"} | {"rows": r["rows"]} for r in games]))


if __name__ == "__main__":
    sys.exit(main())
