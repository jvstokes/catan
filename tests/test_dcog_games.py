from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import audit as A
from catan import dcog as D
from catan import dcog_games as G
from catan import engine as E

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "dcog_synthetic_match.json.gz"


def saved_game(d: str) -> list[dict]:
    matches = D.load_matches([FIXTURE])
    for i, m in enumerate(matches):
        Path(d, f"match_{i + 1:05d}.json").write_text(json.dumps(m))
    return matches


def test_replay_reproduces_every_view():
    with tempfile.TemporaryDirectory() as d:
        matches = saved_game(d)
        rec = G.replay(d)
        again = G.replay(d)
    s = rec.sync
    assert s["batches"] == len(matches) - 1
    assert set(s["mismatch"]) <= {"phase"} and sum(s["mismatch"].values()) <= 1 and s["rows_dropped"] <= 4
    assert s["in_sync"] + sum(s["stopped"].values()) + sum(s["mismatch"].values()) == s["batches"]
    assert s["in_sync"] > 0.9 * s["batches"]
    r = rec.rows
    n = len(r["action"])
    assert n > 60 and r["vinco"].sum() > 20 and (~r["vinco"]).sum() > 20
    cfg = D.engine_config(D.DEFAULT_RULES, True)
    moves = {m.revision: m for m in _moves(matches)}
    for i in range(n):
        g = A.game_from_state(r["state"][i], cfg)
        assert g.decision == r["player"][i] and g.phase == r["phase"][i]
        mask = g.legal().astype(bool)
        assert (mask == r["mask"][i]).all() and mask.sum() >= 2 and mask[r["action"][i]]
        m = moves[int(r["revision"][i])]
        assert m.seat == r["player"][i] and bool(r["vinco"][i]) == (m.seat != rec.seat)
    assert np.all(np.diff(r["revision"]) >= 0)
    assert all(np.array_equal(r[k], again.rows[k]) for k in r)
    assert rec.finished and rec.won is not None and rec.turns > 20 and len(rec.rolls) > 20


def _moves(matches: list[dict]) -> list:
    ad = D.Adapter(None, balanced=True, strict_geometry=True, seed=0)
    for m in matches:
        ad.observe(m)
    return ad.tracker.moves


def test_ledger_and_saved_rows():
    with tempfile.TemporaryDirectory() as d:
        saved_game(d)
        rec = G.replay(d)
        row = G.ledger_row(rec)
        G.save_record(rec, d)
        rows = G.load_rows([d])
        assert G.game_dirs(Path(d).parent)
    json.dumps(row)
    assert row["finished"] and row["decisions_vinco"] == int(rec.rows["vinco"].sum()) == int(rows["vinco"].sum())
    assert row["decisions_ours"] + row["decisions_vinco"] == len(rows["action"]) and (rows["game"] == 0).all()
    assert row["first"] == (row["seat"] == 0) and row["vinco_exact"] <= row["decisions_vinco"]


def test_dev_plan():
    def mv(rev, seat, kind):
        return D.Move(revision=rev, seat=seat, kind=kind, args=[], deltas=[None, None], last_roll=None, source="event")

    vin = 1
    moves = [mv(1, vin, "buy_dev"), mv(2, vin, "end_turn"), mv(3, 0, "end_turn"),
             mv(4, vin, "buy_dev"), mv(5, vin, "play_knight"), mv(6, vin, "end_turn"), mv(7, 0, "end_turn"),
             mv(8, vin, "buy_dev"), mv(9, vin, "play_monopoly"), mv(10, vin, "buy_dev"), mv(11, vin, "end_turn")]
    plan = G.dev_plan(moves, vin, None, None, seed=0)
    assert plan.ok and plan.rev == [1, 4, 8, 10]
    assert plan.kind[0] == D.KNIGHT and plan.played_at[0] == 5
    assert plan.kind[1] == D.MONO and plan.played_at[1] == 9
    assert plan.known == [True, True, False, False] and all(0 <= k < D.NR for k in plan.kind)
    old, new, known = plan.hand(4, 2, True)
    assert old[D.KNIGHT] == 1 and new[D.MONO] == 1 and known
    old, new, known = plan.hand(5, 2, True)
    assert old.sum() == 0 and new[D.MONO] == 1
    old, new, known = plan.hand(10, 4, True)
    assert old.sum() + new.sum() == 2 and new.sum() == 2 and not known
    old, new, _ = plan.hand(10, 5, False)
    assert new.sum() == 0 and old.sum() == 2
    assert plan.bought(8) == plan.kind[2] and plan.bought(99) is None
    bad = G.dev_plan([mv(1, vin, "buy_dev"), mv(2, vin, "play_knight")], vin, None, None)
    assert not bad.ok


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
