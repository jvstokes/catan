from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dcog as D
from . import engine as E
from . import search as S

PLAY_TYPES = D.PLAYS
SYNC_KEYS = ("node_owner", "node_level", "edge_owner", "robber", "phase", "decision", "cur", "turn", "lr_holder",
             "la_holder", "last_roll", "p0_played", "p1_played", "dice_pairs_left", "dice_cards_left")


def load_dir(d: str | Path) -> list[dict]:
    matches = D.load_matches(sorted(Path(d).glob("match_*.json")))
    board, game_id = None, None
    for m in matches:
        v = m.setdefault("view", {})
        game_id = m.get("id") or v.get("id") or game_id
        m.setdefault("id", game_id)
        v.setdefault("id", game_id)
        b = v.get("board")
        if isinstance(b, dict) and "hex_positions" in b:
            board = b
        elif board is not None:
            v["board"] = dict(board) if b == "same" or b is None else {**board, **b}
            board = v["board"]
        v.setdefault("actions", [])
    return matches


def game_dirs(root: str | Path = "runs/dcog") -> list[Path]:
    ds = [p for p in Path(root).iterdir() if p.is_dir() and any(p.glob("match_*.json"))]
    return sorted(ds, key=lambda p: (p / "match_00001.json").stat().st_mtime if (p / "match_00001.json").exists() else 0)


def adapter(d: Path) -> D.Adapter:
    ad = D.Adapter(None, balanced=True, strict_geometry=True, seed=0)
    dec = d / "decisions.json"
    if dec.exists():
        ad.tracker.submitted.update({int(r): a for r, a in json.loads(dec.read_text()).items()})
    return ad


@dataclass
class DevPlan:

    rev: list[int] = field(default_factory=list)
    turn: list[int] = field(default_factory=list)
    kind: list[int] = field(default_factory=list)
    known: list[bool] = field(default_factory=list)
    played_at: list[int] = field(default_factory=list)
    ok: bool = True

    def hand(self, rev: int, turn: int, vinco_to_move: bool) -> tuple[np.ndarray, np.ndarray, bool]:
        old, new, known = np.zeros(D.NR, np.int64), np.zeros(D.NR, np.int64), True
        for r, t, k, kn, pl in zip(self.rev, self.turn, self.kind, self.known, self.played_at):
            if r > rev or 0 <= pl <= rev:
                continue
            (new if vinco_to_move and t == turn else old)[k] += 1
            known &= kn
        return old, new, known

    def bought(self, rev: int) -> int | None:
        return self.kind[self.rev.index(rev)] if rev in self.rev else None


def dev_plan(moves: list, vin: int, final_view: dict | None, tracker: D.Tracker, seed: int = 0) -> DevPlan:
    plan = DevPlan()
    turn, plays = 0, []
    for m in moves:
        if m.seat == vin and m.kind == "buy_dev":
            plan.rev.append(m.revision), plan.turn.append(turn), plan.kind.append(-1), plan.known.append(False)
            plan.played_at.append(-1)
        elif m.seat == vin and m.kind in PLAY_TYPES:
            plays.append((m.revision, turn, PLAY_TYPES[m.kind]))
        if m.kind == "end_turn":
            turn += 1
    for rev, t, kind in plays:
        for i in range(len(plan.rev)):
            if plan.kind[i] < 0 and plan.turn[i] < t and plan.rev[i] < rev:
                plan.kind[i], plan.known[i], plan.played_at[i] = kind, True, rev
                break
        else:
            plan.ok = False
    left = [i for i in range(len(plan.rev)) if plan.kind[i] < 0]
    pool = D.DEV_DECK.copy()
    n_vp = None
    if final_view is not None:
        pl = {q: D._seat_item(final_view["players"], tracker.dseat(q)) for q in (0, 1)}
        hum = 1 - vin
        ours = np.asarray(final_view.get("dev_old") or [0] * D.NR) + np.asarray(final_view.get("dev_new") or [0] * D.NR)
        played = tracker.played.copy()
        for q in (0, 1):
            played[q, D.KNIGHT] = D._int(pl[q].get("knights"))
        pool = pool - ours - played[hum] - played[vin]
        if final_view.get("winner") is not None and None not in (pl[vin].get("vp"), pl[vin].get("public_vp")):
            n_vp = max(0, D._int(pl[vin].get("vp")) - D._int(pl[vin].get("public_vp")))
    if n_vp is not None:
        for i in left[::-1][:n_vp]:
            plan.kind[i], plan.known[i] = D.VPCARD, True
            pool[D.VPCARD] -= 1
        left = [i for i in left if plan.kind[i] < 0]
        pool[D.VPCARD] = 0
    rng = np.random.default_rng(seed)
    for i in left:
        p = np.clip(pool, 0, None).astype(float)
        if p.sum() <= 0:
            p = np.ones(D.NR)
        k = int(rng.choice(D.NR, p=p / p.sum()))
        plan.kind[i] = k
        pool[k] -= 1
    return plan


@dataclass
class GameRecord:
    name: str
    match_id: str | None
    finished: bool
    won: bool | None
    seat: int
    final: dict
    turns: int
    revisions: int
    policy: str | None
    started: str | None
    site: dict | None
    rows: dict[str, np.ndarray]
    sync: dict
    notes: list[str]
    rolls: list[tuple[int, int]]

    @property
    def n_vinco(self) -> int:
        return int(self.rows["vinco"].sum())


def _flat(g: E.Game) -> np.ndarray:
    out = np.zeros(E.STATE_SIZE, np.int32)
    E.lib.game_get_state(g._h, out.ctypes.data_as(E._i32p))
    return out


def _game_from(st: dict, tracker: D.Tracker) -> E.Game:
    g = E.Game(seed=tracker.rev, config=D.engine_config(tracker.rules, True))
    g.set_state(st)
    return g


def view_state(ad: D.Adapter, plan: DevPlan) -> tuple[dict, bool, bool] | None:
    tr = ad.tracker
    try:
        st = ad.state()
    except D.DcogError:
        return None
    vin, hum = tr.vinco_seat, int(tr.human)
    old, new, known = plan.hand(tr.rev, tr.turn, st["cur"] == vin)
    hidden = int(st[f"p{vin}_dev"].sum() + st[f"p{vin}_dev_new"].sum())
    pool = (D.DEV_DECK - st[f"p{hum}_dev"] - st[f"p{hum}_dev_new"] - st[f"p{hum}_played"] - st[f"p{vin}_played"] - old - new)
    if int(old.sum() + new.sum()) == hidden and (pool >= 0).all():
        st[f"p{vin}_dev"], st[f"p{vin}_dev_new"] = old.astype(np.int32), new.astype(np.int32)
        deck = [c for c in range(D.NR) for _ in range(int(pool[c]))]
        st["deck_n"] = len(deck)
        st["deck"] = np.array(deck + [0] * (25 - len(deck)), np.int32)
    else:
        known = False
    return st, bool(tr.vinco.is_exact), bool(known and plan.ok)


def _steal(m, hum: int) -> int | None:
    d = m.deltas[hum]
    if d is None:
        return None
    d = np.asarray(d)
    nz = np.flatnonzero(d)
    return int(nz[0]) if len(nz) == 1 and abs(int(d[nz[0]])) == 1 else None


def replay(d: str | Path, seed: int = 0) -> GameRecord:
    d = Path(d)
    matches = load_dir(d)
    first = adapter(d)
    for m in matches:
        first.observe(m)
    tr0 = first.tracker
    final_view = tr0.view
    hum, vin = int(tr0.human), tr0.vinco_seat
    over = final_view is not None and final_view.get("winner") is not None
    plan = dev_plan(tr0.moves, vin, final_view if over else None, tr0, seed)

    ad = adapter(d)
    tr = ad.tracker
    rows = {k: [] for k in ("state", "mask", "action", "player", "vinco", "revision", "turn", "phase", "exact", "dev_known")}
    sync = {"batches": 0, "in_sync": 0, "stopped": {}, "mismatch": {}, "rows_dropped": 0}
    prev = None
    for match in matches:
        n0 = len(tr.moves)
        ad.observe(match)
        new = tr.moves[n0:]
        cur = view_state(ad, plan)
        if prev is not None and new:
            g, exact, dev_known, our_dev = prev
            g = g.clone()
            batch, stop = [], None
            for m in new:
                if m.args is None and m.kind not in ("roll", "end_turn", "buy_dev", "play_knight", "play_road_building"):
                    stop = f"{m.kind} with hidden content"
                    break
                try:
                    acts = ad.codec.decode({"kind": m.kind, "args": m.args or []})
                except (ValueError, IndexError, TypeError, KeyError):
                    stop = f"{m.kind} not decodable"
                    break
                for a in acts if isinstance(acts, list) else [acts]:
                    legal = g.legal().astype(bool)
                    if g.over or g.decision != m.seat or not legal[a]:
                        stop = f"{m.kind} not offered by the engine"
                        break
                    if legal.sum() >= 2:
                        batch.append((_flat(g), legal, a, m.seat, m.seat == vin, m.revision, int(g.info()[3]), g.phase, exact, dev_known))
                    codes, _ = S.chance_outcomes(g, a)
                    if len(codes) == 0:
                        g.apply(a)
                        continue
                    if a == E.A_ROLL:
                        out = m.last_roll
                    elif a == E.A_BUYDEV:
                        out = plan.bought(m.revision) if m.seat == vin else None
                        if m.seat == hum and cur is not None:
                            now = cur[0][f"p{hum}_dev"] + cur[0][f"p{hum}_dev_new"] + cur[0][f"p{hum}_played"]
                            diff = np.flatnonzero(now - our_dev > 0)
                            out = int(diff[0]) if len(diff) == 1 else None
                    else:
                        out = _steal(m, hum)
                    if out is None or not S.apply_outcome(g, a, int(out)):
                        stop = f"{m.kind} outcome unknown"
                        break
                if stop:
                    break
            sync["batches"] += 1
            if stop:
                sync["stopped"][stop] = sync["stopped"].get(stop, 0) + 1
            bad = []
            if cur is not None and not stop:
                rs = g.state()
                keys = SYNC_KEYS + (f"p{hum}_res",) + ((f"p{vin}_res",) if exact and cur[1] else ())
                bad = [k for k in keys if not np.array_equal(np.asarray(rs[k]), np.asarray(cur[0][k]))]
                for k in bad:
                    sync["mismatch"][k] = sync["mismatch"].get(k, 0) + 1
            if bad:
                sync["rows_dropped"] += len(batch)
            else:
                sync["in_sync"] += 0 if stop else 1
                for row in batch:
                    for key, v in zip(rows, row):
                        rows[key].append(v)
        if cur is None:
            prev = None
        else:
            st = cur[0]
            prev = (_game_from(st, tr), cur[1], cur[2], st[f"p{hum}_dev"] + st[f"p{hum}_dev_new"] + st[f"p{hum}_played"])
    n = len(rows["action"])
    arrays = {"state": np.array(rows["state"], np.int32).reshape(n, E.STATE_SIZE),
              "mask": np.array(rows["mask"], bool).reshape(n, E.NUM_ACTIONS),
              "action": np.array(rows["action"], np.int16), "player": np.array(rows["player"], np.int8),
              "vinco": np.array(rows["vinco"], bool), "revision": np.array(rows["revision"], np.int32),
              "turn": np.array(rows["turn"], np.int16), "phase": np.array(rows["phase"], np.int8),
              "exact": np.array(rows["exact"], bool), "dev_known": np.array(rows["dev_known"], bool)}
    sides = {}
    if final_view is not None:
        for name, q in (("ours", hum), ("vinco", vin)):
            p = D._seat_item(final_view["players"], tr.dseat(q))
            sides[name] = {k: p.get(k) for k in ("vp", "public_vp", "knights", "road_length", "longest_road", "largest_army",
                                                 "dev_cards", "resources")}
    policy = started = None
    log = d / "autoplay.log"
    if log.exists():
        lines = log.read_text().splitlines()
        started = lines[0].split(" ")[0] if lines else None
        for line in lines[:5]:
            hit = re.search(r"policy (\S+)", line)
            if hit:
                policy = hit.group(1)
    site = matches[-1].get("result") if matches and isinstance(matches[-1].get("result"), dict) else None
    won = None if not over else final_view.get("winner") == final_view.get("human")
    return GameRecord(name=d.name, match_id=tr.match_id, finished=bool(over), won=won, seat=hum, final=sides,
                      turns=int(tr.turn), revisions=int(tr.rev), policy=policy, started=started, site=site, rows=arrays,
                      sync=sync, notes=list(tr.notes), rolls=[(int(p), int(t)) for p, t in tr.rolls])


def ledger_row(rec: GameRecord) -> dict:
    r = rec.rows
    return {"game": rec.name, "match_id": rec.match_id, "started": rec.started, "policy": rec.policy,
            "finished": rec.finished, "won": rec.won, "seat": rec.seat, "first": rec.seat == 0,
            "vp_ours": (rec.final.get("ours") or {}).get("vp"), "vp_vinco": (rec.final.get("vinco") or {}).get("vp"),
            "final": rec.final, "turns": rec.turns, "revisions": rec.revisions, "rolls": len(rec.rolls), "site": rec.site,
            "decisions_ours": int((~r["vinco"]).sum()), "decisions_vinco": int(r["vinco"].sum()),
            "vinco_exact": int((r["vinco"] & r["exact"] & r["dev_known"]).sum()), "sync": rec.sync, "notes": rec.notes}


def save_record(rec: GameRecord, d: str | Path) -> Path:
    p = Path(d) / "record.npz"
    np.savez_compressed(p, **rec.rows)
    return p


def load_rows(dirs: list[str | Path]) -> dict[str, np.ndarray]:
    parts = []
    for i, d in enumerate(dirs):
        p = Path(d) / "record.npz"
        if p.exists():
            with np.load(p) as z:
                a = {k: z[k] for k in z.files}
            a["game"] = np.full(len(a["action"]), i, np.int32)
            parts.append(a)
    if not parts:
        raise FileNotFoundError("no record.npz found; run scripts/dcog_games.py index first")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
