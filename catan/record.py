from __future__ import annotations

import dataclasses
import functools
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import engine as E
from .players import Player, load_player

FORMAT = "catan-vinco/game-record"
VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GAMES_DIR = REPO_ROOT / "runs" / "games"
DESERT, GENERIC_PORT = 5, 5


class IllegalActionError(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def _topology() -> dict:
    return {k: v.copy() for k, v in E.topology().items()}


@functools.lru_cache(maxsize=1)
def _commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=7"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else None


def _xy(v) -> list[float]:
    return [round(float(v[0]), 4) + 0.0, round(float(v[1]), 4) + 0.0]


def board_from_state(st: dict) -> dict:
    topo = _topology()
    tiles = []
    for t in range(E.NUM_TILES):
        res = int(st["tile_res"][t])
        x, y = _xy(topo["tile_xy"][t])
        tiles.append(
            {
                "resource": "desert" if res == DESERT else E.RESOURCES[res],
                "number": int(st["tile_num"][t]) or None,
                "x": x,
                "y": y,
                "nodes": [int(n) for n in topo["tile_nodes"][t]],
            }
        )
    node_port = st["node_port"]
    ports, used = [], set()
    for e in topo["coast"]:
        a, b = (int(n) for n in topo["edge_nodes"][e])
        kind = int(node_port[a])
        if kind < 0 or kind != int(node_port[b]) or a in used or b in used:
            continue
        used.update((a, b))
        ports.append(
            {
                "edge": int(e),
                "nodes": [a, b],
                "type": "generic" if kind == GENERIC_PORT else E.RESOURCES[kind],
                "ratio": 3 if kind == GENERIC_PORT else 2,
            }
        )
    return {
        "tiles": tiles,
        "nodes": [_xy(v) for v in topo["node_xy"]],
        "edges": [[int(a), int(b)] for a, b in topo["edge_nodes"]],
        "coast": [int(e) for e in topo["coast"]],
        "ports": ports,
        "robber": int(st["robber"]),
    }


def snapshot(game: E.Game, st: dict | None = None) -> dict:
    st = game.state() if st is None else st
    nodes = "".join(
        "." if o < 0 else ("ab" if lv == 1 else "AB")[o] for o, lv in zip(st["node_owner"], st["node_level"])
    )
    edges = "".join("." if o < 0 else "ab"[o] for o in st["edge_owner"])
    return {
        "nodes": nodes,
        "edges": edges,
        "robber": int(st["robber"]),
        "phase": int(st["phase"]),
        "cur": int(st["cur"]),
        "turn": int(st["turn"]),
        "lr": int(st["lr_holder"]),
        "la": int(st["la_holder"]),
        "bank": st["bank"].tolist(),
        "deck_n": int(st["deck_n"]),
        "res": [st["p0_res"].tolist(), st["p1_res"].tolist()],
        "dev": [st["p0_dev"].tolist(), st["p1_dev"].tolist()],
        "dev_new": [st["p0_dev_new"].tolist(), st["p1_dev_new"].tolist()],
        "played": [st["p0_played"].tolist(), st["p1_played"].tolist()],
        "road_len": [int(st["p0_road_len"]), int(st["p1_road_len"])],
        "vp": [game.public_vp(0), game.public_vp(1)],
        "total_vp": [game.total_vp(0), game.total_vp(1)],
    }


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return _jsonable(x.tolist())
    if isinstance(x, float):
        return round(x, 6)
    return x


def clean_annotation(ann: dict | None) -> dict | None:
    if not ann:
        return None
    if not isinstance(ann, dict):
        raise TypeError(f"annotation must be a dict, got {type(ann).__name__}")
    out = _jsonable(ann)
    if out.get("value") is not None:
        out["value"] = round(min(1.0, max(-1.0, float(out["value"]))), 4)
    if out.get("top") is not None:
        top = [[str(name), round(float(prob), 4)] for name, prob in out["top"]]
        top.sort(key=lambda x: -x[1])
        out["top"] = top[:5]
    return out


def record_game(
    player0: str | Player, player1: str | Player, seed: int, config: E.Config | None = None
) -> dict:
    cfg = dataclasses.replace(config or E.Config(), auto_forced=0)
    players = [load_player(player0), load_player(player1)]
    for seat, pl in enumerate(players):
        pl.reset(seat, seed)
    game = E.Game(seed=int(seed), config=cfg)
    st = game.state()
    board = board_from_state(st)
    initial = snapshot(game, st)
    frames: list[dict] = []
    forced_n = 0
    decisions = [0, 0]
    while not game.over:
        legal = game.legal_actions()
        actor = game.decision
        if len(legal) == 0:
            raise RuntimeError(f"no legal actions at move {len(frames)} (phase {E.PHASES[game.phase]})")
        if len(legal) == 1:
            action, ann, forced = int(legal[0]), None, True
            forced_n += 1
        else:
            action, ann = players[actor].act(game)
            action, forced = int(action), False
            if action not in legal:
                raise IllegalActionError(
                    f"{players[actor].name} (seat {actor}) chose illegal action {action} "
                    f"({E.action_name(action) if 0 <= action < E.NUM_ACTIONS else '?'}) at move {len(frames)}"
                )
            ann = clean_annotation(ann)
            decisions[actor] += 1
        game.apply(action)
        st = game.state()
        frame = {"actor": actor, "action": action, "name": E.action_name(action), "forced": forced}
        if action == E.A_ROLL:
            frame["roll"] = int(st["last_roll"])
        if ann is not None:
            frame["annotation"] = ann
        frame["state"] = snapshot(game, st)
        frames.append(frame)
    summary = {
        "winner": int(game.winner),
        "truncated": bool(st["truncated"]),
        "vp": [game.total_vp(0), game.total_vp(1)],
        "public_vp": [game.public_vp(0), game.public_vp(1)],
        "final_turn": int(st["turn"]),
        "moves": len(frames),
        "forced": forced_n,
        "decisions": decisions,
    }
    return {
        "format": FORMAT,
        "version": VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _commit(),
        "seed": int(seed),
        "config": dataclasses.asdict(cfg),
        "players": [{"seat": s, "name": pl.name, "spec": pl.spec} for s, pl in enumerate(players)],
        "resources": list(E.RESOURCES),
        "dev_cards": list(E.DEV_CARDS),
        "phases": list(E.PHASES),
        "summary": summary,
        "board": board,
        "initial": initial,
        "frames": frames,
    }


def _slug(spec: str) -> str:
    if spec.startswith("checkpoint:"):
        p = Path(spec[len("checkpoint:") :])
        spec = f"{p.parent.name}-{p.stem}" if p.parent.name else p.stem
    s = re.sub(r"[^A-Za-z0-9_.-]+", "-", spec).strip("-.")
    return s[:60] or "player"


def record_filename(record: dict) -> str:
    p0, p1 = (pl.get("spec") or pl.get("name") or "player" for pl in record["players"])
    return f"{_slug(p0)}_vs_{_slug(p1)}_seed{record['seed']}.json"


def dumps(record: dict) -> str:
    return json.dumps(record, separators=(",", ":"))


def save_record(record: dict, out_dir: str | Path = DEFAULT_GAMES_DIR, name: str | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (name or record_filename(record))
    fd, tmp = tempfile.mkstemp(dir=out, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(dumps(record))
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_record(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def record_summary(record: dict) -> dict:
    s = record.get("summary", {})
    return {
        "players": [pl.get("name") for pl in record.get("players", [])],
        "specs": [pl.get("spec") for pl in record.get("players", [])],
        "seed": record.get("seed"),
        "created": record.get("created"),
        "winner": s.get("winner"),
        "truncated": s.get("truncated"),
        "vp": s.get("vp"),
        "final_turn": s.get("final_turn"),
        "moves": s.get("moves"),
    }


def validate_record(record: dict) -> None:

    def need(cond: bool, msg: str):
        if not cond:
            raise ValueError(msg)

    need(record.get("format") == FORMAT and record.get("version") == VERSION, "format/version")
    for key in ("seed", "config", "players", "summary", "board", "initial", "frames"):
        need(key in record, f"missing {key}")
    board = record["board"]
    need(len(board["tiles"]) == E.NUM_TILES and len(board["nodes"]) == E.NUM_NODES, "board size")
    need(len(board["edges"]) == E.NUM_EDGES and len(board["ports"]) == 9, "edges/ports")
    need(sorted(t["resource"] for t in board["tiles"]).count("desert") == 1, "one desert")
    need(len(record["players"]) == 2, "two players")

    def check_state(s: dict, where: str):
        need(len(s["nodes"]) == E.NUM_NODES and set(s["nodes"]) <= set(".abAB"), f"{where}: nodes")
        need(len(s["edges"]) == E.NUM_EDGES and set(s["edges"]) <= set(".ab"), f"{where}: edges")
        need(0 <= s["phase"] < len(E.PHASES) and 0 <= s["robber"] < E.NUM_TILES, f"{where}: phase/robber")
        need(len(s["bank"]) == 5 and s["cur"] in (0, 1), f"{where}: bank/cur")
        for p in (0, 1):
            for key in ("res", "dev", "dev_new", "played"):
                need(len(s[key][p]) == 5 and min(s[key][p]) >= 0, f"{where}: seat {p} {key}")
            need(s["total_vp"][p] >= s["vp"][p] >= 0 and s["road_len"][p] >= 0, f"{where}: seat {p} vp/road")
        for r in range(5):
            need(s["bank"][r] + s["res"][0][r] + s["res"][1][r] == 19, f"{where}: resource {r} conservation")

    check_state(record["initial"], "initial")
    frames = record["frames"]
    need(len(frames) == record["summary"]["moves"], "summary.moves")
    for i, f in enumerate(frames):
        need(f["actor"] in (0, 1) and 0 <= f["action"] < E.NUM_ACTIONS, f"frame {i}: actor/action")
        need(f["name"] == E.action_name(f["action"]), f"frame {i}: name")
        need(isinstance(f["forced"], bool), f"frame {i}: forced")
        need((f["action"] == E.A_ROLL) == ("roll" in f), f"frame {i}: roll")
        if "roll" in f:
            need(2 <= f["roll"] <= 12, f"frame {i}: roll value")
        ann = f.get("annotation")
        if ann is not None:
            need(ann.get("value") is None or -1 <= ann["value"] <= 1, f"frame {i}: annotation value")
            need(len(ann.get("top") or []) <= 5, f"frame {i}: annotation top")
        check_state(f["state"], f"frame {i}")
    need(sum(f["forced"] for f in frames) == record["summary"]["forced"], "summary.forced")
    if frames:
        last = frames[-1]["state"]
        need(E.PHASES[last["phase"]] == "over", "last frame is game over")
        need(last["total_vp"] == record["summary"]["vp"], "summary.vp")
