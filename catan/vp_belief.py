from __future__ import annotations

from math import comb
from typing import Iterable, Sequence

import numpy as np

DECK = np.array([14, 5, 2, 2, 2])
VP = 1
EPS = 0.6


def card_ages(events: Iterable[tuple[str, int]]) -> list[int]:
    held: list[list[int]] = []
    played_on: set[int] = set()
    for kind, t in events:
        if kind == "buy":
            held.append([t, 0])
        elif kind == "play":
            played_on.add(t)
            old = [i for i, c in enumerate(held) if c[0] < t]
            if old:
                held.pop(old[-1])
            elif held:
                held.pop()
        elif kind == "end":
            if t not in played_on:
                for c in held:
                    if c[0] < t:
                        c[1] += 1
        else:
            raise ValueError(f"unknown event {kind!r}")
    return [c[1] for c in held]


def _esp(xs: Sequence[float]) -> np.ndarray:
    e = np.zeros(len(xs) + 1)
    e[0] = 1.0
    for i, x in enumerate(xs):
        e[1 : i + 2] = e[1 : i + 2] + x * e[: i + 1]
    return e


def vp_distribution(ages: Sequence[int], pool: Sequence[int], public_vp: int, *, eps: float = EPS,
                    vp_to_win: int = 15) -> np.ndarray | None:
    h = len(ages)
    pool = np.asarray(pool, np.int64)
    v, nv = int(pool[VP]), int(pool.sum() - pool[VP])
    if h == 0 or h > v + nv:
        return None
    e = _esp([float(eps) ** int(a) for a in ages])
    lo, hi = max(0, h - nv), min(h, v, vp_to_win - 1 - int(public_vp))
    w = np.zeros(h + 1)
    for x in range(lo, hi + 1):
        w[x] = comb(v, x) * comb(nv, h - x) * e[h - x] / comb(h, x)
    tot = w.sum()
    return w / tot if tot > 0 else None


def unseen_pool(state: dict, observer: int) -> np.ndarray:
    o = 1 - observer
    return (DECK - np.asarray(state[f"p{observer}_dev"]) - np.asarray(state[f"p{observer}_dev_new"])
            - np.asarray(state[f"p{observer}_played"]) - np.asarray(state[f"p{o}_played"]))


def hidden_count(state: dict, observer: int) -> int:
    o = 1 - observer
    return int(np.sum(state[f"p{o}_dev"]) + np.sum(state[f"p{o}_dev_new"]))


def game_belief(game, observer: int, ages: Sequence[int], *, eps: float = EPS) -> np.ndarray | None:
    st = game.state()
    h = hidden_count(st, observer)
    if h == 0:
        return None
    ages = sorted((int(a) for a in ages), reverse=True)[:h]
    ages += [0] * (h - len(ages))
    return vp_distribution(ages, unseen_pool(st, observer), int(game.public_vp(1 - observer)), eps=eps,
                           vp_to_win=int(game.config.vp_to_win) if hasattr(game.config, "vp_to_win") else 15)


PLAY_KINDS = ("play_knight", "play_road_building", "play_year_of_plenty", "play_monopoly")


def tracker_events(moves, seat: int) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    turn = 0
    for m in moves:
        if m.kind == "end_turn":
            if m.seat == seat:
                out.append(("end", turn))
            turn += 1
        elif m.seat == seat and m.kind == "buy_dev":
            out.append(("buy", turn))
        elif m.seat == seat and m.kind in PLAY_KINDS:
            out.append(("play", turn))
    return out
