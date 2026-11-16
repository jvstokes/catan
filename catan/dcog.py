from __future__ import annotations

import functools
import gzip
import json
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import engine as E

NR = 5
DESERT = 5
GENERIC_PORT = 5
KNIGHT, VPCARD, ROADB, YOP, MONO = range(5)
DEV_DECK = np.array([14, 5, 2, 2, 2])
P_SETUP_SETTLE, P_SETUP_ROAD, P_PRE_ROLL, P_MAIN, P_DISCARD, P_ROBBER, P_FREE_ROAD, P_OVER = range(8)
PHASE_IDS = {
    "setup_settlement": P_SETUP_SETTLE,
    "setup_road": P_SETUP_ROAD,
    "pre_roll": P_PRE_ROLL,
    "main": P_MAIN,
    "discard": P_DISCARD,
    "robber": P_ROBBER,
    "free_road": P_FREE_ROAD,
}
SETUP_ORDER = (0, 1, 1, 0)
DICE_PAIRS = (1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1)
COST = {
    "build_road": np.array([1, 1, 0, 0, 0]),
    "build_settlement": np.array([1, 1, 1, 1, 0]),
    "build_city": np.array([0, 0, 0, 2, 3]),
    "buy_dev": np.array([0, 0, 1, 1, 1]),
}
PLAYS = {"play_knight": KNIGHT, "play_road_building": ROADB, "play_year_of_plenty": YOP, "play_monopoly": MONO}
KINDS = (
    "build_settlement", "build_city", "build_road", "move_robber", "buy_dev", "bank_trade", "play_knight",
    "play_road_building", "play_year_of_plenty", "play_monopoly", "roll", "end_turn", "discard",
)
TERMINAL_STATUSES = frozenset({"completed", "resigned", "abandoned", "failed", "expired"})
GEOMETRY_TOL = 0.05
DEFAULT_RULES = {"victory_points": 15, "discard_limit": 9, "friendly_robber": True, "friendly_robber_min_public_vp": 3}


class DcogError(RuntimeError):
    pass


class BoardMappingError(DcogError):
    pass


class HandInconsistency(DcogError):
    pass


class ProtocolError(DcogError):
    pass


def _seat_item(container, seat: int):
    if isinstance(container, dict):
        return container.get(seat, container.get(str(seat)))
    return container[seat]


def _int(x, default: int = 0) -> int:
    return default if x is None else int(x)


@dataclass(frozen=True, eq=False)
class EngineTopology:
    tile_nodes: np.ndarray
    edge_nodes: np.ndarray
    node_xy: np.ndarray
    tile_xy: np.ndarray
    node_tiles: tuple
    node_edges: tuple
    edge_of: dict
    node_by_tiles: dict
    tile_adj: tuple


def _ring_sides(rings) -> dict:
    sides: dict = {}
    for t, ring in enumerate(rings):
        for k in range(6):
            sides.setdefault(frozenset((int(ring[k]), int(ring[(k + 1) % 6]))), []).append(t)
    return sides


def _side_adjacency(sides: dict, n_tiles: int) -> list[set]:
    adj = [set() for _ in range(n_tiles)]
    for ts in sides.values():
        if len(ts) == 2:
            a, b = ts
            adj[a].add(b)
            adj[b].add(a)
    return adj


@functools.lru_cache(maxsize=1)
def engine_topology() -> EngineTopology:
    t = E.topology()
    tile_nodes = t["tile_nodes"].astype(int)
    edge_nodes = t["edge_nodes"].astype(int)
    node_tiles = [[] for _ in range(E.NUM_NODES)]
    for ti, ring in enumerate(tile_nodes):
        for n in ring:
            node_tiles[n].append(ti)
    node_edges = [[] for _ in range(E.NUM_NODES)]
    edge_of = {}
    for e, (a, b) in enumerate(edge_nodes):
        edge_of[frozenset((int(a), int(b)))] = e
        node_edges[a].append(e)
        node_edges[b].append(e)
    node_by_tiles = {frozenset(ts): n for n, ts in enumerate(node_tiles) if len(ts) >= 2}
    assert len(node_by_tiles) == sum(len(ts) >= 2 for ts in node_tiles)
    adj = _side_adjacency(_ring_sides(tile_nodes), E.NUM_TILES)
    return EngineTopology(
        tile_nodes=tile_nodes,
        edge_nodes=edge_nodes,
        node_xy=t["node_xy"].astype(float),
        tile_xy=t["tile_xy"].astype(float),
        node_tiles=tuple(tuple(x) for x in node_tiles),
        node_edges=tuple(tuple(x) for x in node_edges),
        edge_of=edge_of,
        node_by_tiles=node_by_tiles,
        tile_adj=tuple(frozenset(a) for a in adj),
    )


def ports_from_node_port(node_port) -> list[tuple[int, int, int]]:
    T = engine_topology()
    coast = E.topology()["coast"]
    out, used = [], set()
    for e in coast:
        a, b = (int(x) for x in T.edge_nodes[e])
        kind = int(node_port[a])
        if kind < 0 or kind != int(node_port[b]) or a in used or b in used:
            continue
        used.update((a, b))
        out.append((a, b, kind))
    return out


@dataclass(frozen=True, eq=False)
class BoardMap:

    tile: np.ndarray
    node: np.ndarray
    edge: np.ndarray
    tile_inv: np.ndarray
    node_inv: np.ndarray
    edge_inv: np.ndarray
    method: str
    linear: np.ndarray | None
    offset: np.ndarray | None
    residual: float
    candidates: int

    @classmethod
    def from_board(cls, board: dict, strict_geometry: bool = True) -> "BoardMap":
        return map_board(board, strict_geometry=strict_geometry)

    def tiles(self, board: dict) -> tuple[np.ndarray, np.ndarray]:
        res, nums = board.get("resources"), board.get("numbers")
        if res is None or nums is None or len(res) != E.NUM_TILES or len(nums) != E.NUM_TILES:
            raise ProtocolError("board.resources / board.numbers must list 19 tiles")
        tile_res = np.zeros(E.NUM_TILES, np.int32)
        tile_num = np.zeros(E.NUM_TILES, np.int32)
        for i in range(E.NUM_TILES):
            t = self.tile[i]
            if res[i] is None:
                tile_res[t], tile_num[t] = DESERT, 0
                continue
            r, n = int(res[i]), _int(nums[i], -1)
            if not 0 <= r < NR or n not in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
                raise ProtocolError(f"tile {i}: resource {res[i]!r} number {nums[i]!r}")
            tile_res[t], tile_num[t] = r, n
        return tile_res, tile_num

    def node_ports(self, board: dict) -> np.ndarray:
        T = engine_topology()
        out = np.full(E.NUM_NODES, -1, np.int32)
        for port in board.get("ports") or []:
            nodes = port.get("nodes") or []
            r, ratio = port.get("resource"), port.get("ratio")
            kind, expect = (GENERIC_PORT, 3) if r is None else (int(r), 2)
            if ratio is not None and int(ratio) != expect:
                raise BoardMappingError(f"port {port}: the engine only has 2:1 resource and 3:1 generic ports")
            if len(nodes) != 2 or not (0 <= kind <= GENERIC_PORT):
                raise BoardMappingError(f"port {port}: expected two nodes and a resource 0-4 or null")
            a, b = (int(self.node[int(n)]) for n in nodes)
            if frozenset((a, b)) not in T.edge_of:
                raise BoardMappingError(f"port {port}: its nodes are not adjacent")
            for n in (a, b):
                if out[n] >= 0 and out[n] != kind:
                    raise BoardMappingError(f"node {self.node_inv[n]} is on two different ports")
                out[n] = kind
        return out

    def pieces(self, board: dict, eseat: Callable[[int], int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        owner = np.full(E.NUM_NODES, -1, np.int32)
        level = np.zeros(E.NUM_NODES, np.int32)
        roads = np.full(E.NUM_EDGES, -1, np.int32)
        b_own, b_lev, b_road = board.get("buildings"), board.get("levels"), board.get("roads")
        if b_own is None or b_lev is None or b_road is None:
            raise ProtocolError("board.buildings / levels / roads missing")
        for i in range(E.NUM_NODES):
            o = b_own[i]
            if o is None or int(o) < 0:
                continue
            lv = _int(b_lev[i])
            if lv not in (1, 2):
                raise ProtocolError(f"node {i}: building level {b_lev[i]!r}")
            owner[self.node[i]] = eseat(int(o))
            level[self.node[i]] = lv
        for j in range(E.NUM_EDGES):
            o = b_road[j]
            if o is not None and int(o) >= 0:
                roads[self.edge[j]] = eseat(int(o))
        return owner, level, roads


def _int_array(board: dict, key: str, shape: tuple) -> np.ndarray:
    try:
        arr = np.asarray(board[key], dtype=np.int64)
    except (KeyError, TypeError, ValueError) as exc:
        raise BoardMappingError(f"board.{key} missing or not integer: {exc}") from exc
    if arr.shape != shape:
        raise BoardMappingError(f"board.{key}: expected shape {shape}, got {arr.shape}")
    return arr


def _positions(board: dict, key: str, n: int) -> np.ndarray | None:
    try:
        arr = np.asarray(board.get(key), dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (n, 2) or not np.isfinite(arr).all():
        return None
    return arr


def _whiten(p: np.ndarray) -> np.ndarray | None:
    p = p - p.mean(axis=0)
    cov = p.T @ p / len(p)
    w, v = np.linalg.eigh(cov)
    if not np.isfinite(w).all() or w.min() <= 1e-9 * max(float(w.max()), 1e-12):
        return None
    return p @ (v @ np.diag(w**-0.5) @ v.T)


def _geometric_tile_candidates(dxy: np.ndarray, exy: np.ndarray) -> list[list[int]]:
    qd, qe = _whiten(dxy), _whiten(exy)
    if qd is None or qe is None:
        return []
    rd, re_ = np.linalg.norm(qd, axis=1), np.linalg.norm(qe, axis=1)
    order = np.argsort(-re_)
    corners = order[:6]
    de = np.linalg.norm(qe[:, None] - qe[None], axis=2)
    tol = 0.25 * de[de > 1e-9].min()
    i0 = int(np.argmax(rd))
    out, seen = [], set()
    for j in corners:
        for flip in (1.0, -1.0):
            q = qd * np.array([1.0, flip])
            ang = math.atan2(qe[j, 1], qe[j, 0]) - math.atan2(q[i0, 1], q[i0, 0])
            c, s = math.cos(ang), math.sin(ang)
            q2 = q @ np.array([[c, s], [-s, c]])
            d = np.linalg.norm(q2[:, None] - qe[None], axis=2)
            nearest = d.argmin(axis=1)
            if d[np.arange(len(q2)), nearest].max() > tol or len(set(nearest.tolist())) != len(q2):
                continue
            key = tuple(int(x) for x in nearest)
            if key not in seen:
                seen.add(key)
                out.append(list(key))
    return out


def _topological_tile_candidates(adj_d: list[set], adj_e: tuple, limit: int = 48) -> list[list[int]]:
    n = len(adj_d)
    deg_d = [len(a) for a in adj_d]
    deg_e = [len(a) for a in adj_e]
    start = max(range(n), key=lambda t: (deg_d[t], sum(deg_d[u] for u in adj_d[t])))
    order, seen = [start], {start}
    for t in order:
        for u in sorted(adj_d[t]):
            if u not in seen:
                seen.add(u)
                order.append(u)
    order += [t for t in range(n) if t not in seen]
    assign = [-1] * n
    used = [False] * n
    out: list[list[int]] = []

    def bt(i: int):
        if len(out) >= limit:
            return
        if i == n:
            out.append(assign.copy())
            return
        t = order[i]
        for c in range(n):
            if used[c] or deg_e[c] != deg_d[t]:
                continue
            if all((assign[u] in adj_e[c]) == (u in adj_d[t]) for u in order[:i]):
                assign[t], used[c] = c, True
                bt(i + 1)
                assign[t], used[c] = -1, False

    bt(0)
    return out


def _complete_map(sigma, rings, node_tiles, edge_sets, adj, T: EngineTopology):
    nt, nn = E.NUM_TILES, E.NUM_NODES
    for a in range(nt):
        if {sigma[b] for b in adj[a]} != T.tile_adj[sigma[a]]:
            return None
    phi = [-1] * nn
    for n, ts in enumerate(node_tiles):
        if len(ts) >= 2:
            m = T.node_by_tiles.get(frozenset(sigma[t] for t in ts))
            if m is None:
                return None
            phi[n] = m
    for t in range(nt):
        rd, re_ = rings[t], T.tile_nodes[sigma[t]]
        fits = [
            (shift, step)
            for shift in range(6)
            for step in (1, -1)
            if all(phi[rd[i]] < 0 or phi[rd[i]] == re_[(shift + step * i) % 6] for i in range(6))
        ]
        if len(fits) != 1:
            return None
        shift, step = fits[0]
        for i in range(6):
            target = int(re_[(shift + step * i) % 6])
            if phi[rd[i]] < 0:
                phi[rd[i]] = target
            elif phi[rd[i]] != target:
                return None
    if sorted(phi) != list(range(nn)):
        return None
    eps = []
    for s in edge_sets:
        a, b = tuple(s)
        e = T.edge_of.get(frozenset((phi[a], phi[b])))
        if e is None:
            return None
        eps.append(e)
    if len(set(eps)) != E.NUM_EDGES:
        return None
    return list(sigma), phi, eps


def _affine_fit(dxy, nxy, sigma, phi, T: EngineTopology):
    src = np.vstack([dxy, nxy])
    dst = np.vstack([T.tile_xy[sigma], T.node_xy[phi]])
    x = np.hstack([src, np.ones((len(src), 1))])
    b, *_ = np.linalg.lstsq(x, dst, rcond=None)
    resid = float(np.linalg.norm(x @ b - dst, axis=1).max())
    return b[:2], b[2], resid


def _orientation_score(linear: np.ndarray) -> float:
    off = abs(linear[0, 1]) + abs(linear[1, 0])
    diag = abs(linear[0, 0]) + abs(linear[1, 1])
    return off / (diag + 1e-12) + float(linear[0, 0] <= 0) + float(linear[1, 1] <= 0)


def map_board(board: dict, strict_geometry: bool = True) -> BoardMap:
    T = engine_topology()
    nt, nn, ne = E.NUM_TILES, E.NUM_NODES, E.NUM_EDGES
    rings = _int_array(board, "hex_nodes", (nt, 6))
    edges = _int_array(board, "edge_nodes", (ne, 2))
    if rings.min() < 0 or rings.max() >= nn or edges.min() < 0 or edges.max() >= nn:
        raise BoardMappingError(f"node ids must be 0..{nn - 1}")
    for t, ring in enumerate(rings):
        if len(set(ring.tolist())) != 6:
            raise BoardMappingError(f"hex_nodes[{t}] repeats a node: {ring.tolist()}")
    sides = _ring_sides(rings)
    if any(len(ts) > 2 for ts in sides.values()):
        raise BoardMappingError("a hex side is shared by more than two hexes")
    edge_sets = [frozenset(int(x) for x in e) for e in edges]
    if any(len(s) != 2 for s in edge_sets):
        raise BoardMappingError("an edge joins a node to itself")
    if len(set(edge_sets)) != ne:
        raise BoardMappingError("edge_nodes lists the same edge twice")
    if set(edge_sets) != set(sides):
        raise BoardMappingError("edge_nodes are not the sides of the hexes in hex_nodes (rings must be in polygon order)")
    node_tiles = [[] for _ in range(nn)]
    for t, ring in enumerate(rings):
        for n in ring:
            node_tiles[int(n)].append(t)
    if any(not ts for ts in node_tiles):
        raise BoardMappingError("a node is on no hex")
    adj = _side_adjacency(sides, nt)
    if sorted(len(a) for a in adj) != sorted(len(a) for a in T.tile_adj):
        raise BoardMappingError("hex adjacency is not the standard 19-hex board")
    rings_l = [[int(x) for x in r] for r in rings]

    dxy = _positions(board, "hex_positions", nt)
    nxy = _positions(board, "node_positions", nn)
    method = "geometry"
    maps = []
    if dxy is not None and nxy is not None:
        for sigma in _geometric_tile_candidates(dxy, T.tile_xy):
            m = _complete_map(sigma, rings_l, node_tiles, edge_sets, adj, T)
            if m is not None:
                maps.append(m)
    if not maps:
        if strict_geometry:
            why = "missing or degenerate" if dxy is None or nxy is None else "not an affine image of the standard board"
            raise BoardMappingError(
                f"hex_positions/node_positions are {why} under the hex_nodes topology; "
                "pass strict_geometry=False to map by topology alone"
            )
        method = "topology"
        for sigma in _topological_tile_candidates(adj, T.tile_adj):
            m = _complete_map(sigma, rings_l, node_tiles, edge_sets, adj, T)
            if m is not None:
                maps.append(m)
        if not maps:
            raise BoardMappingError("no isomorphism between the dcog board and the engine board")
    best = None
    for sigma, phi, eps in maps:
        fit = _affine_fit(dxy, nxy, sigma, phi, T) if dxy is not None and nxy is not None else None
        score = (_orientation_score(fit[0]) if fit is not None else 0.0, tuple(sigma))
        if best is None or score < best[0]:
            best = (score, sigma, phi, eps, fit)
    _, sigma, phi, eps, fit = best
    residual = fit[2] if fit is not None else float("nan")
    if method == "geometry" and residual > GEOMETRY_TOL and strict_geometry:
        raise BoardMappingError(f"positions are inconsistent with the hex topology (fit error {residual:.3f} hex radii)")
    tile, node, edge = (np.asarray(x, dtype=np.int64) for x in (sigma, phi, eps))
    return BoardMap(
        tile=tile,
        node=node,
        edge=edge,
        tile_inv=np.argsort(tile),
        node_inv=np.argsort(node),
        edge_inv=np.argsort(edge),
        method=method,
        linear=None if fit is None else fit[0],
        offset=None if fit is None else fit[1],
        residual=residual,
        candidates=len(maps),
    )


@dataclass
class HandBelief:

    lo: np.ndarray
    hi: np.ndarray
    n: int

    @classmethod
    def exact(cls, hand) -> "HandBelief":
        h = np.asarray(hand, dtype=np.int64).copy()
        return cls(h.copy(), h.copy(), int(h.sum()))

    @classmethod
    def unknown(cls, n: int, cap=None) -> "HandBelief":
        b = cls(np.zeros(NR, np.int64), np.full(NR, int(n), np.int64), int(n))
        if cap is not None:
            b.hi = np.minimum(b.hi, np.asarray(cap, np.int64))
        b._tighten()
        return b

    def copy(self) -> "HandBelief":
        return HandBelief(self.lo.copy(), self.hi.copy(), self.n)

    @property
    def is_exact(self) -> bool:
        return bool((self.lo == self.hi).all())

    @property
    def pool(self) -> int:
        return self.n - int(self.lo.sum())

    def contains(self, hand) -> bool:
        h = np.asarray(hand)
        return int(h.sum()) == self.n and bool((self.lo <= h).all() and (h <= self.hi).all())

    def apply_delta(self, delta) -> None:
        d = np.asarray(delta, dtype=np.int64)
        for r in range(NR):
            if d[r] < 0:
                self._lose(r, int(-d[r]))
        for r in range(NR):
            if d[r] > 0:
                self.lo[r] += d[r]
                self.hi[r] += d[r]
                self.n += int(d[r])
        self._tighten()

    def _lose(self, r: int, k: int) -> None:
        if self.hi[r] < k:
            raise HandInconsistency(f"lost {k} of resource {r} but at most {self.hi[r]} were possible")
        self.lo[r] = max(self.lo[r], k)
        self.lo[r] -= k
        self.hi[r] -= k
        self.n -= k

    def gain_unknown(self, k: int) -> None:
        self.n += int(k)
        self.hi = self.hi + int(k)
        self._tighten()

    def lose_unknown(self, k: int) -> None:
        if k > self.n:
            raise HandInconsistency(f"lost {k} unknown cards from a hand of {self.n}")
        self.n -= int(k)
        self.lo = np.maximum(self.lo - int(k), 0)
        self._tighten()

    def observe_count(self, r: int, x: int) -> None:
        if not self.lo[r] <= x <= self.hi[r]:
            raise HandInconsistency(f"resource {r}: observed {x}, belief [{self.lo[r]}, {self.hi[r]}]")
        self.lo[r] = self.hi[r] = x
        self._tighten()

    def cap(self, caps) -> None:
        self.hi = np.minimum(self.hi, np.asarray(caps, dtype=np.int64))
        self._tighten()

    def _tighten(self) -> None:
        for _ in range(8):
            lo_sum, hi_sum = int(self.lo.sum()), int(self.hi.sum())
            hi = np.minimum(self.hi, self.n - (lo_sum - self.lo))
            lo = np.maximum(self.lo, self.n - (hi_sum - self.hi))
            if np.array_equal(hi, self.hi) and np.array_equal(lo, self.lo):
                break
            self.lo, self.hi = lo, hi
        if (self.lo < 0).any() or (self.lo > self.hi).any() or self.lo.sum() > self.n or self.hi.sum() < self.n:
            raise HandInconsistency(f"empty belief lo={self.lo.tolist()} hi={self.hi.tolist()} n={self.n}")

    def expected(self) -> np.ndarray:
        out = self.lo.copy()
        pool = self.pool
        if pool <= 0:
            return out
        slack = (self.hi - self.lo).astype(float)
        share = pool * slack / slack.sum()
        add = np.minimum(np.floor(share).astype(np.int64), (self.hi - self.lo))
        rem = pool - int(add.sum())
        for r in np.argsort(-(share - add), kind="stable"):
            if rem <= 0:
                break
            if add[r] < self.hi[r] - self.lo[r]:
                add[r] += 1
                rem -= 1
        r = 0
        while rem > 0:
            if add[r] < self.hi[r] - self.lo[r]:
                add[r] += 1
                rem -= 1
            r = (r + 1) % NR
        return out + add

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        out = self.lo.copy()
        slack = (self.hi - self.lo).astype(float)
        for _ in range(self.pool):
            r = int(rng.choice(NR, p=slack / slack.sum()))
            out[r] += 1
            slack[r] -= 1
        return out


@dataclass
class BalancedDice:

    pairs_left: list = field(default_factory=lambda: list(DICE_PAIRS))
    cards_left: int = 36
    recent: list = field(default_factory=lambda: [0] * 6)
    nrecent: int = 0
    recent_count: list = field(default_factory=lambda: [0] * 11)
    streak_player: int = -1
    streak_count: int = 0
    sevens: list = field(default_factory=lambda: [0, 0])
    rolled: list = field(default_factory=lambda: [0, 0])

    def seven_adjust(self, p: int) -> float:
        size = int(bool(self.rolled[0]) or p == 0) + int(bool(self.rolled[1]) or p == 1)
        total7 = self.sevens[0] + self.sevens[1]
        imbalance = 1.0
        if total7 >= size:
            ideal = 1.0 / size
            imbalance = 1.0 + (ideal - self.sevens[p] / total7) / ideal
        streak = 0.4 * self.streak_count * (-1.0 if self.streak_player == p else 1.0)
        return min(max(imbalance + streak, 0.0), 2.0)

    def weights(self, p: int) -> np.ndarray:
        pairs, cards = (DICE_PAIRS, 36) if self.cards_left < 13 else (self.pairs_left, self.cards_left)
        w = np.array([pairs[i] / cards * (1.0 - self.recent_count[i] * 0.34) for i in range(11)])
        w = np.maximum(w, 0.0)
        w[5] *= self.seven_adjust(p)
        return w

    def distribution(self, p: int) -> np.ndarray:
        w = self.weights(p)
        s = w.sum()
        return w / s if s > 0 else np.array(DICE_PAIRS) / 36.0

    def update(self, p: int, total: int) -> None:
        self.rolled[p] = 1
        if self.cards_left < 13:
            self.pairs_left = list(DICE_PAIRS)
            self.cards_left = 36
        i = int(total) - 2
        self.pairs_left[i] -= 1
        self.cards_left -= 1
        self.recent[self.nrecent] = i
        self.nrecent += 1
        self.recent_count[i] += 1
        if self.nrecent > 5:
            self.recent_count[self.recent[0]] -= 1
            for j in range(1, self.nrecent):
                self.recent[j - 1] = self.recent[j]
            self.nrecent -= 1
        if i == 5:
            self.sevens[p] += 1
            if self.streak_player == p:
                self.streak_count += 1
            else:
                self.streak_player = p
                self.streak_count = 1

    def fields(self) -> dict:
        return {
            "dice_pairs_left": np.array(self.pairs_left, np.int32),
            "dice_cards_left": int(self.cards_left),
            "dice_recent": np.array(self.recent, np.int32),
            "dice_nrecent": int(self.nrecent),
            "dice_recent_count": np.array(self.recent_count, np.int32),
            "dice_streak_player": int(self.streak_player),
            "dice_streak_count": int(self.streak_count),
            "dice_sevens": np.array(self.sevens, np.int32),
            "dice_rolled": np.array(self.rolled, np.int32),
        }


@dataclass
class Move:

    revision: int
    seat: int
    kind: str
    args: list | None
    deltas: list
    last_roll: int | None
    source: str = "event"


def _vector(x) -> list[int] | None:
    if x is None:
        return None
    try:
        v = [int(c) for c in x]
    except (TypeError, ValueError):
        return None
    return v if len(v) == NR else None


_ROLL_TEXT = re.compile(r"\b(1[0-2]|[2-9])\b")


class Tracker:

    def __init__(self, *, strict_geometry: bool = True, first_seat: int | None = None):
        self.strict_geometry = strict_geometry
        self.match_id = None
        self.flip: int | None = None if first_seat is None else int(first_seat)
        self.human: int | None = None
        self.bmap: BoardMap | None = None
        self.view: dict | None = None
        self.rules = dict(DEFAULT_RULES)
        self.rev = 0
        self.moves: list[Move] = []
        self.submitted: dict[int, dict] = {}
        self._buffer: list[dict] = []
        self._static_key = None
        self.tile_res = None
        self.node_port = None
        self._notes: dict[str, int] = {}
        self.history_complete = True
        self.dice_reliable = True
        self.vinco = HandBelief.exact(np.zeros(NR, np.int64))
        self.human_hand = np.zeros(NR, np.int64)
        self.private_events = 0
        self._vinco_unknown = False
        self._vinco_broken = False
        self._human_unsure = False
        self.played = np.zeros((2, NR), np.int64)
        self.bought = [0, 0]
        self.bought_this_turn = [0, 0]
        self.dice = BalancedDice()
        self.rolls: list[tuple[int, int]] = []
        self.loglik = {"balanced": 0.0, "2d6": 0.0}
        self.impossible_rolls = 0
        self.last_roll = 0
        self.turn = 0
        self.cur = 0
        self.rolled = False
        self.dev_played = False
        self.traded_for = np.zeros(NR, np.int64)
        self.free_roads = 0
        self.free_road_active = False
        self.ret_phase = P_MAIN
        self.discard_left = [0, 0]
        self.setup_step = 0
        self.setup_count = [0, 0]
        self.last_settle = -1
        self.nactions = 0
        self.ratio = [[4] * NR, [4] * NR]

    def eseat(self, d) -> int:
        return int(d) ^ int(self.flip or 0)

    def dseat(self, e) -> int:
        return int(e) ^ int(self.flip or 0)

    @property
    def vinco_seat(self) -> int:
        return 1 - int(self.human)

    @property
    def notes(self) -> list[str]:
        return [k if v == 1 else f"{k} (x{v})" for k, v in self._notes.items()]

    def note(self, msg: str) -> None:
        self._notes[msg] = self._notes.get(msg, 0) + 1

    def observe(self, match: dict) -> None:
        if not isinstance(match, dict):
            raise ProtocolError("Match must be a JSON object")
        mid = match.get("id")
        if self.match_id is None:
            self.match_id = mid
        elif mid is not None and mid != self.match_id:
            raise ProtocolError(f"tracker follows match {self.match_id}, got {mid}")
        view = match.get("view")
        events = [e for e in (match.get("events") or []) if isinstance(e, dict)]
        if view is None:
            self._buffer.extend(events)
            return
        if self.view is not None and int(view["revision"]) < int(self.view["revision"]):
            return
        events = self._buffer + events
        self._buffer = []
        if self.bmap is None:
            self._start(view, events)
        else:
            self._check_static(view)
        target = int(view["revision"])
        moves: dict[int, Move] = {}
        for ev in events:
            if ev.get("event", "move") != "move":
                if ev.get("event") == "resigned":
                    self.note(f"resigned event at revision {ev.get('revision')}")
                continue
            r = _int(ev.get("revision"), -1)
            if self.rev < r <= target and r not in moves:
                moves[r] = self._move_from_event(ev)
        missing = [r for r in range(self.rev + 1, target + 1) if r not in moves]
        if missing:
            by_rev = {}
            for entry in view.get("log") or []:
                if isinstance(entry, dict) and entry.get("kind") and _int(entry.get("revision"), -1) in missing:
                    by_rev.setdefault(int(entry["revision"]), []).append(entry)
            for r, entries in by_rev.items():
                moves[r] = self._move_from_log(entries)
                mine = self.submitted.get(r)
                if mine is not None and mine["kind"] == moves[r].kind and moves[r].seat == self.human:
                    moves[r].args = list(mine.get("args") or [])
            for r in missing:
                if r not in moves and r in self.submitted:
                    mine = self.submitted[r]
                    moves[r] = Move(r, int(self.human), mine["kind"], list(mine.get("args") or []), [None, None], None, "submitted")
                    self.note("own move missing from events and log; used the submitted action")
            still = [r for r in missing if r not in moves]
            if still:
                self.history_complete = False
                self.dice_reliable = False
                self.note(f"revisions {still[0]}..{still[-1]} missing from events and log")
        order = sorted(moves)
        for i, r in enumerate(order):
            m = moves[r]
            if m.kind == "roll" and m.last_roll is None:
                nxt = moves[order[i + 1]] if i + 1 < len(order) else None
                if nxt is not None and nxt.revision == r + 1 and nxt.kind != "roll" and nxt.source == "event":
                    m.last_roll = nxt.last_roll
                elif nxt is None and r == target:
                    m.last_roll = _int(view.get("last_roll")) or None
        for r in order:
            self._apply(moves[r])
        self.rev = max(self.rev, target)
        self.submitted = {r: a for r, a in self.submitted.items() if r > self.rev}
        self._reconcile(view)
        self.view = view

    def _start(self, view: dict, events: list[dict]) -> None:
        self.bmap = map_board(view["board"], strict_geometry=self.strict_geometry)
        self._static_key = self._static(view["board"])
        self.rules.update({k: v for k, v in (view.get("rules") or {}).items() if v is not None})
        self.tile_res, _ = self.bmap.tiles(view["board"])
        self.node_port = self.bmap.node_ports(view["board"])
        if self.flip is None:
            self.flip = self._first_placer(view, events)
        self.human = self.eseat(view["human"])
        if int(view["revision"]) > 0 and not any(_int(e.get("revision"), -1) == 1 for e in events):
            logged = {_int(x.get("revision"), -1) for x in view.get("log") or [] if isinstance(x, dict)}
            if not set(range(1, int(view["revision"]) + 1)) <= logged | {
                _int(e.get("revision"), -1) for e in events
            }:
                self.history_complete = False
                self.dice_reliable = False
                self.note("history before the first view is incomplete; hand, dice and turn state are approximate")
                self.rev = int(view["revision"])
                self._bootstrap(view)

    def _bootstrap(self, view: dict) -> None:
        players = view["players"]
        vin = self.vinco_seat
        hand = np.asarray(view["hand"], np.int64)
        self.human_hand = hand.copy()
        self.vinco = HandBelief.unknown(_int(_seat_item(players, self.dseat(vin)).get("resources")), cap=19 - hand)
        for q in (0, 1):
            self.played[q, KNIGHT] = _int(_seat_item(players, self.dseat(q)).get("knights"))
            self.bought[q] = int(self.played[q].sum()) + (
                _int(_seat_item(players, self.dseat(q)).get("dev_cards"))
                if q == vin
                else int(np.sum(view.get("dev_old") or 0) + np.sum(view.get("dev_new") or 0))
            )
        self.bought_this_turn[int(self.human)] = int(np.sum(view.get("dev_new") or 0))
        owner, _, roads = self.bmap.pieces(view["board"], self.eseat)
        phase = PHASE_IDS.get(view.get("phase"), P_MAIN)
        self.turn = _int(view.get("turn"))
        if phase in (P_SETUP_SETTLE, P_SETUP_ROAD):
            self.setup_step = int((roads >= 0).sum())
            self.setup_count = [int((owner == q).sum()) for q in (0, 1)]
        else:
            self.setup_step, self.setup_count = 4, [2, 2]
        self.cur = self.eseat(view["decision_player"]) if phase != P_DISCARD else self.turn % 2
        self.last_roll = _int(view.get("last_roll"))

    @staticmethod
    def _static(board: dict):
        return json.dumps([board.get(k) for k in ("hex_nodes", "edge_nodes", "resources", "numbers", "ports")])

    def _check_static(self, view: dict) -> None:
        if self._static(view["board"]) != self._static_key:
            raise ProtocolError("the static board (hexes, edges, tiles, ports) changed during the match")

    def _first_placer(self, view: dict, events: list[dict]) -> int:
        for ev in events:
            if _int(ev.get("revision"), -1) == 1 and ev.get("seat") in (0, 1):
                return int(ev["seat"])
        for entry in view.get("log") or []:
            if isinstance(entry, dict) and _int(entry.get("revision"), -1) == 1 and entry.get("seat") in (0, 1):
                return int(entry["seat"])
        phase = view.get("phase")
        if phase in ("setup_settlement", "setup_road"):
            k = sum(1 for o in view["board"]["buildings"] if o is not None and int(o) >= 0)
            idx = k if phase == "setup_settlement" else k - 1
            if 0 <= idx < 4:
                d = int(view["decision_player"])
                return d if SETUP_ORDER[idx] == 0 else 1 - d
        self.note("could not tell who placed first; assuming dcog seat 0")
        return 0

    def _move_from_event(self, ev: dict) -> Move:
        return Move(
            revision=int(ev["revision"]),
            seat=self.eseat(ev["seat"]) if ev.get("seat") in (0, 1) else self.cur,
            kind=str(ev.get("kind")),
            args=list(ev["args"]) if isinstance(ev.get("args"), list) else None,
            deltas=self._deltas(ev.get("deltas")),
            last_roll=None if ev.get("last_roll") is None else int(ev["last_roll"]),
            source="event",
        )

    def _move_from_log(self, entries: list[dict]) -> Move:
        e0 = entries[0]
        if e0.get("seat") in (0, 1):
            seat = self.eseat(e0["seat"])
        elif e0.get("actor") == "VINCO":
            seat = self.vinco_seat
        elif e0.get("actor") == "You":
            seat = int(self.human)
        else:
            seat = self.cur
        total = [[0] * NR, [0] * NR]
        private, seen = [False, False], False
        for entry in entries:
            if entry.get("deltas") is None:
                continue
            seen = True
            d = self._deltas(entry["deltas"])
            for q in (0, 1):
                if d[q] is None:
                    private[q] = True
                else:
                    total[q] = [a + b for a, b in zip(total[q], d[q])]
        deltas = [None if (private[q] or not seen) else total[q] for q in (0, 1)]
        roll = None
        if e0.get("kind") == "roll":
            m = _ROLL_TEXT.search(str(e0.get("text") or ""))
            roll = int(m.group(1)) if m else None
        self.note("some moves rebuilt from view.log (no args; roll totals parsed from text)")
        return Move(int(e0["revision"]), seat, str(e0["kind"]), None, deltas, roll, source="log")

    def _deltas(self, raw) -> list:
        out = [None, None]
        if raw is None:
            return out
        for d in (0, 1):
            try:
                v = _seat_item(raw, d)
            except (IndexError, KeyError, TypeError):
                v = None
            out[self.eseat(d)] = _vector(v)
        return out

    def _free_road_pending(self, p: int) -> bool:
        return self.free_road_active and p == self.cur and self.free_roads > 0

    def _engine_node(self, args) -> int | None:
        if not args:
            return None
        try:
            return int(self.bmap.node[int(args[0])])
        except (IndexError, TypeError, ValueError):
            return None

    def _setup_income(self, p: int, node: int | None):
        if self.setup_count[p] != 1:
            return np.zeros(NR, np.int64)
        if node is None:
            return None
        d = np.zeros(NR, np.int64)
        for t in engine_topology().node_tiles[node]:
            if self.tile_res[t] != DESERT:
                d[self.tile_res[t]] += 1
        return d

    def _delta(self, m: Move, q: int):
        d = m.deltas[q]
        if d is not None:
            return "vec", np.asarray(d, np.int64)
        k, p = m.kind, m.seat
        zero = np.zeros(NR, np.int64)
        other = m.deltas[1 - q]
        if k in ("move_robber", "play_monopoly"):
            return ("vec", -np.asarray(other, np.int64)) if other is not None else ("unknown", None)
        if k == "roll":
            return ("vec", zero) if m.last_roll == 7 else ("unknown", None)
        if q != p:
            return "vec", zero
        if k in ("end_turn", "play_knight", "play_road_building"):
            return "vec", zero
        if k in ("buy_dev", "build_city"):
            return "vec", -COST[k]
        if k == "build_road":
            return "vec", (zero if self.setup_step < 4 or self._free_road_pending(p) else -COST[k])
        if k == "build_settlement":
            if self.setup_step < 4:
                inc = self._setup_income(p, self._engine_node(m.args))
                return ("vec", inc) if inc is not None else ("unknown", None)
            return "vec", -COST[k]
        if k == "bank_trade" and m.args is not None and len(m.args) == 2:
            give, get = (int(x) for x in m.args)
            d = zero.copy()
            d[give] -= self.ratio[p][give]
            d[get] += 1
            return "vec", d
        if k == "play_year_of_plenty" and not m.args:
            return "gain", 2
        if k == "play_year_of_plenty":
            d = zero.copy()
            for r in m.args:
                d[int(r)] += 1
            return "vec", d
        if k == "discard":
            v = _vector(m.args)
            if v is not None and sum(v) > 0:
                return "vec", -np.asarray(v, np.int64)
            return "lose", int(self.discard_left[p])
        return "unknown", None

    def _add_port(self, p: int, node: int) -> None:
        port = int(self.node_port[node])
        if port == GENERIC_PORT:
            self.ratio[p] = [min(x, 3) for x in self.ratio[p]]
        elif port >= 0:
            self.ratio[p][port] = 2

    def _roll(self, p: int, total: int) -> None:
        w = self.dice.weights(p)
        i = total - 2
        pb = w[i] / w.sum() if w.sum() > 0 else 0.0
        self.loglik["balanced"] += math.log(pb) if pb > 0 else -1e9
        self.loglik["2d6"] += math.log(DICE_PAIRS[i] / 36.0)
        if pb <= 0:
            self.impossible_rolls += 1
            self.note("a roll had zero probability under balanced dice (dcog dice may be plain 2d6)")
        self.dice.update(p, total)
        self.rolls.append((p, total))
        self.last_roll = total

    def _apply(self, m: Move) -> None:
        p, k = m.seat, m.kind
        if k not in KINDS:
            self.note(f"unknown move kind {k!r}")
        dv = [self._delta(m, q) for q in (0, 1)]
        for q in (0, 1):
            kind, val = dv[q]
            if q == self.human:
                if kind == "vec":
                    self.human_hand = self.human_hand + val
                else:
                    self._human_unsure = True
                continue
            if kind != "vec":
                self.private_events += 1
            try:
                if kind == "vec":
                    self.vinco.apply_delta(val)
                    if k == "play_monopoly" and p == self.human:
                        r = _int(m.args[0]) if m.args else (int(np.argmin(val)) if val.min() < 0 else None)
                        if r is not None:
                            self.vinco.observe_count(r, 0)
                elif kind == "lose":
                    self.vinco.lose_unknown(val)
                elif kind == "gain":
                    self.vinco.gain_unknown(val)
                else:
                    self._vinco_unknown = True
            except HandInconsistency as exc:
                self.note(f"VINCO hand belief broke at revision {m.revision}: {exc}")
                self._vinco_broken = True
        if k == "discard":
            kind, val = dv[p]
            cards = int(-val.sum()) if kind == "vec" else int(val) if kind == "lose" else int(self.discard_left[p])
            self.nactions += max(cards, 1)
        else:
            self.nactions += 1
        if self.setup_step >= 4 and k != "discard" and p != self.cur:
            self.note(f"{k} by seat {p} during seat {self.cur}'s turn")
        if k != "build_road":
            self.free_road_active = False
        if k == "build_settlement":
            node = self._engine_node(m.args)
            if self.setup_step < 4:
                if p != SETUP_ORDER[self.setup_step]:
                    self.note("setup order is not 0-1-1-0 (engine assumption)")
                self.setup_count[p] += 1
                if node is not None:
                    self.last_settle = node
            if node is not None:
                self._add_port(p, node)
        elif k == "build_road":
            paid = dv[p][0] == "vec" and bool(dv[p][1].any())
            if self.setup_step < 4:
                self.setup_step += 1
                self.cur = 0 if self.setup_step == 4 else SETUP_ORDER[self.setup_step]
                if self.setup_step == 4:
                    self.turn = 0
            elif self._free_road_pending(p) and not paid:
                self.free_roads -= 1
                if self.free_roads <= 0:
                    self.free_road_active = False
            else:
                self.free_road_active = False
        elif k == "roll":
            total = m.last_roll
            if total is None or not 2 <= total <= 12:
                self.dice_reliable = False
                self.note(f"roll at revision {m.revision} has no usable total")
            else:
                self._roll(p, total)
                if total == 7:
                    limit = _int(self.rules.get("discard_limit"), 9)
                    for q in (0, 1):
                        tot = int(self.human_hand.sum()) if q == self.human else int(self.vinco.n)
                        self.discard_left[q] = tot // 2 if tot > limit else 0
                    if not any(self.discard_left):
                        self.ret_phase = P_MAIN
            self.rolled = True
        elif k == "discard":
            self.discard_left[p] = 0
            if not any(self.discard_left):
                self.ret_phase = P_MAIN
        elif k in PLAYS:
            self.played[p, PLAYS[k]] += 1
            self.dev_played = True
            if k in ("play_knight", "play_road_building"):
                self.ret_phase = P_MAIN if self.rolled else P_PRE_ROLL
            if k == "play_road_building":
                self.free_roads = 2
                self.free_road_active = True
        elif k == "buy_dev":
            self.bought[p] += 1
            self.bought_this_turn[p] += 1
        elif k == "bank_trade":
            get = None
            if m.args is not None and len(m.args) == 2:
                get = int(m.args[1])
            elif dv[p][0] == "vec" and (dv[p][1] > 0).any():
                get = int(np.argmax(dv[p][1]))
            if get is None:
                self.note("bank trade with unknown resources; traded-for mask may be incomplete")
            else:
                self.traded_for[get] = 1
        elif k == "end_turn":
            self.turn += 1
            self.bought_this_turn[p] = 0
            self.traded_for[:] = 0
            self.dev_played = False
            self.rolled = False
            self.cur = 1 - p
        self.moves.append(m)

    def _reconcile(self, view: dict) -> None:
        hum, vin = int(self.human), self.vinco_seat
        players = view["players"]
        hand = np.asarray(view["hand"], np.int64)
        if not np.array_equal(hand, self.human_hand):
            if not self._human_unsure:
                self.note("human hand from deltas differs from view.hand; resynced")
            self.human_hand = hand.copy()
        pv = _seat_item(players, self.dseat(vin))
        n_obs = _int(pv.get("resources"))
        if self._vinco_broken:
            self.vinco = HandBelief.unknown(n_obs, cap=19 - hand)
            self.note("VINCO hand belief reset to an unknown pool after an inconsistency")
        elif self.vinco.n != n_obs:
            if not self._vinco_unknown:
                self.note("VINCO card count from deltas differs from the view; resynced as unknown cards")
            try:
                diff = n_obs - self.vinco.n
                (self.vinco.gain_unknown if diff > 0 else self.vinco.lose_unknown)(abs(diff))
            except HandInconsistency:
                self.vinco = HandBelief.unknown(n_obs, cap=19 - hand)
        try:
            self.vinco.cap(19 - hand)
        except HandInconsistency:
            self.note("VINCO hand belief contradicted the bank bound; reset")
            self.vinco = HandBelief.unknown(n_obs, cap=19 - hand)
        self._vinco_unknown = self._vinco_broken = self._human_unsure = False
        for q in (0, 1):
            pq = _seat_item(players, self.dseat(q))
            if _int(pq.get("knights")) != self.played[q, KNIGHT]:
                self.note("knight count from events differs from players[].knights")
                self.played[q, KNIGHT] = _int(pq.get("knights"))
        if self.history_complete:
            if _int(pv.get("dev_cards")) != self.bought[vin] - int(self.played[vin].sum()):
                self.note("VINCO dev card count from events differs from players[].dev_cards")
            mine = int(np.sum(view.get("dev_old") or 0) + np.sum(view.get("dev_new") or 0))
            if mine != self.bought[hum] - int(self.played[hum].sum()):
                self.note("human dev card count from events differs from the view")
            if self.setup_step >= 4 and _int(view.get("turn")) != self.turn:
                self.note("view.turn differs from the engine turn counter (end_turn count)")
        owner, _, _ = self.bmap.pieces(view["board"], self.eseat)
        for q in (0, 1):
            self.ratio[q] = _ratios(self.node_port, owner, q).tolist()
        if _int(view.get("last_roll")) != self.last_roll and self.dice_reliable:
            self.note("view.last_roll differs from the last roll event")
        phase = PHASE_IDS.get(view.get("phase"))
        decision = self.eseat(view["decision_player"]) if view.get("decision_player") in (0, 1) else None
        over = view.get("winner") is not None or bool(view.get("truncated"))
        if not over and phase is not None and phase != P_DISCARD and decision is not None and decision != self.cur:
            self.note("decision player differs from the tracked current player")
            self.cur = decision
        if phase == P_DISCARD and decision == hum and _int(view.get("discard_required")) != self.discard_left[hum]:
            self.note("discard_required differs from floor(cards / 2) at the seven")
            self.discard_left[hum] = _int(view.get("discard_required"))

    def summary(self) -> dict:
        sevens = [sum(1 for p, t in self.rolls if p == q and t == 7) for q in (0, 1)]
        repeats = sum(1 for i, (_, t) in enumerate(self.rolls) if t in [x for _, x in self.rolls[max(0, i - 5) : i]])
        return {
            "revision": self.rev,
            "first_placer_dcog_seat": self.flip,
            "human_engine_seat": self.human,
            "rolls": len(self.rolls),
            "sevens_by_engine_seat": sevens,
            "repeats_within_5": repeats,
            "loglik_balanced": round(self.loglik["balanced"], 3),
            "loglik_2d6": round(self.loglik["2d6"], 3),
            "impossible_under_balanced": self.impossible_rolls,
            "private_events": self.private_events,
            "vinco_hand_exact": self.vinco.is_exact,
            "history_complete": self.history_complete,
            "board_method": None if self.bmap is None else self.bmap.method,
            "notes": self.notes,
        }


def _template() -> dict:
    return {name: (np.zeros(n, np.int32) if n > 1 else 0) for name, n in E.STATE_FIELDS}


def _ratios(node_port: np.ndarray, owner: np.ndarray, p: int) -> np.ndarray:
    ratio = np.full(NR, 4, np.int32)
    for n in np.flatnonzero(owner == p):
        port = int(node_port[n])
        if port == GENERIC_PORT:
            ratio = np.minimum(ratio, 3)
        elif port >= 0:
            ratio[port] = 2
    return ratio


_SCRATCH: dict = {}


def _scratch_game() -> E.Game:
    if "g" not in _SCRATCH:
        _SCRATCH["g"] = E.Game(seed=0, config=E.Config(auto_forced=0))
    return _SCRATCH["g"]


def engine_config(rules: dict | None, balanced: bool = True) -> E.Config:
    r = dict(DEFAULT_RULES)
    r.update({k: v for k, v in (rules or {}).items() if v is not None})
    return E.Config(
        vp_to_win=int(r["victory_points"]),
        discard_limit=int(r["discard_limit"]),
        friendly_robber=int(bool(r["friendly_robber"])),
        friendly_min_vp=int(r["friendly_robber_min_public_vp"]),
        dice_mode=1 if balanced else 0,
        auto_forced=0,
    )


def build_state(tracker: Tracker, view: dict | None = None, *, vinco_hand=None, balanced: bool = True) -> dict:
    view = tracker.view if view is None else view
    if view is None or tracker.bmap is None:
        raise ProtocolError("no view observed yet")
    bmap = tracker.bmap
    b = view["board"]
    st = _template()
    hum, vin = int(tracker.human), tracker.vinco_seat
    players = view["players"]
    pl = {q: _seat_item(players, tracker.dseat(q)) for q in (0, 1)}
    st["tile_res"], st["tile_num"] = bmap.tiles(b)
    st["node_port"] = bmap.node_ports(b)
    owner, level, roads = bmap.pieces(b, tracker.eseat)
    st["node_owner"], st["node_level"], st["edge_owner"] = owner, level, roads
    st["robber"] = int(bmap.tile[int(b["robber"])])

    hands = {hum: np.asarray(view["hand"], np.int64)}
    hands[vin] = np.asarray(tracker.vinco.expected() if vinco_hand is None else vinco_hand, np.int64)
    if int(hands[vin].sum()) != _int(pl[vin].get("resources")):
        raise ProtocolError("VINCO hand does not match players[].resources")
    bank = 19 - hands[0] - hands[1]
    if (bank < 0).any():
        raise ProtocolError(f"resource totals exceed 19: bank {bank.tolist()}")

    phase = PHASE_IDS.get(view.get("phase"))
    over = view.get("winner") is not None or bool(view.get("truncated"))
    if over:
        phase = P_OVER
    elif phase is None:
        raise ProtocolError(f"unknown phase {view.get('phase')!r}")
    decision = tracker.eseat(view["decision_player"])
    cur = decision if phase in (P_SETUP_SETTLE, P_SETUP_ROAD, P_PRE_ROLL, P_MAIN, P_ROBBER, P_FREE_ROAD) else tracker.cur

    dev = {hum: np.asarray(view.get("dev_old") or [0] * NR, np.int64), vin: np.zeros(NR, np.int64)}
    dev_new = {hum: np.asarray(view.get("dev_new") or [0] * NR, np.int64), vin: np.zeros(NR, np.int64)}
    played = tracker.played.copy()
    for q in (0, 1):
        played[q, KNIGHT] = _int(pl[q].get("knights"))
    hidden = _int(pl[vin].get("dev_cards"))
    hidden_new = min(tracker.bought_this_turn[vin], hidden) if cur == vin else 0
    pool = DEV_DECK - dev[hum] - dev_new[hum] - played[hum] - played[vin]
    if (pool < 0).any():
        raise ProtocolError(f"development cards exceed the deck: pool {pool.tolist()}")
    order = [KNIGHT, ROADB, YOP, MONO, VPCARD]
    for i in range(hidden):
        for c in order:
            if pool[c] > 0:
                pool[c] -= 1
                (dev_new if i < hidden_new else dev)[vin][c] += 1
                break
        else:
            raise ProtocolError("VINCO holds more development cards than remain")
    deck = [c for c in range(NR) for _ in range(int(pool[c]))]
    st["deck_n"] = len(deck)
    st["deck"] = np.array(deck + [0] * (25 - len(deck)), np.int32)

    for q in (0, 1):
        own = (owner == q)
        n_settle, n_city = int((own & (level == 1)).sum()), int((own & (level == 2)).sum())
        st[f"p{q}_res"] = hands[q].astype(np.int32)
        st[f"p{q}_dev"] = dev[q].astype(np.int32)
        st[f"p{q}_dev_new"] = dev_new[q].astype(np.int32)
        st[f"p{q}_played"] = played[q].astype(np.int32)
        st[f"p{q}_settlements_left"] = 5 - n_settle
        st[f"p{q}_cities_left"] = 4 - n_city
        st[f"p{q}_roads_left"] = 15 - int((roads == q).sum())
        st[f"p{q}_ratio"] = _ratios(st["node_port"], owner, q)
        st[f"p{q}_n_settle"] = n_settle
        st[f"p{q}_n_city"] = n_city
        st[f"p{q}_traded_for"] = (tracker.traded_for if q == cur else np.zeros(NR)).astype(np.int32)
    st["bank"] = bank.astype(np.int32)

    st["phase"] = phase
    st["cur"] = cur
    st["decision"] = decision
    st["setup_step"] = tracker.setup_step
    last_settle = tracker.last_settle
    if phase == P_SETUP_ROAD:
        T = engine_topology()
        lone = [
            int(n)
            for n in np.flatnonzero(owner == cur)
            if not any(roads[e] == cur for e in T.node_edges[int(n)])
        ]
        if len(lone) == 1:
            last_settle = lone[0]
    st["last_settle"] = last_settle
    st["dev_played"] = int(tracker.dev_played)
    st["free_roads"] = tracker.free_roads
    st["ret_phase"] = tracker.ret_phase
    discard_left = list(tracker.discard_left)
    if phase == P_DISCARD and decision == hum and _int(view.get("discard_required")) > 0:
        discard_left[hum] = _int(view.get("discard_required"))
    st["discard_left"] = np.array(discard_left, np.int32)
    lr = [q for q in (0, 1) if pl[q].get("longest_road")]
    la = [q for q in (0, 1) if pl[q].get("largest_army")]
    st["lr_holder"] = lr[0] if lr else -1
    st["la_holder"] = la[0] if la else -1
    st["winner"] = tracker.eseat(view["winner"]) if view.get("winner") is not None else -1
    st["truncated"] = int(bool(view.get("truncated")))
    st["last_roll"] = _int(view.get("last_roll"))
    st["balanced"] = int(balanced)
    st["turn"] = tracker.turn if tracker.history_complete else _int(view.get("turn"))
    st["nactions"] = tracker.nactions
    st.update(tracker.dice.fields() if balanced else BalancedDice().fields())

    g = _scratch_game()
    g.set_state(st)
    for q in (0, 1):
        st[f"p{q}_road_len"] = g.longest_road(q)
        shown = pl[q].get("road_length")
        if shown is not None and int(shown) != st[f"p{q}_road_len"]:
            tracker.note("players[].road_length differs from the engine's longest road")
    if view.get("trade_ratios") is not None and list(map(int, view["trade_ratios"])) != st[f"p{hum}_ratio"].tolist():
        tracker.note("view.trade_ratios differ from ratios computed from ports")
    return st


@dataclass
class LegalCheck:

    mask: np.ndarray
    engine: np.ndarray
    offered: np.ndarray
    engine_only: list[int]
    dcog_only: list[dict]
    yop_single: bool

    @property
    def ok(self) -> bool:
        return not self.engine_only and not self.dcog_only


class ActionCodec:

    def __init__(self, bmap: BoardMap):
        self.bmap = bmap

    def encode(self, a: int, *, yop_single: bool = False) -> dict:
        a = int(a)
        bm = self.bmap
        if a < E.A_CITY:
            return {"kind": "build_settlement", "args": [int(bm.node_inv[a - E.A_SETTLE])]}
        if a < E.A_ROAD:
            return {"kind": "build_city", "args": [int(bm.node_inv[a - E.A_CITY])]}
        if a < E.A_ROBBER:
            return {"kind": "build_road", "args": [int(bm.edge_inv[a - E.A_ROAD])]}
        if a < E.A_BUYDEV:
            return {"kind": "move_robber", "args": [int(bm.tile_inv[a - E.A_ROBBER])]}
        if a == E.A_BUYDEV:
            return {"kind": "buy_dev", "args": []}
        if a < E.A_KNIGHT:
            give, get = E.TRADE_PAIRS[a - E.A_TRADE]
            return {"kind": "bank_trade", "args": [int(give), int(get)]}
        if a == E.A_KNIGHT:
            return {"kind": "play_knight", "args": []}
        if a == E.A_ROADB:
            return {"kind": "play_road_building", "args": []}
        if a < E.A_MONO:
            x, y = E.YOP_PAIRS[a - E.A_YOP]
            return {"kind": "play_year_of_plenty", "args": [int(x)] if yop_single and x == y else [int(x), int(y)]}
        if a < E.A_ROLL:
            return {"kind": "play_monopoly", "args": [int(a - E.A_MONO)]}
        if a == E.A_ROLL:
            return {"kind": "roll", "args": []}
        if a == E.A_END:
            return {"kind": "end_turn", "args": []}
        raise ValueError("discards are submitted as one 5-count vector (see discard_action)")

    @staticmethod
    def discard_action(counts) -> dict:
        return {"kind": "discard", "args": [int(c) for c in counts]}

    def decode(self, action: dict) -> int | list[int]:
        kind = action.get("kind")
        args = [int(x) for x in (action.get("args") or [])]
        bm = self.bmap
        if kind == "build_settlement":
            return E.A_SETTLE + int(bm.node[args[0]])
        if kind == "build_city":
            return E.A_CITY + int(bm.node[args[0]])
        if kind == "build_road":
            return E.A_ROAD + int(bm.edge[args[0]])
        if kind == "move_robber":
            return E.A_ROBBER + int(bm.tile[args[0]])
        if kind == "buy_dev":
            return E.A_BUYDEV
        if kind == "bank_trade":
            return E.A_TRADE + E.TRADE_PAIRS.index((args[0], args[1]))
        if kind == "play_knight":
            return E.A_KNIGHT
        if kind == "play_road_building":
            return E.A_ROADB
        if kind == "play_year_of_plenty":
            pair = (args[0], args[0]) if len(args) == 1 else tuple(sorted(args[:2]))
            return E.A_YOP + E.YOP_PAIRS.index(pair)
        if kind == "play_monopoly":
            return E.A_MONO + args[0]
        if kind == "roll":
            return E.A_ROLL
        if kind == "end_turn":
            return E.A_END
        if kind == "discard":
            if len(args) != NR or min(args) < 0:
                raise ValueError(f"discard needs 5 non-negative counts, got {args}")
            return [E.A_DISCARD + r for r in range(NR) for _ in range(args[r])]
        raise ValueError(f"unknown action kind {kind!r}")

    def offered(self, view: dict, human_decides_discard: bool) -> tuple[np.ndarray, list[dict], bool]:
        mask = np.zeros(E.NUM_ACTIONS, bool)
        bad: list[dict] = []
        if human_decides_discard:
            hand = view.get("hand") or [0] * NR
            for r in range(NR):
                mask[E.A_DISCARD + r] = int(hand[r]) > 0
            return mask, bad, False
        yop = [a for a in view.get("actions") or [] if a.get("kind") == "play_year_of_plenty"]
        single = bool(yop) and all(len(a.get("args") or []) == 1 for a in yop)
        for action in view.get("actions") or []:
            if action.get("kind") == "discard":
                continue
            try:
                a = self.decode(action)
            except (ValueError, IndexError, TypeError, KeyError):
                bad.append(action)
                continue
            mask[a] = True
        return mask, bad, single


Policy = Callable[[E.Game, np.ndarray], int]


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)

    def act(game: E.Game, mask: np.ndarray) -> int:
        return int(rng.choice(np.flatnonzero(mask)))

    return act


def bot_policy(kind: int = E.BOT_GREEDY, seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)

    def act(game: E.Game, mask: np.ndarray) -> int:
        a = int(game.bot_action(kind))
        if 0 <= a < E.NUM_ACTIONS and mask[a]:
            return a
        return int(rng.choice(np.flatnonzero(mask)))

    return act


def player_policy(player) -> Policy:

    def act(game: E.Game, mask: np.ndarray) -> int:
        a, _ = player.act(game)
        if not (0 <= int(a) < E.NUM_ACTIONS and mask[int(a)]):
            raise DcogError(f"player chose {a} ({E.action_name(int(a))}), which is not allowed here")
        return int(a)

    return act


class Adapter:

    def __init__(self, policy: Policy | None = None, *, balanced: bool = True, strict_geometry: bool = True, seed: int = 0):
        self.policy = policy or bot_policy(E.BOT_GREEDY, seed)
        self.balanced = balanced
        self.seed = seed
        self.tracker = Tracker(strict_geometry=strict_geometry)
        self.reports: list[dict] = []

    @property
    def codec(self) -> ActionCodec:
        return ActionCodec(self.tracker.bmap)

    def observe(self, match: dict) -> None:
        self.tracker.observe(match)

    @property
    def view(self) -> dict | None:
        return self.tracker.view

    def is_my_decision(self) -> bool:
        v = self.view
        return bool(
            v is not None
            and not v.get("thinking")
            and v.get("winner") is None
            and not v.get("truncated")
            and v.get("decision_player") == v.get("human")
            and v.get("phase") in PHASE_IDS
        )

    def state(self, vinco_hand=None) -> dict:
        return build_state(self.tracker, vinco_hand=vinco_hand, balanced=self.balanced)

    def game(self, vinco_hand=None) -> E.Game:
        g = E.Game(seed=self.seed + self.tracker.rev, config=engine_config(self.tracker.rules, self.balanced))
        g.set_state(self.state(vinco_hand))
        return g

    def sampled_game(self, rng: np.random.Generator) -> E.Game:
        g = self.game(self.tracker.vinco.sample(rng))
        g.determinize(int(self.tracker.human), int(rng.integers(1 << 62)))
        return g

    def legal(self, game: E.Game | None = None) -> LegalCheck:
        g = self.game() if game is None else game
        engine = g.legal().astype(bool)
        v = self.view
        discard = v.get("phase") == "discard" and v.get("decision_player") == v.get("human")
        offered, bad, single = self.codec.offered(v, discard)
        mask = engine & offered
        engine_only = [int(a) for a in np.flatnonzero(engine & ~offered)]
        dcog_only = bad + [self.codec.encode(int(a), yop_single=single) for a in np.flatnonzero(offered & ~engine)]
        return LegalCheck(mask, engine, offered, engine_only, dcog_only, single)

    def decide(self, *, exclude: Iterable[dict] = (), record: bool = True) -> dict | None:
        action = self._decide(list(exclude))
        if action is not None and record:
            self.tracker.submitted[int(self.view["revision"]) + 1] = action
        return action

    def _decide(self, exclude: list[dict]) -> dict | None:
        if not self.is_my_decision():
            return None
        v = self.view
        g = self.game()
        g.vp_belief = self.vp_belief(g)
        chk = self.legal(g)
        if not chk.ok:
            self.reports.append(
                {
                    "revision": v["revision"],
                    "phase": v["phase"],
                    "engine_only": [E.action_name(a) for a in chk.engine_only],
                    "dcog_only": chk.dcog_only,
                }
            )
        for bad in exclude:
            if bad.get("kind") == "discard":
                raise DcogError(f"the server rejected the discard {bad.get('args')} (discard_required/hand mismatch?)")
            try:
                chk.mask[self.codec.decode(bad)] = False
            except (ValueError, IndexError, TypeError, KeyError):
                pass
        if v["phase"] == "discard":
            k = _int(v.get("discard_required"))
            counts = [0] * NR
            local = g.clone()
            for _ in range(k):
                m = np.zeros(E.NUM_ACTIONS, bool)
                m[E.A_DISCARD : E.A_DISCARD + NR] = local.legal()[E.A_DISCARD : E.A_DISCARD + NR].astype(bool)
                if local.decision != self.tracker.human or not m.any():
                    raise DcogError("engine copy left the discard before discard_required cards were chosen")
                a = self._choose(local, m)
                counts[a - E.A_DISCARD] += 1
                local.apply(a)
            return ActionCodec.discard_action(counts)
        legal = np.flatnonzero(chk.mask)
        if len(legal) == 0:
            offered = [
                a
                for a in v.get("actions") or []
                if a.get("kind") != "discard" and {"kind": a.get("kind"), "args": list(a.get("args") or [])} not in exclude
            ]
            self.tracker.note("engine and dcog share no legal action; submitted a dcog action as-is")
            for kind in ("roll", "end_turn"):
                for a in offered:
                    if a.get("kind") == kind:
                        return {"kind": kind, "args": list(a.get("args") or [])}
            if not offered:
                raise DcogError("no legal action offered")
            return {"kind": offered[0]["kind"], "args": list(offered[0].get("args") or [])}
        a = int(legal[0]) if len(legal) == 1 else self._choose(g, chk.mask)
        return self.codec.encode(a, yop_single=chk.yop_single)

    def vp_belief(self, g: E.Game) -> list[float] | None:
        try:
            from . import vp_belief as B

            tr = self.tracker
            ages = B.card_ages(B.tracker_events(tr.moves, tr.vinco_seat))
            p = B.game_belief(g, int(tr.human), ages)
            return None if p is None else [float(x) for x in p]
        except Exception:
            return None

    def _choose(self, game: E.Game, mask: np.ndarray) -> int:
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])
        a = int(self.policy(game, mask))
        if not mask[a]:
            raise DcogError(f"policy chose {E.action_name(a)}, which is not allowed here")
        return a


DEFAULT_BASE_URL = "https://catan.dcog.com"
BOT_NAME = "catan-bot"
BOT_VERSION = "0.1"
PERMISSION_MESSAGE = (
    "Live play against catan.dcog.com is disabled. Distributed's terms require contacting terms@distributed.inc "
    "before running automated clients; pass permission=True only after "
    "they have confirmed."
)


def user_agent(contact: str | None = None) -> str:
    tail = f"; contact: {contact}" if contact else ""
    return f"{BOT_NAME}/{BOT_VERSION} (automated client{tail})"


class TransportError(DcogError):
    pass


class HttpError(DcogError):
    def __init__(self, status: int, code: str | None, message: str | None):
        super().__init__(f"HTTP {status} {code or ''}: {message or ''}".strip())
        self.status, self.code, self.message = status, code, message


class UrllibTransport:

    def __init__(self, base_url: str = DEFAULT_BASE_URL, *, permission: bool = False, cookie_file: str | None = None):
        if permission is not True:
            raise PermissionError(PERMISSION_MESSAGE)
        import http.cookiejar
        import urllib.request

        self.base_url = base_url.rstrip("/")
        self.cookie_file = cookie_file
        self.jar = http.cookiejar.MozillaCookieJar(cookie_file) if cookie_file else http.cookiejar.CookieJar()
        if cookie_file and Path(cookie_file).exists():
            self.jar.load(ignore_discard=True)
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def request(self, method: str, path: str, body: dict | None, headers: dict, timeout: float):
        import urllib.error
        import urllib.request

        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                status, raw, resp_headers = resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            status, raw, resp_headers = exc.code, exc.read(), dict(exc.headers or {})
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise TransportError(str(exc)) from exc
        if self.cookie_file:
            self.jar.save(ignore_discard=True)
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = None
        return status, parsed, resp_headers


class DcogClient:

    ALLOWED = (
        ("GET", re.compile(r"/api/session")),
        ("POST", re.compile(r"/api/games")),
        ("GET", re.compile(r"/api/games/[A-Za-z0-9_\-]+")),
        ("POST", re.compile(r"/api/games/[A-Za-z0-9_\-]+/actions")),
        ("POST", re.compile(r"/api/games/[A-Za-z0-9_\-]+/resign")),
    )
    RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        transport,
        *,
        contact: str | None = None,
        min_interval: float = 1.0,
        max_attempts: int = 8,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        max_retry_after: float = 600.0,
        timeout: float = 90.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] | None = None,
    ):
        self.transport = transport
        self.user_agent = user_agent(contact)
        self.visit_id = str(uuid.uuid4())
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.max_retry_after = max_retry_after
        self.timeout = timeout
        self.clock = clock
        self.sleep = sleep
        self.log = log or (lambda msg: None)
        self._lock = threading.Lock()
        self._last_request = -math.inf
        self.idle_timeout_s = 1800.0
        self.last_progress: float | None = None
        self.revisions: dict[str, int] = {}
        self.requests = 0

    def _headers(self, body) -> dict:
        h = {"User-Agent": self.user_agent, "Accept": "application/json", "X-Catan-Visit": self.visit_id}
        if body is not None:
            h["Content-Type"] = "application/json"
        return h

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        if not any(m == method and rx.fullmatch(path) for m, rx in self.ALLOWED):
            raise PermissionError(f"{method} {path} is outside the guest game API this client may call")
        with self._lock:
            delay = self.backoff_base
            last_exc: Exception | None = None
            for attempt in range(self.max_attempts):
                wait = self._last_request + self.min_interval - self.clock()
                if wait > 0:
                    self.sleep(wait)
                self._last_request = self.clock()
                self.requests += 1
                retry_after = None
                try:
                    status, data, headers = self.transport.request(method, path, body, self._headers(body), self.timeout)
                except TransportError as exc:
                    last_exc = exc
                    self.log(f"{method} {path}: {exc}; retrying the same command")
                else:
                    info = data if isinstance(data, dict) else {}
                    if 200 <= status < 300 and isinstance(data, dict):
                        return data
                    if not (200 <= status < 300 or status in self.RETRY_STATUS or status >= 500):
                        raise HttpError(status, info.get("code"), info.get("error"))
                    last_exc = HttpError(status, info.get("code"), info.get("error") or "invalid or retryable response")
                    self.log(f"{method} {path}: {last_exc}; retrying the same command")
                    try:
                        retry_after = float((headers or {}).get("Retry-After"))
                    except (TypeError, ValueError):
                        retry_after = None
                if attempt + 1 < self.max_attempts:
                    if retry_after is not None and retry_after > self.max_retry_after:
                        raise TransportError(f"{method} {path}: server asked to wait {retry_after:.0f}s; not retrying early")
                    self.sleep(max(retry_after or 0.0, delay))
                    delay = min(self.backoff_max, delay * 2)
            raise TransportError(f"{method} {path}: gave up after {self.max_attempts} attempts ({last_exc})")

    def _track(self, match: dict) -> dict:
        view = match.get("view") or {}
        mid, rev = match.get("id"), view.get("revision")
        if mid is not None and rev is not None:
            if int(rev) > self.revisions.get(mid, -1):
                self.revisions[mid] = int(rev)
                self.last_progress = self.clock()
        return match

    def idle_remaining(self) -> float:
        if self.last_progress is None:
            return self.idle_timeout_s
        return self.idle_timeout_s - (self.clock() - self.last_progress)

    def session(self) -> dict:
        s = self.request("GET", "/api/session")
        if s.get("idleTimeoutMs"):
            self.idle_timeout_s = float(s["idleTimeoutMs"]) / 1000.0
        if s.get("user") is not None:
            raise DcogError("this session is signed in; the bot plays as a guest only (use a fresh cookie jar)")
        return s

    def create_game(self) -> dict:
        return self._track(self.request("POST", "/api/games", {"commandId": str(uuid.uuid4())}))

    def get_game(self, match_id: str) -> dict:
        return self._track(self.request("GET", f"/api/games/{match_id}"))

    def act(self, match_id: str, revision: int, action: dict) -> dict:
        body = {
            "revision": int(revision),
            "commandId": str(uuid.uuid4()),
            "action": {"kind": str(action["kind"]), "args": [int(x) for x in action.get("args") or []]},
        }
        return self._track(self.request("POST", f"/api/games/{match_id}/actions", body))

    def resign(self, match_id: str, revision: int) -> dict:
        body = {"revision": int(revision), "commandId": str(uuid.uuid4())}
        return self._track(self.request("POST", f"/api/games/{match_id}/resign", body))


def is_terminal(match: dict) -> bool:
    return bool(match.get("result")) or match.get("status") in TERMINAL_STATUSES


def play_game(
    client: DcogClient,
    adapter: Adapter,
    *,
    on_match: Callable[[dict], None] | None = None,
    log: Callable[[str], None] = print,
    poll_initial: float = 2.0,
    poll_max: float = 20.0,
    max_requests: int = 20000,
    idle_margin_s: float = 120.0,
) -> dict:
    on_match = on_match or (lambda m: None)
    sess = client.session()
    active = sess.get("activeMatchId")
    match = client.get_game(active) if active else client.create_game()
    on_match(match)
    match_id = match["id"]
    log(f"match {match_id} ({'resumed' if active else 'created'})")
    poll = poll_initial
    rejected: dict[int, list[dict]] = {}
    for _ in range(max_requests):
        adapter.observe(match)
        if is_terminal(match):
            log(f"match {match_id} finished: {match.get('result') or match.get('status')}")
            return match
        view = match.get("view")
        if not adapter.is_my_decision():
            client.sleep(poll)
            poll = min(poll * 1.5, poll_max)
            match = client.get_game(match_id)
            on_match(match)
            continue
        poll = poll_initial
        if client.idle_remaining() < idle_margin_s:
            log(f"warning: {client.idle_remaining():.0f}s left before the idle timeout")
        revision = int(view["revision"])
        action = adapter.decide(exclude=rejected.get(revision, ()))
        try:
            match = client.act(match_id, revision, action)
        except HttpError as exc:
            if exc.status not in (400, 409):
                raise
            log(f"action {action} at revision {revision} rejected ({exc}); reloading the game")
            adapter.tracker.note(f"server rejected an action with HTTP {exc.status} ({exc.code})")
            adapter.tracker.submitted.pop(revision + 1, None)
            if exc.status == 400:
                rejected.setdefault(revision, []).append(action)
                if len(rejected[revision]) > 3:
                    raise DcogError(f"the server rejected {len(rejected[revision])} actions at revision {revision}")
            match = client.get_game(match_id)
        on_match(match)
    raise DcogError("request budget exhausted before the game ended")


def _read_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def load_matches(paths: Iterable[str | Path]) -> list[dict]:
    out: list[dict] = []
    for p in paths:
        p = Path(p)
        files = sorted(x for x in p.iterdir() if x.name.endswith((".json", ".json.gz"))) if p.is_dir() else [p]
        for f in files:
            data = _read_json(f)
            if isinstance(data, dict) and "matches" in data:
                data = data["matches"]
            out.extend(data if isinstance(data, list) else [data])
    return out


def replay_matches(matches: list[dict], adapter: Adapter, log: Callable[[str], None] | None = None) -> list[dict]:
    out = []
    for i, match in enumerate(matches):
        adapter.observe(match)
        if not adapter.is_my_decision() or i + 1 >= len(matches):
            continue
        view = adapter.view
        decision = adapter.decide(record=False)
        nxt = matches[i + 1]
        played = None
        for ev in nxt.get("events") or []:
            if _int(ev.get("revision"), -1) == int(view["revision"]) + 1 and ev.get("seat") == view.get("human"):
                played = {"kind": ev.get("kind"), "args": ev.get("args")}
        row = {"revision": int(view["revision"]), "phase": view["phase"], "decision": decision, "played": played}
        out.append(row)
        if log:
            same = "" if played is None else ("  (same)" if played == decision else f"  (played {played})")
            log(f"rev {row['revision']:4d} {row['phase']:<16} -> {decision}{same}")
    return out
