from __future__ import annotations

import gzip
import json
import math
import re
import socket
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _no_network(*args, **kwargs):
    raise RuntimeError("network access is disabled in tests/test_dcog.py")


socket.socket.connect = _no_network
socket.socket.connect_ex = _no_network
socket.create_connection = _no_network
socket.getaddrinfo = _no_network

from catan import dcog as D
from catan import engine as E

FIXTURE = ROOT / "tests" / "fixtures" / "dcog_synthetic_match.json.gz"
T = D.engine_topology()
PHASE_NAMES = {v: k for k, v in D.PHASE_IDS.items()}
NN, NE, NT = E.NUM_NODES, E.NUM_EDGES, E.NUM_TILES
GLOB0 = NN * E.F_NODE + NE * E.F_EDGE + NT * E.F_TILE
OPP_RES = slice(GLOB0 + 5, GLOB0 + 10)
BANK = slice(GLOB0 + 34, GLOB0 + 39)
OPP_HAND = [slice(GLOB0 + E.LAYOUT["glob"][k].start, GLOB0 + E.LAYOUT["glob"][k].stop)
            for k in ("need_op", "need_trade_op", "eta_op", "vp_gain_op")]


def d6(rot: int, reflect: bool) -> np.ndarray:
    a = math.radians(60 * rot)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return r @ np.diag([1.0, -1.0]) if reflect else r


def plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.item() if hasattr(v, "item") else v.tolist()))


class Synth:

    def __init__(
        self,
        seed: int,
        *,
        human: int = 0,
        flip: int = 0,
        rot: int = 0,
        reflect: bool = False,
        lattice: bool = True,
        scale: float = 1.0,
        offset=(0.0, 0.0),
        relabel: bool = True,
        private_discards: bool = False,
        private_discard_args: bool = False,
        null_steals: bool = False,
        private_yop: bool = False,
        superset: bool = False,
        drop_monopoly: bool = False,
        deltas_as_dict: bool = False,
        last_roll_none: bool = False,
        dice_mode: int = 1,
        log_window: int | None = None,
    ):
        self.g = E.Game(seed=seed, config=E.Config(auto_forced=0, dice_mode=dice_mode))
        self.rng = np.random.default_rng(seed * 7919 + 17)
        rng = self.rng
        self.human, self.flip = human, flip
        self.private_discards, self.private_discard_args = private_discards, private_discard_args
        self.null_steals, self.superset, self.deltas_as_dict = null_steals, superset, deltas_as_dict
        self.private_yop = private_yop
        self.drop_r = int(rng.integers(5)) if drop_monopoly else None
        self.last_roll_none, self.log_window = last_roll_none, log_window
        self.match_id = f"synthetic-{seed}"
        perm = (lambda n: rng.permutation(n)) if relabel else (lambda n: np.arange(n))
        self.tile_d2e, self.node_d2e, self.edge_d2e = perm(NT), perm(NN), perm(NE)
        self.tile_e2d, self.node_e2d, self.edge_e2d = (np.argsort(x) for x in (self.tile_d2e, self.node_d2e, self.edge_d2e))
        self.G = d6(rot, reflect)
        stretch = np.array([2 / math.sqrt(3), 2.0]) if lattice else np.array([1.0, 1.0])
        self.A = stretch * scale

        def pos(xy):
            return [round(float(v), 6) for v in (self.G @ xy) * self.A + np.asarray(offset)]

        st = self.g.state()
        rings = []
        for i in range(NT):
            ring = [int(self.node_e2d[n]) for n in T.tile_nodes[self.tile_d2e[i]]]
            k = int(rng.integers(6)) if relabel else 0
            ring = ring[k:] + ring[:k]
            if relabel and rng.random() < 0.5:
                ring = ring[::-1]
            rings.append(ring)
        edges = []
        for j in range(NE):
            a, b = (int(self.node_e2d[n]) for n in T.edge_nodes[self.edge_d2e[j]])
            edges.append([a, b] if not relabel or rng.random() < 0.5 else [b, a])
        ports = []
        for a, b, kind in D.ports_from_node_port(st["node_port"]):
            ports.append(
                {
                    "nodes": [int(self.node_e2d[a]), int(self.node_e2d[b])],
                    "resource": None if kind == D.GENERIC_PORT else kind,
                    "ratio": 3 if kind == D.GENERIC_PORT else 2,
                }
            )
        if relabel:
            rng.shuffle(ports)
        self.static = {
            "hex_nodes": rings,
            "hex_positions": [pos(T.tile_xy[self.tile_d2e[i]]) for i in range(NT)],
            "node_positions": [pos(T.node_xy[self.node_d2e[j]]) for j in range(NN)],
            "edge_nodes": edges,
            "resources": [None if st["tile_res"][t] == D.DESERT else int(st["tile_res"][t]) for t in self.tile_d2e],
            "numbers": [None if st["tile_res"][t] == D.DESERT else int(st["tile_num"][t]) for t in self.tile_d2e],
            "ports": ports,
        }
        self.revision = 0
        self.events: list[dict] = []
        self.log: list[dict] = []
        self._discard = None
        self.private_vinco = 0
        self.private_yops = 0
        self.extras: list[dict] = []
        self.dropped: list[int] = []

    def dseat(self, s: int) -> int:
        return int(s) ^ self.flip

    def eseat(self, d: int) -> int:
        return int(d) ^ self.flip

    @property
    def vinco(self) -> int:
        return 1 - self.human

    def encode(self, a: int, bank) -> dict:
        a = int(a)
        if a < E.A_CITY:
            return {"kind": "build_settlement", "args": [int(self.node_e2d[a])]}
        if a < E.A_ROAD:
            return {"kind": "build_city", "args": [int(self.node_e2d[a - E.A_CITY])]}
        if a < E.A_ROBBER:
            return {"kind": "build_road", "args": [int(self.edge_e2d[a - E.A_ROAD])]}
        if a < E.A_BUYDEV:
            return {"kind": "move_robber", "args": [int(self.tile_e2d[a - E.A_ROBBER])]}
        if a == E.A_BUYDEV:
            return {"kind": "buy_dev", "args": []}
        if a < E.A_KNIGHT:
            return {"kind": "bank_trade", "args": list(E.TRADE_PAIRS[a - E.A_TRADE])}
        if a == E.A_KNIGHT:
            return {"kind": "play_knight", "args": []}
        if a == E.A_ROADB:
            return {"kind": "play_road_building", "args": []}
        if a < E.A_MONO:
            x, y = E.YOP_PAIRS[a - E.A_YOP]
            normal = any((bank[p] >= 2) if p == q else (bank[p] >= 1 and bank[q] >= 1) for p, q in E.YOP_PAIRS)
            return {"kind": "play_year_of_plenty", "args": [x, y] if normal else [x]}
        if a < E.A_ROLL:
            return {"kind": "play_monopoly", "args": [a - E.A_MONO]}
        if a == E.A_ROLL:
            return {"kind": "roll", "args": []}
        if a == E.A_END:
            return {"kind": "end_turn", "args": []}
        raise ValueError(a)

    def decode(self, action: dict) -> list[int]:
        kind, args = action["kind"], [int(x) for x in action.get("args") or []]
        if kind == "discard":
            return [E.A_DISCARD + r for r in range(5) for _ in range(args[r])]
        if kind == "build_settlement":
            return [E.A_SETTLE + int(self.node_d2e[args[0]])]
        if kind == "build_city":
            return [E.A_CITY + int(self.node_d2e[args[0]])]
        if kind == "build_road":
            return [E.A_ROAD + int(self.edge_d2e[args[0]])]
        if kind == "move_robber":
            return [E.A_ROBBER + int(self.tile_d2e[args[0]])]
        if kind == "bank_trade":
            return [E.A_TRADE + E.TRADE_PAIRS.index(tuple(args))]
        if kind == "play_year_of_plenty":
            pair = (args[0], args[0]) if len(args) == 1 else tuple(sorted(args))
            return [E.A_YOP + E.YOP_PAIRS.index(pair)]
        if kind == "play_monopoly":
            return [E.A_MONO + args[0]]
        fixed = {"buy_dev": E.A_BUYDEV, "play_knight": E.A_KNIGHT, "play_road_building": E.A_ROADB, "roll": E.A_ROLL, "end_turn": E.A_END}
        return [fixed[kind]]

    TEXT = {
        "build_settlement": "built a settlement",
        "build_city": "built a city",
        "build_road": "built a road",
        "move_robber": "moved the robber",
        "buy_dev": "bought a development card",
        "bank_trade": "traded with the bank",
        "play_knight": "played a Knight",
        "play_road_building": "played Road Building",
        "play_year_of_plenty": "played Year of Plenty",
        "play_monopoly": "played Monopoly",
        "end_turn": "ended the turn",
        "discard": "discarded",
    }

    def step(self, a: int) -> dict | None:
        g = self.g
        st0 = g.state()
        p = int(st0["decision"])
        if a >= E.A_DISCARD:
            if self._discard is None:
                self._discard = (p, st0, [0] * 5)
            self._discard[2][a - E.A_DISCARD] += 1
            g.apply(a)
            st1 = g.state()
            if st1["discard_left"][p] > 0 and not g.over:
                return None
            p, st0, counts = self._discard
            self._discard = None
            action = {"kind": "discard", "args": counts}
        else:
            action = self.encode(a, st0["bank"])
            g.apply(a)
            st1 = g.state()
        kind, args = action["kind"], action["args"]
        deltas = {s: (st1[f"p{s}_res"] - st0[f"p{s}_res"]).tolist() for s in (0, 1)}
        vin = self.vinco
        if kind == "discard" and p == vin and self.private_discards:
            deltas[vin] = None
            if not self.private_discard_args:
                args = None
                self.private_vinco += 1
        if kind == "move_robber" and self.null_steals:
            deltas[vin] = None
        if kind == "play_year_of_plenty" and p == vin and self.private_yop:
            deltas[vin], args = None, None
            self.private_vinco += 1
            self.private_yops += 1
        self.revision += 1
        by_d = [deltas[self.eseat(0)], deltas[self.eseat(1)]]
        dd = {str(i): v for i, v in enumerate(by_d)} if self.deltas_as_dict else by_d
        last = int(st1["last_roll"])
        ev = {
            "event": "move",
            "revision": self.revision,
            "seat": self.dseat(p),
            "kind": kind,
            "args": args,
            "deltas": dd,
            "last_roll": last or None,
        }
        text = f"rolled {last}" if kind == "roll" else self.TEXT[kind]
        entry = {
            "revision": self.revision,
            "kind": kind,
            "text": text,
            "seat": self.dseat(p),
            "actor": "You" if p == self.human else "VINCO",
            "deltas": dd,
        }
        self.events.append(plain(ev))
        self.log.append(plain(entry))
        return self.events[-1]

    def actions(self, st) -> list[dict]:
        mask = self.g.legal().astype(bool)
        self.extras, self.dropped = [], []
        if st["phase"] == 4:
            return []
        out = []
        for a in np.flatnonzero(mask):
            if self.drop_r is not None and a == E.A_MONO + self.drop_r:
                self.dropped.append(int(a))
                continue
            out.append(self.encode(a, st["bank"]))
        if self.superset and st["phase"] == 3:
            p = int(st["decision"])
            res, ratio, tf = st[f"p{p}_res"], st[f"p{p}_ratio"], st[f"p{p}_traded_for"]
            for give in range(5):
                if res[give] >= ratio[give] and tf[give]:
                    for get in range(5):
                        if get != give and st["bank"][get] > 0:
                            extra = {"kind": "bank_trade", "args": [give, get]}
                            self.extras.append(extra)
                            out.append(extra)
        order = self.rng.permutation(len(out))
        return [out[i] for i in order]

    def view(self) -> dict:
        g = self.g
        st = g.state()
        hum = self.human
        over = g.over
        board = dict(self.static)
        board["roads"] = [self.dseat(o) if o >= 0 else -1 for o in st["edge_owner"][self.edge_d2e]]
        board["buildings"] = [self.dseat(o) if o >= 0 else -1 for o in st["node_owner"][self.node_d2e]]
        board["levels"] = [int(x) for x in st["node_level"][self.node_d2e]]
        board["robber"] = int(self.tile_e2d[st["robber"]])
        players = [None, None]
        for s in (0, 1):
            pl = {
                "vp": g.total_vp(s) if s == hum else g.public_vp(s),
                "resources": int(st[f"p{s}_res"].sum()),
                "dev_cards": int(st[f"p{s}_dev"].sum() + st[f"p{s}_dev_new"].sum()),
                "road_length": int(st[f"p{s}_road_len"]),
                "knights": int(st[f"p{s}_played"][0]),
                "longest_road": bool(st["lr_holder"] == s),
                "largest_army": bool(st["la_holder"] == s),
            }
            if s == hum:
                pl["resource_hand"] = st[f"p{s}_res"].tolist()
            players[self.dseat(s)] = pl
        phase, decision = int(st["phase"]), int(st["decision"])
        mine = decision == hum and not over
        last = int(st["last_roll"])
        log = self.log[-self.log_window :] if self.log_window else list(self.log)
        return {
            "id": self.match_id,
            "revision": self.revision,
            "human": self.dseat(hum),
            "turn": int(st["turn"]),
            "phase": PHASE_NAMES.get(phase, "game_over"),
            "decision_player": self.dseat(decision),
            "discard_required": int(st["discard_left"][hum]) if phase == 4 and decision == hum else 0,
            "last_roll": last if last else (None if self.last_roll_none else 0),
            "winner": self.dseat(st["winner"]) if st["winner"] >= 0 else None,
            "truncated": bool(st["truncated"]),
            "thinking": False,
            "hand": st[f"p{hum}_res"].tolist(),
            "dev_old": st[f"p{hum}_dev"].tolist(),
            "dev_new": st[f"p{hum}_dev_new"].tolist(),
            "trade_ratios": st[f"p{hum}_ratio"].tolist(),
            "actions": self.actions(st) if mine else [],
            "log": log,
            "rules": {"victory_points": 15, "discard_limit": 9, "friendly_robber": True, "friendly_robber_min_public_vp": 3},
            "board": board,
            "players": players,
        }

    def result(self) -> dict | None:
        g = self.g
        if not g.over:
            return None
        st = g.state()
        hum, vin = self.human, self.vinco
        return {
            "id": self.match_id,
            "username": "Human",
            "won": bool(st["winner"] == hum),
            "reason": "action_limit" if st["truncated"] else "victory",
            "humanScore": g.total_vp(hum),
            "aiScore": g.total_vp(vin),
            "claimed": False,
            "rankedEligible": False,
            "ratingDelta": None,
        }

    def match(self, events: list[dict]) -> dict:
        m = {"id": self.match_id, "status": "completed" if self.g.over else "active", "view": self.view(), "events": events}
        res = self.result()
        if res:
            m["result"] = res
        return plain(m)


def board_alpha(syn: Synth, bmap: D.BoardMap) -> dict:
    a = {"tile": bmap.tile[syn.tile_e2d], "node": bmap.node[syn.node_e2d], "edge": bmap.edge[syn.edge_e2d]}
    for t in range(NT):
        assert set(a["node"][T.tile_nodes[t]].tolist()) == set(T.tile_nodes[a["tile"][t]].tolist()), "not an automorphism"
    for e in range(NE):
        assert frozenset(a["node"][T.edge_nodes[e]].tolist()) == frozenset(T.edge_nodes[a["edge"][e]].tolist())
    np.testing.assert_allclose(T.tile_xy[a["tile"]], T.tile_xy @ syn.G.T, atol=1e-6)
    a["identity"] = all(np.array_equal(a[k], np.arange(len(a[k]))) for k in ("tile", "node", "edge"))
    return a


def permute_state(st: dict, a: dict) -> dict:
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
    for name, kind in (("tile_res", "tile"), ("tile_num", "tile"), ("node_port", "node"), ("node_owner", "node"),
                       ("node_level", "node"), ("edge_owner", "edge")):
        out[name][a[kind]] = st[name]
    out["robber"] = int(a["tile"][st["robber"]])
    if st["last_settle"] >= 0:
        out["last_settle"] = int(a["node"][st["last_settle"]])
    return out


def permute_mask(mask: np.ndarray, a: dict) -> np.ndarray:
    out = mask.copy()
    out[E.A_SETTLE + a["node"]] = mask[E.A_SETTLE : E.A_SETTLE + NN]
    out[E.A_CITY + a["node"]] = mask[E.A_CITY : E.A_CITY + NN]
    out[E.A_ROAD + a["edge"]] = mask[E.A_ROAD : E.A_ROAD + NE]
    out[E.A_ROBBER + a["tile"]] = mask[E.A_ROBBER : E.A_ROBBER + NT]
    return out


def permute_obs(obs: np.ndarray, a: dict) -> np.ndarray:
    out = obs.copy()
    n0, e0, t0 = 0, NN * E.F_NODE, NN * E.F_NODE + NE * E.F_EDGE
    nodes = obs[n0:e0].reshape(NN, E.F_NODE)
    edges = obs[e0:t0].reshape(NE, E.F_EDGE)
    tiles = obs[t0:GLOB0].reshape(NT, E.F_TILE)
    on, oe, ot = np.empty_like(nodes), np.empty_like(edges), np.empty_like(tiles)
    on[a["node"]], oe[a["edge"]], ot[a["tile"]] = nodes, edges, tiles
    out[n0:e0], out[e0:t0], out[t0:GLOB0] = on.reshape(-1), oe.reshape(-1), ot.reshape(-1)
    return out


HIDDEN_ALWAYS = {"deck"}


def check_against_truth(syn: Synth, adapter: D.Adapter, alpha: dict, stats: dict) -> None:
    tr = adapter.tracker
    g = syn.g
    hum, vin = syn.human, syn.vinco
    assert tr.human == hum and tr.flip == syn.flip
    st_true = g.state()
    exp = permute_state(st_true, alpha)
    true_v = st_true[f"p{vin}_res"]
    assert tr.vinco.contains(true_v), (tr.vinco, true_v)
    if syn.private_vinco == 0:
        assert tr.private_events == 0
        assert tr.vinco.is_exact and np.array_equal(tr.vinco.lo, true_v), (tr.vinco, true_v)
    exact = tr.vinco.is_exact
    stats["inexact"] += int(not exact)
    st = adapter.state()
    skip = HIDDEN_ALWAYS | {f"p{vin}_dev", f"p{vin}_dev_new"} | (set() if exact else {f"p{vin}_res", "bank"})
    for name, _ in E.STATE_FIELDS:
        if name in skip:
            continue
        assert np.array_equal(np.asarray(st[name]), np.asarray(exp[name])), (
            f"{name}: rebuilt {np.asarray(st[name]).tolist()} true {np.asarray(exp[name]).tolist()} at rev {syn.revision}"
        )
    for name in (f"p{vin}_dev", f"p{vin}_dev_new"):
        assert int(np.sum(st[name])) == int(np.sum(exp[name])), name
    assert st["deck_n"] == exp["deck_n"]
    if not exact:
        assert np.array_equal(st[f"p{vin}_res"] + st["bank"], exp[f"p{vin}_res"] + exp["bank"])

    rebuilt = adapter.game()
    obs, obs_true = rebuilt.obs(hum), permute_obs(g.obs(hum), alpha)
    keep = np.ones(E.OBS_DIM, bool)
    if not exact:
        keep[OPP_RES] = keep[BANK] = False
        for s in OPP_HAND:
            keep[s] = False
    if alpha["identity"]:
        np.testing.assert_array_equal(obs[keep], obs_true[keep])
    else:
        np.testing.assert_allclose(obs[keep], obs_true[keep], rtol=0, atol=1e-6)
    stats["checks"] += 1

    if g.decision == hum and not g.over:
        true_mask = permute_mask(g.legal().astype(bool), alpha)
        chk = adapter.legal(rebuilt)
        np.testing.assert_array_equal(chk.engine, true_mask)
        dropped = permute_mask(np.isin(np.arange(E.NUM_ACTIONS), syn.dropped), alpha)
        np.testing.assert_array_equal(chk.mask, true_mask & ~dropped)
        assert sorted(chk.engine_only) == sorted(np.flatnonzero(dropped).tolist())
        assert sorted(map(json.dumps, chk.dcog_only)) == sorted(map(json.dumps, syn.extras))
        stats["decisions"] += 1
        stats["mismatch_reports"] += int(not chk.ok)
        action = adapter.decide(record=False)
        if st_true["phase"] == 4:
            assert action["kind"] == "discard" and sum(action["args"]) == st_true["discard_left"][hum]
            assert all(0 <= c <= h for c, h in zip(action["args"], st_true[f"p{hum}_res"]))
        else:
            offered = [json.dumps(x) for x in syn.view()["actions"]]
            assert json.dumps(action) in offered or json.dumps({"kind": action["kind"], "args": action["args"]}) in offered


def hoarder(seed: int, p_end: float = 0.85):
    rng = np.random.default_rng(seed)

    def act(g: E.Game) -> int:
        if g.legal()[E.A_END] and rng.random() < p_end:
            return E.A_END
        return int(g.bot_action(E.BOT_GREEDY))

    return act


def bot_move(bot, g: E.Game) -> int:
    return int(bot(g)) if callable(bot) else int(g.bot_action(bot))


def run_observer_game(seed: int, *, bots=(E.BOT_GREEDY, E.BOT_GREEDY), deliver: str = "step", drop_events: float = 0.0, **kw) -> dict:
    syn = Synth(seed, **kw)
    rng = np.random.default_rng(seed + 99)
    adapter = D.Adapter(D.random_policy(seed), balanced=kw.get("dice_mode", 1) == 1, seed=seed)
    stats = {"checks": 0, "decisions": 0, "inexact": 0, "mismatch_reports": 0, "dropped_batches": 0}
    pending: list[dict] = []
    alpha = None

    def deliver_now():
        nonlocal pending, alpha
        events = pending
        setup_done = syn.g.state()["setup_step"] >= 4
        if drop_events and setup_done and rng.random() < drop_events:
            events = []
            stats["dropped_batches"] += 1
        adapter.observe(syn.match(events))
        pending = []
        if alpha is None:
            alpha = board_alpha(syn, adapter.tracker.bmap)
        check_against_truth(syn, adapter, alpha, stats)

    if deliver == "step" or syn.g.decision == syn.human:
        deliver_now()
    while not syn.g.over:
        ev = syn.step(bot_move(bots[syn.g.decision], syn.g))
        if ev is None:
            continue
        pending.append(ev)
        if deliver == "step" or syn.g.decision == syn.human or syn.g.over:
            deliver_now()
    stats["notes"] = adapter.tracker.notes
    stats["private"] = syn.private_vinco
    stats["private_yop"] = syn.private_yops
    stats["revision"] = syn.revision
    stats["loglik"] = dict(adapter.tracker.loglik)
    return stats


EXPECTED_NOTES = re.compile(r"some moves rebuilt from view\.log")
EXPECTED_NOTES_2D6 = re.compile(r"some moves rebuilt from view\.log|zero probability under balanced dice")


def observer_config(seed: int) -> dict:
    return dict(
        human=seed % 2,
        flip=(seed // 2) % 2,
        rot=seed % 6,
        reflect=seed % 4 == 3,
        lattice=seed % 3 != 0,
        scale=[1.0, 37.0, 0.5, 3.0][seed % 4],
        offset=(float(seed), -2.0 * seed),
        relabel=seed != 0,
        private_discards=seed % 2 == 0,
        private_discard_args=seed % 6 == 4,
        null_steals=seed % 5 == 1,
        private_yop=seed % 4 != 1,
        superset=seed % 3 == 1,
        drop_monopoly=seed % 4 == 2,
        deltas_as_dict=seed % 7 == 3,
        last_roll_none=seed % 2 == 1,
        dice_mode=0 if seed % 8 == 5 else 1,
        log_window=64,
    )


def test_observer_games():
    totals = {"checks": 0, "decisions": 0, "inexact": 0, "mismatch_reports": 0, "dropped_batches": 0, "private": 0,
              "private_yop": 0}
    bot_sets = [(E.BOT_GREEDY, E.BOT_GREEDY), (E.BOT_RANDOM, E.BOT_GREEDY), (E.BOT_GREEDY, E.BOT_RANDOM), (E.BOT_RANDOM, E.BOT_RANDOM)]
    for seed in range(24):
        cfg = observer_config(seed)
        deliver = "protocol" if seed % 3 == 2 else "step"
        drop = 0.3 if seed % 5 == 3 else 0.0
        stats = run_observer_game(seed, bots=bot_sets[seed % 4], deliver=deliver, drop_events=drop, **cfg)
        expected = EXPECTED_NOTES if cfg["dice_mode"] == 1 else EXPECTED_NOTES_2D6
        unexpected = [n for n in stats["notes"] if not expected.search(n)]
        assert not unexpected, (seed, unexpected)
        if cfg["dice_mode"] == 0:
            assert stats["loglik"]["2d6"] > stats["loglik"]["balanced"], stats["loglik"]
        for k in totals:
            totals[k] += stats[k]
    assert totals["mismatch_reports"] > 0 and totals["dropped_batches"] > 0 and totals["private_yop"] > 0
    print("observer games:", totals)
    hoard = {"checks": 0, "inexact": 0, "private": 0, "decisions": 0}
    for seed in range(100, 106):
        human = seed % 2
        bots = [None, None]
        bots[human] = E.BOT_GREEDY if seed % 3 else E.BOT_RANDOM
        bots[1 - human] = hoarder(seed)
        cfg = dict(observer_config(seed), human=human, private_discards=True, private_discard_args=seed == 104,
                   null_steals=seed % 2 == 0, private_yop=True, dice_mode=1)
        stats = run_observer_game(seed, bots=bots, deliver="protocol" if seed % 2 else "step",
                                  drop_events=0.2 if seed == 103 else 0.0, **cfg)
        assert not [n for n in stats["notes"] if not EXPECTED_NOTES.search(n)], (seed, stats["notes"])
        for k in hoard:
            hoard[k] += stats[k]
    assert hoard["private"] >= 10 and hoard["inexact"] > 0, hoard
    print("hoarding VINCO:", hoard)


def synth_board(seed: int, **kw) -> tuple[Synth, dict]:
    syn = Synth(seed, **kw)
    return syn, syn.view()["board"]


def test_board_mapper_symmetries():
    for seed in range(36):
        rot, reflect = seed % 6, (seed // 6) % 2 == 1
        syn, board = synth_board(seed, rot=rot, reflect=reflect, lattice=seed % 3 != 0, scale=[1, 64, 0.01][seed % 3])
        bm = D.BoardMap.from_board(board)
        assert bm.method == "geometry" and bm.candidates == 12 and bm.residual < 1e-3, (seed, bm.candidates)
        board_alpha(syn, bm)
        for inv, fwd in ((bm.tile_inv, bm.tile), (bm.node_inv, bm.node), (bm.edge_inv, bm.edge)):
            assert np.array_equal(inv[fwd], np.arange(len(fwd)))
    syn, board = synth_board(5, relabel=False, rot=0, reflect=False, lattice=False)
    bm = D.BoardMap.from_board(board)
    assert np.array_equal(bm.tile, np.arange(NT)) and np.array_equal(bm.node, np.arange(NN))
    assert np.array_equal(bm.edge, np.arange(NE))


def test_board_mapper_fails_loudly():
    syn, board = synth_board(3)
    garbage = dict(board, hex_positions=[[0.0, 0.0]] * NT)
    try:
        D.BoardMap.from_board(garbage)
        raise AssertionError("degenerate positions were accepted")
    except D.BoardMappingError:
        pass
    bm = D.BoardMap.from_board(garbage, strict_geometry=False)
    assert bm.method == "topology" and bm.candidates == 12
    shuffled = dict(board, hex_positions=list(reversed(board["hex_positions"])))
    try:
        D.BoardMap.from_board(shuffled)
        raise AssertionError("positions inconsistent with hex_nodes were accepted")
    except D.BoardMappingError:
        pass
    broken = json.loads(json.dumps(board))
    broken["hex_nodes"][4][0], broken["hex_nodes"][4][2] = broken["hex_nodes"][4][2], broken["hex_nodes"][4][0]
    for bad in (broken, dict(board, edge_nodes=board["edge_nodes"][:-1] + [board["edge_nodes"][0]])):
        try:
            D.BoardMap.from_board(bad)
            raise AssertionError("broken topology was accepted")
        except D.BoardMappingError:
            pass
    weird_port = json.loads(json.dumps(board))
    weird_port["ports"][0]["ratio"] = 5
    bm = D.BoardMap.from_board(weird_port)
    try:
        bm.node_ports(weird_port)
        raise AssertionError("unsupported port ratio was accepted")
    except D.BoardMappingError:
        pass


def test_hand_belief():
    b = D.HandBelief.exact([5, 0, 0, 0, 5])
    b.lose_unknown(5)
    assert b.n == 5 and b.lo.tolist() == [0] * 5 and b.hi.tolist() == [5, 0, 0, 0, 5]
    assert b.contains([2, 0, 0, 0, 3]) and not b.contains([2, 1, 0, 0, 2])
    e = b.expected()
    assert e.sum() == 5 and b.contains(e)
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert b.contains(b.sample(rng))
    b.apply_delta([-4, 0, 0, 0, 0])
    assert b.lo.tolist() == [0, 0, 0, 0, 0] and b.hi.tolist() == [1, 0, 0, 0, 1] and b.n == 1
    b.apply_delta([0, 0, 0, 0, -1])
    assert b.is_exact and b.lo.tolist() == [0] * 5 and b.n == 0
    b = D.HandBelief.exact([3, 2, 0, 1, 0])
    b.lose_unknown(3)
    b.apply_delta([0, 1, 0, 0, 0])
    b.observe_count(0, 0)
    assert b.is_exact and b.lo.tolist() == [0, 3, 0, 1, 0]
    try:
        D.HandBelief.exact([1, 0, 0, 0, 0]).apply_delta([0, -1, 0, 0, 0])
        raise AssertionError("impossible loss accepted")
    except D.HandInconsistency:
        pass
    b = D.HandBelief.unknown(30, cap=[19, 19, 19, 2, 19])
    assert b.hi[3] == 2 and b.contains([10, 10, 8, 2, 0])


def test_balanced_dice_port():
    for seed in range(6):
        g = E.Game(seed=seed, config=E.Config(auto_forced=0, dice_mode=1))
        dice = D.BalancedDice()
        rolls = 0
        while not g.over:
            st = g.state()
            a = int(g.bot_action(E.BOT_RANDOM if seed % 2 else E.BOT_GREEDY))
            if a == E.A_ROLL:
                p = int(st["cur"])
                np.testing.assert_allclose(dice.distribution(p), g.next_roll_dist(p), atol=1e-12)
                g.apply(a)
                dice.update(p, int(g.state()["last_roll"]))
                for k, v in dice.fields().items():
                    np.testing.assert_array_equal(np.asarray(v), np.asarray(g.state()[k]), err_msg=k)
                rolls += 1
            else:
                g.apply(a)
        assert rolls > 20


def test_action_codec_roundtrip():
    syn, board = synth_board(11)
    bm = D.BoardMap.from_board(board)
    codec = D.ActionCodec(bm)
    for a in range(E.A_DISCARD):
        enc = codec.encode(a)
        assert codec.decode(plain(enc)) == a, (a, enc)
    for r in range(5):
        single = codec.encode(E.A_YOP + E.YOP_PAIRS.index((r, r)), yop_single=True)
        assert single["args"] == [r] and codec.decode(single) == E.A_YOP + E.YOP_PAIRS.index((r, r))
    assert codec.decode({"kind": "play_year_of_plenty", "args": [4, 1]}) == E.A_YOP + E.YOP_PAIRS.index((1, 4))
    assert codec.decode({"kind": "discard", "args": [2, 0, 1, 0, 0]}) == [E.A_DISCARD, E.A_DISCARD, E.A_DISCARD + 2]
    try:
        codec.encode(E.A_DISCARD)
        raise AssertionError("one-card discard encoded")
    except ValueError:
        pass


def test_log_fallback_and_gaps():
    syn = Synth(21, human=0, flip=1, private_discards=False)
    ad = D.Adapter(seed=0)
    ad.observe(syn.match([]))
    for _ in range(60):
        syn.step(int(syn.g.bot_action(E.BOT_GREEDY)))
    ad.observe(syn.match([]))
    assert ad.tracker.history_complete and ad.tracker.rev == syn.revision
    assert np.array_equal(ad.tracker.vinco.lo, syn.g.state()[f"p{syn.vinco}_res"])
    syn2 = Synth(22, human=1, log_window=3)
    ad2 = D.Adapter(seed=0)
    ad2.observe(syn2.match([]))
    for _ in range(40):
        syn2.step(int(syn2.g.bot_action(E.BOT_GREEDY)))
    ad2.observe(syn2.match([]))
    assert not ad2.tracker.history_complete
    assert any("missing from events and log" in n for n in ad2.tracker.notes)
    st = ad2.state()
    assert st["phase"] == syn2.g.state()["phase"]


def test_mid_game_join():
    syn = Synth(31, human=1, log_window=5)
    for _ in range(120):
        if syn.g.over:
            break
        syn.step(int(syn.g.bot_action(E.BOT_GREEDY)))
    while syn.g.decision != syn.human and not syn.g.over:
        syn.step(int(syn.g.bot_action(E.BOT_GREEDY)))
    ad = D.Adapter(seed=0)
    ad.observe(syn.match([]))
    tr = ad.tracker
    assert not tr.history_complete and tr.vinco.contains(syn.g.state()[f"p{syn.vinco}_res"])
    if ad.is_my_decision():
        assert ad.decide() is not None


class FakeServer:

    def __init__(self, seed: int, vinco=E.BOT_GREEDY, omit_own: bool = False, **synth_kw):
        self.seed, self.synth_kw, self.vinco, self.omit_own = seed, synth_kw, vinco, omit_own
        self.syn: Synth | None = None
        self.responses: dict[str, tuple] = {}
        self.applied = 0
        self.calls: list[tuple] = []

    def run_vinco(self):
        syn = self.syn
        while not syn.g.over and syn.g.decision != syn.human:
            syn.step(bot_move(self.vinco, syn.g))

    def request(self, method, path, body, headers, timeout):
        self.calls.append((method, path, json.loads(json.dumps(body)) if body is not None else None))
        assert headers["User-Agent"].startswith(D.BOT_NAME + "/") and "X-Catan-Visit" in headers
        if method == "GET" and path == "/api/session":
            active = self.syn.match_id if self.syn is not None and not self.syn.g.over else None
            return 200, {"user": None, "xEnabled": False, "activeMatchId": active, "idleTimeoutMs": 1800000}, {}
        cid = (body or {}).get("commandId")
        if cid is not None and cid in self.responses:
            return self.responses[cid]
        if method == "POST" and path == "/api/games":
            if self.syn is None or self.syn.g.over:
                self.syn = Synth(self.seed, **self.synth_kw)
                self.run_vinco()
            resp = (200, self.syn.match(list(self.syn.events)), {})
            self.responses[cid] = resp
            return resp
        m = re.fullmatch(r"/api/games/([^/]+)(/actions|/resign)?", path)
        if not m or self.syn is None or m.group(1) != self.syn.match_id:
            return 404, {"error": "not found", "code": "not_found"}, {}
        syn = self.syn
        if method == "GET":
            return 200, syn.match([]), {}
        if syn.g.over:
            return 410, {"error": "game over", "code": "gone"}, {}
        if body["revision"] != syn.revision:
            return 409, {"error": "stale revision", "code": "stale_revision"}, {}
        start = syn.revision
        if m.group(2) == "/resign":
            resp = (200, dict(syn.match([]), status="resigned"), {})
            self.responses[cid] = resp
            return resp
        action = body["action"]
        view = syn.view()
        if action["kind"] == "discard":
            hand, need = view["hand"], view["discard_required"]
            if view["phase"] != "discard" or sum(action["args"]) != need or any(c > h for c, h in zip(action["args"], hand)):
                return 400, {"error": "illegal discard", "code": "illegal"}, {}
        elif {"kind": action["kind"], "args": action["args"]} not in view["actions"]:
            return 400, {"error": "illegal action", "code": "illegal"}, {}
        for a in syn.decode(action):
            assert syn.g.legal()[a], f"fake server cannot apply {E.action_name(a)}"
            syn.step(a)
        self.applied += 1
        self.run_vinco()
        events = [e for e in syn.events if e["revision"] > start]
        if self.omit_own:
            events = [e for e in events if e["seat"] != syn.dseat(syn.human)]
        resp = (200, syn.match(events), {})
        self.responses[cid] = resp
        return resp


class FlakyTransport:

    def __init__(self, inner, seed: int, p: float = 0.08):
        self.inner, self.rng, self.p = inner, np.random.default_rng(seed), p
        self.faults = {"before": 0, "after": 0, "503": 0}

    def request(self, method, path, body, headers, timeout):
        x = self.rng.random()
        if x < self.p:
            self.faults["before"] += 1
            raise D.TransportError("synthetic: connection reset before the request was sent")
        if x < 2 * self.p:
            self.faults["503"] += 1
            return 503, {"error": "busy", "code": "unavailable"}, {"Retry-After": "0"}
        resp = self.inner.request(method, path, body, headers, timeout)
        if x < 3 * self.p:
            self.faults["after"] += 1
            raise D.TransportError("synthetic: response lost after the server applied the command")
        return resp


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.slept = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)
        self.slept += max(0.0, s)


def make_client(transport, clock: FakeClock) -> D.DcogClient:
    return D.DcogClient(transport, contact="tests@example.invalid", clock=clock, sleep=clock.sleep, min_interval=1.0, max_attempts=12)


def test_client_end_to_end():
    for seed, kw in [
        (40, dict(human=0, flip=0, private_discards=True)),
        (41, dict(human=1, flip=1, private_discards=True, superset=True, rot=2, reflect=True)),
        (42, dict(human=1, flip=0, null_steals=True, drop_monopoly=True, rot=5)),
        (43, dict(human=0, flip=1, dice_mode=0)),
        (44, dict(human=1, flip=1, private_discards=True, null_steals=True, rot=3, vinco=hoarder(44))),
    ]:
        server = FakeServer(seed, **kw)
        kw.pop("vinco", None)
        flaky = FlakyTransport(server, seed)
        clock = FakeClock()
        client = make_client(flaky, clock)
        policy = D.bot_policy(E.BOT_GREEDY, seed) if seed % 2 else D.random_policy(seed)
        adapter = D.Adapter(policy, balanced=kw.get("dice_mode", 1) == 1, seed=seed)
        seen = []
        final = D.play_game(client, adapter, on_match=seen.append, log=lambda m: None)
        syn = server.syn
        assert D.is_terminal(final) and syn.g.over
        human_moves = sum(1 for e in syn.events if e["seat"] == syn.dseat(syn.human))
        assert server.applied == human_moves, "a retried command was applied twice"
        cids = [c[2]["commandId"] for c in server.calls if c[2] and "commandId" in c[2]]
        assert len(set(cids)) >= human_moves
        assert flaky.faults["after"] > 0 and flaky.faults["before"] > 0
        tr = adapter.tracker
        assert tr.rev == syn.revision and tr.vinco.contains(syn.g.state()[f"p{syn.vinco}_res"])
        expected = EXPECTED_NOTES if kw.get("dice_mode", 1) == 1 else EXPECTED_NOTES_2D6
        assert not [n for n in tr.notes if not expected.search(n)], tr.notes
        dice_ok = all(
            np.array_equal(np.asarray(v), np.asarray(syn.g.state()[k])) for k, v in tr.dice.fields().items()
        ) if kw.get("dice_mode", 1) == 1 else True
        assert dice_ok
        assert clock.slept > 0
        print(f"e2e seed {seed}: {syn.revision} revisions, {server.applied} human moves, faults {flaky.faults}, "
              f"winner {'human' if syn.g.winner == syn.human else 'vinco' if syn.g.winner >= 0 else 'none'}")


def test_client_own_moves_missing():
    for seed in (70, 71):
        server = FakeServer(seed, omit_own=True, human=seed % 2, flip=1, log_window=2)
        clock = FakeClock()
        adapter = D.Adapter(D.bot_policy(E.BOT_GREEDY, seed), seed=seed)
        D.play_game(make_client(server, clock), adapter, log=lambda m: None)
        syn, tr = server.syn, adapter.tracker
        assert syn.g.over and tr.rev == syn.revision and tr.history_complete
        assert tr.vinco.contains(syn.g.state()[f"p{syn.vinco}_res"])
        for k, v in tr.dice.fields().items():
            np.testing.assert_array_equal(np.asarray(v), np.asarray(syn.g.state()[k]), err_msg=k)
        assert len(tr.rolls) == sum(1 for e in syn.events if e["kind"] == "roll")
        assert any("used the submitted action" in n for n in tr.notes)


def test_decide_exclude():
    syn = Synth(80, human=0)
    while not (syn.g.decision == syn.human and syn.g.phase == 3 and len(syn.g.legal_actions()) > 3):
        syn.step(int(syn.g.bot_action(E.BOT_GREEDY)))
    ad = D.Adapter(D.bot_policy(E.BOT_GREEDY, 0), seed=0)
    ad.observe(syn.match(list(syn.events)))
    first = ad.decide()
    second = ad.decide(exclude=[first])
    assert second != first and second in syn.view()["actions"]
    assert ad.tracker.submitted[syn.revision + 1] == second
    assert ad.decide(record=False, exclude=[first, second]) not in (first, second)


def test_client_errors_and_guards():
    server = FakeServer(50, human=0)
    clock = FakeClock()
    client = make_client(server, clock)
    client.session()
    match = client.create_game()
    view = match["view"]
    again = client.request("POST", "/api/games", {"commandId": server.calls[-1][2]["commandId"]})
    assert again == match
    try:
        client.act(match["id"], view["revision"] + 5, view["actions"][0])
        raise AssertionError("stale revision accepted")
    except D.HttpError as exc:
        assert exc.status == 409
    try:
        client.act(match["id"], view["revision"], {"kind": "build_city", "args": [0]})
        raise AssertionError("illegal action accepted")
    except D.HttpError as exc:
        assert exc.status == 400
    for method, path in [("POST", f"/api/games/{match['id']}/share"), ("POST", "/api/telemetry"), ("GET", "/auth/x/start"),
                         ("POST", "/api/logout"), ("DELETE", "/api/account"), ("GET", "/api/leaderboard")]:
        try:
            client.request(method, path, {})
            raise AssertionError(f"{method} {path} allowed")
        except PermissionError:
            pass
    try:
        D.UrllibTransport()
        raise AssertionError("live transport built without permission")
    except PermissionError:
        pass

    class SignedIn:
        def request(self, *a, **k):
            return 200, {"user": {"id": "u1", "username": "x"}, "activeMatchId": None, "idleTimeoutMs": 1}, {}

    try:
        make_client(SignedIn(), FakeClock()).session()
        raise AssertionError("signed-in session accepted")
    except D.DcogError:
        pass

    class Down:
        calls = 0

        def request(self, *a, **k):
            Down.calls += 1
            raise D.TransportError("down")

    c = make_client(Down(), FakeClock())
    c.max_attempts = 3
    try:
        c.session()
        raise AssertionError("gave up silently")
    except D.TransportError:
        assert Down.calls == 3

    class Limited:
        def __init__(self, after):
            self.after, self.calls = after, 0

        def request(self, *a, **k):
            self.calls += 1
            if self.calls == 1:
                return 429, {"error": "slow down", "code": "rate_limited"}, {"Retry-After": str(self.after)}
            return 200, {"user": None, "activeMatchId": None, "idleTimeoutMs": 1800000}, {}

    clock = FakeClock()
    make_client(Limited(30), clock).session()
    assert clock.slept >= 30
    clock = FakeClock()
    try:
        make_client(Limited(3600), clock).session()
        raise AssertionError("an hour-long Retry-After was retried early")
    except D.TransportError:
        assert clock.slept < 3600

    class Html403:
        calls = 0

        def request(self, *a, **k):
            Html403.calls += 1
            return 403, None, {}

    try:
        make_client(Html403(), FakeClock()).session()
        raise AssertionError("403 accepted")
    except D.HttpError as exc:
        assert exc.status == 403 and Html403.calls == 1


def test_user_agent_contact_is_optional():
    assert D.user_agent() == f"{D.BOT_NAME}/{D.BOT_VERSION} (automated client)"
    assert D.user_agent("ops@example.org").endswith("; contact: ops@example.org)")


def record_fixture_game(seed: int = 60) -> list[dict]:
    server = FakeServer(seed, human=1, flip=0, rot=1, private_discards=True, log_window=6)
    clock = FakeClock()
    client = make_client(server, clock)
    adapter = D.Adapter(D.bot_policy(E.BOT_GREEDY, 0), seed=0)
    seen: list[dict] = []
    D.play_game(client, adapter, on_match=seen.append, log=lambda m: None)
    return seen


def write_fixture(path: Path = FIXTURE) -> None:
    matches = record_fixture_game()
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "format": "dcog-match-sequence",
        "synthetic": True,
        "note": "Generated by tests/test_dcog.py --write-fixture from an engine game (FakeServer); not real dcog data.",
        "matches": matches,
    }
    with gzip.open(path, "wt") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"wrote {len(matches)} matches to {path} ({path.stat().st_size} bytes)")


def test_dry_run_fixture():
    if FIXTURE.exists():
        matches = D.load_matches([FIXTURE])
    else:
        matches = record_fixture_game()
    rows = D.replay_matches(matches, D.Adapter(D.bot_policy(E.BOT_GREEDY, 0), seed=0))
    compared = [r for r in rows if r["played"] is not None]
    assert compared and all(r["played"] == r["decision"] for r in compared), "replay diverged from the recording"


ALL = [
    test_board_mapper_symmetries,
    test_board_mapper_fails_loudly,
    test_hand_belief,
    test_balanced_dice_port,
    test_action_codec_roundtrip,
    test_log_fallback_and_gaps,
    test_mid_game_join,
    test_observer_games,
    test_client_end_to_end,
    test_client_own_moves_missing,
    test_decide_exclude,
    test_client_errors_and_guards,
    test_dry_run_fixture,
]


if __name__ == "__main__":
    if "--write-fixture" in sys.argv:
        write_fixture()
        sys.exit(0)
    for fn in ALL:
        fn()
        print(f"ok {fn.__name__}")
    print("all dcog tests passed")
