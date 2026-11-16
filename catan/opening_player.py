from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import audit as A
from . import engine as E
from . import opening_solver as OS
from .players import REPO_ROOT, Player
from .rollout import _rollouts, deciders
from .setup_rollout import search_candidates

PREFIX = "opening:"
DEFAULTS = {"opp": "self", "rollouts": 1024, "halving": "128,512", "horizon": 20, "k": 8, "k2": 4, "threads": 8,
            "reply": "argmax", "early": 0, "early_k": 2, "early_level1": 128, "early_rollouts": 2048, "early_batches": 8,
            "early_z": 3.0, "early_min": 0.02, "early_qgap": 1e9,
            "late": 0, "late_k": 2, "late_level1": 128, "late_rollouts": 1152, "late_batches": 8, "late_z": 3.0,
            "late_min": 0.04, "late_qgap": 1e9, "late_opp": "", "late_kinds": "", "early_kinds": "", "early_opp": "",
            "mid": 0, "mid_k": 2, "mid_level1": 128, "mid_rollouts": 1152, "mid_batches": 8, "mid_z": 3.0, "mid_min": 0.06,
            "mid_qgap": 1e9, "mid_kinds": "road,knight", "early_skip": -1e9, "mid_skip": -1e9, "late_skip": -1e9,
            "opp_model": "", "belief": 0}

KINDS = (("settle", E.A_SETTLE, E.A_CITY), ("city", E.A_CITY, E.A_ROAD), ("road", E.A_ROAD, E.A_ROBBER),
         ("robber", E.A_ROBBER, E.A_BUYDEV), ("buydev", E.A_BUYDEV, E.A_TRADE), ("trade", E.A_TRADE, E.A_KNIGHT),
         ("knight", E.A_KNIGHT, E.A_ROADB), ("roadb", E.A_ROADB, E.A_YOP), ("yop", E.A_YOP, E.A_MONO),
         ("mono", E.A_MONO, E.A_ROLL), ("roll", E.A_ROLL, E.A_END), ("end", E.A_END, E.A_DISCARD),
         ("discard", E.A_DISCARD, E.NUM_ACTIONS))


def move_kind(a: int) -> str:
    return next(name for name, lo, hi in KINDS if lo <= a < hi)


def setup_settlements(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    return m[:, E.A_SETTLE:E.A_CITY].any(1) & ~m[:, E.A_CITY:].any(1)


def net_policy(evaluator, sample_setup: bool = False, seed: int = 0):
    rng = [np.random.default_rng(seed)]

    def act(env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        logits, _ = A.net_forward(evaluator, obs[idx])
        m = mask[idx].astype(bool)
        lg = np.where(m, logits, -np.inf)
        a = lg.argmax(1)
        if sample_setup:
            s = np.flatnonzero(setup_settlements(m))
            if len(s):
                a[s] = (lg[s] + rng[0].gumbel(size=lg[s].shape)).argmax(1)
        return a

    act.reseed = lambda sd: rng.__setitem__(0, np.random.default_rng(sd))
    return act


def opponent_policy(name: str, evaluator, sample_setup: bool = False):
    if name == "self":
        if not sample_setup:
            return "self", None, None
        pol = net_policy(evaluator, True)
        return "self", pol, pol.reseed
    from .search import load_evaluator

    p = Path(name)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"opening: opponent checkpoint not found: {name}")
    ev = load_evaluator(str(p))
    if ev.obs_version != evaluator.obs_version:
        raise ValueError(f"opening: {name} reads observation v{ev.obs_version}, the player v{evaluator.obs_version}")
    pol = net_policy(ev, sample_setup)
    return p.stem, pol, pol.reseed if sample_setup else None


class InlinePool:

    def __init__(self, evaluator, opponents: list, horizon: int | None = 20, threads: int = 8, seed: int = 7):
        self.ev, self.opponents, self.horizon, self.threads, self.seed = evaluator, opponents, horizon, threads, seed
        self.rollouts, self.wall, self.calls = 0, 0.0, 0

    def values(self, states: np.ndarray, observers: np.ndarray, streams: np.ndarray, rollouts: int,
               chunk: int = 16384, horizon="default", first: np.ndarray | None = None, vp_belief=None
               ) -> tuple[np.ndarray, np.ndarray]:
        horizon = self.horizon if horizon == "default" else horizon
        states = np.ascontiguousarray(states, np.int32)
        observers = np.asarray(observers, np.int32)
        streams = np.asarray(streams, np.int64)
        t0 = time.time()
        m = len(self.opponents)
        shares = [rollouts // m + (1 if i < rollouts % m else 0) for i in range(m)]
        win, sq, off = np.zeros(len(states)), np.zeros(len(states)), 0
        self.calls += 1
        for (_, policy, reseed), n in zip(self.opponents, shares):
            if n == 0:
                continue
            if reseed is not None:
                reseed(self.seed * 1_000_003 + self.calls)
            w, q = _rollouts(self.ev, states, n, num_envs=min(2048, len(states) * n), seed=self.seed, threads=self.threads,
                             observers=observers, horizon=horizon, opponent=policy, streams=streams + off, first=first,
                             vp_belief=vp_belief)
            win += w
            sq += q
            off += n
        v = 2 * win / rollouts - 1
        v = np.where(deciders(states) == observers, v, -v)
        self.rollouts += len(states) * rollouts
        self.wall += time.time() - t0
        return v, np.maximum(0.0, sq / rollouts - v ** 2)

    def close(self):
        pass


class OpeningPlayer(Player):

    def __init__(self, path: Path, spec: str, overrides: dict, opts: dict):
        from .players import SearchModelPlayer

        self.main = SearchModelPlayer(path, spec, overrides)
        self.ev = self.main.searcher.evaluator
        if str(opts.get("opp_model") or ""):
            from .oppmodel import OppModelEvaluator, OppSearchPlayer
            from .search import load_evaluator

            p = Path(str(opts["opp_model"]))
            if not p.is_absolute() and not p.exists():
                p = REPO_ROOT / p
            if not p.exists():
                raise FileNotFoundError(f"opening: opp_model checkpoint not found: {opts['opp_model']}")
            self.main.searcher = OppSearchPlayer(OppModelEvaluator(self.ev, load_evaluator(str(p))),
                                                 self.main.searcher.config, max_searches=1)
        self.main.searcher.use_belief = bool(int(opts.get("belief") or 0))
        self.opts, self.overrides = dict(opts), dict(overrides)
        self.opp_names = [n.strip() for n in str(opts["opp"]).split(",") if n.strip()]
        if not self.opp_names:
            raise ValueError("opening: opp names no opponent model")
        self.solver: OS.OpeningSolver | None = None
        self.opponents: list = []
        self.seed = 0
        self.spec = spec
        labels = [n if n == "self" else Path(n).stem for n in self.opp_names]
        self.name = f"{self.main.name} + opening rollouts vs {'+'.join(labels)}"
        self.last: dict | None = None

    def _build(self):
        from .search import SearchConfig

        ev = self.ev
        o = self.opts
        if o["reply"] not in ("argmax", "sample"):
            raise ValueError(f"opening: reply must be argmax or sample, not {o['reply']!r}")
        self.opponents = [opponent_policy(n, ev, o["reply"] == "sample") for n in self.opp_names]
        horizon = int(o["horizon"])
        self.pool = InlinePool(ev, self.opponents, horizon=horizon if horizon > 0 else None, threads=int(o["threads"]),
                               seed=7 + self.seed)
        halving = tuple(int(x) for x in str(o["halving"]).split(",") if x)
        cfg = replace(SearchConfig(**self.overrides), obs_version=ev.obs_version)
        self.solver = OS.OpeningSolver(ev, None, self.pool, cfg, k=int(o["k"]), k2=int(o["k2"]), rollouts=int(o["rollouts"]),
                                       halving=halving, search_batch=64, stream_seed=self.seed & 0xFFFF)
        for kind in ("second2",):
            self.solver.decisions.setdefault(kind, 0)
            self.solver.changed.setdefault(kind, 0)

    def reset(self, seat: int, seed: int) -> None:
        self.main.reset(seat, seed)
        self.seed = int(seed)
        self.solver = None
        self._late = None
        self._early_p = None

    def _log(self, row: dict):
        log = os.environ.get("CATAN_OPENING_LOG")
        if log:
            with open(log, "a") as f:
                f.write(json.dumps({**row, "spec": self.spec}) + "\n")

    def _early(self, game: E.Game) -> tuple[int, dict | None]:
        return self._check(game, "early")

    def _late_pool(self):
        if getattr(self, "_late", None) is None:
            names = [n.strip() for n in str(self.opts["late_opp"]).split(",") if n.strip()]
            ev = self.ev
            opponents = [opponent_policy(n, ev) for n in names] if names else self.opponents
            self._late = InlinePool(ev, opponents, horizon=None, threads=int(self.opts["threads"]), seed=17 + self.seed)
        return self._late

    def _early_pool(self):
        names = [n.strip() for n in str(self.opts["early_opp"]).split(",") if n.strip()]
        if not names:
            return self.pool
        if getattr(self, "_early_p", None) is None:
            ev = self.ev
            self._early_p = InlinePool(ev, [opponent_policy(n, ev) for n in names], horizon=self.pool.horizon,
                                       threads=int(self.opts["threads"]), seed=27 + self.seed)
        return self._early_p

    def _check(self, game: E.Game, tag: str) -> tuple[int, dict | None]:
        o = {k[len(tag) + 1:]: v for k, v in self.opts.items() if k.startswith(tag + "_")}
        o = {**{"early_" + k: v for k, v in o.items()}}
        t0 = time.time()
        searcher = self.main.searcher
        res = searcher.act(game, return_result=True)
        a0 = int(res["action"])
        ann = {"value": float(res.get("root_search_value", 0.0)), "sims": int(self.main.sims)}
        kinds = [x for x in str(self.opts[tag + "_kinds"]).split(",") if x]
        if kinds and move_kind(a0) not in kinds:
            return a0, ann
        mask = game.legal().astype(bool)
        logits, _ = A.net_forward(self.ev, game.obs(version=self.ev.obs_version)[None])
        cands = search_candidates(a0, res["q"], res["visits"], logits[0], mask, int(o["early_k"]))[: int(o["early_k"]) + 1]
        q = np.nan_to_num(np.asarray(res["q"], np.float64), nan=-np.inf)
        cands = [a0] + [c for c in cands[1:] if res["visits"][c] > 0 and q[a0] - q[c] < float(o["early_qgap"])]
        if len(cands) < 2:
            return a0, ann
        if self.solver is None:
            self._build()
        pool = self._late_pool() if tag == "late" else self._early_pool()
        state = OS.flat(game)
        mover = int(game.decision)
        base = self.solver.streams
        self.solver.streams += 1 << 20
        n1 = int(o["early_level1"])
        st = np.repeat(state[None], len(cands), 0)
        vp = {"vp_belief": getattr(game, "vp_belief", None)} if searcher.use_belief and getattr(game, "vp_belief", None) is not None else {}
        v1, _ = pool.values(st, np.full(len(cands), mover), np.full(len(cands), base), n1, first=np.array(cands), **vp)
        alt = 1 + int(np.argmax(v1[1:]))
        m1, skip = float(v1[alt] - v1[0]), float(o["early_skip"])
        if skip > -1e8 and (m1 < skip or 1.0 - float(v1[0]) <= float(o["early_min"])):
            self.last = {"kind": tag, "turn": int(game.info()[3]), "moves": [[int(c)] for c in cands],
                         "values": [float(x) for x in v1], "rollouts": [n1] * len(cands), "best": 0, "search": a0,
                         "diff": m1, "diff_se": None, "switched": False, "skipped": True,
                         "seconds": round(time.time() - t0, 1)}
            self._log({**self.last, "action": a0, "state": state.tolist()})
            return a0, ann
        batches = int(o["early_batches"])
        nb = max(1, (int(o["early_rollouts"]) - n1) // batches)
        pair = np.array([cands[0], cands[alt]])
        v, _ = pool.values(np.repeat(state[None], 2 * batches, 0), np.full(2 * batches, mover),
                           np.repeat(base + n1 + np.arange(batches) * nb, 2), nb, first=np.tile(pair, batches), **vp)
        diffs = [float(x) for x in (v[1::2] - v[0::2])]
        d = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / np.sqrt(batches)) if batches > 1 else float("inf")
        switch = d > max(float(o["early_min"]), float(o["early_z"]) * se)
        a = int(cands[alt]) if switch else a0
        self.last = {"kind": tag, "turn": int(game.info()[3]), "moves": [[int(c)] for c in cands],
                     "values": [float(x) for x in v1], "rollouts": [n1 + (batches * nb if i in (0, alt) else 0) for i in range(len(cands))],
                     "best": alt if switch else 0, "search": a0, "diff": d, "diff_se": se, "switched": bool(switch),
                     "seconds": round(time.time() - t0, 1)}
        self._log({**self.last, "action": a, "state": state.tolist()})
        return a, ann

    def act(self, game: E.Game) -> tuple[int, dict | None]:
        if game.phase != 0:
            early, mid, late = int(self.opts["early"]), int(self.opts["mid"]), int(self.opts["late"])
            turn = int(game.info()[3])
            tag = ("early" if early and 1 <= turn <= early else "late" if late and turn >= late
                   else "mid" if mid and max(early, 0) < turn <= mid else "")
            if tag and game.phase >= 2 and int(game.legal().sum()) >= 2:
                try:
                    return self._check(game, tag)
                except Exception as e:
                    self._log({"kind": tag + "_error", "error": f"{type(e).__name__}: {e}", "turn": turn})
            return self.main.act(game)
        t0 = time.time()
        if self.solver is None:
            self._build()
        state = OS.flat(game)
        res = self.solver._search([game.clone()])
        picks, info = self.solver.pick(state[None], res)
        inf = info[0]
        self.last = {"kind": OS.kind_of(state), "moves": [list(map(int, m)) for m in inf["moves"]],
                     "values": [float(v) for v in inf["values"]], "rollouts": [int(r) for r in inf["rollouts"]],
                     "best": int(inf["best"]), "search": int(res[0]["action"]), "seconds": round(time.time() - t0, 1)}
        a = int(picks[0][0])
        self._log({**self.last, "action": a, "state": state.tolist()})
        ann = {"value": float(inf["values"][inf["best"]]), "sims": int(self.main.sims),
               "top": [{"action": int(m[0]), "name": E.action_name(int(m[0])), "p": 0.0} for m in inf["moves"][:5]]}
        return a, ann


def load_opening_player(arg: str) -> Player:
    from .tournament import parse_search_query

    raw, _, query = arg.partition("?")
    opts = dict(DEFAULTS)
    rest = []
    for kv in [x for x in query.split("&") if x]:
        key, _, val = kv.partition("=")
        if key in opts:
            opts[key] = val
        else:
            rest.append(kv)
    overrides, setup_sims, rollout = parse_search_query("&".join(rest))
    if rollout or setup_sims or "main" in overrides:
        raise ValueError("opening: takes sims and SearchConfig fields, not setup_sims, setup_rollouts or main")
    p = Path(raw)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {raw}")
    return OpeningPlayer(p, PREFIX + arg, overrides, opts)
