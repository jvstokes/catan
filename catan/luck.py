from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from . import engine as E
from . import search as S
from .evaluate import MatchResult, Policy

lib = E.lib
_i32p = ctypes.POINTER(ctypes.c_int32)
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)

KINDS = ("roll", "dev", "steal")
P_OVER = E.PHASES.index("over")
MAX_OUTCOMES = 11


def chance_candidates(actions: np.ndarray) -> np.ndarray:
    a = np.asarray(actions)
    kind = np.full(a.shape, -1, np.int8)
    kind[a == E.A_ROLL] = 0
    kind[a == E.A_BUYDEV] = 1
    kind[(a >= E.A_ROBBER) & (a < E.A_BUYDEV)] = 2
    return kind


class LuckTracker:

    def __init__(self, evaluator, env: E.VecEnv, ref: int = 0):
        assert env.config.auto_forced == 0, "LuckTracker needs Config(auto_forced=0): forced rolls must be steps"
        self.ev, self.env, self.ref = evaluator, env, int(ref)
        self.version = int(getattr(evaluator, "obs_version", 2))
        self.obs_dim = E.OBS_DIMS[self.version].obs_dim
        self._obs_fn = lib.game_obs if self.version == 2 else lib.game_obs_v1
        self._base, self._work = E.Game(config=env.config), E.Game(config=env.config)
        self._flat = np.zeros(E.STATE_SIZE, np.int32)
        self._codes = np.zeros(MAX_OUTCOMES, np.int32)
        self._probs = np.zeros(MAX_OUTCOMES, np.float64)
        self._pending: dict[int, dict] = {}
        n = env.num_envs
        self.last_var = np.zeros(n)
        self.last_kind = np.full(n, -1, np.int8)
        self.stats = {k: {"n": 0, "sum": 0.0, "sq": 0.0, "var": 0.0} for k in KINDS}
        self.unmatched = 0
        self.rows = 0

    def _values(self, obs: np.ndarray) -> np.ndarray:
        n = len(obs)
        out = np.empty(n, np.float64)
        for s in range(0, n, 4096):
            k = min(4096, n - s)
            buf = np.zeros((S.bucket(k), self.obs_dim), np.float32)
            buf[:k] = obs[s : s + k]
            _, v = self.ev(buf, None, k)
            out[s : s + k] = np.asarray(v[:k], np.float64)
        self.rows += n
        return out

    def before(self, actions: np.ndarray, idx: np.ndarray | None = None) -> None:
        assert not self._pending, "after() was not called for the previous step"
        actions = np.asarray(actions)
        kinds = chance_candidates(actions)
        cand = np.flatnonzero(kinds >= 0)
        if idx is not None:
            cand = np.intersect1d(cand, np.asarray(idx))
        if not len(cand):
            return
        env_h, base_h, work_h = self.env._h, self._base._h, self._work._h
        flat_p = self._flat.ctypes.data_as(_i32p)
        codes_p, probs_p = self._codes.ctypes.data_as(_i32p), self._probs.ctypes.data_as(_f64p)
        obs_parts, events = [], []
        n_rows = 0
        for e in cand:
            a = int(actions[e])
            lib.venv_get_state(env_h, int(e), flat_p)
            lib.game_set_state(base_h, flat_p)
            n = lib.game_chance_outcomes(base_h, a, codes_p, probs_p)
            if n < 2:
                continue
            states = np.empty((n, E.STATE_SIZE), np.int32)
            obs = np.zeros((n, self.obs_dim), np.float32)
            f = np.zeros(n)
            sign = np.zeros(n)
            over = np.zeros(n, bool)
            for k in range(n):
                lib.game_copy(work_h, base_h)
                lib.game_apply_outcome(work_h, a, int(self._codes[k]))
                lib.game_get_state(work_h, states[k].ctypes.data_as(_i32p))
                if lib.game_phase(work_h) == P_OVER:
                    over[k] = True
                    w = lib.game_winner(work_h)
                    f[k] = 0.0 if w < 0 else (1.0 if w == self.ref else -1.0)
                else:
                    d = lib.game_decision(work_h)
                    sign[k] = 1.0 if d == self.ref else -1.0
                    self._obs_fn(work_h, d, obs[k].ctypes.data_as(_f32p))
            events.append({"env": int(e), "kind": int(kinds[e]), "p": self._probs[:n].copy(), "states": states,
                           "f": f, "sign": sign, "over": over, "row": n_rows})
            obs_parts.append(obs)
            n_rows += n
        if not events:
            return
        v = self._values(np.concatenate(obs_parts))
        for ev in events:
            n = len(ev["p"])
            f = np.where(ev["over"], ev["f"], ev["sign"] * v[ev["row"] : ev["row"] + n])
            mean = float(ev["p"] @ f)
            ev["f"], ev["mean"], ev["var"] = f, mean, float(ev["p"] @ (f - mean) ** 2)
            self._pending[ev["env"]] = ev

    def after(self, done: np.ndarray) -> np.ndarray:
        luck = np.zeros(self.env.num_envs)
        self.last_var[:] = 0.0
        self.last_kind[:] = -1
        flat_p = self._flat.ctypes.data_as(_i32p)
        for e, ev in self._pending.items():
            if done[e]:
                hit = np.flatnonzero(ev["over"])
                if ev["over"].all():
                    continue
            else:
                lib.venv_get_state(self.env._h, e, flat_p)
                hit = np.flatnonzero(~ev["over"] & (ev["states"] == self._flat).all(1))
            if len(hit) != 1:
                self.unmatched += 1
                continue
            x = float(ev["f"][hit[0]] - ev["mean"])
            luck[e] = x
            self.last_var[e] = ev["var"]
            self.last_kind[e] = ev["kind"]
            st = self.stats[KINDS[ev["kind"]]]
            st["n"] += 1
            st["sum"] += x
            st["sq"] += x * x
            st["var"] += ev["var"]
        self._pending = {}
        return luck

    def summary(self) -> dict:
        total = sum(s["var"] for s in self.stats.values())
        out = {}
        for k, s in self.stats.items():
            n = s["n"]
            out[k] = {"n": n, "mean": s["sum"] / n if n else 0.0, "z": s["sum"] / math.sqrt(s["var"]) if s["var"] > 0 else 0.0,
                      "var_ratio": s["sq"] / s["var"] if s["var"] > 0 else None, "share": s["var"] / total if total > 0 else 0.0}
        out["unmatched"] = self.unmatched
        return out


@dataclass
class LuckMatch:

    score: np.ndarray
    luck: np.ndarray
    pred_var: np.ndarray
    a_first: np.ndarray
    vp_a: np.ndarray
    vp_b: np.ndarray
    turns: np.ndarray
    events: dict

    @property
    def games(self) -> int:
        return len(self.score)

    def result(self) -> MatchResult:
        s, f = self.score, self.a_first
        return MatchResult(games=len(s), wins_a=int((s == 1).sum()), wins_b=int((s == 0).sum()), draws=int((s == 0.5).sum()),
                           wins_a_first=int(((s == 1) & f).sum()), games_a_first=int(f.sum()),
                           mean_vp_a=float(self.vp_a.mean()), mean_vp_b=float(self.vp_b.mean()),
                           mean_turns=float(self.turns.mean()))

    def raw(self) -> tuple[float, float]:
        return mean_se(self.score)

    def adjusted(self, coef: float = 1.0) -> tuple[float, float]:
        return mean_se(self.score - coef * self.luck)

    def fitted_coef(self) -> float:
        v = float(self.luck.var())
        return float(np.cov(self.score, self.luck)[0, 1] / v) if v > 0 and len(self.luck) > 2 else 1.0

    def efficiency(self, coef: float = 1.0) -> float:
        v = float((self.score - coef * self.luck).var())
        return float(self.score.var() / v) if v > 0 else float("inf")

    def calibration(self) -> float:
        v = float(self.pred_var.sum())
        return float(self.luck.sum() / math.sqrt(v)) if v > 0 else 0.0

    def summary(self) -> dict:
        (r, rs), (a, as_), c = self.raw(), self.adjusted(), self.fitted_coef()
        f, fs = self.adjusted(c)
        return {"games": self.games, "raw": r, "raw_se": rs, "adjusted": a, "adjusted_se": as_, "efficiency": self.efficiency(),
                "fitted_coef": c, "fitted": f, "fitted_se": fs, "efficiency_fitted": self.efficiency(c),
                "mean_luck": float(self.luck.mean()), "luck_sd": float(self.luck.std()), "calibration_z": self.calibration(),
                "pred_var_per_game": float(self.pred_var.mean()), "a_first": float(self.a_first.mean()),
                "mean_turns": float(self.turns.mean()), "events": self.events}

    def __str__(self) -> str:
        (r, rs), (a, as_) = self.raw(), self.adjusted()
        return (f"A {100 * r:.1f}% +- {100 * rs:.1f} raw, {100 * a:.1f}% +- {100 * as_:.1f} luck-adjusted over {self.games} games "
                f"(one adjusted game = {self.efficiency():.1f} raw; mean luck {100 * self.luck.mean():+.1f} points, "
                f"calibration z {self.calibration():+.2f})")


def mean_se(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, np.float64)
    n = len(x)
    return (float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))) if n > 1 else (float(x.mean()) if n else 0.0, float("nan"))


def play_match(policy_a: Policy, policy_b: Policy, games: int, evaluator, *, num_envs: int = 256, seed: int = 0,
               threads: int = 8, config: E.Config | None = None, obs_version: int = 2,
               log: Callable[[str], None] | None = None, log_every: float = 60.0) -> LuckMatch:
    cfg = replace(config or E.Config(), auto_forced=0)
    env = E.VecEnv(num_envs, seed=seed, threads=threads, config=cfg, obs_version=obs_version)
    tracker = LuckTracker(evaluator, env)
    obs, mask, player = env.reset()
    a_seat = (np.arange(num_envs) % 2).astype(np.int32)
    started, finished = num_envs, 0
    active = np.ones(num_envs, bool)
    luck0, var = np.zeros(num_envs), np.zeros(num_envs)
    rows: list[tuple] = []
    t0 = last = time.perf_counter()
    while finished < games:
        actions = mask.argmax(1).astype(np.int32)
        free = active & (mask.sum(1) >= 2)
        is_a = player == a_seat
        idx_a, idx_b = np.flatnonzero(free & is_a), np.flatnonzero(free & ~is_a)
        if len(idx_a):
            actions[idx_a] = policy_a(env, obs, mask, idx_a)
        if len(idx_b):
            actions[idx_b] = policy_b(env, obs, mask, idx_b)
        tracker.before(actions, np.flatnonzero(active))
        obs, mask, player, done, info = env.step(actions)
        luck0 += tracker.after(done)
        var += tracker.last_var
        for i in np.flatnonzero(done):
            if active[i]:
                finished += 1
                w, seat = int(info[i, 0]), int(a_seat[i])
                sgn = 1.0 if seat == 0 else -1.0
                rows.append((0.5 if w < 0 else float(w == seat), 0.5 * sgn * luck0[i], 0.25 * var[i], seat == 0,
                             info[i, 1 + seat], info[i, 2 - seat], info[i, 3]))
                a_seat[i] = 1 - seat
                if started >= games:
                    active[i] = False
                else:
                    started += 1
            luck0[i] = var[i] = 0.0
        if log and time.perf_counter() - last > log_every:
            last = time.perf_counter()
            log(f"  {finished}/{games} games [{last - t0:.0f}s]")
    env.close()
    r = np.array(rows, np.float64).reshape(-1, 7)
    return LuckMatch(score=r[:, 0], luck=r[:, 1], pred_var=r[:, 2], a_first=r[:, 3].astype(bool), vp_a=r[:, 4],
                     vp_b=r[:, 5], turns=r[:, 6], events=tracker.summary())


def returns(b: np.ndarray, zz: np.ndarray, decider: np.ndarray, game: np.ndarray, ply: np.ndarray, lam: float,
            luck: np.ndarray | None = None) -> np.ndarray:
    b = np.asarray(b, np.float64)
    zz = np.asarray(zz, np.float64)
    dec = np.asarray(decider)
    lk = np.zeros(len(b)) if luck is None else np.asarray(luck, np.float64)
    out = np.empty(len(b))
    order = np.lexsort((np.asarray(ply), np.asarray(game)))
    g_sorted = np.asarray(game)[order]
    ends = np.flatnonzero(np.r_[g_sorted[1:] != g_sorted[:-1], True]) if len(order) else np.zeros(0, np.int64)
    start = 0
    for end in ends:
        idx = order[start : end + 1]
        h, w, prev = 0.0, 1.0, dec[idx[-1]]
        for i in idx[::-1]:
            if dec[i] != prev:
                h, prev = -h, dec[i]
            h = (1.0 - lam) * b[i] + lam * (h - (lk[i] if dec[i] == 0 else -lk[i]))
            w *= lam
            out[i] = h + w * zz[i]
        start = end + 1
    return out


def horizon_returns(b: np.ndarray, zz: np.ndarray, decider: np.ndarray, game: np.ndarray, ply: np.ndarray,
                    at_horizon: np.ndarray, lam: float = 1.0, luck: np.ndarray | None = None) -> np.ndarray:
    out = returns(b, zz, decider, game, ply, lam, luck)
    n = len(out)
    if n == 0:
        return out
    order = np.lexsort((np.asarray(ply), np.asarray(game)))
    g = np.asarray(game)[order]
    new = np.r_[True, g[1:] != g[:-1]]
    first, gi = np.flatnonzero(new), np.cumsum(new) - 1
    sgn = np.where(np.asarray(decider)[order] == 0, 1.0, -1.0)
    lk = np.zeros(n) if luck is None else np.asarray(luck, np.float64)[order]
    before = np.cumsum(lk) - lk
    pos = np.where(np.asarray(at_horizon, bool)[order], np.arange(n), n)
    anchor = np.minimum.reduceat(pos, first)[gi]
    early = np.flatnonzero(np.arange(n) < np.where(anchor < n, anchor, 0))
    a = anchor[early]
    b0 = np.asarray(b, np.float64)[order] * sgn
    out[order[early]] = sgn[early] * (b0[a] - (before[a] - before[early]))
    return out
