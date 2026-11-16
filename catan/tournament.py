from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Iterable

import numpy as np

from . import engine as E
from .evaluate import MatchResult, Policy, bot_policy, play_match

FORMAT = "catan-vinco/tournament"
VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "runs" / "tournaments"
ELO_PER_NAT = 400.0 / math.log(10.0)
DEFAULTS = {"seed": 0, "games": 200, "anchor": "greedy", "anchor_elo": 1000.0, "prior_sd_elo": 2000.0, "level": 0.95}
CHECKPOINT_PREFIX, SEARCH_PREFIX, SAMPLE_SUFFIX = "checkpoint:", "search:", "?sample"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Contestant:

    spec: str = ""
    name: str = ""
    kind: str = "bot"
    obs_version: int | None = None

    def meta(self) -> dict:
        return {}

    def policy(self, num_envs: int, seed: int) -> Policy:
        raise NotImplementedError


class BotContestant(Contestant):
    def __init__(self, spec: str, bot: int):
        self.spec = self.name = spec
        self.bot = bot

    def policy(self, num_envs: int, seed: int) -> Policy:
        return bot_policy(self.bot)


_EVALUATORS: dict[str, object] = {}


def evaluator(path: Path):
    key = str(path)
    if key not in _EVALUATORS:
        from .search import load_evaluator

        _EVALUATORS[key] = load_evaluator(key)
    return _EVALUATORS[key]


def with_obs_version(act: Policy, version: int) -> Policy:

    def wrapped(env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        if env.obs_version != version:
            obs = env.obs_for(version)
        return act(env, obs, mask, idx)

    return wrapped


def sampling_policy(ev, seed: int) -> Policy:
    from .search import bucket

    rng = np.random.default_rng(seed)

    def act(env, obs, mask, idx):
        n = len(idx)
        x = np.zeros((bucket(n, ev.min_batch), ev.obs_dim), np.float32)
        x[:n] = obs[idx]
        logits, _ = ev(x, None, n)
        logits = np.where(mask[idx].astype(bool), logits.astype(np.float64), -np.inf)
        return (logits + rng.gumbel(size=logits.shape)).argmax(1).astype(np.int32)

    return act


def resolve_checkpoint(raw: str) -> Path:
    p = Path(raw).expanduser()
    for base in [p] if p.is_absolute() else [Path.cwd() / p, REPO_ROOT / p]:
        for cand in (base, base.with_name(base.name + ".safetensors")):
            if cand.is_file() and Path(str(cand) + ".json").is_file():
                return cand.resolve()
    raise FileNotFoundError(f"checkpoint not found (or no .json sidecar): {raw}")


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _short_name(path: Path) -> str:
    step = path.name.split("_")[-1].split(".")[0].lstrip("0") or "0"
    return f"{path.parent.name}@{step}"


def checkpoint_meta(path: Path) -> dict:
    with open(str(path) + ".json") as f:
        info = json.load(f)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": _rel(path),
        "sha256": digest[:16],
        "bytes": path.stat().st_size,
        "iter": info.get("iter"),
        "params": info.get("params"),
        "net": info.get("kind"),
        "obs_version": 2,
    }


class NetContestant(Contestant):

    kind = "checkpoint"

    def __init__(self, path: Path, sample: bool = False):
        self.path = path
        self.sample = sample
        self.spec = CHECKPOINT_PREFIX + _rel(path) + (SAMPLE_SUFFIX if sample else "")
        self.name = _short_name(path) + (" (sampled)" if sample else "")
        self._meta = checkpoint_meta(path)
        self.obs_version = self._meta["obs_version"]

    def meta(self) -> dict:
        return {"checkpoint": self._meta}

    def policy(self, num_envs: int, seed: int) -> Policy:
        ev = evaluator(self.path)
        act = sampling_policy(ev, seed) if self.sample else ev.policy(greedy=True)
        return with_obs_version(act, ev.obs_version)


_PHASE_OFFSET = 0
for _name, _n in E.STATE_FIELDS:
    if _name == "phase":
        break
    _PHASE_OFFSET += _n


def env_phases(env: E.VecEnv, idx: np.ndarray) -> np.ndarray:
    buf = np.zeros(E.STATE_SIZE, np.int32)
    ptr = buf.ctypes.data_as(E._i32p)
    out = np.zeros(len(idx), np.int32)
    for k, i in enumerate(idx):
        E.lib.venv_get_state(env._h, int(i), ptr)
        out[k] = buf[_PHASE_OFFSET]
    return out


class _SetupSplit:

    def __init__(self, main, setup):
        self.main, self.setup = main, setup

    def __call__(self, env, obs, mask, idx):
        in_setup = env_phases(env, idx) <= 1
        out = np.zeros(len(idx), np.int32)
        for sel, player in ((in_setup, self.setup), (~in_setup, self.main)):
            if sel.any():
                out[sel] = player(env, obs, mask, idx[sel])
        return out


SEARCH_FIXED = ("seed", "obs_version")


def parse_search_query(query: str) -> tuple[dict, int | None, dict | None]:
    from .search import SearchConfig

    types = {f.name: f.type for f in fields(SearchConfig)}
    overrides: dict = {"sims": 1024}
    setup_sims = None
    rollout: dict = {}
    for kv in filter(None, query.split("&")):
        k, _, v = kv.partition("=")
        if k == "setup_sims":
            setup_sims = int(v)
        elif k in ("setup_rollouts", "setup_k", "setup_horizon"):
            rollout[k[len("setup_"):]] = int(v)
        elif k == "setup_phases":
            if v not in ("settle", "road", "both"):
                raise ValueError(f"setup_phases must be settle, road or both, not {v!r}")
            rollout["phases"] = v
        elif k == "main":
            if v not in ("search", "raw"):
                raise ValueError(f"main must be search or raw, not {v!r}")
            overrides["main"] = v
        elif k in types and k not in SEARCH_FIXED:
            overrides[k] = float(v) if types[k] in ("float", float) else int(v)
        else:
            raise ValueError(f"unknown search option {k!r}; expected setup_sims, setup_rollouts, setup_k, "
                             "setup_horizon or a SearchConfig field")
    if rollout and "rollouts" not in rollout:
        raise ValueError("setup_k / setup_horizon / setup_phases need setup_rollouts")
    return overrides, setup_sims, ({"k": 8, "horizon": None, "phases": "both", **rollout} if rollout else None)


class SearchContestant(Contestant):

    kind = "search"

    def __init__(self, path: Path, overrides: dict, setup_sims: int | None = None, setup_rollout: dict | None = None):
        from .search import SearchConfig

        self.path = path
        overrides = dict(overrides)
        self.main = overrides.pop("main", "search")
        self.config = SearchConfig(**overrides)
        self.setup_sims = setup_sims if setup_sims and setup_sims != self.config.sims else None
        self.setup_rollout = setup_rollout
        extra = sorted((k, v) for k, v in overrides.items() if k != "sims")
        query = [f"sims={self.config.sims}"] + ([f"setup_sims={self.setup_sims}"] if self.setup_sims else [])
        if self.main == "raw":
            query.insert(0, "main=raw")
        if setup_rollout:
            query += [f"setup_rollouts={setup_rollout['rollouts']}", f"setup_k={setup_rollout['k']}"]
            query += [f"setup_horizon={setup_rollout['horizon']}"] if setup_rollout["horizon"] is not None else []
            query += [f"setup_phases={setup_rollout['phases']}"] if setup_rollout["phases"] != "both" else []
        query += [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in extra]
        self.spec = SEARCH_PREFIX + _rel(path) + "?" + "&".join(query)
        self.name = f"{_short_name(path)} + search {self.config.sims}"
        if self.main == "raw":
            self.name = f"{_short_name(path)} (raw, setup search {self.setup_sims or self.config.sims})"
        if self.setup_sims and self.main != "raw":
            self.name += f", setup {self.setup_sims}"
        if setup_rollout:
            h = setup_rollout["horizon"]
            self.name += f", setup rollouts {setup_rollout['rollouts']} (k {setup_rollout['k']}" + (f", h {h}" if h is not None else "")
            self.name += (f", {setup_rollout['phases']})" if setup_rollout["phases"] != "both" else ")")
        if extra:
            self.name += " (" + ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in extra) + ")"
        self._meta = checkpoint_meta(path)

    def meta(self) -> dict:
        cfg = {k: v for k, v in asdict(self.config).items() if k not in SEARCH_FIXED}
        return {"checkpoint": self._meta, "search": {**cfg, "setup_sims": self.setup_sims,
                                                     "setup_rollout": self.setup_rollout, "main": self.main}}

    def policy(self, num_envs: int, seed: int) -> Policy:
        from .search import SearchPlayer
        from .setup_rollout import SetupRollout

        ev = evaluator(self.path)
        if self.main == "raw":
            main = with_obs_version(ev.policy(greedy=True), ev.obs_version)
        else:
            main = SearchPlayer(ev, replace(self.config, seed=seed), max_searches=num_envs)
        if self.setup_rollout:
            r = self.setup_rollout
            phases = {"settle": (0,), "road": (1,), "both": (0, 1)}[r["phases"]]
            return SetupRollout(ev, main, k=r["k"], rollouts=r["rollouts"], horizon=r["horizon"], phases=phases,
                                sims=self.setup_sims or self.config.sims, seed=seed + 1, search_batch=num_envs)
        if not self.setup_sims and self.main != "raw":
            return main
        setup = SearchPlayer(ev, replace(self.config, sims=self.setup_sims or self.config.sims, seed=seed + 1),
                             max_searches=num_envs)
        return _SetupSplit(main, setup)


REGISTRY: dict[str, Callable[[], Contestant]] = {
    "random": lambda: BotContestant("random", E.BOT_RANDOM),
    "greedy": lambda: BotContestant("greedy", E.BOT_GREEDY),
}


def register(name: str, factory: Callable[[], Contestant]) -> None:
    REGISTRY[name] = factory


def load_contestant(spec: str) -> Contestant:
    spec = str(spec).strip()
    if spec in REGISTRY:
        c = REGISTRY[spec]()
        c.spec = spec
        return c
    if spec.startswith(CHECKPOINT_PREFIX):
        raw = spec[len(CHECKPOINT_PREFIX) :]
        sample = raw.endswith(SAMPLE_SUFFIX)
        return NetContestant(resolve_checkpoint(raw[: -len(SAMPLE_SUFFIX)] if sample else raw), sample)
    if spec.startswith(SEARCH_PREFIX):
        raw, _, query = spec[len(SEARCH_PREFIX) :].partition("?")
        overrides, setup_sims, setup_rollout = parse_search_query(query)
        return SearchContestant(resolve_checkpoint(raw), overrides, setup_sims, setup_rollout)
    raise ValueError(f"unknown player {spec!r}; expected {sorted(REGISTRY)}, checkpoint:<path> or search:<path>?sims=N")


def wilson(score: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    d = 1 + z * z / n
    c = (score + z * z / (2 * n)) / d
    h = z * math.sqrt(max(0.0, score * (1 - score) / n + z * z / (4 * n * n))) / d
    return (max(0.0, c - h), min(1.0, c + h))


def expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _reach(adj: np.ndarray) -> np.ndarray:
    r = adj | np.eye(len(adj), dtype=bool)
    while True:
        nxt = r | ((r.astype(np.int32) @ r.astype(np.int32)) > 0)
        if (nxt == r).all():
            return r
        r = nxt


def fit_ratings(
    players: list[str],
    pairings: Iterable[dict],
    anchor: str,
    anchor_elo: float = 1000.0,
    prior_sd_elo: float = 2000.0,
    level: float = 0.95,
    names: dict[str, str] | None = None,
) -> dict:
    n = len(players)
    label = [(names or {}).get(p, p) for p in players]
    index = {p: i for i, p in enumerate(players)}
    if anchor not in index:
        raise ValueError(f"anchor {anchor!r} is not a player")
    W = np.zeros((n, n))
    N = np.zeros((n, n))
    wins, draws, losses = np.zeros(n), np.zeros(n), np.zeros(n)
    for pr in pairings:
        i, j = index.get(pr["a"]), index.get(pr["b"])
        if i is None or j is None or i == j:
            continue
        wa, wb, d = float(pr["wins_a"]), float(pr["wins_b"]), float(pr["draws"])
        W[i, j] += wa + 0.5 * d
        W[j, i] += wb + 0.5 * d
        N[i, j] += wa + wb + d
        N[j, i] += wa + wb + d
        wins[i] += wa
        wins[j] += wb
        losses[i] += wb
        losses[j] += wa
        draws[i] += d
        draws[j] += d
    games = N.sum(1)
    z = NormalDist().inv_cdf(0.5 + level / 2)
    a = index[anchor]
    rated = _reach(N > 0)[a] & (games > 0)
    rated[a] = True
    free = np.array([i for i in range(n) if rated[i] and i != a], dtype=np.int64)
    prec = (ELO_PER_NAT / prior_sd_elo) ** 2
    r = np.zeros(n)

    def objective(x):
        return float((W * _log_sigmoid(x[:, None] - x[None, :])).sum() - 0.5 * prec * (x[free] ** 2).sum())

    def grad_hess(x):
        p = _sigmoid(x[:, None] - x[None, :])
        g = (W - N * p).sum(1) - prec * x
        q = N * p * (1 - p)
        h = q - np.diag(q.sum(1) + prec)
        return g[free], h[np.ix_(free, free)]

    cov = np.zeros((0, 0))
    if len(free):
        f0 = objective(r)
        for _ in range(500):
            g, h = grad_hess(r)
            step = np.linalg.solve(h, -g)
            t = 1.0
            while True:
                cand = r.copy()
                cand[free] += t * step
                f1 = objective(cand)
                if f1 >= f0 - 1e-12 * max(1.0, abs(f0)) or t < 1e-8:
                    break
                t *= 0.5
            r, f0 = cand, f1
            if np.abs(t * step).max() < 1e-10:
                break
        _, h = grad_hess(r)
        cov = np.linalg.inv(-h)
    se = np.zeros(n)
    se[free] = np.sqrt(np.maximum(np.diag(cov), 0.0)) * ELO_PER_NAT
    elo = anchor_elo + ELO_PER_NAT * r

    scored = (W > 0) & rated[:, None] & rated[None, :]
    reach = _reach(scored)
    comp = reach & reach.T
    groups: list[list[int]] = []
    seen = set()
    for i in np.flatnonzero(rated):
        if i not in seen:
            members = [int(j) for j in np.flatnonzero(comp[i] & rated)]
            seen.update(members)
            groups.append(members)
    notes = []
    bound = [None] * n
    lo, hi = elo - z * se, elo + z * se
    lo, hi = lo.astype(object), hi.astype(object)
    crit = z * z / 2
    for i in free:
        pts = W[i].sum()
        if pts > 0 and pts < games[i]:
            continue
        opp = np.flatnonzero(N[i] > 0)
        upper = pts == 0

        def drop(x, i=i, opp=opp, upper=upper):
            d = (x - r[opp]) if not upper else (r[opp] - x)
            return float((N[i, opp] * _log_sigmoid(d)).sum()) + crit

        span = 10000.0 / ELO_PER_NAT
        lo_x, hi_x = r[opp].min() - span, r[opp].max() + span
        for _ in range(200):
            mid = 0.5 * (lo_x + hi_x)
            if (drop(mid) > 0) == upper:
                lo_x = mid
            else:
                hi_x = mid
        b = anchor_elo + ELO_PER_NAT * 0.5 * (lo_x + hi_x)
        name = label[i]
        if upper:
            bound[i], lo[i], hi[i] = "upper", None, b
            notes.append(f"{name} has no wins in {int(games[i])} games: its rating is only bounded above ({b:.0f}).")
        else:
            bound[i], lo[i], hi[i] = "lower", b, None
            notes.append(f"{name} has no losses in {int(games[i])} games: its rating is only bounded below ({b:.0f}).")
    unexplained = [g for g in groups if not (len(g) == 1 and bound[g[0]])]
    if len(unexplained) > 1:
        notes.append(
            "Results are separated: no player in one of these groups scored against some group below it, "
            + "so the gaps between them are set by the prior: "
            + "; ".join("{" + ", ".join(label[j] for j in g) + "}" for g in unexplained)
            + "."
        )
    unrated = [label[i] for i in range(n) if not rated[i]]
    if unrated:
        notes.append("Unrated (no games connecting them to the anchor): " + ", ".join(unrated) + ".")

    order = sorted(range(n), key=lambda i: (not rated[i], -elo[i] if rated[i] else 0.0, players[i]))
    out = []
    for rank, i in enumerate(order, 1):
        ok = bool(rated[i])
        rnd = lambda v: None if v is None or not ok else round(float(v), 1)
        out.append(
            {
                "spec": players[i],
                "rank": rank if ok else None,
                "elo": rnd(elo[i]),
                "se": rnd(se[i]),
                "lo": rnd(lo[i]),
                "hi": rnd(hi[i]),
                "bound": bound[i],
                "anchor": i == a,
                "games": int(games[i]),
                "wins": int(wins[i]),
                "draws": int(draws[i]),
                "losses": int(losses[i]),
                "score": round(float(W[i].sum() / games[i]), 4) if games[i] else None,
            }
        )
    return {
        "fitted": _now(),
        "method": (
            f"Bradley-Terry MAP over all games, draws as half wins; {anchor} fixed at {anchor_elo:g}; "
            f"N(0, {prior_sd_elo:g} Elo) prior on each other rating minus the anchor's; "
            f"{100 * level:g}% Wald intervals from the Hessian, profile-likelihood bounds without wins or losses"
        ),
        "anchor": anchor,
        "anchor_elo": anchor_elo,
        "level": level,
        "separated": len(groups) > 1,
        "players": out,
        "notes": notes,
    }


def chunk_seed(seed: int, a: str, b: str, k: int) -> int:
    lo, hi = sorted((a, b))
    digest = hashlib.sha256(f"{seed}|{lo}|{hi}|{k}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def tournament_path(name_or_path: str | Path, root: str | Path | None = None) -> Path:
    p = Path(name_or_path)
    if p.suffix == ".json" or len(p.parts) > 1:
        return p if p.suffix == ".json" else p.with_suffix(".json")
    return Path(root or DEFAULT_DIR) / f"{p.name}.json"


def _atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    with open(lock, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{path} is being run by another process") from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _commit() -> str | None:
    from .record import _commit as commit

    return commit()


def new_tournament(name: str, config: dict) -> dict:
    now = _now()
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": name,
        "created": now,
        "updated": now,
        "status": "new",
        "commit": _commit(),
        "config": config,
        "players": [],
        "pairings": [],
        "ratings": None,
        "runs": [],
    }


def load_tournament(path: str | Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    if data.get("version") != VERSION:
        raise ValueError(f"{path}: unsupported version {data.get('version')}")
    return data


def save_tournament(data: dict, path: str | Path):
    data["updated"] = _now()
    _atomic_write(Path(path), json.dumps(data, indent=1) + "\n")


def _cap_keys(player: dict) -> set[str]:
    return {player["spec"], player["name"], player["kind"]}


def target_games(data: dict, a: dict, b: dict) -> int:
    cfg = data["config"]
    n = int(cfg["games"])
    for key, cap in (cfg.get("caps") or {}).items():
        if key in _cap_keys(a) or key in _cap_keys(b):
            n = min(n, int(cap))
    return n + (n % 2)


def pairing_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _summarize(pr: dict, level: float = 0.95):
    keys = ("games", "wins_a", "wins_b", "draws", "games_a_first", "wins_a_first", "vp_a_sum", "vp_b_sum", "turns_sum")
    tot = {k: sum(c[k] for c in pr["chunks"]) for k in keys}
    g = tot["games"]
    for k in ("games", "wins_a", "wins_b", "draws", "games_a_first", "wins_a_first"):
        pr[k] = int(tot[k])
    pr["mean_vp_a"] = round(tot["vp_a_sum"] / g, 3) if g else None
    pr["mean_vp_b"] = round(tot["vp_b_sum"] / g, 3) if g else None
    pr["mean_turns"] = round(tot["turns_sum"] / g, 2) if g else None
    score = (pr["wins_a"] + 0.5 * pr["draws"]) / g if g else None
    pr["score_a"] = round(score, 4) if g else None
    z = NormalDist().inv_cdf(0.5 + level / 2)
    pr["ci_a"] = [round(x, 4) for x in wilson(score, g, z)] if g else None


def refit(data: dict) -> dict:
    cfg = data["config"]
    data["ratings"] = fit_ratings(
        [p["spec"] for p in data["players"]], data["pairings"], cfg["anchor"],
        cfg["anchor_elo"], cfg["prior_sd_elo"], cfg["level"], {p["spec"]: p["name"] for p in data["players"]},
    )
    return data["ratings"]


def schedule(data: dict) -> list[tuple[dict, int]]:
    by_spec = {p["spec"]: p for p in data["players"]}
    cost = {s: (float(p["search"]["sims"]) if p["kind"] == "search" else 1.0) for s, p in by_spec.items()}
    order = {s: k for k, s in enumerate(by_spec)}
    existing = {pairing_key(pr["a"], pr["b"]): pr for pr in data["pairings"]}
    todo = []
    specs = list(by_spec)
    for i, sa in enumerate(specs):
        for sb in specs[i + 1 :]:
            key = pairing_key(sa, sb)
            pr = existing.get(key)
            if pr is None:
                pr = {"a": key[0], "b": key[1], "target": 0, "games": 0, "chunks": []}
                _summarize(pr)
                data["pairings"].append(pr)
                existing[key] = pr
            pr["target"] = target_games(data, by_spec[key[0]], by_spec[key[1]])
            left = pr["target"] - pr["games"]
            if left > 0:
                todo.append((pr, left))

    def cheap_first(item):
        a, b = item[0]["a"], item[0]["b"]
        return (cost[a] + cost[b], max(order[a], order[b]), min(order[a], order[b]))

    todo.sort(key=cheap_first)
    return todo


def play_chunk(ca: Contestant, cb: Contestant, games: int, seed: int, threads: int, config: E.Config) -> MatchResult:
    assert games >= 2 and games % 2 == 0
    versions = [c.obs_version for c in (ca, cb) if c.obs_version]
    obs_version = versions[0] if versions else 2
    pa = ca.policy(games, seed * 2 + 1)
    pb = cb.policy(games, seed * 2 + 2)
    return play_match(pa, pb, games, num_envs=games, seed=seed, threads=threads, config=config, obs_version=obs_version)


def _chunk_record(index: int, seed: int, num_envs: int, res: MatchResult, wall: float) -> dict:
    g = int(res.games)
    return {
        "index": index, "seed": seed, "games": g, "num_envs": num_envs, "wins_a": int(res.wins_a),
        "wins_b": int(res.wins_b), "draws": int(res.draws), "games_a_first": int(res.games_a_first),
        "wins_a_first": int(res.wins_a_first), "vp_a_sum": round(float(res.mean_vp_a) * g, 3),
        "vp_b_sum": round(float(res.mean_vp_b) * g, 3), "turns_sum": round(float(res.mean_turns) * g, 3),
        "wall_s": round(wall, 2), "finished": _now(),
    }


def _check_meta(spec: str, stored: dict, contestant: Contestant):
    old = (stored.get("checkpoint") or {}).get("sha256")
    meta = contestant.meta()
    new = (meta.get("checkpoint") or {}).get("sha256")
    if old and new and old != new:
        raise RuntimeError(
            f"{spec}: checkpoint changed since it joined the tournament (sha256 {old} -> {new}); "
            "its old games came from other weights, so start a new tournament"
        )


def run_tournament(
    path: str | Path,
    players: Iterable[str] = (),
    *,
    games: int | None = None,
    caps: dict[str, int] | None = None,
    seed: int | None = None,
    config: E.Config | None = None,
    anchor: str | None = None,
    anchor_elo: float | None = None,
    num_envs: int = 200,
    search_envs: int = 128,
    threads: int = 4,
    max_minutes: float | None = None,
    dry_run: bool = False,
    argv: list[str] | None = None,
    log: Callable[[str], None] = print,
    after_chunk: Callable[[dict, dict], None] | None = None,
) -> dict:
    path = Path(path)
    with _locked(path):
        created = not path.exists()
        if not created:
            data = load_tournament(path)
            cfg = data["config"]
            if seed is not None and seed != cfg["seed"]:
                raise ValueError(f"{path} uses seed {cfg['seed']}; a different seed needs a new tournament")
            if config is not None and asdict(config) != cfg["engine"]:
                raise ValueError(f"{path} was played with engine config {cfg['engine']}; use a new tournament")
        else:
            cfg = dict(DEFAULTS)
            cfg.update(caps={}, engine=asdict(config or E.Config()))
            if seed is not None:
                cfg["seed"] = int(seed)
            data = new_tournament(path.stem, cfg)
        if games is not None:
            cfg["games"] = int(games)
        if caps:
            cfg["caps"] = {**(cfg.get("caps") or {}), **{k: int(v) for k, v in caps.items()}}
        if anchor_elo is not None:
            cfg["anchor_elo"] = float(anchor_elo)

        known = {p["spec"] for p in data["players"]}
        loaded: dict[str, Contestant] = {}
        for spec in players:
            c = load_contestant(spec)
            loaded[c.spec] = c
            if c.spec in known:
                stored = next(p for p in data["players"] if p["spec"] == c.spec)
                _check_meta(c.spec, stored, c)
                continue
            known.add(c.spec)
            data["players"].append({"spec": c.spec, "name": c.name, "kind": c.kind, "added": _now(), **c.meta()})
            log(f"added {c.name} ({c.spec})")
        names = {p["spec"]: p["name"] for p in data["players"]}
        if not data["players"]:
            raise ValueError("a tournament needs players")
        if anchor is not None:
            match = [p["spec"] for p in data["players"] if anchor in (p["spec"], p["name"])]
            cfg["anchor"] = match[0] if match else load_contestant(anchor).spec
        if cfg["anchor"] not in known:
            if not created or anchor is not None:
                raise ValueError(f"anchor {cfg['anchor']!r} is not a player")
            cfg["anchor"] = data["players"][0]["spec"]
            log(f"{DEFAULTS['anchor']} is not playing: anchoring {cfg['anchor']} at {cfg['anchor_elo']:g}")
        engine_cfg = E.Config(**cfg["engine"])

        todo = schedule(data)
        total_left = sum(left for _, left in todo)
        log(f"{path}: {len(data['players'])} players, {len(data['pairings'])} pairings, {total_left} games to play"
            f" in {len(todo)} pairings")
        for pr, left in todo:
            log(f"    {names[pr['a']]} vs {names[pr['b']]}: {pr['games']}/{pr['target']} played, {left} to play")
        if dry_run:
            return data

        run = {"started": _now(), "finished": None, "status": "running", "argv": argv, "chunks": 0, "games": 0,
               "wall_s": 0.0}
        data["runs"].append(run)
        data["status"] = "running"
        refit(data)
        save_tournament(data, path)
        t_start = time.time()
        status = "complete"
        try:
            for pr, _ in todo:
                for spec in (pr["a"], pr["b"]):
                    if spec not in loaded:
                        loaded[spec] = load_contestant(spec)
                        stored = next(p for p in data["players"] if p["spec"] == spec)
                        _check_meta(spec, stored, loaded[spec])
                ca, cb = loaded[pr["a"]], loaded[pr["b"]]
                cap = search_envs if "search" in (ca.kind, cb.kind) else num_envs
                cap -= cap % 2
                while pr["games"] < pr["target"]:
                    if max_minutes is not None and time.time() - t_start > 60 * max_minutes:
                        status = "partial"
                        break
                    n = max(2, min(cap, pr["target"] - pr["games"]))
                    k = len(pr["chunks"])
                    s = chunk_seed(cfg["seed"], pr["a"], pr["b"], k)
                    t0 = time.time()
                    res = play_chunk(ca, cb, n, s, threads, engine_cfg)
                    wall = time.time() - t0
                    pr["chunks"].append(_chunk_record(k, s, n, res, wall))
                    _summarize(pr, cfg["level"])
                    run["chunks"] += 1
                    run["games"] += res.games
                    run["wall_s"] = round(time.time() - t_start, 1)
                    refit(data)
                    save_tournament(data, path)
                    lo, hi = pr["ci_a"]
                    log(f"{names[pr['a']]} vs {names[pr['b']]}: +{res.wins_a} ={res.draws} -{res.wins_b} ({wall:.1f}s);"
                        f" total {pr['wins_a']}-{pr['draws']}-{pr['wins_b']} in {pr['games']}/{pr['target']},"
                        f" score {100 * pr['score_a']:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]")
                    if after_chunk is not None:
                        after_chunk(data, pr)
                if status != "complete":
                    break
            if status == "complete" and schedule(data):
                status = "partial"
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            run.update(finished=_now(), status=status, wall_s=round(time.time() - t_start, 1))
            data["status"] = status
            refit(data)
            save_tournament(data, path)
        return data


def format_elo(row: dict) -> str:
    if row["elo"] is None:
        return "unrated"
    if row["bound"] == "upper":
        return f"< {row['hi']:.0f}"
    if row["bound"] == "lower":
        return f"> {row['lo']:.0f}"
    if row["anchor"]:
        return f"{row['elo']:.0f} (anchor)"
    return f"{row['elo']:.0f} ± {(row['hi'] - row['lo']) / 2:.0f}"


def report(data: dict) -> str:
    names = {p["spec"]: p["name"] for p in data["players"]}
    rt = data.get("ratings") or refit(data)
    games = sum(pr["games"] for pr in data["pairings"])
    played = sum(1 for pr in data["pairings"] if pr["games"])
    lines = [
        f"Tournament {data['name']}: {len(data['players'])} players, {played}/{len(data['pairings'])} pairings played,"
        f" {games} games, status {data['status']}",
        f"Elo: {rt['method']}",
        "",
        f"{'rank':>4}  {'player':<34} {'Elo':>14}  {'interval':>11}  {'games':>6}  {'W-D-L':>13}  {'score':>6}",
    ]
    for row in rt["players"]:
        if row["bound"] or row["anchor"] or row["elo"] is None:
            interval = ""
        else:
            interval = f"{row['lo']:.0f}-{row['hi']:.0f}"
        wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
        score = f"{100 * row['score']:.1f}%" if row["score"] is not None else "-"
        lines.append(f"{row['rank'] or '-':>4}  {names[row['spec']][:34]:<34} {format_elo(row):>14}  {interval:>11}"
                     f"  {row['games']:>6}  {wdl:>13}  {score:>6}")
    for note in rt["notes"]:
        lines.append(f"note: {note}")
    order = [row["spec"] for row in rt["players"]]
    by_pair = {pairing_key(pr["a"], pr["b"]): pr for pr in data["pairings"]}
    lines += ["", "Head to head: row player's score against the column player, % (Wilson 95% CI)", ""]
    width = 12
    lines.append(" " * 30 + "".join(f"{k + 1:>{width}}" for k in range(len(order))))
    for i, si in enumerate(order):
        cells = []
        for j, sj in enumerate(order):
            pr = by_pair.get(pairing_key(si, sj))
            if i == j:
                cells.append(f"{'-':>{width}}")
            elif pr is None or not pr["games"]:
                cells.append(f"{'.':>{width}}")
            else:
                s, (lo, hi) = pr["score_a"], pr["ci_a"]
                if pr["a"] != si:
                    s, lo, hi = 1 - s, 1 - hi, 1 - lo
                cells.append(f"{100 * s:>4.0f} {100 * lo:>2.0f}-{100 * hi:<3.0f}".rjust(width))
        lines.append(f"{i + 1:>2} {names[si][:27]:<27}" + "".join(cells))
    return "\n".join(lines)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(report(load_tournament(tournament_path(arg))))
