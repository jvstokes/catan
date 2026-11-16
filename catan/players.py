from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from . import engine as E

TOP_K = 5
REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PREFIX = "checkpoint:"


class Player:

    name: str = "player"
    spec: str = ""

    def reset(self, seat: int, seed: int) -> None:
        self.seat = seat

    def act(self, game: E.Game) -> tuple[int, dict | None]:
        raise NotImplementedError


class BotPlayer(Player):

    def __init__(self, kind: int, name: str):
        self.kind = kind
        self.name = name
        self.spec = name

    def act(self, game: E.Game) -> tuple[int, dict | None]:
        return int(game.bot_action(self.kind)), None


BUILTINS: dict[str, Callable[[], Player]] = {
    "random": lambda: BotPlayer(E.BOT_RANDOM, "random"),
    "greedy": lambda: BotPlayer(E.BOT_GREEDY, "greedy"),
    "devrush": lambda: BotPlayer(E.BOT_DEVRUSH, "devrush"),
    "city": lambda: BotPlayer(E.BOT_CITY, "city"),
    "road": lambda: BotPlayer(E.BOT_ROAD, "road"),
}


def register(name: str, factory: Callable[[], Player]) -> None:
    BUILTINS[name] = factory


def load_player(spec: str | Player) -> Player:
    if isinstance(spec, Player):
        if not spec.spec:
            spec.spec = spec.name
        return spec
    spec = str(spec).strip()
    if spec in BUILTINS:
        player = BUILTINS[spec]()
        player.spec = spec
        return player
    if spec.startswith(CHECKPOINT_PREFIX):
        return load_checkpoint_player(spec[len(CHECKPOINT_PREFIX) :])
    if spec.startswith("search:"):
        return load_search_player(spec[len("search:") :])
    if spec.startswith("opening:"):
        from .opening_player import load_opening_player

        return load_opening_player(spec[len("opening:") :])
    raise ValueError(
        f"unknown player {spec!r}; expected one of {sorted(BUILTINS)}, checkpoint:<path>, search:<path>?sims=N,"
        " or opening:<path>?sims=N"
    )


class ModelPlayer(Player):

    def __init__(self, path: Path, spec: str, sample: bool = False):
        import mlx.core as mx

        from .model import load

        self._mx = mx
        self.obs_version = 2
        self.model = load(str(path))
        self.sample = sample
        self.spec = spec
        run = path.parent.name
        step = path.stem.split("_")[-1].split(".")[0].lstrip("0") or "0"
        self.name = f"{run}@{step}" + (" (sampled)" if sample else "")
        self.rng = np.random.default_rng(0)

    def reset(self, seat: int, seed: int) -> None:
        super().reset(seat, seed)
        self.rng = np.random.default_rng(seed * 2 + seat)

    def act(self, game: E.Game) -> tuple[int, dict | None]:
        mx = self._mx
        mask = game.legal().astype(bool)
        out = self.model(mx.array(game.obs(version=self.obs_version)[None]).astype(mx.float16))
        logits, value = out[0], out[1]
        value = mx.tanh(0.5 * value.astype(mx.float32))
        logits = np.array(logits[0], dtype=np.float64)
        logits[~mask] = -np.inf
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        a = int(self.rng.choice(E.NUM_ACTIONS, p=probs)) if self.sample else int(np.argmax(probs))
        return a, policy_annotation(probs, float(np.array(value)[0]))


def load_checkpoint_player(path: str) -> Player:
    sample = path.endswith("?sample")
    raw = path[: -len("?sample")] if sample else path
    p = Path(raw)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {raw}")
    return ModelPlayer(p, CHECKPOINT_PREFIX + path, sample=sample)


SEARCH_PREFIX = "search:"


class SearchModelPlayer(Player):

    def __init__(self, path: Path, spec: str, overrides: dict, setup_sims: int | None = None, bf16: bool = False):
        from dataclasses import replace

        import mlx.core as mx

        from .search import SearchConfig, SearchPlayer, load_evaluator

        self._replace = replace
        ev = load_evaluator(str(path), dtype=mx.bfloat16 if bf16 else None)
        self.searcher = SearchPlayer(ev, SearchConfig(**overrides), max_searches=1)
        self.spec = spec
        self.sims = sims = self.searcher.config.sims
        self.setup_sims = setup_sims or sims
        run = path.parent.name
        step = path.stem.split("_")[-1].split(".")[0].lstrip("0") or "0"
        deeper = f", setup {self.setup_sims}" if self.setup_sims != sims else ""
        self.name = f"{run}@{step} + search {sims}{deeper}"

    def act(self, game: E.Game) -> tuple[int, dict | None]:
        sims = self.setup_sims if game.phase in (0, 1) else self.sims
        if sims != self.searcher.config.sims:
            self.searcher.config = self._replace(self.searcher.config, sims=sims)
            if self.searcher._single is not None:
                self.searcher._single.configure(self.searcher.config)
        res = self.searcher.act(game, return_result=True)
        ann = policy_annotation(res["policy"], res.get("root_search_value"))
        ann["sims"] = int(res.get("sims", self.sims))
        return int(res["action"]), ann


def search_options(query: str) -> tuple[dict, int | None, bool]:
    from .tournament import parse_search_query

    keys = [kv for kv in query.split("&") if kv]
    overrides, setup_sims, rollout = parse_search_query("&".join(kv for kv in keys if kv != "bf16"))
    if rollout or "main" in overrides:
        raise ValueError("setup_rollouts and main=raw are tournament-only search options")
    return overrides, setup_sims, "bf16" in keys


def load_search_player(arg: str) -> Player:
    raw, _, query = arg.partition("?")
    overrides, setup_sims, bf16 = search_options(query)
    p = Path(raw)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {raw}")
    return SearchModelPlayer(p, SEARCH_PREFIX + arg, overrides, setup_sims, bf16)


def policy_annotation(probs, value: float | None = None, k: int = TOP_K) -> dict:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if p.size != E.NUM_ACTIONS:
        raise ValueError(f"expected {E.NUM_ACTIONS} action probabilities, got {p.size}")
    order = np.argsort(-p, kind="stable")[:k]
    ann: dict = {"top": [[E.action_name(int(a)), round(float(p[a]), 4)] for a in order if p[a] > 0]}
    if value is not None:
        ann["value"] = round(min(1.0, max(-1.0, float(value))), 4)
    return ann


def find_checkpoints(runs_dir: str | Path | None = None, limit: int = 200) -> list[str]:
    root = Path(runs_dir) if runs_dir is not None else REPO_ROOT / "runs"
    if not root.is_dir():
        return []
    found = []
    for p in root.glob("**/ckpt*"):
        if any(part.startswith("ckpt") for part in p.relative_to(root).parts[:-1]):
            continue
        if p.suffix == ".json" and p.with_suffix("").exists():
            continue
        try:
            found.append((p.stat().st_mtime, p))
        except OSError:
            continue
    found.sort(key=lambda x: -x[0])
    specs = []
    for _, p in found[:limit]:
        try:
            rel = p.resolve().relative_to(REPO_ROOT)
        except ValueError:
            rel = p.resolve()
        specs.append(CHECKPOINT_PREFIX + rel.as_posix())
    return specs


def available_players(runs_dir: str | Path | None = None) -> list[str]:
    ckpts = find_checkpoints(runs_dir)
    searched = [SEARCH_PREFIX + c[len(CHECKPOINT_PREFIX) :] + "?sims=1024" for c in ckpts[:3]]
    return list(BUILTINS) + searched + ckpts
