from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import audit as A
from . import engine as E

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "runs" / "distill"
LABEL_FORMAT, EVAL_FORMAT, VERSION = "catan-vinco/distill-labels", "catan-vinco/distill-eval", 1


TYPES = (
    "setup_settle", "setup_road", "pre_roll", "main", "discard", "robber", "free_road",
    "main/dev_play", "main/settle_city", "main/buy_dev", "main/road", "main/trade_only",
    "dev_playable", "pre_roll/dev_play",
)
ALIASES = {"setup": ("setup_settle", "setup_road")}


def parse_types(spec: str | Sequence[str]) -> tuple[str, ...]:
    parts = spec.split(",") if isinstance(spec, str) else list(spec)
    out: list[str] = []
    for part in (p.strip() for p in parts):
        for name in ALIASES.get(part, (part,) if part else ()):
            if name not in TYPES:
                raise ValueError(f"unknown decision type {name!r}; expected one of {', '.join(TYPES)} "
                                 f"or {', '.join(ALIASES)}")
            if name not in out:
                out.append(name)
    if not out:
        raise ValueError("no decision types given")
    return tuple(out)


def types_tag(types: Sequence[str]) -> str:
    names = list(types)
    setup = ALIASES["setup"]
    if set(setup) <= set(names):
        at = min(names.index(t) for t in setup)
        names = [t for t in names if t not in setup]
        names.insert(at, "setup")
    return "+".join(names).replace("/", "-")


def type_masks(masks: np.ndarray, phases: np.ndarray, contexts: np.ndarray | None = None) -> dict[str, np.ndarray]:
    m = np.asarray(masks).astype(bool)
    ph = np.asarray(phases)
    ctx = A.decision_contexts(m, ph) if contexts is None else np.asarray(contexts)
    dev = m[:, A.DEV_PLAYS].any(1)
    pre, main = ph == E.PHASES.index("pre_roll"), ph == E.PHASES.index("main")
    out = {}
    for name in TYPES:
        if name in E.PHASES:
            out[name] = ph == E.PHASES.index(name)
        elif name in A.STRATA:
            out[name] = ctx == A.STRATA.index(name)
    out["dev_playable"] = (pre | main) & dev
    out["pre_roll/dev_play"] = pre & dev
    assert set(out) == set(TYPES)
    return out


def classify(types: Sequence[str], masks: np.ndarray, phases: np.ndarray, contexts: np.ndarray | None = None) -> np.ndarray:
    tm = type_masks(masks, phases, contexts)
    out = np.full(len(np.asarray(phases)), -1, np.int16)
    for k in range(len(types) - 1, -1, -1):
        out[tm[types[k]]] = k
    return out


def derive_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little") >> 1


class RowReservoir:

    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity, self.rng = int(capacity), rng
        self.seen = 0
        self.data: dict[str, np.ndarray] = {}

    @property
    def size(self) -> int:
        return min(self.seen, self.capacity)

    def offer(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        empty = np.zeros(0, np.int64)
        if k <= 0:
            return empty, empty
        count = self.seen + np.arange(1, k + 1)
        self.seen += k
        if self.capacity <= 0:
            return empty, empty
        drawn = np.floor(self.rng.random(k) * count).astype(np.int64)
        slot = np.where(count <= self.capacity, count - 1, drawn)
        acc = np.flatnonzero(slot < self.capacity)
        if not len(acc):
            return empty, empty
        _, first_rev = np.unique(slot[acc][::-1], return_index=True)
        win = np.sort(acc[len(acc) - 1 - first_rev])
        return win, slot[win]

    def put(self, slots: np.ndarray, **fields):
        for name, rows in fields.items():
            rows = np.asarray(rows)
            if name not in self.data:
                self.data[name] = np.zeros((self.capacity, *rows.shape[1:]), rows.dtype)
            self.data[name][slots] = rows

    def rows(self) -> dict[str, np.ndarray]:
        return {k: v[: self.size] for k, v in self.data.items()}


def selfplay(evaluator, games: int, visit: Callable, *, seed: int = 0, config: E.Config | None = None,
             num_envs: int = 256, threads: int = 4, log: Callable[[str], None] | None = None,
             label: str = "self-play", opponent: Callable | None = None, opponent_frac: float = 0.0) -> dict:
    from .tournament import env_phases

    rng = np.random.default_rng(seed)
    num_envs = max(1, min(num_envs, games))
    env = E.VecEnv(num_envs, seed=seed, threads=threads, config=config or E.Config(),
                   obs_version=evaluator.obs_version)
    obs, mask, player = env.reset()
    game_id = np.arange(num_envs)
    active = np.ones(num_envs, bool)
    use_opp = opponent is not None and opponent_frac > 0

    def draw_seat(k: int) -> np.ndarray:
        vs = rng.random(k) < opponent_frac if use_opp else np.zeros(k, bool)
        return np.where(vs, rng.integers(0, 2, k), -1).astype(np.int8)

    opp_seat = draw_seat(num_envs)
    started, finished, steps, decisions, opp_games = num_envs, 0, 0, 0, int((opp_seat >= 0).sum())
    t0 = time.perf_counter()
    while finished < games:
        live = np.flatnonzero(active)
        theirs = live[opp_seat[live] == player[live]]
        idx = live[opp_seat[live] != player[live]]
        actions = mask.argmax(1).astype(np.int32)
        if len(idx):
            m, o = mask[idx], obs[idx]
            logits, _ = A.net_forward(evaluator, o)
            lg = np.where(m.astype(bool), logits, -np.inf)
            acts = np.argmax(lg + rng.gumbel(size=lg.shape), 1).astype(np.int32)
            phases = A.phases_from_masks(m)
            unknown = np.flatnonzero(phases < 0)
            if len(unknown):
                phases[unknown] = env_phases(env, idx[unknown])
            ctx = A.decision_contexts(m, phases)
            decisions += int((m.sum(1) >= 2).sum())
            visit(env, idx, o, m, phases, ctx, game_id[idx])
            actions[idx] = acts
        if len(theirs):
            actions[theirs] = opponent(env, obs, mask, theirs)
        obs, mask, player, done, _ = env.step(actions)
        steps += 1
        for i in np.flatnonzero(done):
            if not active[i]:
                continue
            finished += 1
            if started < games:
                game_id[i] = started
                started += 1
                opp_seat[i] = draw_seat(1)[0]
                opp_games += int(opp_seat[i] >= 0)
            else:
                active[i] = False
        if log and steps % 200 == 0:
            log(f"  {label}: {finished}/{games} games, {decisions} decisions [{time.perf_counter() - t0:.0f}s]")
    env.close()
    return {"games": games, "decisions": decisions, "steps": steps, "wall_s": round(time.perf_counter() - t0, 1),
            "opponent_games": opp_games}


def _flat_states(env: E.VecEnv, envs: np.ndarray) -> np.ndarray:
    out = np.zeros((len(envs), E.STATE_SIZE), np.int32)
    for k, i in enumerate(envs):
        E.lib.venv_get_state(env._h, int(i), out[k].ctypes.data_as(E._i32p))
    return out


def sample_positions(evaluator, types: Sequence[str], n: int, games: int, *, seed: int = 0,
                     config: E.Config | None = None, num_envs: int = 256, threads: int = 4, alloc: str = "equal",
                     log: Callable[[str], None] | None = None, opponent: Callable | None = None,
                     opponent_frac: float = 0.0) -> tuple[dict[str, np.ndarray], dict]:
    types = tuple(types)
    rng = np.random.default_rng(seed)
    res = {t: RowReservoir(n, rng) for t in types}

    def visit(env, idx, obs, mask, phases, ctx, gid):
        k = classify(types, mask, phases, ctx)
        k[mask.sum(1) < 2] = -1
        for t in np.unique(k[k >= 0]):
            rows = np.flatnonzero(k == t)
            win, slots = res[types[t]].offer(len(rows))
            if len(win):
                r = rows[win]
                res[types[t]].put(slots, state=_flat_states(env, idx[r]), game=gid[r].astype(np.int32),
                                  seat=env.player[idx[r]].astype(np.int8), turn=env.turn[idx[r]].astype(np.int16),
                                  context=ctx[r].astype(np.int8), phase=phases[r].astype(np.int8))

    info = selfplay(evaluator, games, visit, seed=seed, config=config, num_envs=num_envs, threads=threads, log=log,
                    opponent=opponent, opponent_frac=opponent_frac)
    population = {t: res[t].seen for t in types}
    if alloc == "equal":
        weights = None
    elif alloc == "prop":
        weights = {t: float(population[t]) for t in types}
    else:
        raise ValueError(f"unknown allocation {alloc!r}")
    quota = A.allocate({t: res[t].size for t in types}, n, weights)
    parts = []
    for t in types:
        if not quota[t]:
            continue
        pick = np.sort(rng.choice(res[t].size, size=quota[t], replace=False))
        rows = {k: v[pick] for k, v in res[t].rows().items()}
        rows["type"] = np.full(quota[t], TYPES.index(t), np.int8)
        rows["weight"] = np.full(quota[t], population[t] / quota[t], np.float32)
        parts.append(rows)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    info.update(alloc=alloc, types={t: {"population": population[t], "per_game": population[t] / games,
                                        "kept": quota[t]} for t in types})
    return out, info


def sample_anchor(evaluator, exclude: Sequence[str], n: int, games: int, *, seed: int = 0,
                  config: E.Config | None = None, num_envs: int = 256, threads: int = 4,
                  log: Callable[[str], None] | None = None) -> tuple[dict[str, np.ndarray], dict]:
    rng = np.random.default_rng(seed)
    res = RowReservoir(n, rng)
    excl = tuple(exclude)

    def visit(env, idx, obs, mask, phases, ctx, gid):
        ok = mask.sum(1) >= 2
        if excl:
            ok &= classify(excl, mask, phases, ctx) < 0
        rows = np.flatnonzero(ok)
        win, slots = res.offer(len(rows))
        if len(win):
            r = rows[win]
            res.put(slots, obs=obs[r].astype(np.float16), mask=mask[r].astype(bool), context=ctx[r].astype(np.int8),
                    phase=phases[r].astype(np.int8), game=gid[r].astype(np.int32))

    info = selfplay(evaluator, games, visit, seed=seed, config=config, num_envs=num_envs, threads=threads, log=log,
                    label="anchor self-play")
    info.update(population=res.seen, kept=res.size, exclude=list(excl))
    return res.rows(), info


def completed_q(q: np.ndarray, visits: np.ndarray, prior_logits: np.ndarray, mask: np.ndarray,
                root_value: np.ndarray, fill: str = "mix") -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    vis = (np.asarray(visits) > 0) & m
    qv = np.where(vis, np.asarray(q, np.float64), 0.0)
    v = np.asarray(root_value, np.float64)
    if fill == "mix":
        prior = A.masked_softmax(prior_logits, m)
        mass = np.where(vis, prior, 0.0).sum(1)
        wq = np.where(vis, prior * qv, 0.0).sum(1)
        n_tot = np.where(vis, np.asarray(visits), 0).sum(1)
        fill_v = np.where(mass > 0, (v + n_tot * wq / np.maximum(mass, 1e-300)) / (n_tot + 1), v)
    elif fill == "value":
        fill_v = v
    else:
        raise ValueError(f"unknown fill {fill!r}")
    out = np.where(vis, qv, fill_v[:, None])
    out[~m] = np.nan
    return out


def soft_targets(logits: np.ndarray, qc: np.ndarray, mask: np.ndarray, tau: float) -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    q = np.where(m, np.asarray(qc, np.float64), 0.0)
    if not np.isfinite(q).all():
        raise ValueError("completed Q must be finite on legal actions")
    if tau == 0:
        qm = np.where(m, q, -np.inf)
        best = m & (qm >= qm.max(1, keepdims=True) - 1e-12)
        return best / best.sum(1, keepdims=True)
    if tau < 0:
        raise ValueError("tau must be >= 0")
    z = np.asarray(logits, np.float64)
    if not math.isinf(tau):
        z = z + q / tau
    z = np.where(m, z, -np.inf)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def make_targets(kind: str, logits: np.ndarray, qc: np.ndarray, mask: np.ndarray, tau: float,
                 policy: np.ndarray | None = None, action: np.ndarray | None = None) -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    if kind == "soft":
        return soft_targets(logits, qc, m, tau)
    if kind == "improved":
        p = np.where(m, np.asarray(policy, np.float64), 0.0)
        return p / p.sum(1, keepdims=True)
    if kind == "onehot":
        out = np.zeros(m.shape)
        out[np.arange(len(out)), np.asarray(action)] = 1.0
        return out
    raise ValueError(f"unknown target {kind!r}")


def search_gap(qc: np.ndarray, action: np.ndarray, raw_action: np.ndarray) -> np.ndarray:
    r = np.arange(len(action))
    return np.where(action == raw_action, 0.0, qc[r, action] - qc[r, raw_action])


def confident(qc: np.ndarray, action: np.ndarray, raw_action: np.ndarray, min_gap: float | None,
              drop_agree: bool = False) -> np.ndarray:
    agree = np.asarray(action) == np.asarray(raw_action)
    keep = np.ones(len(agree), bool) if min_gap is None else agree | (search_gap(qc, action, raw_action) >= min_gap)
    return keep & ~agree if drop_agree else keep


def kl_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.asarray(p, np.float64)
    q = np.maximum(np.asarray(q, np.float64), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * (np.log(np.where(p > 0, p, 1.0)) - np.log(q)), 0.0)
    return t.sum(1)


def search_config(sims: int, seed: int, obs_version: int, **overrides):
    from .search import SearchConfig

    base = dict(sims=sims, gumbel=1, gumbel_m=16, gumbel_scale=0.0, c_puct=1.5, dets=4, pending=16, threads=2,
                seed=seed, obs_version=obs_version)
    base.update(overrides)
    return SearchConfig(**base)


def label_rows(evaluator, rows: dict[str, np.ndarray], cfg, *, config: E.Config | None = None, batch: int = 128,
               log: Callable[[str], None] | None = None) -> tuple[dict[str, np.ndarray], list[E.Game], dict]:
    games = [A.game_from_state(s, config) for s in rows["state"]]
    mask = np.stack([g.legal() for g in games]).astype(bool)
    ctx = A.decision_contexts(mask, np.array([g.phase for g in games]))
    assert (ctx == rows["context"]).all(), "positions changed context through the state round trip"
    obs = np.stack([g.obs(version=evaluator.obs_version) for g in games])
    logits, value = A.net_forward(evaluator, obs)
    t = time.perf_counter()
    res = A.run_searches(evaluator, games, cfg, batch=batch, log=log)
    t_search = time.perf_counter() - t
    visits = np.stack([r["visits"] for r in res]).astype(np.int32)
    action = np.array([int(r["action"]) for r in res])
    assert mask[np.arange(len(action)), action].all(), "search returned an illegal action"
    root_value = np.array([r["root_value"] for r in res])
    qc = completed_q(np.stack([r["q"] for r in res]), visits, logits, mask, root_value)
    sims = np.array([int(r["sims"]) for r in res])
    arrays = {
        **rows,
        "obs": obs.astype(np.float16),
        "mask": mask,
        "logits": logits.astype(np.float32),
        "value": value.astype(np.float32),
        "q": qc.astype(np.float32),
        "visits": visits,
        "policy": np.stack([r["policy"] for r in res]).astype(np.float32),
        "action": action.astype(np.int16),
        "raw_action": np.where(mask, logits, -np.inf).argmax(1).astype(np.int16),
        "root_value": root_value.astype(np.float32),
        "search_value": np.array([r["root_search_value"] for r in res], np.float32),
        "sims": sims.astype(np.int32),
    }
    timing = {"search_s": round(t_search, 1), "sims": int(sims.sum()),
              "sims_per_s": round(float(sims.sum()) / max(t_search, 1e-9))}
    return arrays, games, timing


def shard_examples(games: Sequence[E.Game], arrays: dict[str, np.ndarray], k: int) -> list[dict]:
    if k <= 0:
        return []
    qc = arrays["q"].astype(np.float64)
    gap = search_gap(qc, arrays["action"], arrays["raw_action"])
    p0 = A.masked_softmax(arrays["logits"], arrays["mask"])
    out = []
    for i in [int(i) for i in np.argsort(-gap, kind="stable")[:k] if gap[i] > 0]:
        g, st = games[i], games[i].state()

        def side(a):
            a = int(a)
            return {"action": a, "label": A.action_label(st, a), "raw_prob": round(float(p0[i, a]), 4),
                    "q": round(float(qc[i, a]), 4), "visits": int(arrays["visits"][i, a])}

        out.append({"index": i, "type": TYPES[int(arrays["type"][i])], "summary": A.state_summary(g)["text"],
                    "raw": side(arrays["raw_action"][i]), "search": side(arrays["action"][i]),
                    "gap": round(float(gap[i]), 4),
                    "state": {k_: (v.tolist() if hasattr(v, "tolist") else int(v)) for k_, v in st.items()}})
    return out


def shard_files(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("shard_*.npz"))


def write_shard(directory: Path, index: int, arrays: dict[str, np.ndarray], meta: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"shard_{index:05d}.npz"
    sidecar = path.with_suffix(".json")
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(json.dumps(A.jsonable(meta), indent=1, allow_nan=False))
    os.replace(tmp, sidecar)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    return path


def load_labels(dirs: Sequence[str | Path]) -> tuple[dict[str, np.ndarray], list[dict]]:
    parts, metas = [], []
    for d in dirs:
        for p in shard_files(d):
            with np.load(p) as z:
                arr = {k: z[k] for k in z.files}
            sidecar = p.with_suffix(".json")
            meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            s = len(metas)
            arr["shard"] = np.full(len(arr["action"]), s, np.int32)
            arr["gkey"] = s * 1_000_000 + arr["game"].astype(np.int64)
            parts.append(arr)
            metas.append({**meta, "path": str(p)})
    if not parts:
        raise FileNotFoundError(f"no label shards in {', '.join(map(str, dirs))}")
    keys = sorted(set.intersection(*(set(p) for p in parts)))
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}, metas


def label_summary(lab: dict[str, np.ndarray], tau: float = 0.04) -> list[dict]:
    qc = lab["q"].astype(np.float64)
    tgt = soft_targets(lab["logits"], qc, lab["mask"], tau)
    p0 = A.masked_softmax(lab["logits"], lab["mask"])
    gap = search_gap(qc, lab["action"], lab["raw_action"])
    r = np.arange(len(gap))
    kl = kl_rows(tgt, p0)
    t_arg = tgt.argmax(1)
    rows = []
    for t in sorted(set(lab["type"].tolist())):
        sel = lab["type"] == t
        dis = sel & (lab["action"] != lab["raw_action"])
        rows.append({
            "type": TYPES[t],
            "n": int(sel.sum()),
            "disagree": float(dis.sum() / sel.sum()),
            "gap": float(gap[sel].mean()),
            "gap_dis": float(gap[dis].mean()) if dis.any() else None,
            "raw_p_dis": float(np.median(p0[r[dis], lab["raw_action"][dis]])) if dis.any() else None,
            "p0_search": float(p0[r[sel], lab["action"][sel]].mean()),
            "target_search": float(tgt[r[sel], lab["action"][sel]].mean()),
            "kl_target": float(kl[sel].mean()),
            "target_flips": float((t_arg[sel] != lab["raw_action"][sel]).mean()),
            "target_is_search": float((t_arg[sel] == lab["action"][sel]).mean()),
        })
    return rows


def label_summary_markdown(rows: Sequence[dict], tau: float) -> str:
    head = (f"| type | n | disagree | gap | gap if disagree | raw p own choice if disagree | raw p search | "
            f"target p search (tau {tau:g}) | KL(target, raw) | target argmax != raw | target argmax = search |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    return head + "".join(
        f"| {r['type']} | {r['n']} | {_pct(r['disagree'])} | {r['gap']:+.3f} | {_f(r['gap_dis'])} | "
        f"{_f(r['raw_p_dis'], 2, False)} | {r['p0_search']:.2f} | {r['target_search']:.2f} | {r['kl_target']:.3f} | "
        f"{_pct(r['target_flips'])} | {_pct(r['target_is_search'])} |\n"
        for r in rows
    )


def checkpoint_info(path: str | Path) -> dict:
    p = Path(path).resolve()
    info = json.loads(Path(str(p) + ".json").read_text())
    return {"path": _rel(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16], "iter": info.get("iter"),
            "kind": info.get("kind"), "obs_version": 2, "params": info.get("params")}


def load_model(path: str | Path):
    info = json.loads(Path(str(path) + ".json").read_text())
    from .model import load

    return load(str(path)), info


def raw_evaluator(model):
    from .search import MLXEvaluator

    return MLXEvaluator(model)


def value_modules(model) -> list:
    return [model.heads.o_value]


def default_output(ckpt: str | Path, tag: str) -> Path:
    p = Path(ckpt)
    stem = p.name[: -len(".safetensors")] if p.name.endswith(".safetensors") else p.name
    return p.with_name(f"{stem}_ft-{tag}.safetensors")


def run_is_live(directory: str | Path, minutes: float = 15.0) -> bool:
    for name in ("metrics.jsonl", "train.log"):
        p = Path(directory) / name
        if p.exists() and time.time() - p.stat().st_mtime < minutes * 60:
            return True
    return False


def save_checkpoint(model, path: str | Path, base_info: dict, meta: dict):
    meta = {"iter": base_info.get("iter"), **meta}
    from .model import save

    save(model, str(path), meta)


@dataclass
class FinetuneConfig:
    tau: float = 0.04
    fill: str = "mix"
    target: str = "soft"
    min_gap: float | None = None
    drop_agree: bool = False
    anchor_coef: float = 1.0
    value_coef: float = 1.0
    freeze_value: bool = True
    lr: float = 1e-4
    warmup: int = 50
    epochs: int = 30
    batch: int = 128
    anchor_batch: int = 256
    max_grad_norm: float = 1.0
    val_frac: float = 0.1
    select: str = "best"
    select_on: str = "regret"
    seed: int = 0


def _forward(model, x):
    import mlx.core as mx

    logits, v_logit, _ = model(x, None, aux=False)
    return logits.astype(mx.float32), mx.tanh(0.5 * v_logit.astype(mx.float32))


def distill_loss(model, x, mask, target, logits0, value0, *, n_target: int, n_anchor: int,
                 anchor_coef: float, value_coef: float):
    import mlx.core as mx

    logits, v = _forward(model, x)
    lg = mx.where(mask, logits, mx.array(-1e9, mx.float32))
    logp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    ce = -mx.where(mask[:n_target], target * logp[:n_target], 0.0).sum(-1).mean()
    loss = ce
    kl = mx.array(0.0)
    if n_anchor:
        ma = mask[n_target:]
        l0 = mx.where(ma, logits0, mx.array(-1e9, mx.float32))
        lp0 = l0 - mx.logsumexp(l0, axis=-1, keepdims=True)
        kl = mx.where(ma, mx.exp(lp0) * (lp0 - logp[n_target:]), 0.0).sum(-1).mean()
        loss = loss + anchor_coef * kl
    vmse = ((v - value0) ** 2).mean()
    loss = loss + value_coef * vmse
    return loss, (ce, kl, vmse)


def make_step(model, opt, n_target: int, n_anchor: int, anchor_coef: float, value_coef: float,
              max_grad_norm: float):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    loss_and_grad = nn.value_and_grad(model, partial(distill_loss, n_target=n_target,
                                                     n_anchor=n_anchor, anchor_coef=anchor_coef,
                                                     value_coef=value_coef))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, mask, target, logits0, value0):
        (loss, aux), grads = loss_and_grad(model, x, mask, target, logits0, value0)
        grads, gnorm = optim.clip_grad_norm(grads, max_grad_norm)
        opt.update(model, grads)
        return (loss, *aux, gnorm)

    return step


def fit_metrics(ev, d: dict[str, np.ndarray]) -> dict:
    logits, v = A.net_forward(ev, d["obs"])
    return fit_from_outputs(logits, v, d)


def fit_from_outputs(logits: np.ndarray, v: np.ndarray, d: dict[str, np.ndarray]) -> dict:
    p = A.masked_softmax(logits, d["mask"])
    am = np.where(d["mask"], logits, -np.inf).argmax(1)
    r = np.arange(len(am))
    qc = d["q"]
    return {
        "n": int(len(am)),
        "kl_target": float(kl_rows(d["target"], p).mean()),
        "agree_search": float((am == d["action"]).mean()),
        "agree_raw": float((am == d["raw_action"]).mean()),
        "p_search": float(p[r, d["action"]].mean()),
        "q_regret": float(np.mean(qc[r, d["action"]] - qc[r, am])),
        "choice_visited": float((d["visits"][r, am] > 0).mean()),
        "value_mse": float(((v - d["value0"]) ** 2).mean()),
    }


def drift_metrics(ev, d: dict[str, np.ndarray]) -> dict:
    logits, v = A.net_forward(ev, d["obs"])
    m = np.asarray(d["mask"]).astype(bool)
    p = A.masked_softmax(logits, m)
    p0 = A.masked_softmax(d["logits0"], m)
    kl = kl_rows(p0, p)
    a0 = np.where(m, d["logits0"], -np.inf).argmax(1)
    a1 = np.where(m, logits, -np.inf).argmax(1)
    dl = np.where(m, logits.astype(np.float64) - d["logits0"], 0.0)
    cnt = m.sum(1)
    centered = np.where(m, dl - (dl.sum(1) / cnt)[:, None], 0.0)
    dv = v - d["value0"]
    return {"n": int(len(kl)), "kl": float(kl.mean()), "kl_p99": float(np.percentile(kl, 99)),
            "changed": float((a0 != a1).mean()), "logit_rms": float(np.sqrt((centered**2).sum() / cnt.sum())),
            "value_mse": float((dv**2).mean()), "value_abs": float(np.abs(dv).mean())}


def objective(row: dict, cfg: FinetuneConfig) -> float | None:
    if "val" not in row:
        return None
    if cfg.select_on == "regret":
        return float(row["val"]["q_regret"])
    out = row["val"]["kl_target"]
    vm = [row["val"]["value_mse"]]
    if "anchor_val" in row:
        out += cfg.anchor_coef * row["anchor_val"]["kl"]
        vm.append(row["anchor_val"]["value_mse"])
    return float(out + cfg.value_coef * np.mean(vm))


def finetune(model, train: dict[str, np.ndarray], anchor: dict[str, np.ndarray] | None,
             cfg: FinetuneConfig, val: dict[str, np.ndarray] | None = None,
             anchor_val: dict[str, np.ndarray] | None = None, log: Callable[[str], None] | None = None) -> dict:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    if cfg.select not in ("best", "last") or cfg.select_on not in ("objective", "regret"):
        raise ValueError(f"unknown select {cfg.select!r} / select_on {cfg.select_on!r}")
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    frozen = value_modules(model) if cfg.freeze_value else []
    for mod in frozen:
        mod.freeze()
    n = len(train["target"])
    na = len(anchor["obs"]) if anchor else 0
    nt = cfg.batch
    nab = cfg.anchor_batch if na and cfg.anchor_batch > 0 and (cfg.anchor_coef or cfg.value_coef) else 0
    opt = optim.Adam(learning_rate=cfg.lr, bias_correction=True)
    opt.init(model.trainable_parameters())
    step = make_step(model, opt, nt, nab, cfg.anchor_coef, cfg.value_coef, cfg.max_grad_norm)
    T = {k: mx.array(train[k]) for k in ("obs", "mask", "target", "value0")}
    T["target"] = T["target"].astype(mx.float32)
    AN = {k: mx.array(anchor[k]) for k in ("obs", "mask", "logits0", "value0")} if nab else None
    dummy = mx.zeros((1, E.NUM_ACTIONS), mx.float32)
    ev = raw_evaluator(model)
    steps_per_epoch = max(1, math.ceil(n / nt))
    fit_keys = ("obs", "mask", "target", "value0", "action", "raw_action", "q", "visits")
    probe = None
    if all(k in train for k in fit_keys):
        pick = np.sort(np.random.default_rng(cfg.seed + 7).choice(n, min(n, 1024), replace=False))
        probe = {k: train[k][pick] for k in fit_keys}

    def measure(epoch: int, stats: dict) -> dict:
        row = {"epoch": epoch, **stats}
        if probe is not None:
            row["train"] = fit_metrics(ev, probe)
        if val is not None and len(val["target"]):
            row["val"] = fit_metrics(ev, val)
        if anchor_val is not None and len(anchor_val["obs"]):
            row["anchor_val"] = drift_metrics(ev, anchor_val)
        row["objective"] = objective(row, cfg)
        return row

    def snapshot():
        return [(k, v) for k, v in tree_flatten(model.parameters())]

    history = [measure(0, {})]
    best_epoch, best_obj, best_params = 0, history[0]["objective"], snapshot()
    names = ("loss", "ce", "anchor_kl", "value_mse", "grad_norm")
    total = 0
    for epoch in range(1, cfg.epochs + 1):
        perm = rng.permutation(n)
        extra = (-n) % nt
        if extra:
            perm = np.concatenate([perm, rng.integers(0, n, extra)])
        sums = np.zeros(len(names))
        for s in range(steps_per_epoch):
            jt = mx.array(perm[s * nt : (s + 1) * nt])
            if nab:
                ja = mx.array(rng.integers(0, na, nab))
                x = mx.concatenate([T["obs"][jt], AN["obs"][ja]])
                m = mx.concatenate([T["mask"][jt], AN["mask"][ja]])
                v0 = mx.concatenate([T["value0"][jt], AN["value0"][ja]])
                l0 = AN["logits0"][ja]
            else:
                x, m, v0, l0 = T["obs"][jt], T["mask"][jt], T["value0"][jt], dummy
            if cfg.warmup:
                opt.learning_rate = mx.array(cfg.lr * min(1.0, (total + 1) / cfg.warmup), mx.float32)
            out = step(x, m, T["target"][jt], l0, v0)
            sums += np.array([float(o) for o in out])
            total += 1
        row = measure(epoch, {k: float(v / steps_per_epoch) for k, v in zip(names, sums)})
        history.append(row)
        if log:
            msg = (f"  epoch {epoch:3d} | loss {row['loss']:.4f} ce {row['ce']:.4f} anchor {row['anchor_kl']:.4f} "
                   f"v {row['value_mse']:.5f}")
            if "train" in row:
                msg += f" | train kl {row['train']['kl_target']:.4f}"
            if "val" in row:
                vr = row["val"]
                msg += (f" | val kl {vr['kl_target']:.4f} agree search {100 * vr['agree_search']:.1f}% "
                        f"raw {100 * vr['agree_raw']:.1f}% regret {vr['q_regret']:+.4f}")
            if "anchor_val" in row:
                ar = row["anchor_val"]
                msg += f" | drift kl {ar['kl']:.4f} changed {100 * ar['changed']:.2f}% dv {ar['value_abs']:.4f}"
            log(msg)
        if row["objective"] is not None and (best_obj is None or row["objective"] < best_obj):
            best_epoch, best_obj, best_params = epoch, row["objective"], snapshot()
    if cfg.select == "last" or best_obj is None:
        best_epoch = cfg.epochs
    elif best_epoch != cfg.epochs:
        model.update(tree_unflatten(best_params))
        mx.eval(model.parameters())
    for mod in frozen:
        mod.unfreeze()
    return {"history": history, "best_epoch": best_epoch, "steps": total, "steps_per_epoch": steps_per_epoch,
            "wall_s": round(time.perf_counter() - t0, 1)}


def split_by_game(gkey: np.ndarray, val_frac: float, seed: int) -> np.ndarray:
    keys = np.unique(gkey)
    rng = np.random.default_rng(seed)
    n_val = int(round(val_frac * len(keys)))
    if val_frac > 0 and len(keys) > 1:
        n_val = min(max(n_val, 1), len(keys) - 1)
    return np.isin(gkey, rng.permutation(keys)[:n_val])


def head_to_head(ev_a, ev_b, games: int, *, num_envs: int = 200, seed: int = 0, config: E.Config | None = None,
                 threads: int = 8):
    from .evaluate import play_match
    from .tournament import with_obs_version

    pa = with_obs_version(ev_a.policy(greedy=True), ev_a.obs_version)
    pb = with_obs_version(ev_b.policy(greedy=True), ev_b.obs_version)
    n = max(2, min(num_envs, games) // 2 * 2)
    return play_match(pa, pb, games, num_envs=n, seed=seed, threads=threads, config=config,
                      obs_version=ev_a.obs_version)


def search_match(ev_a, ev_b, sims: int, games: int, *, num_envs: int = 64, seed: int = 0,
                 config: E.Config | None = None, threads: int = 8, search_threads: int = 1, **overrides):
    from .evaluate import play_match
    from .search import SearchConfig, SearchPlayer

    n = max(2, min(num_envs, games) // 2 * 2)
    pa = SearchPlayer(ev_a, SearchConfig(sims=sims, seed=seed, threads=search_threads, **overrides), max_searches=n)
    pb = SearchPlayer(ev_b, SearchConfig(sims=sims, seed=seed + 1, threads=search_threads, **overrides),
                      max_searches=n)
    res = play_match(pa, pb, games, num_envs=n, seed=seed, threads=threads, config=config, obs_version=ev_a.obs_version)
    return res, {"a": pa.summary(), "b": pb.summary()}


def match_row(res) -> dict:
    lo, hi = res.wilson()
    return {"games": res.games, "wins": res.wins_a, "losses": res.wins_b, "draws": res.draws,
            "score": res.win_rate_a, "ci": [lo, hi], "wins_first": res.wins_a_first, "games_first": res.games_a_first,
            "mean_vp": res.mean_vp_a, "mean_vp_opp": res.mean_vp_b, "mean_turns": res.mean_turns}


def audit_slice(judge, ev_base, ev_ft, types: Sequence[str], n: int, *, sims: int = 1024, games: int | None = None,
                seed: int = 0, config: E.Config | None = None, num_envs: int = 256, threads: int = 4,
                batch: int = 128, search_threads: int = 2, log: Callable[[str], None] | None = None) -> dict:
    rows, info = sample_positions(ev_base, types, n, games or max(64, n // 2), seed=derive_seed("audit-sample", seed),
                                  config=config, num_envs=num_envs, threads=threads, log=log)
    if not rows:
        return {"records": [], "info": info}
    games_ = [A.game_from_state(s, config) for s in rows["state"]]
    mask = np.stack([g.legal() for g in games_]).astype(bool)

    def choices(ev):
        lg, _ = A.net_forward(ev, np.stack([g.obs(version=ev.obs_version) for g in games_]))
        return np.where(mask, lg, -np.inf).argmax(1), A.masked_softmax(lg, mask)

    a_o, p_o = choices(ev_base)
    a_f, p_f = choices(ev_ft)
    cfg = search_config(sims, derive_seed("audit-judge", seed), judge.obs_version, threads=search_threads)
    t = time.perf_counter()
    res = A.run_searches(judge, games_, cfg, batch=batch, log=log, label="judge")
    t_judge = time.perf_counter() - t
    a_s = np.array([int(r["action"]) for r in res])
    pairs, owner = [], []
    for i in range(len(games_)):
        need = {tuple(sorted((int(a), int(b)))) for a, b in ((a_s[i], a_o[i]), (a_s[i], a_f[i]), (a_o[i], a_f[i])) if a != b}
        for pr in sorted(need):
            pairs.append(pr)
            owner.append(i)
    duel_cfg = replace(cfg, gumbel_m=2, chance_sampled=1, seed=derive_seed("audit-duel", seed))
    duels = A.run_searches(judge, [games_[i] for i in owner], duel_cfg, batch=batch, restrict=pairs, log=log,
                           label="duels") if pairs else []
    dq = {(i, x, y): float(r["q"][x] - r["q"][y]) for (x, y), i, r in zip(pairs, owner, duels)}

    def diff(i: int, a: int, b: int) -> float:
        if a == b:
            return 0.0
        x, y = sorted((a, b))
        d = dq[(i, x, y)]
        return d if a == x else -d

    recs = []
    for i in range(len(games_)):
        s, o, f = int(a_s[i]), int(a_o[i]), int(a_f[i])
        recs.append({"type": TYPES[int(rows["type"][i])], "weight": float(rows["weight"][i]), "judge": s, "base": o,
                     "ft": f, "p_base": float(p_o[i, o]), "p_ft": float(p_f[i, f]), "agree_base": s == o,
                     "agree_ft": s == f, "changed": o != f, "vgap_base": diff(i, s, o), "vgap_ft": diff(i, s, f),
                     "delta": diff(i, f, o)})
    sims_done = sum(int(r["sims"]) for r in res)
    info.update(sims=sims, duels=len(pairs), judge_s=round(t_judge, 1),
                judge_sims_per_s=round(sims_done / max(t_judge, 1e-9)))
    return {"records": recs, "info": info}


def slice_summary(recs: Sequence[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in recs:
        groups.setdefault(r["type"], []).append(r)
    order = [t for t in TYPES if t in groups]
    out = []
    for key, rs in [(t, groups[t]) for t in order] + ([("all", list(recs))] if len(groups) > 1 else []):
        w = np.array([r["weight"] for r in rs])
        col = lambda k: np.array([float(r[k]) for r in rs])
        ch = col("changed") > 0
        delta = col("delta")
        dis_b, dis_f = col("agree_base") == 0, col("agree_ft") == 0
        out.append({
            "type": key, "n": len(rs), "changed": A._wmean(ch.astype(float), w),
            "agree_base": A._wmean(col("agree_base"), w), "agree_ft": A._wmean(col("agree_ft"), w),
            "vgap_base": A._wmean(col("vgap_base"), w), "vgap_base_se": A._wse(col("vgap_base"), w),
            "vgap_ft": A._wmean(col("vgap_ft"), w), "vgap_ft_se": A._wse(col("vgap_ft"), w),
            "delta": A._wmean(delta, w), "delta_se": A._wse(delta, w),
            "delta_changed": A._wmean(delta[ch], w[ch]) if ch.any() else None,
            "win_changed": A._wmean((delta[ch] > 0).astype(float), w[ch]) if ch.any() else None,
            "p_base_dis": float(np.median(col("p_base")[dis_b])) if dis_b.any() else None,
            "p_ft_dis": float(np.median(col("p_ft")[dis_f])) if dis_f.any() else None,
        })
    return out


def _pct(x, nd: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{nd}f}%"


def _f(x, nd: int = 3, signed: bool = True) -> str:
    return "-" if x is None else (f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}")


def _pm(x, se, nd: int = 3) -> str:
    return _f(x, nd) if se is None or x is None else f"{x:+.{nd}f} ±{se:.{nd}f}"


def eval_markdown(report: dict) -> str:
    h = report["header"]
    lines = [f"# Distillation eval: {h['ft']['path']} vs {h['base']['path']}", ""]
    d = h.get("distill") or {}
    if d:
        c = d.get("config", {})
        lines += [f"Fine-tuned on {d.get('n_train')} labeled positions ({', '.join(d.get('types', []))}; labels "
                  f"{', '.join(d.get('labels', []))}), target {c.get('target')} tau {c.get('tau')}, min_gap "
                  f"{c.get('min_gap')}, anchor_coef {c.get('anchor_coef')}, value_coef {c.get('value_coef')}, "
                  f"lr {c.get('lr')}, {d.get('steps')} steps, kept epoch {d.get('best_epoch')}.", ""]
    for key, title in (("raw", "Raw fine-tuned vs raw original"), ("search", "Search vs search")):
        m = report.get(key)
        if not m:
            continue
        extra = f" ({m['sims']} sims each)" if "sims" in m else ""
        lines += [f"**{title}{extra}:** fine-tuned scores {_pct(m['score'])} over {m['games']} games "
                  f"(95% CI {_pct(m['ci'][0])}-{_pct(m['ci'][1])}), {m['wins']}-{m['losses']}"
                  f"{'-' + str(m['draws']) if m['draws'] else ''}; moving first {m['wins_first']}/{m['games_first']}; "
                  f"mean VP {m['mean_vp']:.1f} vs {m['mean_vp_opp']:.1f}, {m['mean_turns']:.0f} turns.", ""]
    sl = report.get("slice")
    if sl:
        lines += [f"## Audit slice: {sl['n']} fresh positions, judged by a {sl['sims']}-sim search with the {sl['judge']} "
                  f"net, {sl['duels']} equal-visit duels", "",
                  "Gaps are duel Q differences (deciding player's view, [-1, 1]); 'delta' = Q(fine-tuned choice) - "
                  "Q(original choice), 0 where the choice is unchanged, positive favors the fine-tuned net.", "",
                  "| type | n | changed | agree orig | agree ft | gap orig | gap ft | delta | delta if changed | "
                  "ft wins if changed | orig p if wrong | ft p if wrong |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sl["summary"]:
            lines.append(
                f"| {r['type']} | {r['n']} | {_pct(r['changed'])} | {_pct(r['agree_base'])} | {_pct(r['agree_ft'])} | "
                f"{_pm(r['vgap_base'], r['vgap_base_se'])} | {_pm(r['vgap_ft'], r['vgap_ft_se'])} | "
                f"{_pm(r['delta'], r['delta_se'])} | {_f(r['delta_changed'])} | {_pct(r['win_changed'], 0)} | "
                f"{_f(r['p_base_dis'], 2, False)} | {_f(r['p_ft_dis'], 2, False)} |")
        lines.append("")
    lines.append(f"Wall time {h.get('wall_s', 0) / 60:.1f} min.")
    return "\n".join(lines) + "\n"


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=7"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def resolve_checkpoint(path: str) -> Path:
    from .search import latest_checkpoint

    p = Path(path).expanduser()
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    if p.is_dir():
        return Path(latest_checkpoint(str(p))).resolve()
    for cand in (p, p.with_name(p.name + ".safetensors")):
        if cand.is_file() and Path(str(cand) + ".json").is_file():
            return cand.resolve()
    raise FileNotFoundError(f"checkpoint not found (or no .json sidecar): {path}")


def checkpoint_name(path: Path) -> str:
    stem = path.name[: -len(".safetensors")] if path.name.endswith(".safetensors") else path.stem
    return f"{path.parent.name}_{stem}"
