from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from typing import Callable, Iterable, Sequence

import numpy as np

from . import engine as E


FAMILIES = (
    "settle", "city", "road", "robber", "buy_dev", "trade", "knight", "road_building", "yop", "monopoly",
    "roll", "end_turn", "discard",
)
_FAMILY_SPANS = (
    (E.A_SETTLE, E.A_CITY, "settle"), (E.A_CITY, E.A_ROAD, "city"), (E.A_ROAD, E.A_ROBBER, "road"),
    (E.A_ROBBER, E.A_BUYDEV, "robber"), (E.A_BUYDEV, E.A_TRADE, "buy_dev"), (E.A_TRADE, E.A_KNIGHT, "trade"),
    (E.A_KNIGHT, E.A_ROADB, "knight"), (E.A_ROADB, E.A_YOP, "road_building"), (E.A_YOP, E.A_MONO, "yop"),
    (E.A_MONO, E.A_ROLL, "monopoly"), (E.A_ROLL, E.A_END, "roll"), (E.A_END, E.A_DISCARD, "end_turn"),
    (E.A_DISCARD, E.NUM_ACTIONS, "discard"),
)
FAMILY_OF = np.empty(E.NUM_ACTIONS, np.int8)
for _lo, _hi, _name in _FAMILY_SPANS:
    FAMILY_OF[_lo:_hi] = FAMILIES.index(_name)

DEV_PLAYS = np.array([E.A_KNIGHT, E.A_ROADB, *range(E.A_YOP, E.A_ROLL)])
CHOICE_PHASES = ("pre_roll", "main")
STRATA = (
    "setup_settle", "setup_road", "pre_roll", "main/dev_play", "main/settle_city", "main/buy_dev",
    "main/road", "main/trade_only", "discard", "robber", "free_road",
)
_PHASE_STRATUM = {"setup_settle": 0, "setup_road": 1, "pre_roll": 2, "discard": 8, "robber": 9, "free_road": 10}


def action_family(a: int) -> str:
    return FAMILIES[FAMILY_OF[int(a)]]


def decision_type(phase: str, family: str) -> str:
    return f"{phase}:{family}" if phase in CHOICE_PHASES else phase


def phases_from_masks(masks: np.ndarray) -> np.ndarray:
    m = np.asarray(masks).astype(bool)
    out = np.full(len(m), -1, np.int8)
    out[m[:, E.A_SETTLE:E.A_CITY].any(1)] = 0
    out[m[:, E.A_ROBBER:E.A_BUYDEV].any(1)] = 5
    out[m[:, E.A_DISCARD:].any(1)] = 4
    out[m[:, E.A_END]] = 3
    out[m[:, E.A_ROLL]] = 2
    return out


def decision_contexts(masks: np.ndarray, phases: np.ndarray) -> np.ndarray:
    m = np.asarray(masks).astype(bool)
    ph = np.asarray(phases)
    out = np.full(len(m), -1, np.int16)
    for name, k in _PHASE_STRATUM.items():
        out[ph == E.PHASES.index(name)] = k
    main = ph == E.PHASES.index("main")
    dev = m[:, DEV_PLAYS].any(1)
    build = m[:, E.A_SETTLE:E.A_ROAD].any(1)
    buy = m[:, E.A_BUYDEV]
    road = m[:, E.A_ROAD:E.A_ROBBER].any(1)
    ctx = np.select([dev, build, buy, road], [3, 4, 5, 6], default=7)
    out[main] = ctx[main]
    assert (out >= 0).all(), "decision outside the decision phases"
    return out


def decision_context(mask: np.ndarray, phase: int) -> str:
    return STRATA[int(decision_contexts(np.asarray(mask)[None], np.array([phase]))[0])]


class Reservoirs:

    def __init__(self, keys: Iterable[str], capacity: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.items: dict[str, list] = {k: [] for k in keys}
        self.seen: Counter = Counter({k: 0 for k in self.items})

    def offer(self, key: str, make: Callable[[], dict]):
        self.seen[key] += 1
        bucket = self.items[key]
        if len(bucket) < self.capacity:
            bucket.append(make())
            return
        j = int(self.rng.random() * self.seen[key])
        if j < self.capacity:
            bucket[j] = make()


def allocate(available: dict[str, int], total: int, weights: dict[str, float] | None = None) -> dict[str, int]:
    w = {k: 1.0 if weights is None else float(weights.get(k, 0.0)) for k in available}
    alloc = {k: 0 for k in available}
    open_ = [k for k in available if available[k] > 0 and w[k] > 0]
    remaining = min(int(total), sum(available[k] for k in open_))
    while remaining > 0 and open_:
        wsum = sum(w[k] for k in open_)
        quota = {k: remaining * w[k] / wsum for k in open_}
        capped = [k for k in open_ if available[k] - alloc[k] <= quota[k]]
        if capped:
            for k in capped:
                remaining -= available[k] - alloc[k]
                alloc[k] = available[k]
            open_ = [k for k in open_ if k not in capped]
            continue
        floors = {k: int(math.floor(quota[k])) for k in open_}
        for k in open_:
            alloc[k] += floors[k]
        extra = remaining - sum(floors.values())
        for k in sorted(open_, key=lambda k: floors[k] - quota[k])[:extra]:
            alloc[k] += 1
        remaining = 0
    return alloc


def net_forward(evaluator, obs: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    from .search import bucket

    obs = np.asarray(obs, np.float32)
    n = len(obs)
    logits = np.empty((n, E.NUM_ACTIONS), np.float32)
    values = np.empty(n, np.float32)
    for s in range(0, n, chunk):
        k = min(chunk, n - s)
        buf = np.zeros((bucket(k), obs.shape[1]), np.float32)
        buf[:k] = obs[s : s + k]
        lg, v = evaluator(buf, None, k)
        logits[s : s + k] = lg[:k]
        values[s : s + k] = v[:k]
    return logits, values


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lg = np.where(np.asarray(mask).astype(bool), np.asarray(logits, np.float64), -np.inf)
    lg = lg - lg.max(-1, keepdims=True)
    p = np.exp(lg)
    return p / p.sum(-1, keepdims=True)


def sample_positions(
    evaluator,
    n_positions: int,
    games: int,
    *,
    seed: int = 0,
    config: E.Config | None = None,
    num_envs: int = 256,
    threads: int = 4,
    alloc: str = "equal",
    log: Callable[[str], None] | None = None,
) -> tuple[list[dict], dict]:
    config = config or E.Config()
    rng = np.random.default_rng(seed)
    num_envs = max(1, min(num_envs, games))
    env = E.VecEnv(num_envs, seed=seed, threads=threads, config=config, obs_version=evaluator.obs_version)
    obs, mask, player = env.reset()
    res = Reservoirs(STRATA, n_positions, rng)
    game_id = np.arange(num_envs)
    active = np.ones(num_envs, bool)
    started, finished, steps = num_envs, 0, 0
    t0 = time.perf_counter()

    def item(i: int, ctx: str) -> dict:
        st = env.get_state(i)
        return {"state": E.encode_state(st), "game": int(game_id[i]), "seat": int(st["decision"]),
                "turn": int(st["turn"]), "context": ctx}

    while finished < games:
        idx = np.flatnonzero(active)
        m = mask[idx]
        logits, _ = net_forward(evaluator, obs[idx])
        lg = np.where(m.astype(bool), logits, -np.inf)
        acts = np.argmax(lg + rng.gumbel(size=lg.shape), 1).astype(np.int32)
        phases = phases_from_masks(m)
        for j in np.flatnonzero(phases < 0):
            phases[j] = env.get_state(int(idx[j]))["phase"]
        ctx = decision_contexts(m, phases)
        nlegal = m.sum(1)
        for j, i in enumerate(idx.tolist()):
            if nlegal[j] >= 2:
                key = STRATA[ctx[j]]
                res.offer(key, lambda i=i, key=key: item(i, key))
        actions = mask.argmax(1).astype(np.int32)
        actions[idx] = acts
        obs, mask, player, done, _ = env.step(actions)
        steps += 1
        for i in np.flatnonzero(done):
            if not active[i]:
                continue
            finished += 1
            if started < games:
                game_id[i] = started
                started += 1
            else:
                active[i] = False
        if log and steps % 200 == 0:
            log(f"  self-play: {finished}/{games} games, {sum(res.seen.values())} decisions "
                f"[{time.perf_counter() - t0:.0f}s]")
    env.close()

    population = {k: int(res.seen[k]) for k in STRATA}
    available = {k: len(res.items[k]) for k in STRATA}
    weights = None
    if alloc == "sqrt":
        weights = {k: math.sqrt(population[k]) for k in STRATA}
    elif alloc == "prop":
        weights = {k: float(population[k]) for k in STRATA}
    elif alloc != "equal":
        raise ValueError(f"unknown allocation {alloc!r}")
    quota = allocate(available, n_positions, weights)
    positions = []
    for k in STRATA:
        if not quota[k]:
            continue
        w = population[k] / quota[k]
        for j in sorted(rng.choice(available[k], size=quota[k], replace=False).tolist()):
            positions.append({**res.items[k][j], "weight": w})
    info = {
        "games": games,
        "decisions": sum(population.values()),
        "num_envs": num_envs,
        "seed": seed,
        "alloc": alloc,
        "wall_s": round(time.perf_counter() - t0, 1),
        "strata": {
            k: {"population": population[k], "per_game": population[k] / games, "selected": quota[k],
                "weight": population[k] / quota[k] if quota[k] else None}
            for k in STRATA
        },
    }
    return positions, info


def game_from_state(state, config: E.Config | None = None) -> E.Game:
    g = E.Game(seed=0, config=config)
    d = state if isinstance(state, dict) else E.decode_state(np.asarray(state, np.int32))
    g.set_state(d)
    return g


def _restrict_roots(pool, evaluator, allowed: Sequence[Sequence[int]]):
    n = pool.collect()
    rows = pool.row_search[:n]
    assert len(set(rows.tolist())) == n, "the first collect after set_root holds one root row per search"
    logits, values = evaluator(pool.obs, pool.mask, n)
    lg = np.full((n, E.NUM_ACTIONS), -np.inf, np.float32)
    for j in range(n):
        keep = np.asarray(allowed[rows[j]], np.int64)
        lg[j, keep] = logits[j, keep]
    pool.apply(lg, np.asarray(values[:n], np.float32))


def run_searches(
    evaluator,
    games: Sequence[E.Game],
    config,
    batch: int = 128,
    restrict: Sequence[Sequence[int]] | None = None,
    log: Callable[[str], None] | None = None,
    label: str = "search",
) -> list[dict]:
    from .search import SearchPool

    out: list[dict] = []
    if not games:
        return out
    pool = SearchPool(min(batch, len(games)), config)
    t0 = time.perf_counter()
    for start in range(0, len(games), pool.n):
        chunk = games[start : start + pool.n]
        for i, g in enumerate(chunk):
            pool.set_root(i, g)
        for i in range(len(chunk), pool.n):
            pool.deactivate(i)
        if restrict is not None:
            _restrict_roots(pool, evaluator, restrict[start : start + len(chunk)])
        pool.run(evaluator)
        for i in range(len(chunk)):
            r = pool.result(i)
            r.update(pool.stats(i))
            out.append(r)
        if log:
            dt = time.perf_counter() - t0
            done = len(out)
            log(f"  {label}: {done}/{len(games)} positions [{dt:.0f}s, eta {dt / done * (len(games) - done):.0f}s]")
    pool.close()
    return out


def _num(x, nd: int = 4):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _top(p: np.ndarray, legal: np.ndarray, k: int) -> list:
    order = legal[np.argsort(-p[legal], kind="stable")][:k]
    return [[E.action_name(int(a)), _num(p[a])] for a in order]


def build_records(
    positions: Sequence[dict],
    games: Sequence[E.Game],
    logits: np.ndarray,
    values: np.ndarray,
    results: Sequence[dict],
    duels: dict[int, dict] | None = None,
    top_k: int = 5,
) -> list[dict]:
    duels = duels or {}
    records = []
    for i, (pos, g, res) in enumerate(zip(positions, games, results)):
        mask = g.legal().astype(bool)
        legal = np.flatnonzero(mask)
        lg = logits[i].astype(np.float64)
        p = masked_softmax(lg, mask)
        a_r = int(legal[np.argmax(lg[legal])])
        a_s = int(res["action"])
        assert mask[a_s], "search returned an illegal action"
        q, pol, vis = res["q"], res["policy"], res["visits"]
        agree = a_r == a_s
        q_r, q_s = _num(q[a_r]), _num(q[a_s])
        gap = 0.0 if agree else (None if q_r is None or q_s is None else _num(q[a_s] - q[a_r]))
        phase = E.PHASES[g.phase]
        rec = {
            "id": i,
            "game": pos["game"],
            "seat": pos["seat"],
            "turn": pos["turn"],
            "phase": phase,
            "context": pos["context"],
            "weight": pos["weight"],
            "n_legal": int(len(legal)),
            "worlds": int(res.get("worlds", 0)),
            "raw_action": a_r,
            "raw_name": E.action_name(a_r),
            "raw_family": action_family(a_r),
            "raw_prob": _num(p[a_r]),
            "search_action": a_s,
            "search_name": E.action_name(a_s),
            "search_family": action_family(a_s),
            "agree": bool(agree),
            "raw_prob_search": _num(p[a_s]),
            "raw_rank_search": 1 + int((p[legal] > p[a_s]).sum()),
            "q_raw": q_r,
            "q_search": q_s,
            "gap": gap,
            "visits_raw": int(vis[a_r]),
            "visits_search": int(vis[a_s]),
            "pi_raw": _num(pol[a_r]),
            "pi_search": _num(pol[a_s]),
            "raw_value": _num(values[i]),
            "search_value": _num(res.get("root_search_value", float("nan"))),
            "vgap": 0.0 if agree else None,
            "verify": None,
            "raw_top": _top(p, legal, top_k),
            "improved_top": _top(pol, legal, top_k),
            "legal": legal.tolist(),
            "logits": [_num(x, 3) for x in lg[legal]],
            "improved": [_num(x) for x in pol[legal]],
            "visits": vis[legal].tolist(),
            "q": [_num(x) for x in q[legal]],
            "state": np.asarray(pos["state"]).tolist(),
        }
        d = duels.get(i)
        if d is not None and not agree:
            dq_r, dq_s = _num(d["q"][a_r]), _num(d["q"][a_s])
            vgap = None if dq_r is None or dq_s is None else _num(d["q"][a_s] - d["q"][a_r])
            rec["verify"] = {"q_raw": dq_r, "q_search": dq_s, "gap": vgap,
                             "visits": [int(d["visits"][a_r]), int(d["visits"][a_s])]}
            rec["vgap"] = vgap
        records.append(rec)
    return records


KEYS: dict[str, Callable[[dict], str]] = {
    "phase": lambda r: r["phase"],
    "context": lambda r: r["context"],
    "raw_type": lambda r: decision_type(r["phase"], r["raw_family"]),
    "search_type": lambda r: decision_type(r["phase"], r["search_family"]),
}


def _arr(records: Sequence[dict], key: str) -> np.ndarray:
    return np.array([np.nan if r.get(key) is None else float(r[key]) for r in records], np.float64)


def _wmean(x: np.ndarray, w: np.ndarray) -> float | None:
    ok = np.isfinite(x)
    if not ok.any() or w[ok].sum() <= 0:
        return None
    return float((x[ok] * w[ok]).sum() / w[ok].sum())


def _wse(x: np.ndarray, w: np.ndarray) -> float | None:
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    if len(x) < 2 or w.sum() <= 0:
        return None
    mu = (x * w).sum() / w.sum()
    return float(np.sqrt((w**2 * (x - mu) ** 2).sum() * len(x) / (len(x) - 1)) / w.sum())


def _order(key: str) -> Callable[[str], tuple]:
    phases = {p: i for i, p in enumerate(E.PHASES)}
    if key == "context":
        return lambda k: (STRATA.index(k) if k in STRATA else len(STRATA), k)
    return lambda k: (phases.get(k.split(":")[0], len(phases)), k)


def summarize(records: Sequence[dict], by: str | Callable[[dict], str], n_games: int) -> list[dict]:
    key_fn = KEYS[by] if isinstance(by, str) else by
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[key_fn(r)].append(r)

    def vloss_of(w, vgap, dm) -> float | None:
        return float(np.nansum(w * vgap)) if not dm.any() or np.isfinite(vgap[dm]).any() else None

    w_all = _arr(records, "weight")
    gap_all, vgap_all = _arr(records, "gap"), _arr(records, "vgap")
    loss_total = float(np.nansum(w_all * gap_all))
    vloss_total = vloss_of(w_all, vgap_all, np.array([not r["agree"] for r in records], bool))
    w_total = float(w_all.sum())
    rows = []
    for k, rs in groups.items():
        w = _arr(rs, "weight")
        dis = np.array([not r["agree"] for r in rs], np.float64)
        gap, vgap = _arr(rs, "gap"), _arr(rs, "vgap")
        dm = dis > 0
        verified_dis = dm & np.isfinite(vgap)
        loss = float(np.nansum(w * gap))
        vloss = vloss_of(w, vgap, dm)
        rows.append({
            "key": k,
            "n": len(rs),
            "per_game": float(w.sum()) / n_games if n_games else None,
            "pop_share": float(w.sum()) / w_total if w_total else None,
            "disagree": _wmean(dis, w),
            "disagree_se": _wse(dis, w),
            "n_disagree": int(dm.sum()),
            "gap": _wmean(gap, w),
            "gap_se": _wse(gap, w),
            "gap_dis": _wmean(gap[dm], w[dm]) if dm.any() else None,
            "gap_dis_se": _wse(gap[dm], w[dm]) if dm.any() else None,
            "vgap": _wmean(vgap, w),
            "vgap_se": _wse(vgap, w),
            "vgap_dis": _wmean(vgap[dm], w[dm]) if dm.any() else None,
            "vgap_dis_se": _wse(vgap[dm], w[dm]) if dm.any() else None,
            "confirm": _wmean((vgap[verified_dis] > 0).astype(np.float64), w[verified_dis]) if verified_dis.any() else None,
            "loss_share": loss / loss_total if loss_total else None,
            "vloss_share": vloss / vloss_total if vloss is not None and vloss_total else None,
            "loss_per_game": loss / n_games if n_games else None,
            "vloss_per_game": vloss / n_games if vloss is not None and n_games else None,
            "raw_prob": _wmean(_arr(rs, "raw_prob"), w),
            "pi_raw": _wmean(_arr(rs, "pi_raw"), w),
        })
    order = _order(by) if isinstance(by, str) else (lambda k: (k,))
    rows.sort(key=lambda r: order(r["key"]))
    return rows


def overall(records: Sequence[dict], n_games: int) -> dict:
    row = summarize(records, lambda r: "all", n_games)[0]
    row["loss_per_seat_game"] = row["loss_per_game"] / 2 if row["loss_per_game"] is not None else None
    row["vloss_per_seat_game"] = row["vloss_per_game"] / 2 if row["vloss_per_game"] is not None else None
    return row


def confusion(records: Sequence[dict], n_games: int, top: int = 15) -> list[dict]:
    dis = [r for r in records if not r["agree"]]
    if not dis:
        return []
    rows = summarize(dis, lambda r: f"{r['phase']}: {r['raw_family']} -> {r['search_family']}", n_games)
    for row in rows:
        row["per_game_disagree"] = row.pop("per_game")
        for k in ("disagree", "disagree_se", "n_disagree", "gap", "gap_se", "vgap", "vgap_se", "pop_share"):
            row.pop(k, None)
    rows.sort(key=lambda r: (-r["n"], r["key"]))
    return rows[:top]


def _family_mass(rec: dict, probs_key: str) -> np.ndarray:
    legal = np.asarray(rec["legal"])
    if probs_key == "logits":
        x = np.asarray(rec["logits"], np.float64)
        p = np.exp(x - x.max())
        p /= p.sum()
    else:
        p = np.asarray([0.0 if v is None else v for v in rec[probs_key]], np.float64)
        p = p / p.sum() if p.sum() > 0 else p
    return np.bincount(FAMILY_OF[legal], weights=p, minlength=len(FAMILIES))


def family_rates(records: Sequence[dict], phase: str) -> list[dict]:
    rs = [r for r in records if r["phase"] == phase and r.get("legal")]
    if not rs:
        return []
    w = _arr(rs, "weight")
    legal_f = np.zeros((len(rs), len(FAMILIES)), bool)
    raw_m = np.zeros((len(rs), len(FAMILIES)))
    imp_m = np.zeros((len(rs), len(FAMILIES)))
    for j, r in enumerate(rs):
        legal_f[j, np.unique(FAMILY_OF[np.asarray(r["legal"])])] = True
        raw_m[j] = _family_mass(r, "logits")
        imp_m[j] = _family_mass(r, "improved")
    raw_f = np.array([FAMILIES.index(r["raw_family"]) for r in rs])
    s_f = np.array([FAMILIES.index(r["search_family"]) for r in rs])
    rows = []
    for f, name in enumerate(FAMILIES):
        sel = legal_f[:, f]
        if not sel.any():
            continue
        ws = w[sel]
        rows.append({
            "family": name,
            "n": int(sel.sum()),
            "legal_share": float(ws.sum() / w.sum()),
            "raw_pick": float((ws * (raw_f[sel] == f)).sum() / ws.sum()),
            "search_pick": float((ws * (s_f[sel] == f)).sum() / ws.sum()),
            "raw_mass": float((ws * raw_m[sel, f]).sum() / ws.sum()),
            "improved_mass": float((ws * imp_m[sel, f]).sum() / ws.sum()),
        })
    return rows


def fit_family_bias(records: Sequence[dict], phase: str, reference: str | None = None, l2: float = 0.01,
                    iters: int = 50, grid: Sequence[float] = tuple(np.arange(-3.0, 3.01, 0.25))) -> dict | None:
    rs = [r for r in records if r["phase"] == phase and r.get("legal")]
    if len(rs) < 10:
        return None
    reference = reference or {"main": "end_turn", "pre_roll": "roll"}.get(phase)
    fams = sorted({int(FAMILY_OF[a]) for r in rs for a in r["legal"]})
    ref = FAMILIES.index(reference) if reference in FAMILIES else -1
    fams = [f for f in fams if f != ref] + ([ref] if ref in fams else [])
    col = {f: k for k, f in enumerate(fams)}
    F = len(fams)
    free = F - 1 if ref in col else F
    N, L = len(rs), max(len(r["legal"]) for r in rs)
    LG = np.full((N, L), -np.inf)
    FA = np.zeros((N, L), np.int64)
    Q = np.full((N, L), np.nan)
    Y = np.zeros(N, np.int64)
    for j, r in enumerate(rs):
        k = len(r["legal"])
        LG[j, :k] = r["logits"]
        FA[j, :k] = [col[int(FAMILY_OF[a])] for a in r["legal"]]
        Y[j] = list(r["legal"]).index(r["search_action"])
        if r.get("q") is not None:
            Q[j, :k] = [np.nan if v is None else v for v in r["q"]]
    W = _arr(rs, "weight")
    W = W / W.mean()
    game = np.array([int(r["game"]) for r in rs])
    valid = np.isfinite(LG)
    OH = (FA[..., None] == np.arange(F)) & valid[..., None]
    YF = OH[np.arange(N), Y].astype(np.float64)
    has_q = np.isfinite(Q[np.arange(N), Y]).all() and np.isfinite(Q).any(1).all()
    q_floor = np.nanmin(np.where(np.isfinite(Q), Q, np.inf), 1) if has_q else None
    rows = np.arange(N)

    def choose(b, sel):
        return np.argmax(LG[sel] + b[FA[sel]], 1)

    def agreement(b, sel) -> float:
        return float((W[sel] * (choose(b, sel) == Y[sel])).sum() / W[sel].sum())

    def qloss(b, sel) -> float:
        c = choose(b, sel)
        qc = Q[rows[sel], c]
        qc = np.where(np.isfinite(qc), qc, q_floor[sel])
        loss = np.where(c == Y[sel], 0.0, Q[rows[sel], Y[sel]] - qc)
        return float((W[sel] * loss).sum() / W[sel].sum())

    def fit_ml(sel) -> np.ndarray:
        b = np.zeros(F)
        wsum = W[sel].sum()
        for _ in range(iters):
            z = LG[sel] + b[FA[sel]]
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            PF = np.einsum("nl,nlf->nf", p, OH[sel])
            w = W[sel]
            grad = (w[:, None] * (YF[sel] - PF)).sum(0) - l2 * wsum * b
            hess = -(np.diag((w[:, None] * PF).sum(0)) - np.einsum("n,nf,ng->fg", w, PF, PF)) - l2 * wsum * np.eye(F)
            step = np.linalg.solve(hess[:free, :free], -grad[:free])
            b[:free] += step
            if np.abs(step).max() < 1e-7:
                break
        return b

    def fit_q(sel) -> np.ndarray:
        b = np.zeros(F)
        best = qloss(b, sel)
        for _ in range(3):
            moved = False
            for f in range(free):
                for v in sorted(grid, key=abs):
                    trial = b.copy()
                    trial[f] = v
                    loss = qloss(trial, sel)
                    if loss < best - 1e-12:
                        best, b, moved = loss, trial, True
            if not moved:
                break
        return b

    def cv(fit, metric) -> float | None:
        folds = [game % 2 == k for k in (0, 1)]
        if any(f.sum() < 5 for f in folds):
            return None
        return sum(metric(fit(folds[1 - k]), folds[k]) * W[folds[k]].sum() for k in (0, 1)) / W.sum()

    everything = np.ones(N, bool)
    zero = np.zeros(F)
    b = fit_ml(everything)
    dis = [r for r in rs if not r["agree"]]
    same = sum(r["weight"] for r in dis if r["raw_family"] == r["search_family"])
    out = {
        "phase": phase,
        "n": N,
        "reference": reference if ref in col else None,
        "bias": {FAMILIES[f]: round(float(b[col[f]]), 3) for f in sorted(fams)},
        "agree_before": agreement(zero, everything),
        "agree_after": agreement(b, everything),
        "agree_after_cv": cv(fit_ml, agreement),
        "same_family_disagree": same / sum(r["weight"] for r in dis) if dis else None,
        "l2": l2,
    }
    if has_q:
        bq = fit_q(everything)
        out.update({
            "qloss_before": qloss(zero, everything),
            "qloss_after": qloss(b, everything),
            "qloss_after_cv": cv(fit_ml, qloss),
            "q_bias": {FAMILIES[f]: round(float(bq[col[f]]), 3) for f in sorted(fams)},
            "q_agree_after": agreement(bq, everything),
            "q_qloss_after": qloss(bq, everything),
            "q_qloss_after_cv": cv(fit_q, qloss),
        })
    return out


def top_categories(rows: Sequence[dict], k: int) -> list[str]:
    def loss(r):
        v = r.get("vloss_per_game")
        return v if v is not None else (r.get("loss_per_game") or 0.0)

    ranked = sorted((r for r in rows if r.get("n_disagree")), key=lambda r: -loss(r))
    return [r["key"] for r in ranked[:k]]


def pick_examples(records: Sequence[dict], by: str, categories: Sequence[str], k: int = 10) -> dict[str, list[int]]:
    key_fn = KEYS[by]

    def score(r):
        g = r["vgap"] if r.get("vgap") is not None else r.get("gap")
        return -math.inf if g is None else g

    out = {}
    for cat in categories:
        rs = [r for r in records if not r["agree"] and key_fn(r) == cat]
        rs.sort(key=lambda r: (-score(r), r["id"]))
        out[cat] = [r["id"] for r in rs[:k]]
    return out


_TOPO: dict | None = None
_RES_SHORT = ("br", "wo", "sh", "wh", "or")
_DEV_SHORT = ("K", "VP", "RB", "YoP", "Mono")


def _topo() -> dict:
    global _TOPO
    if _TOPO is None:
        t = E.topology()
        node_tiles: list[list[int]] = [[] for _ in range(E.NUM_NODES)]
        for tile, ring in enumerate(t["tile_nodes"]):
            for n in ring:
                node_tiles[int(n)].append(tile)
        _TOPO = {"node_tiles": node_tiles, "edge_nodes": t["edge_nodes"], "tile_nodes": t["tile_nodes"]}
    return _TOPO


def _tile(st: dict, t: int) -> str:
    res = int(st["tile_res"][t])
    return "desert" if res == 5 else f"{_RES_SHORT[res]}{int(st['tile_num'][t])}"


def action_label(st: dict, a: int) -> str:
    name = E.action_name(int(a))
    topo = _topo()
    if a < E.A_ROAD:
        n = int(a) % E.A_CITY
        tiles = " ".join(_tile(st, t) for t in topo["node_tiles"][n])
        port = int(st["node_port"][n])
        port_s = "" if port < 0 else (" 3:1" if port == 5 else f" {_RES_SHORT[port]}2:1")
        return f"{name}[{tiles}{port_s}]"
    if a < E.A_ROBBER:
        x, y = topo["edge_nodes"][int(a) - E.A_ROAD]
        return f"{name}[{int(x)}-{int(y)}]"
    if a < E.A_BUYDEV:
        t = int(a) - E.A_ROBBER
        me = int(st["decision"])
        own = [int(st["node_owner"][n]) for n in topo["tile_nodes"][t]]
        return f"{name}[{_tile(st, t)}; opp {own.count(1 - me)} me {own.count(me)}]"
    return name


def _hand(res) -> str:
    return " ".join(f"{s}{int(v)}" for s, v in zip(_RES_SHORT, res))


def _devs(cards) -> str:
    return " ".join(f"{s}{int(v)}" for s, v in zip(_DEV_SHORT, cards) if v) or "-"


def state_summary(game: E.Game) -> dict:
    st = game.state()
    me = int(st["decision"])
    side = {}
    for name, p in (("me", me), ("opp", 1 - me)):
        side[name] = {
            "seat": p,
            "vp": game.total_vp(p),
            "public_vp": game.public_vp(p),
            "res": st[f"p{p}_res"].tolist(),
            "dev": st[f"p{p}_dev"].tolist(),
            "dev_new": st[f"p{p}_dev_new"].tolist(),
            "played": st[f"p{p}_played"].tolist(),
            "settlements": int(st[f"p{p}_n_settle"]),
            "cities": int(st[f"p{p}_n_city"]),
            "roads": 15 - int(st[f"p{p}_roads_left"]),
            "road_len": int(st[f"p{p}_road_len"]),
        }

    def holder(h):
        return "-" if h < 0 else ("me" if h == me else "opp")

    m, o = side["me"], side["opp"]
    text = (
        f"T{int(st['turn'])} seat {me} {E.PHASES[int(st['phase'])]} | VP {m['vp']} (pub {m['public_vp']}) vs "
        f"{o['vp']} (pub {o['public_vp']}) | hand {_hand(m['res'])} vs {sum(o['res'])} cards | "
        f"dev {_devs(m['dev'])}{' new ' + _devs(m['dev_new']) if sum(m['dev_new']) else ''}, "
        f"opp hidden {sum(o['dev']) + sum(o['dev_new'])}, knights {m['played'][0]}-{o['played'][0]} | "
        f"S{m['settlements']} C{m['cities']} R{m['roads']} vs S{o['settlements']} C{o['cities']} R{o['roads']} | "
        f"LR {holder(int(st['lr_holder']))} ({m['road_len']}-{o['road_len']}) LA {holder(int(st['la_holder']))} | "
        f"robber {_tile(st, int(st['robber']))} | deck {int(st['deck_n'])}"
    )
    return {"text": text, "turn": int(st["turn"]), "phase": E.PHASES[int(st["phase"])], "me": m, "opp": o,
            "lr_holder": holder(int(st["lr_holder"])), "la_holder": holder(int(st["la_holder"])),
            "robber": _tile(st, int(st["robber"])), "bank": st["bank"].tolist(), "deck_n": int(st["deck_n"])}


def example(rec: dict, game: E.Game, category: str) -> dict:
    st = game.state()
    return {
        "id": rec["id"],
        "category": category,
        "summary": state_summary(game)["text"],
        "raw": {"action": rec["raw_action"], "label": action_label(st, rec["raw_action"]), "prob": rec["raw_prob"],
                "q": rec["q_raw"], "visits": rec["visits_raw"], "improved": rec["pi_raw"]},
        "search": {"action": rec["search_action"], "label": action_label(st, rec["search_action"]),
                   "raw_prob": rec["raw_prob_search"], "raw_rank": rec["raw_rank_search"], "q": rec["q_search"],
                   "visits": rec["visits_search"], "improved": rec["pi_search"]},
        "gap": rec["gap"],
        "verify": rec["verify"],
        "raw_value": rec["raw_value"],
        "search_value": rec["search_value"],
        "raw_top": rec["raw_top"],
        "improved_top": rec["improved_top"],
        "state": {k: (v.tolist() if hasattr(v, "tolist") else int(v)) for k, v in st.items()},
    }


def _pct(x, nd: int = 0) -> str:
    return "-" if x is None else f"{100 * x:.{nd}f}%"


def _f(x, nd: int = 3, signed: bool = True) -> str:
    return "-" if x is None else (f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}")


def _pm(x, se, nd: int = 3) -> str:
    return _f(x, nd) if se is None or x is None else f"{x:+.{nd}f} ±{se:.{nd}f}"


def table_markdown(rows: Sequence[dict], title: str) -> str:
    head = (f"| {title} | n | /game | disagree | gap | gap if disagree | verified if disagree | confirmed | "
            "Q loss share | verified share |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    body = "".join(
        f"| {r['key']} | {r['n']} | {_f(r['per_game'], 1, False)} | {_pct(r['disagree'])} | {_f(r['gap'])} | "
        f"{_f(r['gap_dis'])} | {_pm(r['vgap_dis'], r.get('vgap_dis_se'))} | {_pct(r['confirm'])} | "
        f"{_pct(r['loss_share'])} | {_pct(r['vloss_share'])} |\n"
        for r in rows
    )
    return head + body


def to_markdown(report: dict) -> str:
    h, o, s = report["header"], report["overall"], report["sampling"]
    lines = [
        f"# Policy audit: {h['ckpt_name']} ({h['sims']} sims)",
        "",
        f"Checkpoint `{h['ckpt']}` (iter {h.get('iter')}, obs v{h['obs_version']}). {o['n']} positions from "
        f"{s['games']} raw-policy self-play games ({s['decisions']} decisions, {s['decisions'] / s['games']:.0f} "
        f"per game), stratified ({s['alloc']}); search {h['search_desc']}; duels {h['verify_desc']}. "
        f"Wall time {h['wall_s'] / 60:.1f} min.",
        "",
        "Q is the search's value for the deciding player in [-1, 1] (gap 0.10 = 5 points of win probability). "
        "'gap' averages over all decisions of the type (agreements count 0); 'verified' is the gap from an "
        "equal-visit duel between the two actions (± one standard error); 'confirmed' is the share of duels "
        "the search's choice wins; shares are of the total population-weighted Q loss; '/game' counts "
        "decisions per game, both seats.",
        "",
        f"**Overall:** disagreement {_pct(o['disagree'], 1)}, mean gap {_f(o['gap'])} per decision, "
        f"Q loss per seat per game {_f(o['loss_per_seat_game'], 2)} (verified {_f(o['vloss_per_seat_game'], 2)}). "
        "These are the search's own value estimates: summed over a game they can overstate the real win-rate "
        "edge, so read the shares as a ranking and check a category's size with a match (raw policy plus "
        "search on that category only, against the raw policy) before acting on it.",
        "",
        "## By phase",
        "",
        table_markdown(report["tables"]["phase"], "phase"),
        "## By decision type (raw choice's family in pre_roll / main)",
        "",
        table_markdown(report["tables"]["raw_type"], "type (raw)"),
        "## By decision type (search choice's family in pre_roll / main)",
        "",
        table_markdown(report["tables"]["search_type"], "type (search)"),
        "## By sampling context (options on offer)",
        "",
        table_markdown(report["tables"]["context"], "context"),
        "## Top confusion pairs (raw -> search)",
        "",
        "| pair | n | /game | mean gap | verified | confirmed | Q loss share | verified share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["confusion"]:
        lines.append(
            f"| {r['key']} | {r['n']} | {_f(r['per_game_disagree'], 2, False)} | {_f(r['gap_dis'])} | "
            f"{_pm(r['vgap_dis'], r.get('vgap_dis_se'))} | {_pct(r['confirm'])} | {_pct(r['loss_share'])} | "
            f"{_pct(r['vloss_share'])} |"
        )
    for phase, fam in report["families"].items():
        fit = report["bias_fit"].get(phase)
        lines += ["", f"## Action families in {phase} (where legal)", ""]
        if fit:
            text = (
                f"Offsets relative to {fit['reference']}. Likelihood fit (ML): agreement with search "
                f"{_pct(fit['agree_before'], 1)} -> {_pct(fit['agree_after'], 1)} in sample, "
                f"{_pct(fit['agree_after_cv'], 1)} cross-validated"
            )
            if fit.get("qloss_before") is not None:
                text += (
                    f"; root-Q loss per decision {_f(fit['qloss_before'], 4)} -> {_f(fit['qloss_after'], 4)} "
                    f"({_f(fit['qloss_after_cv'], 4)} cross-validated). Tuned on Q loss (Q): "
                    f"{_f(fit['q_qloss_after'], 4)} in sample, {_f(fit['q_qloss_after_cv'], 4)} cross-validated, "
                    f"agreement {_pct(fit['q_agree_after'], 1)}"
                )
            text += (f". {_pct(fit['same_family_disagree'])} of {phase} disagreements are within one family "
                     "(no offset fixes those).")
            lines += [text, ""]
        q_col = bool(fit and fit.get("q_bias"))
        lines += ["| family | n | legal in | raw picks | search picks | raw mass | improved mass | ML offset |"
                  + (" Q offset |" if q_col else ""),
                  "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if q_col else "")]
        for r in fam:
            b = fit["bias"].get(r["family"]) if fit else None
            line = (f"| {r['family']} | {r['n']} | {_pct(r['legal_share'])} | {_pct(r['raw_pick'], 1)} | "
                    f"{_pct(r['search_pick'], 1)} | {_pct(r['raw_mass'], 1)} | {_pct(r['improved_mass'], 1)} | "
                    f"{_f(b, 2)} |")
            if q_col:
                line += f" {_f(fit['q_bias'].get(r['family']), 2)} |"
            lines.append(line)
    lines += ["", "## Examples (largest verified gaps per top category)", ""]
    for cat, exs in report["examples"].items():
        lines.append(f"### {cat}")
        lines.append("")
        for ex in exs:
            v = ex["verify"] or {}
            lines.append(
                f"- #{ex['id']} {ex['summary']}  \n  raw {ex['raw']['label']} (p {_f(ex['raw']['prob'], 2, False)}, "
                f"Q {_f(ex['raw']['q'])}) vs search {ex['search']['label']} (raw p {_f(ex['search']['raw_prob'], 2, False)}, "
                f"Q {_f(ex['search']['q'])}); gap {_f(ex['gap'])}, verified {_f(v.get('gap'))}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if hasattr(x, "tolist"):
        return jsonable(x.tolist())
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x
