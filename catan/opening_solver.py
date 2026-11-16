from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
from typing import Callable

import numpy as np

from . import audit as A
from . import engine as E
from .rollout import _rollouts, deciders
from .setup_rollout import search_candidates

KINDS = ("first1", "first2", "pair")
FIRST1_MODES = ("rollout", "minimax", "expected")

_W: dict = {}


def _init(ckpt: str, worlds: int):
    from .tournament import evaluator

    _W["ev"] = evaluator(Path(ckpt))


def _task(states, observers, streams, rollouts, seed, horizon, threads, opp_seed):
    return _rollouts(_W["ev"], states, rollouts, num_envs=min(2048, len(states) * rollouts), seed=seed,
                     threads=threads, observers=observers, horizon=horizon, streams=streams)


class RolloutPool:

    def __init__(self, ckpt: str, workers: int = 6, worlds: int = 4, threads: int = 2, horizon: int = 20,
                 seed: int = 7, log: Callable[[str], None] | None = None, timeout: float = 1800.0,
                 max_restarts: int = 3, task: Callable = None, init: Callable = None):
        self.ckpt, self.worlds = str(ckpt), worlds
        self.task, self.init = task or _task, init or _init
        self.workers, self.threads, self.horizon, self.seed, self.log = workers, threads, horizon, seed, log
        self.timeout, self.max_restarts = timeout, max_restarts
        self.ex = self._executor()
        self.tasks = 0
        self.rollouts = 0
        self.wall = 0.0
        self.restarts = 0

    def _executor(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"), initializer=self.init,
                                   initargs=(self.ckpt, self.worlds))

    def _restart(self, why: str):
        if self.log:
            self.log(f"  rollout pool: {why}; restarting {self.workers} workers")
        procs = list((getattr(self.ex, "_processes", None) or {}).values())
        self.ex.shutdown(wait=False, cancel_futures=True)
        for pr in procs:
            if pr.is_alive():
                pr.kill()
        for pr in procs:
            pr.join(30)
        self.ex = self._executor()
        self.restarts += 1

    def values(self, states: np.ndarray, observers: np.ndarray, streams: np.ndarray, rollouts: int,
               chunk: int = 16384, horizon: int | None | str = "default") -> tuple[np.ndarray, np.ndarray]:
        horizon = self.horizon if horizon == "default" else horizon
        states = np.ascontiguousarray(states, np.int32)
        observers = np.asarray(observers, np.int32)
        streams = np.asarray(streams, np.int64)
        t0 = time.time()
        per = max(1, min(chunk // rollouts, -(-len(states) // (2 * self.workers))))
        jobs = []
        for s in range(0, len(states), per):
            sl = slice(s, s + per)
            self.tasks += 1
            jobs.append((states[sl], observers[sl], streams[sl], rollouts, self.seed, horizon, self.threads,
                         self.seed * 1_000_003 + self.tasks))
        futs = {i: self.ex.submit(self.task, *a) for i, a in enumerate(jobs)}
        win = np.zeros(len(states))
        sq = np.zeros(len(states))
        restarts, finished = 0, 0
        while futs:
            done, _ = wait(list(futs.values()), timeout=self.timeout, return_when=FIRST_COMPLETED)
            why = None if done else f"no task finished in {self.timeout:.0f}s"
            for i in [i for i, f in futs.items() if f in done]:
                try:
                    w, q = futs[i].result()
                except BrokenProcessPool as e:
                    why = f"worker died ({e})"
                    break
                win[i * per: i * per + len(w)], sq[i * per: i * per + len(q)] = w, q
                del futs[i]
                finished += 1
                if self.log and len(jobs) >= 20 and finished % (len(jobs) // 10) == 0:
                    self.log(f"  rollouts: {finished}/{len(jobs)} tasks [{time.time() - t0:.0f}s]")
            if why is not None:
                restarts += 1
                if restarts > self.max_restarts:
                    raise RuntimeError(f"rollout pool: {why}, after {self.max_restarts} restarts")
                self._restart(why)
                futs = {i: self.ex.submit(self.task, *jobs[i]) for i in futs}
        v = 2 * win / rollouts - 1
        v = np.where(deciders(states) == observers, v, -v)
        self.rollouts += len(states) * rollouts
        self.wall += time.time() - t0
        return v, np.maximum(0.0, sq / rollouts - v ** 2)

    def close(self):
        self.ex.shutdown()


def after(state_or_game, action: int) -> E.Game:
    g = state_or_game.clone() if isinstance(state_or_game, E.Game) else A.game_from_state(state_or_game)
    g.apply(int(action))
    g.auto_forced()
    return g


def flat(g: E.Game) -> np.ndarray:
    return E.encode_state(g.state())


def _road_between(g: E.Game, target: np.ndarray) -> int:
    if (flat(g) == target).all():
        return -1
    for r in np.flatnonzero(g.legal()):
        if (flat(after(g, int(r))) == target).all():
            return int(r)
    raise ValueError("no road leads to the given position")


def kind_of(state: np.ndarray) -> str | None:
    d = E.decode_state(np.asarray(state, np.int32))
    if E.PHASES[d["phase"]] != "setup_settle":
        return None
    p = int(d["decision"])
    n = int(d[f"p{p}_n_settle"])
    if p == 0:
        return "first1" if n == 0 else "first2"
    return "pair" if n == 0 else "second2"


class OpeningSolver:

    def __init__(self, evaluator, main, pool: RolloutPool, search_cfg, *, k: int = 8, k2: int = 4,
                 rollouts: int = 1024, halving: tuple[int, ...] = (128, 512), kinds=KINDS, search_batch: int = 256,
                 stream_seed: int = 0, first1: str = "rollout", opponent=None, replies: int = 8,
                 tree_levels: tuple[int, ...] = (64, 256, 512), tree_keep: tuple[int, ...] = (3, 2),
                 log: Callable[[str], None] | None = None):
        if first1 not in FIRST1_MODES:
            raise ValueError(f"first1 must be one of {FIRST1_MODES}, not {first1!r}")
        if first1 != "rollout" and opponent is None:
            raise ValueError("the reply tree needs an opponent model")
        self.first1, self.opponent, self.replies = first1, opponent, replies
        self.tree_levels, self.tree_keep = tuple(tree_levels), tuple(tree_keep)
        self.evaluator, self.main, self.pool, self.search_cfg = evaluator, main, pool, search_cfg
        self.k, self.k2, self.rollouts, self.halving, self.kinds = k, k2, rollouts, tuple(halving), tuple(kinds)
        self.search_batch, self.log = search_batch, log
        self.streams = stream_seed << 40
        self.plans: dict[bytes, int] = {}
        self.records: list[dict] = []
        self.decisions = {k: 0 for k in KINDS}
        self.changed = {k: 0 for k in KINDS}
        self.wall = 0.0


    def _search(self, games: list[E.Game]) -> list[dict]:
        return A.run_searches(self.evaluator, games, self.search_cfg, batch=self.search_batch)

    def _ranked(self, games: list[E.Game], res: list[dict], k: int) -> list[list[int]]:
        masks = np.stack([g.legal() for g in games]).astype(bool)
        logits, _ = A.net_forward(self.evaluator, np.stack([g.obs(version=self.evaluator.obs_version) for g in games]))
        return [search_candidates(r["action"], r["q"], r["visits"], lg, m, k + 1)[: k + 1]
                for r, lg, m in zip(res, logits, masks)]

    def candidates(self, states: np.ndarray, results: list[dict], tails: list | None = None
                   ) -> list[list[tuple[np.ndarray, list[int]]]]:
        games = [A.game_from_state(s) for s in states]
        firsts = self._ranked(games, results, self.k)
        out: list[list] = [[] for _ in states]
        pair_ref, pair_games, r1 = [], [], []
        known = []
        for j, (s, cs) in enumerate(zip(states, firsts)):
            if kind_of(s) != "pair":
                out[j] = [(flat(after(games[j], a)), [a]) for a in cs]
                continue
            tail = tails[j] if tails is not None else None
            for a1 in cs:
                g = after(games[j], a1)
                if tail is not None and a1 == int(results[j]["action"]):
                    g2 = A.game_from_state(tail["state"])
                    known.append((j, a1, _road_between(g, flat(g2)), g2, tail["result"]))
                    continue
                pair_ref.append((j, a1))
                pair_games.append(g)
        roads = [g for g in pair_games if g.phase == 1]
        road_act = iter([r["action"] for r in self._search(roads)] if roads else [])
        for i, g in enumerate(pair_games):
            if g.phase == 1:
                r1.append(int(next(road_act)))
                pair_games[i] = after(g, r1[-1])
            else:
                r1.append(-1)
        for g in pair_games:
            assert g.phase == 0 and kind_of(flat(g)) == "second2", "expected our second settlement"
        res2 = self._search(pair_games) if pair_games else []
        seconds = self._ranked(pair_games, res2, self.k2) if pair_games else []
        rows = list(zip(pair_ref, r1, pair_games, seconds))
        if known:
            ks = self._ranked([x[3] for x in known], [x[4] for x in known], self.k2)
            rows = [((j, a1), road, g2, cs) for (j, a1, road, g2, _), cs in zip(known, ks)] + rows
        first_s1 = {j: int(results[j]["action"]) for j in range(len(states))}
        for (j, a1), road, g, cs in sorted(rows, key=lambda x: (x[0][0], x[0][1] != first_s1[x[0][0]],
                                                                firsts[x[0][0]].index(x[0][1]))):
            out[j].extend((flat(after(g, a2)), [a1, road, a2]) for a2 in cs)
        return out


    def _ours(self, games: list[E.Game], seat: list[int]) -> list[int]:
        idx = [i for i, g in enumerate(games) if g.phase <= 1 and g.decision == seat[i]]
        moves = [-1] * len(games)
        for i, r in zip(idx, self._search([games[i] for i in idx]) if idx else []):
            moves[i] = int(r["action"])
            games[i] = after(games[i], moves[i])
        return moves

    def _opp_probs(self, games: list[E.Game]) -> np.ndarray:
        _, p, _, failed = self.opponent.decide([g.state() for g in games], np.stack([g.legal() for g in games]).astype(bool))
        assert not failed.any(), "the opponent model could not read a setup position"
        return p

    def _opp_argmax(self, games: list[E.Game], seat: list[int]) -> list[int]:
        idx = [i for i, g in enumerate(games) if g.phase == 1 and g.decision != seat[i]]
        moves = [-1] * len(games)
        if idx:
            p = self._opp_probs([games[i] for i in idx])
            for i, pi in zip(idx, p):
                moves[i] = int(np.argmax(pi))
                games[i] = after(games[i], moves[i])
        return moves

    def reply_tree(self, states: np.ndarray, results: list[dict]) -> list[dict]:
        games = [A.game_from_state(s) for s in states]
        firsts = self._ranked(games, results, self.k)
        seat_of = [int(g.decision) for g in games]
        ref = [(j, c) for j, cs in enumerate(firsts) for c in cs]
        g1 = [after(games[j], c) for j, c in ref]
        seat = [seat_of[j] for j, _ in ref]
        r1 = self._ours(g1, seat)
        for g, sv in zip(g1, seat):
            assert g.phase == 0 and g.decision != sv, "expected the opponent's first settlement"
        p1 = self._opp_probs(g1)
        k1 = self.replies
        ref2, g2 = [], []
        for i, (g, p) in enumerate(zip(g1, p1)):
            legal = np.flatnonzero(g.legal())
            for a in legal[np.argsort(-p[legal], kind="stable")[:k1]]:
                ref2.append((i, int(a), float(p[a])))
                g2.append(after(g, int(a)))
        seat2 = [seat[i] for i, _, _ in ref2]
        o_r1 = self._opp_argmax(g2, seat2)
        p2 = self._opp_probs(g2)
        pairs: dict[int, list] = {}
        for k, ((i, a1, pa), g, p) in enumerate(zip(ref2, g2, p2)):
            legal = np.flatnonzero(g.legal())
            for a2 in legal[np.argsort(-p[legal], kind="stable")[:self.replies]]:
                pairs.setdefault(i, []).append((pa * float(p[a2]), k, int(a2)))
        sel = []
        for i in range(len(ref)):
            for prob, k, a2 in sorted(pairs[i], key=lambda x: -x[0])[: self.replies]:
                sel.append((i, k, a2, prob))
        g3 = [after(g2[k], a2) for _, k, a2, _ in sel]
        seat3 = [seat[i] for i, _, _, _ in sel]
        o_r2 = self._opp_argmax(g3, seat3)
        for g, sv in zip(g3, seat3):
            assert g.phase == 0 and g.decision == sv, "expected our second settlement"
        res3 = self._search(g3)
        out = [{"moves": [[c] for c in cs], "seat": seat_of[j], "cand": [], "weight": [], "leaf": [], "reply": [],
                "ours": []} for j, cs in enumerate(firsts)]
        for (i, k, a2, prob), g, r, orr in zip(sel, g3, res3, o_r2):
            j, c = ref[i]
            t = out[j]
            t["cand"].append(firsts[j].index(c))
            t["weight"].append(prob)
            t["leaf"].append(flat(after(g, int(r["action"]))))
            t["reply"].append([ref2[k][1], o_r1[k], a2, orr])
            t["ours"].append([r1[i], int(r["action"])])
        for t in out:
            t["cand"] = np.array(t["cand"])
            w = np.array(t["weight"], np.float64)
            for c in np.unique(t["cand"]):
                m = t["cand"] == c
                w[m] = w[m] / max(w[m].sum(), 1e-300)
            t["weight"] = w
            t["leaf"] = np.stack(t["leaf"])
            t["reply"], t["ours"] = np.array(t["reply"]), np.array(t["ours"])
        return out

    @staticmethod
    def tree_values(t: dict, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(t["moves"])
        worst = np.array([mean[t["cand"] == c].min() for c in range(n)])
        expected = np.array([(t["weight"] * mean)[t["cand"] == c].sum() for c in range(n)])
        return worst, expected

    def score_tree(self, trees: list[dict]) -> list[dict]:
        dec = np.concatenate([np.full(len(t["cand"]), j) for j, t in enumerate(trees)])
        cand = np.concatenate([t["cand"] for t in trees])
        leaves = np.concatenate([t["leaf"] for t in trees])
        movers = np.array([t["seat"] for t in trees])[dec]
        base = self.streams + (dec.astype(np.int64) << 20)
        self.streams += len(trees) << 20
        off = np.cumsum([0] + [len(t["moves"]) for t in trees])
        gc = off[dec] + cand
        alive = np.ones(off[-1], bool)
        done = np.zeros(len(dec), np.int64)
        total = np.zeros(len(dec))
        levels = self.tree_levels
        for li, level in enumerate(levels):
            idx = np.flatnonzero(alive[gc])
            n_new = level - int(done[idx[0]])
            v, _ = self.pool.values(leaves[idx], movers[idx], base[idx] + done[idx], n_new)
            total[idx] += v * n_new
            done[idx] = level
            if li == len(levels) - 1:
                break
            mean = total / np.maximum(done, 1)
            keep = self.tree_keep[min(li, len(self.tree_keep) - 1)]
            for j, t in enumerate(trees):
                lj = dec == j
                worst, expected = self.tree_values(t, mean[lj])
                live = np.flatnonzero(alive[off[j]:off[j + 1]])
                stay = set(live[np.argsort(-worst[live], kind="stable")[:keep]]) | \
                    set(live[np.argsort(-expected[live], kind="stable")[:keep]])
                alive[off[j]:off[j + 1]] = np.isin(np.arange(off[j + 1] - off[j]), list(stay))
        mean = total / np.maximum(done, 1)
        out = []
        for j, t in enumerate(trees):
            lj = dec == j
            worst, expected = self.tree_values(t, mean[lj])
            dc = np.array([done[lj][t["cand"] == c].max() for c in range(len(t["moves"]))])
            final = dc == dc.max()
            out.append({"worst": worst, "expected": expected, "done": dc, "mean": mean[lj], "leaf_done": done[lj],
                        "pick_worst": int(np.argmax(np.where(final, worst, -np.inf))),
                        "pick_expected": int(np.argmax(np.where(final, expected, -np.inf)))})
        return out


    def pick(self, states: np.ndarray, results: list[dict], tails: list | None = None
             ) -> tuple[list[list[int]], list[dict]]:
        tree_rows = [j for j, s in enumerate(states) if self.first1 != "rollout" and kind_of(s) == "first1"]
        if tree_rows:
            rest = [j for j in range(len(states)) if j not in tree_rows]
            picks: list = [None] * len(states)
            info: list = [None] * len(states)
            for j, pk, inf in zip(tree_rows, *self._pick_tree(np.asarray(states)[tree_rows],
                                                             [results[j] for j in tree_rows])):
                picks[j], info[j] = pk, inf
            if rest:
                for j, pk, inf in zip(rest, *self.pick(np.asarray(states)[rest], [results[j] for j in rest],
                                                       [tails[j] for j in rest] if tails is not None else None)):
                    picks[j], info[j] = pk, inf
            return picks, info
        t0 = time.time()
        cands = self.candidates(states, results, tails)
        all_states = np.concatenate([np.stack([c[0] for c in cs]) for cs in cands])
        dec = np.concatenate([np.full(len(cs), j) for j, cs in enumerate(cands)])
        movers = deciders(np.asarray(states))[dec]
        base = self.streams + (dec.astype(np.int64) << 20)
        self.streams += len(cands) << 20
        levels = [r for r in self.halving if r < self.rollouts] + [self.rollouts]
        keeps = [lambda c: max(2, -(-c // 4))] * (len(levels) - 2) + [lambda c: 2] if len(levels) > 1 else []
        done = np.zeros(len(dec), np.int64)
        total = np.zeros(len(dec))
        alive = np.array([len(cs) > 1 for cs in cands])[dec]
        for li, level in enumerate(levels):
            idx = np.flatnonzero(alive)
            if not len(idx):
                break
            n_new = level - int(done[idx[0]])
            v, _ = self.pool.values(all_states[idx], movers[idx], base[idx] + done[idx], n_new)
            total[idx] += v * n_new
            done[idx] = level
            if li < len(levels) - 1:
                mean = total / np.maximum(done, 1)
                for j in np.unique(dec[idx]):
                    live = idx[dec[idx] == j]
                    alive[live[np.argsort(-mean[live], kind="stable")[keeps[li](len(live)):]]] = False
        mean = np.where(done > 0, total / np.maximum(done, 1), -np.inf)
        picks, info = [], []
        for j, cs in enumerate(cands):
            sel = dec == j
            dj, mj = done[sel], mean[sel]
            best = int(np.argmax(np.where(dj == dj.max(), mj, -np.inf)))
            picks.append(cs[best][1])
            kind = kind_of(states[j])
            self.decisions[kind] += 1
            self.changed[kind] += int(best != 0)
            info.append({"values": mj, "rollouts": dj, "moves": [c[1] for c in cs], "best": best})
            self.records.append({"state": np.asarray(states[j]), "kind": kind, **info[-1]})
        self.wall += time.time() - t0
        if self.log:
            self.log(f"  opening solver: {len(cands)} decisions, {len(all_states)} candidates, {int(done.sum())} "
                     f"rollouts in {time.time() - t0:.0f}s")
        return picks, info

    def _pick_tree(self, states: np.ndarray, results: list[dict]) -> tuple[list[list[int]], list[dict]]:
        t0 = time.time()
        trees = self.reply_tree(states, results)
        scores = self.score_tree(trees)
        picks, info = [], []
        for s, t, sc in zip(states, trees, scores):
            best = sc["pick_worst"] if self.first1 == "minimax" else sc["pick_expected"]
            values = sc["worst"] if self.first1 == "minimax" else sc["expected"]
            picks.append(t["moves"][best])
            self.decisions["first1"] += 1
            self.changed["first1"] += int(best != 0)
            info.append({"values": values, "rollouts": sc["done"], "moves": t["moves"], "best": best,
                         "worst": sc["worst"], "expected": sc["expected"]})
            self.records.append({"state": np.asarray(s), "kind": "first1", **info[-1]})
        self.wall += time.time() - t0
        if self.log:
            self.log(f"  opening solver (reply tree, {self.first1}): {len(trees)} decisions, "
                     f"{sum(len(t['cand']) for t in trees)} leaves in {time.time() - t0:.0f}s")
        return picks, info

    def plan(self, state: np.ndarray, moves: list[int]):
        if len(moves) < 3:
            return
        g = after(state, moves[0])
        if moves[1] >= 0:
            self.plans[flat(g).tobytes()] = moves[1]
            g = after(g, moves[1])
        self.plans[flat(g).tobytes()] = moves[2]


    def __call__(self, env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        from .tournament import env_phases

        out = np.zeros(len(idx), np.int32)
        ph = env_phases(env, idx)
        states = env.get_flat_states(idx[ph <= 1]) if (ph <= 1).any() else np.zeros((0, E.STATE_SIZE), np.int32)
        planned = np.full(len(idx), -1)
        solve = []
        for j, s in zip(np.flatnonzero(ph <= 1), states):
            a = self.plans.pop(s.tobytes(), None)
            if a is not None:
                planned[j] = a
            elif kind_of(s) in self.kinds:
                solve.append(j)
        rest = np.flatnonzero((planned < 0) & ~np.isin(np.arange(len(idx)), solve))
        if len(rest):
            out[rest] = self.main(env, obs, mask, idx[rest])
        out[planned >= 0] = planned[planned >= 0]
        if solve:
            st = env.get_flat_states(idx[solve])
            res = self._search([A.game_from_state(s) for s in st])
            picks, _ = self.pick(st, res)
            for j, s, moves in zip(solve, st, picks):
                out[j] = moves[0]
                self.plan(s, moves)
        assert mask[idx, out].all(), "opening solver returned an illegal action"
        return out

    def summary(self) -> dict:
        return {"decisions": self.decisions, "changed": self.changed, "rollouts": self.pool.rollouts,
                "wall_s": round(self.wall, 1), "rollouts_per_s": round(self.pool.rollouts / max(self.pool.wall, 1e-9))}
