from __future__ import annotations

import ctypes
import glob
import os
import re
import time
from dataclasses import dataclass, fields, replace
from functools import partial

import numpy as np

from . import engine as E

lib = E.lib
_vp = ctypes.c_void_p
_i32p = ctypes.POINTER(ctypes.c_int32)
_f32p = ctypes.POINTER(ctypes.c_float)
_u8p = ctypes.POINTER(ctypes.c_uint8)
_i8p = ctypes.POINTER(ctypes.c_int8)
_f64p = ctypes.POINTER(ctypes.c_double)


def _sig(name, res, *args):
    fn = getattr(lib, name)
    fn.restype = res
    fn.argtypes = list(args)
    return fn


_sig("game_chance_outcomes", ctypes.c_int, _vp, ctypes.c_int, _i32p, _f64p)
_sig("game_apply_outcome", ctypes.c_int, _vp, ctypes.c_int, ctypes.c_int)
_sig("search_cfg_layout", ctypes.c_char_p)
_sig("search_cfg_dim", ctypes.c_int)
_sig("search_cfg_defaults", None, _f64p)
_sig("search_create", _vp, ctypes.c_int, _f64p)
_sig("search_free", None, _vp)
_sig("search_size", ctypes.c_int, _vp)
_sig("search_max_rows", ctypes.c_int, _vp)
_sig("search_configure", None, _vp, _f64p)
_sig("search_set_root", ctypes.c_int, _vp, ctypes.c_int, _vp, ctypes.c_int)
_sig("search_set_roots_venv", None, _vp, _vp, _i32p, ctypes.c_int)
_sig("search_deactivate", None, _vp, ctypes.c_int)
HAS_VP_BELIEF = hasattr(lib, "search_set_vp_belief")
if HAS_VP_BELIEF:
    _sig("search_set_vp_belief", None, _vp, ctypes.c_int, _f64p, ctypes.c_int)
HAS_OPP_PUCT = hasattr(lib, "search_set_opp_puct")
if HAS_OPP_PUCT:
    _sig("search_set_opp_puct", None, _vp, ctypes.c_int, ctypes.c_double)
_sig("search_collect", ctypes.c_int, _vp, _f32p, _u8p, _i32p)
_sig("search_apply", None, _vp, _f32p, _f32p)
_sig("search_done", ctypes.c_int, _vp, ctypes.c_int)
_sig("search_num_running", ctypes.c_int, _vp)
_sig("search_result", ctypes.c_int, _vp, ctypes.c_int, _i32p, _f32p, _f32p)
_sig("search_stats", None, _vp, ctypes.c_int, _f64p)
_sig("search_world_state", ctypes.c_int, _vp, ctypes.c_int, ctypes.c_int, _i32p)
_sig("search_check", ctypes.c_int, _vp, ctypes.c_int)
_sig("search_trace_enable", None, _vp, ctypes.c_int, ctypes.c_int)
_sig("search_trace", ctypes.c_int, _vp, ctypes.c_int, _i32p, _i32p, _i32p, _i32p, _f32p)
_sig("search_root", ctypes.c_int, _vp, ctypes.c_int, _i32p, _f64p, _f64p, _f64p)
_sig("search_tree", ctypes.c_int, _vp, ctypes.c_int, ctypes.c_int, _i32p, _i32p, _i8p, _i8p, _i32p, _f32p)

CFG_FIELDS = lib.search_cfg_layout().decode().split(",")
assert len(CFG_FIELDS) == lib.search_cfg_dim()
STAT_FIELDS = [
    "sims", "net_rows", "nodes", "chance_nodes", "worlds", "max_depth", "mean_depth", "collisions",
    "halving_waits", "root_value", "root_search_value", "tree_bytes",
]


def chance_outcomes(game: E.Game, action: int) -> tuple[np.ndarray, np.ndarray]:
    codes = np.zeros(11, np.int32)
    probs = np.zeros(11, np.float64)
    n = lib.game_chance_outcomes(game._h, int(action), codes.ctypes.data_as(_i32p), probs.ctypes.data_as(_f64p))
    return codes[:n].copy(), probs[:n].copy()


def apply_outcome(game: E.Game, action: int, outcome: int) -> bool:
    return lib.game_apply_outcome(game._h, int(action), int(outcome)) == 0


_DEFAULTS = np.zeros(len(CFG_FIELDS), np.float64)
lib.search_cfg_defaults(_DEFAULTS.ctypes.data_as(_f64p))


@dataclass
class SearchConfig:

    sims: int = int(_DEFAULTS[CFG_FIELDS.index("sims")])
    c_puct: float = float(_DEFAULTS[CFG_FIELDS.index("c_puct")])
    gumbel: int = int(_DEFAULTS[CFG_FIELDS.index("gumbel")])
    gumbel_m: int = int(_DEFAULTS[CFG_FIELDS.index("gumbel_m")])
    gumbel_scale: float = float(_DEFAULTS[CFG_FIELDS.index("gumbel_scale")])
    c_visit: float = float(_DEFAULTS[CFG_FIELDS.index("c_visit")])
    c_scale: float = float(_DEFAULTS[CFG_FIELDS.index("c_scale")])
    dets: int = int(_DEFAULTS[CFG_FIELDS.index("dets")])
    pending: int = int(_DEFAULTS[CFG_FIELDS.index("pending")])
    seed: int = int(_DEFAULTS[CFG_FIELDS.index("seed")])
    threads: int = int(_DEFAULTS[CFG_FIELDS.index("threads")])
    dirichlet_alpha: float = float(_DEFAULTS[CFG_FIELDS.index("dirichlet_alpha")])
    dirichlet_frac: float = float(_DEFAULTS[CFG_FIELDS.index("dirichlet_frac")])
    fpu_reduction: float = float(_DEFAULTS[CFG_FIELDS.index("fpu_reduction")])
    chance_sampled: int = int(_DEFAULTS[CFG_FIELDS.index("chance_sampled")])
    obs_version: int = int(_DEFAULTS[CFG_FIELDS.index("obs_version")])

    def array(self) -> np.ndarray:
        names = {f.name for f in fields(self)}
        assert names == set(CFG_FIELDS), (names ^ set(CFG_FIELDS))
        return np.array([float(getattr(self, k)) for k in CFG_FIELDS], np.float64)


def bucket(n: int, lo: int = 64) -> int:
    return max(lo, 1 << max(0, n - 1).bit_length())


class SearchPool:

    def __init__(self, n: int, config: SearchConfig | None = None):
        self.n = n
        self.config = config or SearchConfig()
        cfg = self.config.array()
        self._h = lib.search_create(n, cfg.ctypes.data_as(_f64p))
        self.max_rows = lib.search_max_rows(self._h)
        self._max_pending = self.config.pending
        rows = bucket(self.max_rows)
        self.obs = np.zeros((rows, E.OBS_DIMS[self.config.obs_version].obs_dim), np.float32)
        self.mask = np.zeros((rows, E.NUM_ACTIONS), np.uint8)
        self.row_search = np.zeros(rows, np.int32)
        self.rows = 0
        self._visits = np.zeros(E.NUM_ACTIONS, np.int32)
        self._q = np.zeros(E.NUM_ACTIONS, np.float32)
        self._policy = np.zeros(E.NUM_ACTIONS, np.float32)
        self._stats = np.zeros(len(STAT_FIELDS), np.float64)

    def configure(self, config: SearchConfig):
        assert config.pending <= self._max_pending, "pending cannot grow past the buffer size"
        assert config.obs_version == self.config.obs_version, "obs_version is fixed per pool"
        self.config = config
        lib.search_configure(self._h, config.array().ctypes.data_as(_f64p))

    def set_root(self, i: int, game: E.Game, observer: int | None = None) -> int:
        return lib.search_set_root(self._h, i, game._h, game.decision if observer is None else observer)

    def set_roots_venv(self, env: E.VecEnv, env_idx: np.ndarray):
        idx = np.ascontiguousarray(env_idx, dtype=np.int32)
        assert len(idx) <= self.n
        lib.search_set_roots_venv(self._h, env._h, idx.ctypes.data_as(_i32p), len(idx))

    def set_vp_belief(self, i: int, probs) -> bool:
        if not HAS_VP_BELIEF:
            return False
        p = np.ascontiguousarray([] if probs is None else probs, np.float64)
        lib.search_set_vp_belief(self._h, i, p.ctypes.data_as(_f64p), len(p))
        return True

    def set_opp_puct(self, scale: float, i: int | None = None) -> bool:
        if not HAS_OPP_PUCT:
            return False
        for j in range(self.n) if i is None else (i,):
            lib.search_set_opp_puct(self._h, j, float(scale))
        return True

    def deactivate(self, i: int):
        lib.search_deactivate(self._h, i)

    def collect(self) -> int:
        self.rows = lib.search_collect(
            self._h,
            self.obs.ctypes.data_as(_f32p),
            self.mask.ctypes.data_as(_u8p),
            self.row_search.ctypes.data_as(_i32p),
        )
        return self.rows

    def apply(self, logits: np.ndarray, values: np.ndarray):
        lg = np.ascontiguousarray(logits[: self.rows], dtype=np.float32)
        v = np.ascontiguousarray(values[: self.rows], dtype=np.float32)
        assert lg.shape == (self.rows, E.NUM_ACTIONS) and v.shape == (self.rows,)
        lib.search_apply(self._h, lg.ctypes.data_as(_f32p), v.ctypes.data_as(_f32p))
        self.rows = 0

    def run(self, evaluator) -> dict:
        t_eval = t_tree = 0.0
        batches = rows_total = 0
        while True:
            t0 = time.perf_counter()
            n = self.collect()
            t1 = time.perf_counter()
            t_tree += t1 - t0
            if n == 0:
                break
            logits, values = evaluator(self.obs, self.mask, n)
            t2 = time.perf_counter()
            self.apply(logits, values)
            t_eval += t2 - t1
            t_tree += time.perf_counter() - t2
            batches += 1
            rows_total += n
        return {"eval_s": t_eval, "tree_s": t_tree, "batches": batches, "rows": rows_total}

    def running(self) -> int:
        return lib.search_num_running(self._h)

    def done(self, i: int) -> bool:
        return bool(lib.search_done(self._h, i))

    def action(self, i: int) -> int:
        return lib.search_result(self._h, i, None, None, None)

    def result(self, i: int) -> dict:
        a = lib.search_result(
            self._h, i, self._visits.ctypes.data_as(_i32p), self._q.ctypes.data_as(_f32p),
            self._policy.ctypes.data_as(_f32p),
        )
        return {"action": a, "visits": self._visits.copy(), "q": self._q.copy(), "policy": self._policy.copy()}

    def stats(self, i: int) -> dict:
        lib.search_stats(self._h, i, self._stats.ctypes.data_as(_f64p))
        return {k: float(v) for k, v in zip(STAT_FIELDS, self._stats)}

    def check(self, i: int) -> int:
        return lib.search_check(self._h, i)

    def world_state(self, i: int, world: int) -> dict | None:
        arr = np.zeros(E.STATE_SIZE, np.int32)
        if lib.search_world_state(self._h, i, world, arr.ctypes.data_as(_i32p)) != 0:
            return None
        return E.decode_state(arr)

    def trace_enable(self, i: int, on: bool = True):
        lib.search_trace_enable(self._h, i, int(on))

    def trace(self, i: int) -> dict:
        n = lib.search_trace(self._h, i, None, None, None, None, None)
        out = {k: np.zeros(n, np.int32) for k in ("world", "edge", "node", "nodes")}
        out["value"] = np.zeros(n, np.float32)
        lib.search_trace(
            self._h, i, *(out[k].ctypes.data_as(_i32p) for k in ("world", "edge", "node", "nodes")),
            out["value"].ctypes.data_as(_f32p),
        )
        return out

    def root(self, i: int) -> dict:
        n = lib.search_root(self._h, i, None, None, None, None)
        action = np.zeros(n, np.int32)
        prior, gumbel, info = np.zeros(n), np.zeros(n), np.zeros(2)
        lib.search_root(
            self._h, i, action.ctypes.data_as(_i32p), prior.ctypes.data_as(_f64p), gumbel.ctypes.data_as(_f64p),
            info.ctypes.data_as(_f64p),
        )
        return {"action": action, "prior": prior, "gumbel": gumbel, "player": int(info[0]), "value": float(info[1])}

    def tree(self, i: int, world: int) -> dict | None:
        n = lib.search_tree(self._h, i, world, None, None, None, None, None, None)
        if n < 0:
            return None
        out = {"parent": np.zeros(n, np.int32), "action": np.zeros(n, np.int32), "kind": np.zeros(n, np.int8),
               "player": np.zeros(n, np.int8), "visits": np.zeros(n, np.int32), "w0": np.zeros(n, np.float32)}
        lib.search_tree(
            self._h, i, world, out["parent"].ctypes.data_as(_i32p), out["action"].ctypes.data_as(_i32p),
            out["kind"].ctypes.data_as(_i8p), out["player"].ctypes.data_as(_i8p),
            out["visits"].ctypes.data_as(_i32p), out["w0"].ctypes.data_as(_f32p),
        )
        return out

    def close(self):
        if getattr(self, "_h", None):
            lib.search_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class UniformEvaluator:

    def __init__(self, value: float = 0.0):
        self.value = value

    def __call__(self, obs, mask, n):
        return np.zeros((n, E.NUM_ACTIONS), np.float32), np.full(n, self.value, np.float32)


class RandomEvaluator:

    def __init__(self, seed: int = 0, scale: float = 2.0):
        self.rng = np.random.default_rng(seed)
        self.scale = scale

    def __call__(self, obs, mask, n):
        logits = (self.rng.standard_normal((n, E.NUM_ACTIONS)) * self.scale).astype(np.float32)
        return logits, self.rng.uniform(-1, 1, n).astype(np.float32)


class MLXEvaluator:

    def __init__(self, model, min_batch: int = 64, dtype=None):
        import mlx.core as mx

        self.mx = mx
        if dtype is not None:
            model.set_dtype(dtype)
            mx.eval(model.parameters())
        self.in_dtype = dtype if dtype is not None else mx.float16
        self.model = model
        self.obs_version = 2
        self.obs_dim = E.OBS_DIMS[self.obs_version].obs_dim
        self.min_batch = min_batch

        @partial(mx.compile, inputs=[model.state])
        def forward(x):
            logits, value_logit, _ = model(x, None, aux=False)
            return logits, mx.tanh(value_logit / 2)

        self._forward = forward
        self.rows = 0
        self.batches = 0

    def __call__(self, obs, mask, n):
        mx = self.mx
        b = min(bucket(n, self.min_batch), len(obs)) if n <= len(obs) else n
        x = mx.array(obs[:b]).astype(self.in_dtype)
        logits, value = self._forward(x)
        mx.eval(logits, value)
        lg = np.array(logits[:n].astype(mx.float32))
        v = np.array(value[:n].astype(mx.float32))
        self.rows += n
        self.batches += 1
        return lg, v

    def policy(self, greedy: bool = True):
        mx = self.mx

        def act(env, obs, mask, idx):
            n = len(idx)
            b = bucket(n, 1)
            x = np.zeros((b, self.obs_dim), np.float32)
            x[:n] = obs[idx]
            logits, _ = self._forward(mx.array(x).astype(mx.float16))
            lg = np.array(logits[:n].astype(mx.float32))
            lg = np.where(mask[idx].astype(bool), lg, -1e9)
            if not greedy:
                lg = lg + np.random.default_rng().gumbel(size=lg.shape)
            return lg.argmax(1).astype(np.int32)

        return act


def load_evaluator(ckpt_path: str, min_batch: int = 64, dtype=None) -> MLXEvaluator:
    from .model import load

    return MLXEvaluator(load(ckpt_path), min_batch=min_batch, dtype=dtype)


def latest_checkpoint(run_dir: str) -> str:
    ckpts = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.safetensors")))
    ckpts = [c for c in ckpts if re.fullmatch(r"ckpt_\d+\.safetensors", os.path.basename(c))
             and os.path.exists(c + ".json")]
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    return ckpts[-1]


class SearchPlayer:

    def __init__(self, evaluator, config: SearchConfig | None = None, max_searches: int = 256):
        self.evaluator = evaluator
        self.config = replace(config or SearchConfig(), obs_version=getattr(evaluator, "obs_version", 2))
        self.pool = SearchPool(max_searches, self.config)
        self._single: SearchPool | None = None
        self.use_belief = False
        self.reset_stats()

    def reset_stats(self):
        self.moves = 0
        self.calls = 0
        self.wall = 0.0
        self.sims = 0
        self.rows = 0
        self.eval_s = 0.0
        self.tree_s = 0.0
        self.batch_wall: list[float] = []

    def __call__(self, env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        self.pool.set_roots_venv(env, idx)
        timing = self.pool.run(self.evaluator)
        actions = np.array([self.pool.action(j) for j in range(len(idx))], np.int32)
        dt = time.perf_counter() - t0
        sims = 0
        for j in range(len(idx)):
            lib.search_stats(self.pool._h, j, self.pool._stats.ctypes.data_as(_f64p))
            sims += int(self.pool._stats[0])
        self.moves += len(idx)
        self.calls += 1
        self.wall += dt
        self.sims += sims
        self.rows += timing["rows"]
        self.eval_s += timing["eval_s"]
        self.tree_s += timing["tree_s"]
        self.batch_wall.append(dt)
        assert mask[idx, actions].all(), "search returned an illegal action"
        return actions

    def act(self, game: E.Game, return_result: bool = False):
        if self._single is None:
            self._single = SearchPool(1, self.config)
        self._single.set_vp_belief(0, getattr(game, "vp_belief", None) if self.use_belief else None)
        self._single.set_root(0, game)
        self._single.run(self.evaluator)
        if return_result:
            res = self._single.result(0)
            res.update(self._single.stats(0))
            return res
        return self._single.action(0)

    def summary(self) -> dict:
        lat = np.array(self.batch_wall) if self.batch_wall else np.zeros(1)
        return {
            "moves": self.moves,
            "sims_per_s": self.sims / max(self.wall, 1e-9),
            "rows_per_s": self.rows / max(self.wall, 1e-9),
            "moves_per_s": self.moves / max(self.wall, 1e-9),
            "mean_sims_per_move": self.sims / max(1, self.moves),
            "batch_latency_mean_s": float(lat.mean()),
            "batch_latency_p90_s": float(np.percentile(lat, 90)),
            "eval_frac": self.eval_s / max(self.wall, 1e-9),
            "tree_frac": self.tree_s / max(self.wall, 1e-9),
        }
