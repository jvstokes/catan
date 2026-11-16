from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field

import numpy as np

_LIB_PATH = os.environ.get(
    "CATAN_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "libcatan.so")
)
lib = ctypes.CDLL(os.path.abspath(_LIB_PATH))

_vp = ctypes.c_void_p
_i32p = ctypes.POINTER(ctypes.c_int32)
_f32p = ctypes.POINTER(ctypes.c_float)
_u8p = ctypes.POINTER(ctypes.c_uint8)
_f64p = ctypes.POINTER(ctypes.c_double)


def _sig(name, res, *args):
    fn = getattr(lib, name)
    fn.restype = res
    fn.argtypes = list(args)
    return fn


_sig("catan_obs_dim", ctypes.c_int)
_sig("catan_obs_v1_dim", ctypes.c_int)
_sig("catan_priv_dim", ctypes.c_int)
_sig("catan_final_dim", ctypes.c_int)
_sig("catan_num_actions", ctypes.c_int)
_sig("catan_info_dim", ctypes.c_int)
_sig("catan_cfg_dim", ctypes.c_int)
_sig("catan_state_size", ctypes.c_int)
_sig("catan_state_layout", ctypes.c_char_p)
_sig("catan_feature_layout", ctypes.c_char_p)
_sig("catan_feature_dims", None, _i32p)
_sig("catan_feature_dims_v1", None, _i32p)
_sig("catan_topology", None, _i32p, _i32p, _f64p, _f64p, _i32p)
_sig("venv_create", _vp, ctypes.c_int, ctypes.c_uint64, _i32p, ctypes.c_int)
_sig("venv_free", None, _vp)
_sig("venv_set_obs_version", None, _vp, ctypes.c_int)
_sig("venv_obs_version", ctypes.c_int, _vp)
_sig("venv_reset", None, _vp, _f32p, _u8p, _i32p)
_sig("venv_reset_ex", None, _vp, _f32p, _u8p, _i32p, _f32p, _i32p)
_sig("venv_step", None, _vp, _i32p, _f32p, _u8p, _i32p, _i32p, _i32p)
_sig("venv_step_ex", None, _vp, _i32p, _f32p, _u8p, _i32p, _i32p, _i32p, _f32p, _i32p, _i32p)
_sig("venv_obs", None, _vp, ctypes.c_int, _f32p)
_sig("venv_get_state", None, _vp, ctypes.c_int, _i32p)
_sig("venv_set_states", None, _vp, _i32p, ctypes.c_int, _i32p, ctypes.POINTER(ctypes.c_uint64), _i32p, _f32p, _u8p,
     _i32p, _i32p)
HAS_VP_BELIEF = hasattr(lib, "venv_set_vp_belief")
if HAS_VP_BELIEF:
    _sig("venv_set_vp_belief", None, _vp, _f64p, ctypes.c_int)
_sig("game_new", _vp, ctypes.c_uint64, _i32p)
_sig("game_free", None, _vp)
_sig("game_clone", _vp, _vp)
_sig("game_copy", None, _vp, _vp)
_sig("game_reset", None, _vp)
_sig("game_reset_pieces", None, _vp)
_sig("game_seed", None, _vp, ctypes.c_uint64)
_sig("game_legal", ctypes.c_int, _vp, _u8p)
_sig("game_apply", None, _vp, ctypes.c_int)
_sig("game_auto_forced", None, _vp)
_sig("game_obs", None, _vp, ctypes.c_int, _f32p)
_sig("game_obs_v1", None, _vp, ctypes.c_int, _f32p)
_sig("game_priv", None, _vp, ctypes.c_int, _f32p)
_sig("game_info", None, _vp, _i32p)
_sig("game_final", None, _vp, _i32p)
_sig("game_decision", ctypes.c_int, _vp)
_sig("game_phase", ctypes.c_int, _vp)
_sig("game_winner", ctypes.c_int, _vp)
_sig("game_public_vp", ctypes.c_int, _vp, ctypes.c_int)
_sig("game_total_vp", ctypes.c_int, _vp, ctypes.c_int)
_sig("game_longest_road", ctypes.c_int, _vp, ctypes.c_int)
_sig("game_next_roll_dist", None, _vp, ctypes.c_int, _f64p)
_sig("game_get_state", None, _vp, _i32p)
_sig("game_set_state", None, _vp, _i32p)
_sig("game_set_config", None, _vp, _i32p)
_sig("venv_bot_actions", None, _vp, ctypes.c_int, _i32p)
_sig("game_bot_action", ctypes.c_int, _vp, ctypes.c_int)
_sig("venv_bot_actions_idx", None, _vp, ctypes.c_int, _i32p, ctypes.c_int, _i32p)
_sig("game_greedy_value", ctypes.c_double, _vp, ctypes.c_int)
_sig("game_determinize", None, _vp, ctypes.c_int, ctypes.c_uint64)

BOT_RANDOM, BOT_GREEDY, BOT_DEVRUSH, BOT_CITY, BOT_ROAD = 0, 1, 2, 3, 4
BOTS = {"random": BOT_RANDOM, "greedy": BOT_GREEDY, "devrush": BOT_DEVRUSH, "city": BOT_CITY, "road": BOT_ROAD}

NUM_ACTIONS = lib.catan_num_actions()
INFO_DIM = lib.catan_info_dim()
CFG_DIM = lib.catan_cfg_dim()
STATE_SIZE = lib.catan_state_size()
F_PRIV = lib.catan_priv_dim()
FINAL_DIM = lib.catan_final_dim()


@dataclass(frozen=True)
class ObsDims:

    version: int
    num_nodes: int
    f_node: int
    num_edges: int
    f_edge: int
    num_tiles: int
    f_tile: int
    f_glob: int

    @property
    def node_size(self) -> int:
        return self.num_nodes * self.f_node

    @property
    def edge_size(self) -> int:
        return self.num_edges * self.f_edge

    @property
    def tile_size(self) -> int:
        return self.num_tiles * self.f_tile

    @property
    def glob_offset(self) -> int:
        return self.node_size + self.edge_size + self.tile_size

    @property
    def obs_dim(self) -> int:
        return self.glob_offset + self.f_glob


def _dims(fn, version: int) -> ObsDims:
    out = np.zeros(7, dtype=np.int32)
    fn(out.ctypes.data_as(_i32p))
    return ObsDims(version, *(int(x) for x in out))


OBS_V2 = _dims(lib.catan_feature_dims, 2)
OBS_V1 = _dims(lib.catan_feature_dims_v1, 1)
OBS_DIMS = {1: OBS_V1, 2: OBS_V2}
assert OBS_V2.obs_dim == lib.catan_obs_dim() and OBS_V1.obs_dim == lib.catan_obs_v1_dim()
OBS_DIM = OBS_V2.obs_dim
NUM_NODES, F_NODE, NUM_EDGES, F_EDGE = OBS_V2.num_nodes, OBS_V2.f_node, OBS_V2.num_edges, OBS_V2.f_edge
NUM_TILES, F_TILE, F_GLOB = OBS_V2.num_tiles, OBS_V2.f_tile, OBS_V2.f_glob
GLOB_OFFSET = OBS_V2.glob_offset


def _parse_layout(text: str) -> dict[str, dict[str, slice]]:
    blocks: dict[str, dict[str, slice]] = {}
    for block in text.split(";"):
        name, items = block.split("=")
        fields, off = {}, 0
        for item in items.split(","):
            key, n = item.split(":")
            fields[key] = slice(off, off + int(n))
            off += int(n)
        blocks[name] = fields
    return blocks


LAYOUT = _parse_layout(lib.catan_feature_layout().decode())
for _blk, _size in (("node", F_NODE), ("edge", F_EDGE), ("tile", F_TILE), ("glob", F_GLOB), ("priv", F_PRIV)):
    assert max(s.stop for s in LAYOUT[_blk].values()) == _size, _blk


def glob_index(name: str) -> int:
    s = LAYOUT["glob"][name]
    assert s.stop - s.start == 1, name
    return GLOB_OFFSET + s.start

A_SETTLE, A_CITY, A_ROAD, A_ROBBER = 0, 54, 108, 180
A_BUYDEV, A_TRADE, A_KNIGHT, A_ROADB, A_YOP, A_MONO = 199, 200, 220, 221, 222, 237
A_ROLL, A_END, A_DISCARD = 242, 243, 244
PHASES = ["setup_settle", "setup_road", "pre_roll", "main", "discard", "robber", "free_road", "over"]
RESOURCES = ["brick", "wood", "sheep", "wheat", "ore"]
DEV_CARDS = ["knight", "vp", "road_building", "year_of_plenty", "monopoly"]
YOP_PAIRS = [(a, b) for a in range(5) for b in range(a, 5)]
TRADE_PAIRS = [(g, t) for g in range(5) for t in range(5) if g != t]

STATE_FIELDS: list[tuple[str, int]] = []
for _item in lib.catan_state_layout().decode().split(","):
    _name, _n = _item.split(":")
    STATE_FIELDS.append((_name, int(_n)))
assert sum(n for _, n in STATE_FIELDS) == STATE_SIZE


@dataclass
class Config:
    vp_to_win: int = 15
    discard_limit: int = 9
    friendly_robber: int = 1
    friendly_min_vp: int = 3
    dice_mode: int = 1
    max_actions: int = 3000
    port_offset_random: int = 1
    auto_forced: int = 1

    def array(self) -> np.ndarray:
        return np.array(
            [
                self.vp_to_win,
                self.discard_limit,
                self.friendly_robber,
                self.friendly_min_vp,
                self.dice_mode,
                self.max_actions,
                self.port_offset_random,
                self.auto_forced,
            ],
            dtype=np.int32,
        )


def topology() -> dict[str, np.ndarray]:
    tile_nodes = np.zeros((NUM_TILES, 6), np.int32)
    edge_nodes = np.zeros((NUM_EDGES, 2), np.int32)
    node_xy = np.zeros((NUM_NODES, 2), np.float64)
    tile_xy = np.zeros((NUM_TILES, 2), np.float64)
    coast = np.zeros(30, np.int32)
    lib.catan_topology(
        tile_nodes.ctypes.data_as(_i32p),
        edge_nodes.ctypes.data_as(_i32p),
        node_xy.ctypes.data_as(_f64p),
        tile_xy.ctypes.data_as(_f64p),
        coast.ctypes.data_as(_i32p),
    )
    return dict(tile_nodes=tile_nodes, edge_nodes=edge_nodes, node_xy=node_xy, tile_xy=tile_xy, coast=coast)


def decode_state(arr: np.ndarray) -> dict[str, np.ndarray | int]:
    out: dict[str, np.ndarray | int] = {}
    i = 0
    for name, n in STATE_FIELDS:
        v = arr[i : i + n]
        out[name] = int(v[0]) if n == 1 else v.copy()
        i += n
    return out


def encode_state(d: dict) -> np.ndarray:
    parts = []
    for name, n in STATE_FIELDS:
        v = np.asarray(d[name], dtype=np.int32).reshape(-1)
        assert v.size == n, (name, v.size, n)
        parts.append(v)
    return np.concatenate(parts).astype(np.int32)


def final_targets(final: np.ndarray, player: np.ndarray, turn: np.ndarray | None = None) -> dict[str, np.ndarray]:
    final = np.asarray(final)
    p = np.asarray(player).astype(np.int64)[:, None]
    vp = final[:, 1:3]
    margin = np.take_along_axis(vp, p, 1)[:, 0] - np.take_along_axis(vp, 1 - p, 1)[:, 0]
    node = final[:, INFO_DIM : INFO_DIM + NUM_NODES]
    seat, level = (node - 1) // 2, (node - 1) % 2
    node_rel = np.where(node == 0, 0, np.where(seat == p, 1 + level, 3 + level))
    edge = final[:, INFO_DIM + NUM_NODES :]
    edge_rel = np.where(edge == 0, 0, np.where(edge - 1 == p, 1, 2))
    out = {
        "vp_margin": np.clip(margin, -15, 15),
        "node": node_rel,
        "edge": edge_rel,
        "win": (final[:, 0] == p[:, 0]).astype(np.float32),
    }
    if turn is not None:
        out["turns_left"] = final[:, 3] - np.asarray(turn)
    return out


def action_name(a: int) -> str:
    if a < A_CITY:
        return f"settle({a - A_SETTLE})"
    if a < A_ROAD:
        return f"city({a - A_CITY})"
    if a < A_ROBBER:
        return f"road({a - A_ROAD})"
    if a < A_BUYDEV:
        return f"robber({a - A_ROBBER})"
    if a == A_BUYDEV:
        return "buy_dev"
    if a < A_KNIGHT:
        g, t = TRADE_PAIRS[a - A_TRADE]
        return f"trade({RESOURCES[g]}->{RESOURCES[t]})"
    if a == A_KNIGHT:
        return "knight"
    if a == A_ROADB:
        return "road_building"
    if a < A_MONO:
        x, y = YOP_PAIRS[a - A_YOP]
        return f"yop({RESOURCES[x]},{RESOURCES[y]})"
    if a < A_ROLL:
        return f"monopoly({RESOURCES[a - A_MONO]})"
    if a == A_ROLL:
        return "roll"
    if a == A_END:
        return "end_turn"
    return f"discard({RESOURCES[a - A_DISCARD]})"


def _ptr(a: np.ndarray | None, kind):
    return None if a is None else a.ctypes.data_as(kind)


class VecEnv:

    def __init__(self, num_envs: int, seed: int = 0, threads: int = 8, config: Config | None = None,
                 obs_version: int = 2, priv: bool = False):
        self.num_envs = num_envs
        self.config = config or Config()
        self.dims = OBS_DIMS[obs_version]
        cfg = self.config.array()
        self._h = lib.venv_create(num_envs, seed, cfg.ctypes.data_as(_i32p), threads)
        lib.venv_set_obs_version(self._h, obs_version)
        self.obs = np.zeros((num_envs, self.dims.obs_dim), np.float32)
        self.mask = np.zeros((num_envs, NUM_ACTIONS), np.uint8)
        self.player = np.zeros(num_envs, np.int32)
        self.done = np.zeros(num_envs, np.int32)
        self.info = np.zeros((num_envs, INFO_DIM), np.int32)
        self.final = np.zeros((num_envs, FINAL_DIM), np.int32)
        self.turn = np.zeros(num_envs, np.int32)
        self.priv = np.zeros((num_envs, F_PRIV), np.float32) if priv else None
        self._actions = np.zeros(num_envs, np.int32)

    @property
    def obs_version(self) -> int:
        return self.dims.version

    def reset(self):
        lib.venv_reset_ex(
            self._h, self.obs.ctypes.data_as(_f32p), self.mask.ctypes.data_as(_u8p), self.player.ctypes.data_as(_i32p),
            _ptr(self.priv, _f32p), self.turn.ctypes.data_as(_i32p),
        )
        return self.obs, self.mask, self.player

    def step(self, actions: np.ndarray):
        self._actions[:] = actions
        lib.venv_step_ex(
            self._h,
            self._actions.ctypes.data_as(_i32p),
            self.obs.ctypes.data_as(_f32p),
            self.mask.ctypes.data_as(_u8p),
            self.player.ctypes.data_as(_i32p),
            self.done.ctypes.data_as(_i32p),
            self.info.ctypes.data_as(_i32p),
            _ptr(self.priv, _f32p),
            self.final.ctypes.data_as(_i32p),
            self.turn.ctypes.data_as(_i32p),
        )
        return self.obs, self.mask, self.player, self.done, self.info

    def obs_for(self, version: int) -> np.ndarray:
        if version == self.obs_version:
            return self.obs.copy()
        out = np.zeros((self.num_envs, OBS_DIMS[version].obs_dim), np.float32)
        lib.venv_obs(self._h, version, out.ctypes.data_as(_f32p))
        return out

    def bot_actions_idx(self, kind: int, idx: np.ndarray) -> np.ndarray:
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        out = np.zeros(len(idx), np.int32)
        if len(idx):
            lib.venv_bot_actions_idx(self._h, kind, idx.ctypes.data_as(_i32p), len(idx), out.ctypes.data_as(_i32p))
        return out

    def bot_actions(self, kind: int) -> np.ndarray:
        out = np.zeros(self.num_envs, np.int32)
        lib.venv_bot_actions(self._h, kind, out.ctypes.data_as(_i32p))
        return out

    def get_state(self, i: int) -> dict:
        arr = np.zeros(STATE_SIZE, np.int32)
        lib.venv_get_state(self._h, i, arr.ctypes.data_as(_i32p))
        return decode_state(arr)

    def get_flat_states(self, idx: np.ndarray) -> np.ndarray:
        out = np.zeros((len(idx), STATE_SIZE), np.int32)
        for k, i in enumerate(idx):
            lib.venv_get_state(self._h, int(i), out[k].ctypes.data_as(_i32p))
        return out

    def set_vp_belief(self, probs) -> bool:
        if not HAS_VP_BELIEF:
            return False
        p = np.ascontiguousarray([] if probs is None else probs, np.float64)
        lib.venv_set_vp_belief(self._h, p.ctypes.data_as(_f64p), len(p))
        return True

    def set_states(self, idx: np.ndarray, states: np.ndarray, seeds: np.ndarray, observers: np.ndarray | None = None):
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        states = np.ascontiguousarray(states, dtype=np.int32)
        seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
        assert states.shape == (len(idx), STATE_SIZE) and seeds.shape == (len(idx),)
        obs_p = None
        if observers is not None:
            observers = np.ascontiguousarray(observers, dtype=np.int32)
            assert observers.shape == (len(idx),)
            obs_p = observers.ctypes.data_as(_i32p)
        if len(idx):
            lib.venv_set_states(
                self._h, idx.ctypes.data_as(_i32p), len(idx), states.ctypes.data_as(_i32p),
                seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), obs_p, self.obs.ctypes.data_as(_f32p),
                self.mask.ctypes.data_as(_u8p), self.player.ctypes.data_as(_i32p), self.turn.ctypes.data_as(_i32p),
            )

    def close(self):
        if self._h:
            lib.venv_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Game:

    def __init__(self, seed: int = 0, config: Config | None = None, _handle=None):
        self.config = config or Config()
        if _handle is not None:
            self._h = _handle
        else:
            self._h = lib.game_new(seed, self.config.array().ctypes.data_as(_i32p))
        self._mask = np.zeros(NUM_ACTIONS, np.uint8)

    def clone(self) -> "Game":
        return Game(config=self.config, _handle=lib.game_clone(self._h))

    def copy_from(self, other: "Game"):
        lib.game_copy(self._h, other._h)

    def reset(self):
        lib.game_reset(self._h)

    def seed(self, s: int):
        lib.game_seed(self._h, s)

    def legal(self) -> np.ndarray:
        lib.game_legal(self._h, self._mask.ctypes.data_as(_u8p))
        return self._mask.copy()

    def legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.legal())

    def apply(self, a: int):
        lib.game_apply(self._h, int(a))

    def auto_forced(self):
        lib.game_auto_forced(self._h)

    def obs(self, player: int | None = None, version: int = 2) -> np.ndarray:
        out = np.zeros(OBS_DIMS[version].obs_dim, np.float32)
        fn = lib.game_obs if version == 2 else lib.game_obs_v1
        fn(self._h, self.decision if player is None else player, out.ctypes.data_as(_f32p))
        return out

    def priv(self, player: int | None = None) -> np.ndarray:
        out = np.zeros(F_PRIV, np.float32)
        lib.game_priv(self._h, self.decision if player is None else player, out.ctypes.data_as(_f32p))
        return out

    def info(self) -> np.ndarray:
        out = np.zeros(INFO_DIM, np.int32)
        lib.game_info(self._h, out.ctypes.data_as(_i32p))
        return out

    def final(self) -> np.ndarray:
        out = np.zeros(FINAL_DIM, np.int32)
        lib.game_final(self._h, out.ctypes.data_as(_i32p))
        return out

    @property
    def decision(self) -> int:
        return lib.game_decision(self._h)

    @property
    def phase(self) -> int:
        return lib.game_phase(self._h)

    @property
    def winner(self) -> int:
        return lib.game_winner(self._h)

    @property
    def over(self) -> bool:
        return self.phase == 7

    def public_vp(self, p: int) -> int:
        return lib.game_public_vp(self._h, p)

    def total_vp(self, p: int) -> int:
        return lib.game_total_vp(self._h, p)

    def longest_road(self, p: int) -> int:
        return lib.game_longest_road(self._h, p)

    def next_roll_dist(self, roller: int) -> np.ndarray:
        out = np.zeros(11, np.float64)
        lib.game_next_roll_dist(self._h, roller, out.ctypes.data_as(_f64p))
        return out

    def determinize(self, observer: int, seed: int):
        lib.game_determinize(self._h, observer, seed)

    def bot_action(self, kind: int) -> int:
        return lib.game_bot_action(self._h, kind)

    def state(self) -> dict:
        arr = np.zeros(STATE_SIZE, np.int32)
        lib.game_get_state(self._h, arr.ctypes.data_as(_i32p))
        return decode_state(arr)

    def set_state(self, d: dict):
        arr = encode_state(d)
        lib.game_set_state(self._h, arr.ctypes.data_as(_i32p))

    def __del__(self):
        try:
            if self._h:
                lib.game_free(self._h)
                self._h = None
        except Exception:
            pass
