from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from catan import engine as E


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OV = _load("opening_value")


class Stub:

    obs_version = 2

    def __init__(self, value: float = 0.3, seed: int = 0):
        self.pref = np.random.default_rng(seed).normal(size=E.NUM_ACTIONS).astype(np.float32)
        self.value = value

    def __call__(self, obs, priv, n):
        return np.tile(self.pref, (len(obs), 1)), np.full(len(obs), self.value, np.float32)


def test_fresh_states_are_new_boards_at_the_first_decision():
    s = OV.fresh_states(np.arange(5, 25, dtype=np.uint64))
    assert len(np.unique(s, axis=0)) == 20
    env = E.VecEnv(20, seed=0, threads=2)
    env.reset()
    env.set_states(np.arange(20), s, np.arange(20, dtype=np.uint64))
    assert (env.mask.sum(1) == 54).all() and (env.turn == 0).all() and (env.player == 0).all()
    for st in s:
        d = E.decode_state(st)
        assert E.PHASES[d["phase"]] == "setup_settle" and d["nactions"] == 0


def test_top_k_draw_is_legal_and_within_the_top():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(500, 30)).astype(np.float32)
    mask = rng.random((500, 30)) < 0.4
    mask[:, 0] = True
    mask[:5, 1:] = False
    a = OV.top_k_draw(logits, mask, 4, rng)
    assert mask[np.arange(500), a].all()
    rank = (np.where(mask, logits, -np.inf) > logits[np.arange(500), a][:, None]).sum(1)
    assert (rank < 4).all() and len(np.unique(rank)) == 4


def test_rows_start_after_the_last_explored_settlement():
    ev = Stub(0.3)
    d, st = OV.generate(ev, 120, turn=10, explore=0.0, top_k=8, keep=0.5, num_envs=32, threads=2, seed=1)
    assert st["boards"] == 120 and not d["explored"].any()
    n_setup = np.bincount(np.unique(d["game"][d["setup"]], return_inverse=True)[1])
    per_game = n_setup.max()
    assert (n_setup == per_game).all() and per_game >= 4
    assert (d["turn"][~d["setup"]] < 10).all() and (d["turn"][d["setup"]] == 0).all()
    live = ~d["ended"]
    assert np.allclose(np.abs(d["target"][live]), 0.3, atol=1e-6)
    assert np.isin(d["target"][~live], (-1.0, 0.0, 1.0)).all()
    seat0 = d["target"] * np.where(d["decider"] == 0, 1.0, -1.0)
    for g in np.unique(d["game"])[:40]:
        assert len(np.unique(np.round(seat0[d["game"] == g], 5))) == 1
    d2, _ = OV.generate(ev, 120, turn=10, explore=1.0, top_k=8, keep=0.5, num_envs=32, threads=2, seed=1)
    assert d2["explored"].all()
    n2 = np.bincount(np.unique(d2["game"][d2["setup"]], return_inverse=True)[1])
    assert n2.max() <= 1
    d3, _ = OV.generate(ev, 60, turn=10, explore=1.0, top_k=1, keep=1.0, num_envs=60, threads=2, seed=4)
    d4, _ = OV.generate(ev, 60, turn=10, explore=0.0, top_k=8, keep=1.0, num_envs=60, threads=2, seed=4)
    assert len(d3["game"]) < len(d4["game"])
    main3, main4 = ~d3["setup"], ~d4["setup"]
    assert main3.sum() == main4.sum() and np.array_equal(d3["obs"][main3], d4["obs"][main4])
