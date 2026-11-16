from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import opening_solver as OS
from catan import oppmodel as OM
from catan.search import SearchConfig, SearchPlayer


class Slope:

    obs_version = 2

    def __init__(self, k: float):
        self.k = k
        self.obs_dim = E.OBS_DIMS[2].obs_dim
        self.rows = 0

    def __call__(self, obs, mask, n):
        self.rows += n
        return np.tile(self.k * np.arange(E.NUM_ACTIONS, dtype=np.float32), (n, 1)), np.zeros(n, np.float32)


def child_orders(tree: dict, root_player: int) -> tuple[list[str], list[str]]:
    kids = defaultdict(list)
    for node in range(1, len(tree["parent"])):
        kids[int(tree["parent"][node])].append(int(tree["action"][node]))
    own, opp = [], []
    for node, acts in kids.items():
        if node == 0 or tree["kind"][node] != 1 or len(acts) < 2:
            continue
        up = all(a < b for a, b in zip(acts, acts[1:]))
        down = all(a > b for a, b in zip(acts, acts[1:]))
        (own if tree["player"][node] == root_player else opp).append("up" if up else "down" if down else "mixed")
    return own, opp


def setup_position(seed: int, moves: int) -> E.Game:
    g = E.Game(seed=seed)
    for _ in range(moves):
        g.apply(int(np.flatnonzero(g.legal())[0]))
    return g


def test_seat_feature_is_the_movers_seat():
    rng = np.random.default_rng(0)
    seen = set()
    for seed in range(6):
        g = E.Game(seed=seed)
        for _ in range(60):
            if g.over:
                break
            assert (g.obs(version=2)[OM.SEAT0] > 0.5) == (g.decision == 0)
            seen.add(int(g.decision))
            legal = np.flatnonzero(g.legal())
            g.apply(int(rng.choice(legal)))
    assert seen == {0, 1}


def test_opponent_nodes_follow_the_model():
    cfg = SearchConfig(sims=400, dets=1, pending=1, threads=1)
    counts = {"own": 0, "opp0": 0, "opp1": 0}
    for seed, moves in ((1, 0), (2, 5), (3, 3), (4, 1)):
        g = setup_position(seed, moves)
        ours, theirs = Slope(-0.05), Slope(0.05)
        ev = OM.OppModelEvaluator(ours, theirs)
        player = OM.OppSearchPlayer(ev, cfg, max_searches=1)
        a = player.act(g)
        assert g.legal()[a]
        own, opp = child_orders(player._single.tree(0, 0), g.decision)
        assert set(own) <= {"up"} and set(opp) <= {"down"}, (own, opp)
        assert ev.opp_rows == theirs.rows and 0 < ev.opp_rows < ev.rows == ours.rows
        counts["own"] += len(own)
        counts[f"opp{g.decision}"] += len(opp)
        plain = SearchPlayer(Slope(-0.05), cfg, max_searches=1)
        plain.act(g)
        own, opp = child_orders(plain._single.tree(0, 0), g.decision)
        assert set(own) <= {"up"} and set(opp) <= {"up"}
    assert min(counts.values()) > 5, counts


def test_batched_roots_of_both_seats():
    games = [setup_position(10 + i, (0, 5, 1, 3)[i % 4]) for i in range(8)]
    seats = np.array([g.decision for g in games])
    assert set(seats.tolist()) == {0, 1}
    env = E.VecEnv(8, seed=0, threads=2, obs_version=2)
    env.reset()
    env.set_states(np.arange(8), np.stack([OS.flat(g) for g in games]), np.arange(8, dtype=np.uint64) + 77)
    assert (np.asarray(env.player) == seats).all()
    ev = OM.OppModelEvaluator(Slope(-0.05), Slope(0.05))
    player = OM.OppSearchPlayer(ev, SearchConfig(sims=300, dets=1, pending=1, threads=2), max_searches=8)
    idx = np.array([0, 1, 2, 3, 5, 6, 7])
    acts = player(env, env.obs, env.mask, idx)
    assert env.mask[idx, acts].all()
    n_own = n_opp = 0
    for j, e in enumerate(idx):
        own, opp = child_orders(player.pool.tree(j, 0), int(seats[e]))
        assert set(own) <= {"up"} and set(opp) <= {"down"}, (j, own, opp)
        n_own += len(own)
        n_opp += len(opp)
    assert n_own > 10 and n_opp > 10
    env.close()


class Valued(Slope):

    def __call__(self, obs, mask, n):
        logits, _ = super().__call__(obs, mask, n)
        return logits, np.tanh(3 * ((obs[:n] * np.arange(1, obs.shape[1] + 1)).sum(1) % 2.0 - 1.0)).astype(np.float32)


def child_visits(tree: dict, root_player: int) -> list[tuple[list[int], list[int]]]:
    from collections import defaultdict

    kids = defaultdict(list)
    for node in range(1, len(tree["parent"])):
        kids[int(tree["parent"][node])].append(node)
    out = []
    for node, ch in kids.items():
        if node and tree["kind"][node] == 1 and tree["player"][node] != root_player and tree["visits"][node] >= 12:
            out.append(([int(tree["action"][c]) for c in ch], [int(tree["visits"][c]) for c in ch]))
    return out


def test_opp_puct_follows_the_model():
    from catan import search as S

    if not S.HAS_OPP_PUCT:
        print("  (library without search_set_opp_puct: skipped)")
        return
    cfg = SearchConfig(sims=600, dets=1, pending=1, threads=1, c_puct=0.2)
    g = setup_position(1, 1)
    shares = {}
    for scale in (1.0, 1e9):
        ev = OM.OppModelEvaluator(Valued(-0.05), Valued(0.05))
        player = OM.OppSearchPlayer(ev, cfg, max_searches=1, opp_puct=scale)
        a = player.act(g)
        assert g.legal()[a]
        nodes = child_visits(player._single.tree(0, 0), g.decision)
        assert nodes
        top = []
        for acts, vis in nodes:
            top.append(vis[int(np.argmax(acts))] / sum(vis))
            if scale > 1:
                order = np.argsort(acts)
                assert all(vis[i] <= vis[j] + 1 for i, j in zip(order, order[1:])), (acts, vis)
        shares[scale] = float(np.mean(top))
    assert shares[1e9] > 0
    ev = OM.OppModelEvaluator(Valued(-0.05), Valued(0.05))
    plain = OM.OppSearchPlayer(ev, cfg, max_searches=1)
    plain.act(g)
    mixed = any(any(vis[i] > vis[j] + 1 for i, j in zip(np.argsort(acts), np.argsort(acts)[1:])) for acts, vis in child_visits(plain._single.tree(0, 0), g.decision))
    assert mixed, "with values that differ, PUCT at scale 1 does not keep to the order of the prior"


class Probe(Slope):

    def __init__(self, k: float):
        super().__init__(k)
        self.bits: list[float] = []

    def __call__(self, obs, mask, n):
        self.bits += obs[:n, OM.ROLE].tolist()
        return super().__call__(obs, mask, n)


def test_role_bit_marks_the_opponents_rows():
    cfg = SearchConfig(sims=300, dets=1, pending=1, threads=1)
    for seed, moves in ((1, 0), (2, 5)):
        g = setup_position(seed, moves)
        ours, theirs = Probe(-0.05), Probe(0.05)
        ev = OM.OppModelEvaluator(ours, theirs, role=True)
        OM.OppSearchPlayer(ev, cfg, max_searches=1).act(g)
        bits = np.array(ours.bits)
        assert set(bits.tolist()) == {0.0, 1.0}
        assert int((bits == 0).sum()) == ev.opp_rows == theirs.rows and set(theirs.bits) == {1.0}
        plain_ours, plain_theirs = Probe(-0.05), Probe(0.05)
        OM.OppSearchPlayer(OM.OppModelEvaluator(plain_ours, plain_theirs), cfg, max_searches=1).act(g)
        assert set(plain_ours.bits) == {1.0} and set(plain_theirs.bits) == {1.0}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
