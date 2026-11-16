import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from catan.gae import two_player_gae, two_player_gae_reference


def random_rollout(T, N, rng):
    players = np.zeros((T, N), np.int32)
    dones = np.zeros((T, N), bool)
    outcome = np.zeros((T, N), np.float32)
    for i in range(N):
        p = rng.integers(2)
        for t in range(T):
            players[t, i] = p
            if rng.random() < 0.05:
                dones[t, i] = True
                outcome[t, i] = rng.choice([1.0, -1.0, 0.0], p=[0.8, 0.1, 0.1])
                p = rng.integers(2)
            elif rng.random() < 0.4:
                p = 1 - p
    values = rng.normal(size=(T, N)).astype(np.float32)
    return values, players, dones, outcome, rng.normal(size=N), rng.integers(0, 2, size=N)


def test_matches_reference():
    rng = np.random.default_rng(0)
    for gamma, lam in [(1.0, 0.95), (0.99, 0.9), (1.0, 1.0), (0.97, 0.0)]:
        v, p, d, o, lv, lp = random_rollout(80, 40, rng)
        adv, ret = two_player_gae(v, p, d, o, lv, lp, gamma, lam)
        ref = two_player_gae_reference(v, p, d, o, lv, lp, gamma, lam)
        np.testing.assert_allclose(adv, ref, atol=1e-5)
        np.testing.assert_allclose(ret, adv + v, atol=1e-5)
        other = np.where(rng.random(o.shape) < 0.3, -1.0, -o).astype(np.float32)
        adv2, _ = two_player_gae(v, p, d, o, lv, lp, gamma, lam, outcome_other=other)
        ref2 = two_player_gae_reference(v, p, d, o, lv, lp, gamma, lam, outcome_other=other)
        np.testing.assert_allclose(adv2, ref2, atol=1e-5)


def test_shaping_telescopes():
    rng = np.random.default_rng(1)
    T, N = 60, 8
    v, p, d, o, lv, lp = random_rollout(T, N, rng)
    v[:] = 0
    lv[:] = 0
    phi = rng.normal(size=(T, N)).astype(np.float32)
    adv, _ = two_player_gae(v, p, d, o, lv, lp, 1.0, 1.0, shaping=phi)
    base, _ = two_player_gae(v, p, d, o, lv, lp, 1.0, 1.0)
    for i in range(N):
        t_end = [t for t in range(T) if d[t, i]]
        start = 0
        for te in t_end + [None]:
            steps = list(range(start, T if te is None else te + 1))
            for q in (0, 1):
                chain = [t for t in steps if p[t, i] == q]
                for k, t in enumerate(chain):
                    if te is not None:
                        expect = base[t, i] - phi[t, i]
                    else:
                        expect = base[t, i] + phi[chain[-1], i] - phi[t, i]
                    assert abs(adv[t, i] - expect) < 1e-4, (i, t)
            start = (te + 1) if te is not None else T


if __name__ == "__main__":
    test_matches_reference()
    test_shaping_telescopes()
    print("gae tests passed")
