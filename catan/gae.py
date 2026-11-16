from __future__ import annotations

import numpy as np


def two_player_gae(
    values: np.ndarray,
    players: np.ndarray,
    dones: np.ndarray,
    outcome: np.ndarray,
    last_value: np.ndarray,
    last_player: np.ndarray,
    gamma: float = 1.0,
    lam: float = 0.95,
    shaping: np.ndarray | None = None,
    outcome_other: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if outcome_other is None:
        outcome_other = -outcome
    T, N = values.shape
    ar = np.arange(N)
    next_value = np.zeros((N, 2), np.float64)
    next_adv = np.zeros((N, 2), np.float64)
    next_live = np.ones((N, 2), np.float64)
    pending_reward = np.zeros((N, 2), np.float64)
    next_phi = np.zeros((N, 2), np.float64)
    next_value[ar, last_player] = last_value
    next_value[ar, 1 - last_player] = -last_value
    if shaping is not None:
        next_phi[:] = np.nan
    adv = np.zeros((T, N), np.float64)
    for t in range(T - 1, -1, -1):
        p = players[t]
        q = 1 - p
        d = dones[t].astype(bool)
        v = values[t].astype(np.float64)
        phi = shaping[t].astype(np.float64) if shaping is not None else None
        live = np.where(d, 0.0, next_live[ar, p])
        reward = np.where(d, outcome[t], pending_reward[ar, p])
        if phi is not None:
            nphi = next_phi[ar, p]
            nphi = np.where(np.isnan(nphi), phi, nphi)
            reward = np.where(d, outcome[t] - phi, reward + gamma * live * nphi - phi)
        delta = reward + gamma * live * next_value[ar, p] - v
        a = delta + gamma * lam * live * next_adv[ar, p]
        adv[t] = a
        next_live[ar[d], q[d]] = 0.0
        next_adv[ar[d], q[d]] = 0.0
        next_value[ar[d], q[d]] = 0.0
        pending_reward[ar[d], q[d]] = outcome_other[t][d]
        if phi is not None:
            next_phi[ar[d], q[d]] = 0.0
        next_value[ar, p] = v
        next_adv[ar, p] = a
        next_live[ar, p] = 1.0
        pending_reward[ar, p] = 0.0
        if phi is not None:
            next_phi[ar, p] = phi
    returns = adv + values
    return adv.astype(np.float32), returns.astype(np.float32)


def two_player_gae_reference(values, players, dones, outcome, last_value, last_player, gamma=1.0, lam=0.95,
                             outcome_other=None):
    T, N = values.shape
    if outcome_other is None:
        outcome_other = -outcome
    adv = np.zeros((T, N))
    for i in range(N):
        games, cur = [], []
        for t in range(T):
            cur.append(t)
            if dones[t, i]:
                games.append((cur, True))
                cur = []
        if cur:
            games.append((cur, False))
        for steps, finished in games:
            if finished:
                tend = steps[-1]
                actor = players[tend, i]
                res = {actor: outcome[tend, i], 1 - actor: outcome_other[tend, i]}
            for p in (0, 1):
                chain = [t for t in steps if players[t, i] == p]
                if not chain:
                    continue
                if finished:
                    final_v, final_r = 0.0, res[p]
                else:
                    final_v = last_value[i] if last_player[i] == p else -last_value[i]
                    final_r = 0.0
                g = 0.0
                for k in range(len(chain) - 1, -1, -1):
                    t = chain[k]
                    if k == len(chain) - 1:
                        r, nv, live = final_r, final_v, 0.0 if finished else 1.0
                    else:
                        r, nv, live = 0.0, values[chain[k + 1], i], 1.0
                    delta = r + gamma * live * nv - values[t, i]
                    if k == len(chain) - 1:
                        g = delta
                    else:
                        g = delta + gamma * lam * g
                    adv[t, i] = g
    return adv
