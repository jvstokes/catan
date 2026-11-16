from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, fields

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import audit as A
from catan import distill as D
from catan import engine as E
from catan import rollout as R
from catan import valuefit as V
from catan.search import load_evaluator
from catan.tournament import env_phases

GROUPS = {"setup": 300, "post_setup": 300, "early": 300, "mid": 200}


def mc_positions(ev, cfg: V.ValueFitConfig, seed: int, games: int = 1200) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    env = E.VecEnv(games, seed=seed, threads=cfg.threads, obs_version=ev.obs_version)
    obs, mask, _ = env.reset()
    seen_main = np.zeros(games, bool)
    pick = {g: {"obs": [], "state": []} for g in GROUPS}
    want = {"setup": 0.05, "post_setup": 0.4, "early": 0.02, "mid": 0.01}
    active = np.ones(games, bool)
    while active.any():
        idx = np.flatnonzero(active)
        logits, _ = A.net_forward(ev, obs[idx])
        m = mask[idx].astype(bool)
        lg = np.where(m, logits, -np.inf)
        ph = A.phases_from_masks(m)
        unknown = np.flatnonzero(ph < 0)
        if len(unknown):
            ph[unknown] = env_phases(env, idx[unknown])
        setup = ph <= 1
        turn = env.turn[idx]
        first = ~setup & ~seen_main[idx]
        member = {"setup": setup, "post_setup": first, "early": ~setup & ~first & (turn >= 1) & (turn <= 10),
                  "mid": ~setup & (turn >= 30) & (turn <= 50)}
        for g, sel in member.items():
            take = np.flatnonzero(sel & (rng.random(len(idx)) < want[g]))
            if len(take):
                pick[g]["obs"].append(obs[idx[take]].astype(np.float16))
                pick[g]["state"].append(env.get_flat_states(idx[take]))
        seen_main[idx[~setup]] = True
        explore = rng.random(len(idx)) < np.where(setup, cfg.eps_setup, cfg.eps)
        acts = lg.argmax(1)
        if explore.any():
            acts[explore] = (lg[explore] + rng.gumbel(size=(int(explore.sum()), lg.shape[1]))).argmax(1)
        actions = mask.argmax(1).astype(np.int32)
        actions[idx] = acts
        obs, mask, _, done, _ = env.step(actions)
        active &= ~done.astype(bool)
    env.close()
    out = {}
    for g, n in GROUPS.items():
        o, s = np.concatenate(pick[g]["obs"]), np.concatenate(pick[g]["state"])
        j = rng.permutation(len(o))[:n]
        out[g] = {"obs": o[j], "state": s[j]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--val-games", type=int, default=2048)
    ap.add_argument("--mc-rollouts", type=int, default=96)
    ap.add_argument("--val-rows", type=int, default=30000, help="held-out rows scored each iteration")
    defaults = V.ValueFitConfig()
    for f in fields(V.ValueFitConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=type(getattr(defaults, f.name)),
                        default=getattr(defaults, f.name))
    args = ap.parse_args()
    cfg = V.ValueFitConfig(**{f.name: getattr(args, f.name) for f in fields(V.ValueFitConfig)})

    out_dir = os.path.join("runs", "values", args.name)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = str(D.resolve_checkpoint(args.ckpt))
    behavior = load_evaluator(ckpt)
    model, info = D.load_model(ckpt)
    t0 = time.time()

    mc_path = os.path.join(out_dir, "mc_groups.npz")
    if os.path.exists(mc_path):
        z = np.load(mc_path)
        groups = {g: {k: z[f"{g}/{k}"] for k in ("obs", "state", "mc", "mc_var")} for g in GROUPS}
    else:
        groups = mc_positions(behavior, cfg, seed=D.derive_seed("value-mc", cfg.seed))
        for g, d in groups.items():
            mc, _ = R.rollout_values(behavior, d["state"], args.mc_rollouts, num_envs=cfg.num_envs,
                                     seed=D.derive_seed("value-mc-rollouts", cfg.seed, g), threads=cfg.threads)
            d["mc"], d["mc_var"] = mc, (1 - mc ** 2) / args.mc_rollouts
            print(f"MC group {g}: {len(mc)} positions, mean {mc.mean():+.3f} [{time.time() - t0:.0f}s]", flush=True)
        np.savez(mc_path, **{f"{g}/{k}": v for g, d in groups.items() for k, v in d.items()})
    val = V.selfplay_rows(behavior, args.val_games, cfg, seed=D.derive_seed("value-val", cfg.seed),
                          game_offset=2_000_000_000)
    keep = np.random.default_rng(1).permutation(len(val["z"]))[: args.val_rows]
    val = {k: v[np.sort(keep)] for k, v in val.items()}
    print(f"validation: {len(val['z'])} rows from {args.val_games} games [{time.time() - t0:.0f}s]", flush=True)

    best = {"bce": None}
    hist_path = os.path.join(out_dir, "history.jsonl")
    out_ckpt = os.path.join(out_dir, "value.safetensors")

    def on_eval(it: int, row: dict):
        with open(hist_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        mc = " ".join(f"{g} {r['err_sd']:.3f}/{r['corr']:.3f}" for g, r in row["mc"].items())
        v = row["val"]
        train = f"train bce {row['bce']:.4f} kl {row['kl']:.4f} | " if "bce" in row else ""
        print(f"iter {it:3d} | {train}val bce {v['bce']:.4f} setup {v['bce_setup']:.4f} kl {v['kl']:.4f} "
              f"changed {100 * v['argmax_changed']:.2f}% | MC err sd/corr {mc} | {row['wall_s']:.0f}s", flush=True)
        if it and (best["bce"] is None or v["bce"] < best["bce"]):
            best.update(bce=v["bce"], iter=it)
            D.save_checkpoint(model, out_ckpt, info, {
                "value_fit": {"base": D.checkpoint_info(ckpt), "iter": it, "config": asdict(cfg), "val": v,
                              "mc": row["mc"], "commit": D.git_commit(), "created": D.now()}})

    V.fit_value(model, behavior, cfg, args.iters, val, groups, on_eval=on_eval)
    print(f"best iteration {best.get('iter')} (val bce {best['bce']}) -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
