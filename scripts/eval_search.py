from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import search as S
from catan.evaluate import bot_policy, play_match


def sample_positions(evaluator: S.MLXEvaluator, n: int, seed: int, config: E.Config) -> list[E.Game]:
    rng = np.random.default_rng(seed)
    policy = evaluator.policy(greedy=False)
    out: list[E.Game] = []
    k = 0
    while len(out) < n:
        g = E.Game(seed=seed * 1000 + k, config=config)
        k += 1
        g.auto_forced()
        while not g.over and len(out) < n:
            if rng.random() < 0.05:
                out.append(g.clone())
            obs, mask = g.obs(version=evaluator.obs_version)[None], g.legal()[None]
            a = int(policy(None, obs, mask, np.array([0]))[0])
            g.apply(a)
            g.auto_forced()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/v1_gnn", help="run dir; its latest checkpoint is used")
    ap.add_argument("--ckpt", default="", help="checkpoint path (overrides --run)")
    ap.add_argument("--sims", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--opponents", nargs="+", default=["raw", "greedy"], choices=["raw", "greedy", "random"])
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--env-threads", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="search threads")
    ap.add_argument("--gumbel", type=int, default=1)
    ap.add_argument("--gumbel-m", type=int, default=16)
    ap.add_argument("--gumbel-scale", type=float, default=1.0)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--dets", type=int, default=4)
    ap.add_argument("--pending", type=int, default=16)
    ap.add_argument("--chance-sampled", type=int, default=0)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.0)
    ap.add_argument("--raw-sample", action="store_true", help="raw policy samples instead of argmax")
    ap.add_argument("--dice-mode", type=int, default=1, help="0 2d6, 1 balanced (Colonist), 2 random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latency", type=int, default=0, help="also time N single searches per budget")
    ap.add_argument("--latency-only", action="store_true",
                    help="only time single searches: every budget back to back on each of --latency positions")
    ap.add_argument("--baseline", action="store_true", help="also play the raw policy itself")
    ap.add_argument("--out", default="", help="append one JSON line per match here")
    args = ap.parse_args()

    ckpt = args.ckpt or S.latest_checkpoint(args.run)
    with open(ckpt + ".json") as f:
        meta = json.load(f)
    evaluator = S.load_evaluator(ckpt)
    raw = evaluator.policy(greedy=not args.raw_sample)
    env_cfg = E.Config(dice_mode=args.dice_mode)
    print(f"checkpoint {ckpt} (iter {meta.get('iter')}, {meta.get('params')} params)")
    opponents = {"raw": raw, "greedy": bot_policy(E.BOT_GREEDY), "random": bot_policy(E.BOT_RANDOM)}

    def record(row: dict):
        line = json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(line, flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(line + "\n")

    def make_cfg(sims: int) -> S.SearchConfig:
        return S.SearchConfig(
            sims=sims, gumbel=args.gumbel, gumbel_m=args.gumbel_m, gumbel_scale=args.gumbel_scale,
            c_puct=args.c_puct, dets=args.dets, pending=args.pending, threads=args.threads,
            chance_sampled=args.chance_sampled, dirichlet_alpha=args.dirichlet_alpha, seed=args.seed,
        )

    if args.latency_only:
        positions = sample_positions(evaluator, args.latency or 16, args.seed + 1, env_cfg)
        players = {s: S.SearchPlayer(evaluator, make_cfg(s), max_searches=1) for s in args.sims}
        for p in players.values():
            p.act(positions[0])
        times: dict[int, list[float]] = {s: [] for s in args.sims}
        for g in positions:
            for s, p in players.items():
                t = time.perf_counter()
                p.act(g)
                times[s].append(time.perf_counter() - t)
        for s, ts in times.items():
            ts = np.array(ts)
            print(f"single search {s} sims (pending {args.pending}): median {np.median(ts) * 1e3:.0f} ms, "
                  f"p90 {np.percentile(ts, 90) * 1e3:.0f} ms, max {ts.max() * 1e3:.0f} ms over {len(ts)} positions")
            record({"ckpt": ckpt, "player": f"search{s}", "pending": args.pending, "latency_positions": len(ts),
                    "single_search_ms_median": float(np.median(ts) * 1e3),
                    "single_search_ms_p90": float(np.percentile(ts, 90) * 1e3), "single_search_ms_max": float(ts.max() * 1e3)})
        return

    if args.baseline:
        for name in args.opponents:
            if name == "raw":
                continue
            t = time.time()
            res = play_match(raw, opponents[name], args.games, num_envs=args.num_envs, seed=args.seed,
                             threads=args.env_threads, config=env_cfg, obs_version=evaluator.obs_version)
            lo, hi = res.wilson()
            print(f"raw vs {name}: {res}  [{time.time() - t:.0f}s]")
            record({"ckpt": ckpt, "iter": meta.get("iter"), "player": "raw", "opponent": name, "games": res.games,
                    "win_rate": res.win_rate_a, "ci": [lo, hi], "wins": res.wins_a, "draws": res.draws})

    for sims in args.sims:
        cfg = make_cfg(sims)
        player = S.SearchPlayer(evaluator, cfg, max_searches=args.num_envs)
        for name in args.opponents:
            player.reset_stats()
            t = time.time()
            res = play_match(player, opponents[name], args.games, num_envs=args.num_envs, seed=args.seed,
                             threads=args.env_threads, config=env_cfg, obs_version=evaluator.obs_version)
            wall = time.time() - t
            lo, hi = res.wilson()
            sm = player.summary()
            elo = -400 * np.log10(1 / min(max(res.win_rate_a, 1e-3), 1 - 1e-3) - 1)
            print(f"search({sims}) vs {name}: {res}  Elo {elo:+.0f}  [{wall:.0f}s]")
            print(f"    {sm['sims_per_s']:.0f} sims/s, {sm['rows_per_s']:.0f} net rows/s, "
                  f"{sm['moves']} search moves, batch latency {sm['batch_latency_mean_s']:.2f}s "
                  f"(p90 {sm['batch_latency_p90_s']:.2f}s, {sm['moves'] / max(1, len(player.batch_wall)):.0f} moves/batch), "
                  f"GPU share {100 * sm['eval_frac']:.0f}%")
            record({"ckpt": ckpt, "iter": meta.get("iter"), "player": f"search{sims}", "opponent": name,
                    "config": vars(cfg) if hasattr(cfg, "__dict__") else {}, "games": res.games,
                    "win_rate": res.win_rate_a, "ci": [lo, hi], "elo": elo, "wins": res.wins_a, "draws": res.draws,
                    "wins_first": res.wins_a_first, "games_first": res.games_a_first, "mean_turns": res.mean_turns,
                    "wall_s": wall, **sm})
        if args.latency:
            positions = sample_positions(evaluator, args.latency, args.seed + 1, env_cfg)
            times, stats = [], []
            player.act(positions[0])
            for g in positions:
                t = time.perf_counter()
                r = player.act(g, return_result=True)
                times.append(time.perf_counter() - t)
                stats.append(r)
            times = np.array(times)
            nodes = np.mean([s["nodes"] for s in stats])
            depth = np.mean([s["mean_depth"] for s in stats])
            print(f"    single search ({sims} sims, pending {args.pending}): median {np.median(times) * 1e3:.0f} ms, "
                  f"p90 {np.percentile(times, 90) * 1e3:.0f} ms, max {times.max() * 1e3:.0f} ms; "
                  f"{nodes:.0f} nodes, mean depth {depth:.1f}")
            record({"ckpt": ckpt, "player": f"search{sims}", "single_search_ms_median": float(np.median(times) * 1e3),
                    "single_search_ms_p90": float(np.percentile(times, 90) * 1e3), "nodes": float(nodes),
                    "mean_depth": float(depth)})


if __name__ == "__main__":
    main()
