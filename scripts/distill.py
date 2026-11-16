from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from catan import audit as A
from catan import distill as D
from catan import engine as E
from catan import search as S
from catan import tournament as T


def log(msg: str):
    print(msg, flush=True)


def cmd_label(args):
    types = D.parse_types(args.types)
    ckpt = D.resolve_checkpoint(args.ckpt)
    ident = D.checkpoint_info(ckpt)
    out = Path(args.out) if args.out else D.DEFAULT_DIR / f"{D.checkpoint_name(ckpt)}_{D.types_tag(types)}_{args.sims}"
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["ckpt"]["sha256"] != ident["sha256"] and not args.force:
            raise SystemExit(f"{out} holds labels of {meta['ckpt']['path']} ({meta['ckpt']['sha256']}), not "
                             f"{ident['path']} ({ident['sha256']}); pass another --out, or --force to mix them")
    else:
        out.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({"format": D.LABEL_FORMAT, "version": D.VERSION, "ckpt": ident,
                                         "created": D.now()}, indent=1))
    shards = D.shard_files(out)
    have = 0
    for p in shards:
        with np.load(p) as z:
            have += len(z["action"])
    nxt = int(shards[-1].stem.split("_")[1]) + 1 if shards else 0
    ev = S.load_evaluator(str(ckpt))
    env_cfg = E.Config(dice_mode=args.dice_mode)
    log(f"checkpoint {ident['path']} (iter {ident['iter']}, obs v{ev.obs_version}); types {', '.join(types)}; "
        f"{args.sims} sims; {have} positions in {out} ({len(shards)} shards), target {args.positions}")
    t_all = time.perf_counter()
    while have < args.positions:
        n = min(args.shard_size, args.positions - have)
        seed = D.derive_seed("label", args.seed, nxt)
        t0 = time.perf_counter()
        games = max(16, math.ceil(n * args.games_per_position))
        opp_spec, opp_frac = getattr(args, "opponent", ""), getattr(args, "opponent_frac", 0.0)
        opponent = None
        if opp_spec and opp_frac > 0:
            opponent = T.load_contestant(opp_spec).policy(args.num_envs, D.derive_seed("label-opponent", seed))
        rows, info = D.sample_positions(ev, types, n, games, seed=seed, config=env_cfg, num_envs=args.num_envs,
                                        threads=args.env_threads, alloc=args.alloc, log=log, opponent=opponent,
                                        opponent_frac=opp_frac)
        t_sample = time.perf_counter() - t0
        if not rows:
            raise SystemExit(f"{games} self-play games produced no decisions of {', '.join(types)}")
        cfg = D.search_config(args.sims, seed, ev.obs_version, gumbel_m=args.gumbel_m, c_puct=args.c_puct,
                              dets=args.dets, pending=args.pending, threads=args.threads)
        arrays, games_, timing = D.label_rows(ev, rows, cfg, config=env_cfg, batch=args.batch, log=log)
        k = len(arrays["action"])
        sidecar = {
            "format": D.LABEL_FORMAT, "version": D.VERSION, "shard": nxt, "n": k, "ckpt": ident,
            "types": list(types), "dice_mode": args.dice_mode, "seed": seed, "search": asdict(cfg),
            "opponent": {"spec": opp_spec, "frac": opp_frac} if opponent is not None else None,
            "sampling": info, "created": D.now(), "commit": D.git_commit(),
            "timing": {"sample_s": round(t_sample, 1), **timing, "wall_s": round(time.perf_counter() - t0, 1)},
            "examples": D.shard_examples(games_, arrays, args.examples),
        }
        path = D.write_shard(out, nxt, arrays, sidecar)
        have += k
        nxt += 1
        counts = ", ".join(f"{t} {info['types'][t]['kept']}/{info['types'][t]['population']}" for t in types)
        log(f"wrote {path.name}: {k} positions ({counts}) from {info['games']} games; {timing['sims_per_s']} sims/s, "
            f"{time.perf_counter() - t0:.0f}s; {have}/{args.positions}")
    lab, _ = D.load_labels([out])
    print()
    print(D.label_summary_markdown(D.label_summary(lab, args.tau), args.tau))
    log(f"{len(lab['action'])} positions in {out} [{(time.perf_counter() - t_all) / 60:.1f} min this run]")


def compact(row: dict) -> dict:
    return {k: compact(v) if isinstance(v, dict) else (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}


def cmd_finetune(args):
    cfg = D.FinetuneConfig(**{f.name: getattr(args, f.name) for f in fields(D.FinetuneConfig)})
    t_start = time.perf_counter()
    lab, metas = D.load_labels(args.labels)
    label_ckpts = {m["ckpt"]["sha256"]: m["ckpt"] for m in metas}
    if args.ckpt:
        ckpt = D.resolve_checkpoint(args.ckpt)
    elif len(label_ckpts) == 1:
        ckpt = D.resolve_checkpoint(next(iter(label_ckpts.values()))["path"])
    else:
        raise SystemExit("labels come from several checkpoints; pass --ckpt")
    ident = D.checkpoint_info(ckpt)
    model, info = D.load_model(ckpt)
    version = 2
    types = tuple(D.TYPES[t] for t in sorted(set(lab["type"].tolist())))
    tag = args.tag or D.types_tag(types)
    out = Path(args.out).resolve() if args.out else D.default_output(ckpt, tag)
    if not out.name.endswith(".safetensors"):
        out = out.with_name(out.name + ".safetensors")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite or another --tag / --out")
    if out.parent == ckpt.parent and D.run_is_live(ckpt.parent) and not args.force:
        raise SystemExit(f"{ckpt.parent} looks like a live run (recent metrics.jsonl / train.log); its directory is "
                         "read-only for this tool: pass --out elsewhere (or --force)")
    dice = {m.get("dice_mode", 1) for m in metas}
    env_cfg = E.Config(dice_mode=dice.pop() if len(dice) == 1 else 1)
    log(f"checkpoint {ident['path']} ({info['kind']}, iter {ident['iter']}); "
        f"{len(lab['action'])} labeled positions from {len(metas)} shards ({', '.join(types)}) -> {D._rel(out)}")

    obs = lab["obs"]
    if any(m["ckpt"]["obs_version"] != version for m in metas):
        log(f"  re-encoding observations from the stored states for obs v{version}")
        obs = np.stack([A.game_from_state(s, env_cfg).obs(version=version) for s in lab["state"]]).astype(np.float16)
    ev = D.raw_evaluator(model)
    logits0, value0 = A.net_forward(ev, obs)
    mask = lab["mask"].astype(bool)
    if set(label_ckpts) == {ident["sha256"]}:
        diff = np.abs(np.where(mask, logits0 - lab["logits"], 0.0)).max()
        log(f"  labels were made with this checkpoint (max |logit difference| {diff:.2e})")
        if diff > 0.05:
            raise SystemExit("recomputed logits disagree with the stored ones; is the label checkpoint the same file?")
    else:
        log("  labels come from another checkpoint: targets use this net's logits with the label search's Q")
    q_raw = np.where(lab["visits"] > 0, lab["q"].astype(np.float64), np.nan)
    qc = D.completed_q(q_raw, lab["visits"], lab["logits"], mask, lab["root_value"], fill=cfg.fill)
    raw0 = np.where(mask, logits0, -np.inf).argmax(1)
    target = D.make_targets(cfg.target, logits0, qc, mask, cfg.tau, policy=lab["policy"], action=lab["action"])
    keep = D.confident(qc, lab["action"], raw0, cfg.min_gap, cfg.drop_agree)
    is_val = D.split_by_game(lab["gkey"], cfg.val_frac, cfg.seed)

    def subset(sel):
        return {"obs": obs[sel], "mask": mask[sel], "target": target[sel].astype(np.float32),
                "value0": value0[sel].astype(np.float32), "action": lab["action"][sel].astype(np.int64),
                "raw_action": raw0[sel], "q": qc[sel], "visits": lab["visits"][sel], "type": lab["type"][sel],
                "logits0": logits0[sel]}

    train, val = subset(keep & ~is_val), subset(keep & is_val)
    log(f"  {int(keep.sum())} positions used (min_gap {cfg.min_gap}, drop_agree {cfg.drop_agree}); "
        f"{len(train['target'])} train / {len(val['target'])} validation, split by game")
    if not len(train["target"]):
        raise SystemExit("no training positions left")

    exclude = () if args.anchor_include_targets else types
    anchor_seed = D.derive_seed("anchor", args.anchor_seed)
    cache = Path(args.labels[0]) / (f"anchor_{ident['sha256'][:12]}_{D.types_tag(exclude) if exclude else 'all'}_"
                                    f"{args.anchor_positions}_{args.anchor_games}_s{args.anchor_seed}.npz")
    anchor_info: dict = {"positions": args.anchor_positions, "games": args.anchor_games, "seed": args.anchor_seed,
                         "exclude": list(exclude), "cache": D._rel(cache)}
    an = None
    if cfg.anchor_coef or cfg.value_coef:
        if cache.exists():
            with np.load(cache) as z:
                an = {k: z[k] for k in z.files}
            log(f"  anchor: {len(an['obs'])} positions from {D._rel(cache)}")
        else:
            t = time.perf_counter()
            an, ainfo = D.sample_anchor(ev, exclude, args.anchor_positions, args.anchor_games, seed=anchor_seed,
                                        config=env_cfg, num_envs=args.num_envs, threads=args.env_threads, log=log)
            tmp = cache.with_name(cache.name + ".tmp")
            with open(tmp, "wb") as f:
                np.savez_compressed(f, **an)
            os.replace(tmp, cache)
            anchor_info["sampling"] = ainfo
            log(f"  anchor: {len(an['obs'])} of {ainfo['population']} self-play decisions outside "
                f"{', '.join(exclude) or 'nothing'} from {args.anchor_games} games [{time.perf_counter() - t:.0f}s]")
        a_logits0, a_value0 = A.net_forward(ev, an["obs"])
        a_val = D.split_by_game(an["game"].astype(np.int64), cfg.val_frac, cfg.seed + 1)
        anchor = {"obs": an["obs"][~a_val], "mask": an["mask"][~a_val].astype(bool),
                  "logits0": a_logits0[~a_val].astype(np.float32), "value0": a_value0[~a_val].astype(np.float32)}
        anchor_val = {"obs": an["obs"][a_val], "mask": an["mask"][a_val].astype(bool),
                      "logits0": a_logits0[a_val].astype(np.float32), "value0": a_value0[a_val].astype(np.float32)}
        anchor_info.update(n_train=int((~a_val).sum()), n_val=int(a_val.sum()))
    else:
        anchor = anchor_val = None

    log(f"  fine-tuning: target {cfg.target} tau {cfg.tau:g} (fill {cfg.fill}), anchor_coef {cfg.anchor_coef:g}, "
        f"value_coef {cfg.value_coef:g}{' (value head frozen)' if cfg.freeze_value else ''}, lr {cfg.lr:g} "
        f"(warmup {cfg.warmup}), "
        f"{cfg.epochs} epochs of batch {cfg.batch} + {cfg.anchor_batch if anchor else 0} anchor")
    res = D.finetune(model, train, anchor, cfg, val=val if len(val["target"]) else None,
                     anchor_val=anchor_val, log=log)
    hist = res["history"]
    before, after = hist[0], hist[res["best_epoch"]]
    by_type = []
    if len(val["target"]):
        lg1, v1 = A.net_forward(D.raw_evaluator(model), val["obs"])
        for t in sorted(set(val["type"].tolist())):
            sel = val["type"] == t
            d = {k: x[sel] for k, x in val.items()}
            b = D.fit_from_outputs(val["logits0"][sel], val["value0"][sel], d)
            a = D.fit_from_outputs(lg1[sel], v1[sel], d)
            by_type.append({"type": D.TYPES[t], "n": int(sel.sum()), "before": compact(b), "after": compact(a)})
    prov = {
        "base": ident,
        "labels": [D._rel(Path(d)) for d in args.labels],
        "label_ckpts": list(label_ckpts.values()),
        "types": list(types),
        "n_labels": int(len(lab["action"])),
        "n_used": int(keep.sum()),
        "n_train": int(len(train["target"])),
        "n_val": int(len(val["target"])),
        "config": asdict(cfg),
        "optimizer": "adam (bias-corrected), betas 0.9/0.999, linear warmup",
        "anchor": anchor_info,
        "steps": res["steps"],
        "best_epoch": res["best_epoch"],
        "before": compact(before),
        "after": compact(after),
        "by_type": by_type,
        "history": [compact(r) for r in hist],
        "created": D.now(),
        "commit": D.git_commit(),
        "wall_s": round(time.perf_counter() - t_start, 1),
    }
    meta = {"distill": prov}
    out.parent.mkdir(parents=True, exist_ok=True)
    D.save_checkpoint(model, out, info, meta)
    check = S.load_evaluator(str(out))
    log(f"saved {D._rel(out)} (+ .json); kept epoch {res['best_epoch']} of {cfg.epochs} ({res['steps']} steps, "
        f"{res['wall_s']:.0f}s); load_evaluator ok (obs v{check.obs_version})")
    for name, row in (("before", before), ("after", after)):
        msg = f"  {name:6s}"
        if "val" in row:
            v = row["val"]
            msg += (f" validation: KL(target||pi) {v['kl_target']:.4f}, argmax = search "
                    f"{100 * v['agree_search']:.1f}%, = original {100 * v['agree_raw']:.1f}%, "
                    f"pi(search) {v['p_search']:.3f}, Qc regret {v['q_regret']:+.4f}")
        if "anchor_val" in row:
            a = row["anchor_val"]
            msg += (f" | held-out anchor: KL(pi0||pi) {a['kl']:.4f} (p99 {a['kl_p99']:.3f}), argmax changed "
                    f"{100 * a['changed']:.2f}%, |dv| {a['value_abs']:.4f}")
        log(msg)
    for r in by_type:
        b, a = r["before"], r["after"]
        log(f"  validation {r['type']} (n {r['n']}): KL(target||pi) {b['kl_target']:.4f} -> {a['kl_target']:.4f}, "
            f"argmax = search {100 * b['agree_search']:.1f}% -> {100 * a['agree_search']:.1f}%, argmax changed vs "
            f"original {100 * (1 - a['agree_raw']):.1f}%, pi(search) {b['p_search']:.3f} -> {a['p_search']:.3f}")


def cmd_eval(args):
    t_start = time.perf_counter()
    ft = D.resolve_checkpoint(args.ckpt)
    ft_info = json.loads(Path(str(ft) + ".json").read_text())
    dist = ft_info.get("distill") or {}
    if not args.base and not dist:
        raise SystemExit(f"{ft} has no distill provenance; pass --base")
    base = D.resolve_checkpoint(args.base or dist["base"]["path"])
    types = D.parse_types(args.types) if args.types else tuple(dist.get("types", ()))
    ev_ft, ev_base = S.load_evaluator(str(ft)), S.load_evaluator(str(base))
    env_cfg = E.Config(dice_mode=args.dice_mode)
    out = Path(args.out) if args.out else D.DEFAULT_DIR / "evals" / f"{D.checkpoint_name(ft)}_s{args.seed}.json"
    report: dict = {"format": D.EVAL_FORMAT, "version": D.VERSION, "header": {
        "ft": D.checkpoint_info(ft), "base": D.checkpoint_info(base), "types": list(types), "dice_mode": args.dice_mode,
        "seed": args.seed, "created": D.now(), "commit": D.git_commit(),
        "distill": ({k: dist.get(k) for k in ("labels", "types", "n_train", "config", "steps", "best_epoch")}
                    if dist else None),
    }}
    if args.games:
        t = time.perf_counter()
        res = D.head_to_head(ev_ft, ev_base, args.games, num_envs=args.num_envs,
                             seed=D.derive_seed("eval-raw", args.seed), config=env_cfg, threads=args.env_threads)
        report["raw"] = {**D.match_row(res), "wall_s": round(time.perf_counter() - t, 1)}
        log(f"raw fine-tuned vs raw original: {res} [{time.perf_counter() - t:.0f}s]")
    if args.search_sims and args.search_games:
        t = time.perf_counter()
        res, speed = D.search_match(ev_ft, ev_base, args.search_sims, args.search_games, num_envs=args.search_envs,
                                    seed=D.derive_seed("eval-search", args.seed), config=env_cfg,
                                    threads=args.env_threads, search_threads=args.search_threads)
        report["search"] = {**D.match_row(res), "sims": args.search_sims, "speed": speed,
                            "wall_s": round(time.perf_counter() - t, 1)}
        log(f"search {args.search_sims} fine-tuned vs search {args.search_sims} original: {res} "
            f"[{time.perf_counter() - t:.0f}s]")
    if args.audit_positions and types:
        t = time.perf_counter()
        judge = ev_base if args.judge == "base" else ev_ft
        sl = D.audit_slice(judge, ev_base, ev_ft, types, args.audit_positions, sims=args.audit_sims,
                           games=max(16, math.ceil(args.audit_positions * args.games_per_position)), seed=args.seed,
                           config=env_cfg, num_envs=args.num_envs, threads=args.env_threads, batch=args.batch,
                           search_threads=args.search_threads, log=log)
        report["slice"] = {"n": len(sl["records"]), "sims": args.audit_sims, "judge": args.judge,
                           "duels": sl["info"].get("duels", 0), "summary": D.slice_summary(sl["records"]),
                           "info": sl["info"], "records": sl["records"], "wall_s": round(time.perf_counter() - t, 1)}
    report["header"]["wall_s"] = round(time.perf_counter() - t_start, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(A.jsonable(report), indent=1, allow_nan=False))
    os.replace(tmp, out)
    md = D.eval_markdown(report)
    out.with_suffix(".md").write_text(md)
    print()
    print(md)
    log(f"wrote {D._rel(out)} and {D._rel(out.with_suffix('.md'))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    lb = sub.add_parser("label", help="deep-search positions of chosen decision types into npz shards")
    lb.add_argument("--ckpt", required=True, help="checkpoint file, or a run dir (its latest checkpoint)")
    lb.add_argument("--types", default="setup_settle,setup_road",
                    help=f"comma-separated decision types: {', '.join(D.TYPES)}; alias setup")
    lb.add_argument("--positions", type=int, default=2000, help="total positions wanted in the output directory")
    lb.add_argument("--sims", type=int, default=2048)
    lb.add_argument("--out", default="", help="label directory (default runs/distill/<run>_<ckpt>_<types>_<sims>)")
    lb.add_argument("--shard-size", type=int, default=512)
    lb.add_argument("--games-per-position", type=float, default=0.5,
                    help="self-play games per kept position (more games: fewer positions per board)")
    lb.add_argument("--alloc", choices=["equal", "prop"], default="equal", help="positions per type")
    lb.add_argument("--batch", type=int, default=128, help="searches run in lockstep")
    lb.add_argument("--threads", type=int, default=2, help="search tree threads")
    lb.add_argument("--gumbel-m", type=int, default=16)
    lb.add_argument("--c-puct", type=float, default=1.5)
    lb.add_argument("--dets", type=int, default=4)
    lb.add_argument("--pending", type=int, default=16)
    lb.add_argument("--dice-mode", type=int, default=1, help="0 2d6, 1 balanced (Colonist), 2 random per game")
    lb.add_argument("--num-envs", type=int, default=256, help="self-play envs")
    lb.add_argument("--env-threads", type=int, default=4)
    lb.add_argument("--seed", type=int, default=0)
    lb.add_argument("--examples", type=int, default=8, help="largest-gap examples (full states) per shard sidecar")
    lb.add_argument("--tau", type=float, default=0.04, help="temperature for the summary table only")
    lb.add_argument("--force", action="store_true", help="append to labels of another checkpoint")
    lb.add_argument("--opponent", default="", help="tournament spec (e.g. search:<ckpt>?sims=256) some self-play games face")
    lb.add_argument("--opponent-frac", dest="opponent_frac", type=float, default=0.0,
                    help="share of the games played against --opponent (the net's positions only)")
    lb.set_defaults(fn=cmd_label)

    ft = sub.add_parser("finetune", help="fine-tune on labeled shards, anchored elsewhere")
    ft.add_argument("--labels", nargs="+", required=True, help="label directories")
    ft.add_argument("--ckpt", default="", help="checkpoint to fine-tune (default: the labels' checkpoint)")
    ft.add_argument("--out", default="", help="output checkpoint (default <ckpt>_ft-<tag>.safetensors next to it)")
    ft.add_argument("--tag", default="", help="output tag (default from the label types, e.g. setup)")
    ft.add_argument("--overwrite", action="store_true")
    ft.add_argument("--force", action="store_true", help="write next to a checkpoint of a live run")
    defaults = D.FinetuneConfig()
    ft.add_argument("--tau", type=float, default=defaults.tau, help="target temperature on Q")
    ft.add_argument("--fill", choices=["mix", "value"], default=defaults.fill,
                    help="completed Q for unvisited legal actions: mctx mixed value, or the root value")
    ft.add_argument("--target", choices=["soft", "improved", "onehot"], default=defaults.target)
    ft.add_argument("--min-gap", dest="min_gap", type=float, default=defaults.min_gap,
                    help="keep disagreements only where Qc(search) - Qc(raw argmax) >= this")
    ft.add_argument("--drop-agree", dest="drop_agree", action="store_true", help="with --min-gap, drop agreements too")
    ft.add_argument("--anchor-coef", dest="anchor_coef", type=float, default=defaults.anchor_coef)
    ft.add_argument("--value-coef", dest="value_coef", type=float, default=defaults.value_coef)
    ft.add_argument("--no-freeze-value", dest="freeze_value", action="store_false",
                    help="let the value head's own weights train (the value term still anchors its output)")
    ft.add_argument("--lr", type=float, default=defaults.lr)
    ft.add_argument("--warmup", type=int, default=defaults.warmup, help="steps of linear learning-rate warmup")
    ft.add_argument("--epochs", type=int, default=defaults.epochs)
    ft.add_argument("--batch", type=int, default=defaults.batch)
    ft.add_argument("--anchor-batch", dest="anchor_batch", type=int, default=defaults.anchor_batch)
    ft.add_argument("--max-grad-norm", dest="max_grad_norm", type=float, default=defaults.max_grad_norm)
    ft.add_argument("--val-frac", dest="val_frac", type=float, default=defaults.val_frac)
    ft.add_argument("--select", choices=["best", "last"], default=defaults.select)
    ft.add_argument("--select-on", dest="select_on", choices=["objective", "regret"], default=defaults.select_on,
                    help="validation criterion for --select best: the held-out loss, or the argmax's completed-Q regret")
    ft.add_argument("--seed", type=int, default=defaults.seed)
    ft.add_argument("--anchor-positions", type=int, default=65536)
    ft.add_argument("--anchor-games", type=int, default=1024)
    ft.add_argument("--anchor-seed", type=int, default=0)
    ft.add_argument("--anchor-include-targets", action="store_true",
                    help="anchor on the target types too (default: only on the other decisions)")
    ft.add_argument("--num-envs", type=int, default=256, help="anchor self-play envs")
    ft.add_argument("--env-threads", type=int, default=4)
    ft.set_defaults(fn=cmd_finetune)

    ev = sub.add_parser("eval", help="fine-tuned vs original: matches and an audit slice")
    ev.add_argument("--ckpt", required=True, help="fine-tuned checkpoint")
    ev.add_argument("--base", default="", help="original checkpoint (default: from the provenance)")
    ev.add_argument("--games", type=int, default=400, help="raw vs raw games (0 skips)")
    ev.add_argument("--num-envs", type=int, default=200)
    ev.add_argument("--env-threads", type=int, default=4)
    ev.add_argument("--search-sims", type=int, default=0, help="also play search vs search at this budget")
    ev.add_argument("--search-games", type=int, default=100)
    ev.add_argument("--search-envs", type=int, default=64)
    ev.add_argument("--search-threads", type=int, default=2)
    ev.add_argument("--audit-positions", type=int, default=400, help="audit slice size (0 skips)")
    ev.add_argument("--audit-sims", type=int, default=1024)
    ev.add_argument("--games-per-position", type=float, default=0.5)
    ev.add_argument("--judge", choices=["base", "ft"], default="base", help="net whose search judges the slice")
    ev.add_argument("--types", default="", help="slice types (default: the fine-tune's)")
    ev.add_argument("--batch", type=int, default=128)
    ev.add_argument("--dice-mode", type=int, default=1)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--out", default="", help="report path (default runs/distill/evals/<run>_<ckpt>_s<seed>.json)")
    ev.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
