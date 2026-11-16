from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import tournament as T


def player_spec(arg: str) -> str:
    if arg in T.REGISTRY or arg.startswith((T.CHECKPOINT_PREFIX, T.SEARCH_PREFIX)):
        return arg
    return T.CHECKPOINT_PREFIX + arg


def cap(arg: str) -> tuple[str, int]:
    key, sep, value = arg.rpartition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=N, got {arg!r}")
    return key, int(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="tournament name (runs/tournaments/<name>.json) or a .json path")
    ap.add_argument("--dir", default=str(T.DEFAULT_DIR), help="directory for tournament files")
    ap.add_argument("--players", nargs="*", default=[], type=player_spec, help="players to add")
    ap.add_argument("--games", type=int, help=f"target games per pairing (default {T.DEFAULTS['games']})")
    ap.add_argument("--cap", action="append", type=cap, default=[], metavar="KEY=N",
                    help="at most N games in pairings involving KEY (repeatable)")
    ap.add_argument("--seed", type=int, help=f"base seed of a new tournament (default {T.DEFAULTS['seed']})")
    ap.add_argument("--dice-mode", type=int, help="new tournaments: 0 2d6, 1 balanced (Colonist, default), 2 random")
    ap.add_argument("--anchor", help="player fixed at --anchor-elo (default greedy)")
    ap.add_argument("--anchor-elo", type=float, help=f"anchor rating (default {T.DEFAULTS['anchor_elo']:g})")
    ap.add_argument("--num-envs", type=int, default=200, help="games per chunk without a search player")
    ap.add_argument("--search-envs", type=int, default=128, help="games per chunk with a search player")
    ap.add_argument("--env-threads", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, help="start no new chunk after this long")
    ap.add_argument("--dry-run", action="store_true", help="show the games still to play and exit")
    ap.add_argument("--report", action="store_true", help="print the standings and exit")
    args = ap.parse_args(argv)

    path = T.tournament_path(args.name, args.dir)
    if args.report:
        print(T.report(T.load_tournament(path)))
        return 0
    if not path.exists() and not args.players:
        ap.error(f"{path} does not exist; give --players to create it")
    config = E.Config(dice_mode=args.dice_mode) if args.dice_mode is not None else None
    try:
        data = T.run_tournament(
            path, args.players, games=args.games, caps=dict(args.cap), seed=args.seed, config=config,
            anchor=args.anchor, anchor_elo=args.anchor_elo, num_envs=args.num_envs, search_envs=args.search_envs,
            threads=args.env_threads, max_minutes=args.max_minutes, dry_run=args.dry_run,
            argv=sys.argv if argv is None else argv,
        )
    except KeyboardInterrupt:
        print(f"\ninterrupted: finished chunks are saved in {path}; rerun the same command to resume", file=sys.stderr)
        return 130
    if not args.dry_run:
        print()
        print(T.report(data))
        print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
