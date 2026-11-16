from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import tournament as T


def simulate(true: dict[str, float], games: int, rng, draw_rate: float = 0.0) -> list[dict]:
    specs = list(true)
    out = []
    for i, a in enumerate(specs):
        for b in specs[i + 1 :]:
            p = T.expected_score(true[a], true[b])
            dr = min(draw_rate, 2 * min(p, 1 - p))
            wa, wb, d = rng.multinomial(games, [p - dr / 2, 1 - p - dr / 2, dr])
            out.append({"a": a, "b": b, "wins_a": int(wa), "wins_b": int(wb), "draws": int(d)})
    return out


def by_spec(ratings: dict) -> dict[str, dict]:
    return {row["spec"]: row for row in ratings["players"]}


def test_fit_recovers_known_ratings():
    true = {"anchor": 1000.0, "a": 1250.0, "b": 820.0, "c": 1500.0, "d": 600.0, "e": 1010.0}
    rng = np.random.default_rng(0)
    fit = T.fit_ratings(list(true), simulate(true, 2000, rng, draw_rate=0.05), "anchor")
    rows = by_spec(fit)
    assert rows["anchor"]["elo"] == 1000.0 and rows["anchor"]["se"] == 0.0 and rows["anchor"]["anchor"]
    for spec, elo in true.items():
        row = rows[spec]
        assert row["bound"] is None
        assert abs(row["elo"] - elo) < 15, (spec, row["elo"], elo)
        if spec != "anchor":
            assert abs(row["elo"] - elo) < 4 * row["se"], (spec, row)
            assert row["lo"] < row["elo"] < row["hi"]
    assert [row["spec"] for row in fit["players"]] == sorted(true, key=lambda s: -true[s])
    assert [row["rank"] for row in fit["players"]] == list(range(1, len(true) + 1))
    assert not fit["separated"] and not fit["notes"]


def test_fit_interval_coverage():
    true = {"anchor": 1000.0, "a": 1150.0, "b": 900.0, "c": 1300.0, "d": 1000.0}
    rng = np.random.default_rng(1)
    hits = trials = 0
    for _ in range(200):
        rows = by_spec(T.fit_ratings(list(true), simulate(true, 120, rng), "anchor"))
        for spec, elo in true.items():
            if spec == "anchor":
                continue
            trials += 1
            hits += rows[spec]["lo"] <= elo <= rows[spec]["hi"]
    assert 0.92 <= hits / trials <= 0.98, hits / trials


def test_fit_draws_and_prior():
    pairings = [{"a": "x", "b": "anchor", "wins_a": 60, "wins_b": 20, "draws": 20}]
    rows = by_spec(T.fit_ratings(["anchor", "x"], pairings, "anchor"))
    assert abs(rows["x"]["elo"] - (1000 + 400 * math.log10(0.7 / 0.3))) < 0.5, rows["x"]
    assert rows["x"]["wins"] == 60 and rows["x"]["draws"] == 20 and rows["x"]["losses"] == 20
    assert rows["x"]["score"] == 0.7 and rows["x"]["games"] == 100
    even = [{"a": "x", "b": "anchor", "wins_a": 0, "wins_b": 0, "draws": 50}]
    assert by_spec(T.fit_ratings(["anchor", "x"], even, "anchor"))["x"]["elo"] == 1000.0
    shifted = by_spec(T.fit_ratings(["anchor", "x"], pairings, "anchor", anchor_elo=1500))
    assert abs(shifted["x"]["elo"] - rows["x"]["elo"] - 500) < 1e-6


def test_fit_separation_bounds():
    true = {"anchor": 1000.0, "a": 1200.0, "b": 850.0}
    rng = np.random.default_rng(2)
    pairings = simulate(true, 400, rng)
    pairings += [{"a": "loser", "b": s, "wins_a": 0, "wins_b": 40, "draws": 0} for s in true]
    pairings += [{"a": "winner", "b": s, "wins_a": 30, "wins_b": 0, "draws": 0} for s in true]
    pairings += [{"a": "loser", "b": "winner", "wins_a": 0, "wins_b": 10, "draws": 0}]
    fit = T.fit_ratings(list(true) + ["loser", "winner"], pairings, "anchor")
    rows = by_spec(fit)
    lose, win = rows["loser"], rows["winner"]
    assert lose["bound"] == "upper" and lose["lo"] is None and lose["hi"] < rows["b"]["elo"]
    assert win["bound"] == "lower" and win["hi"] is None and win["lo"] > rows["a"]["elo"]
    assert lose["rank"] == 5 and win["rank"] == 1
    assert fit["separated"] and len(fit["notes"]) == 2, fit["notes"]
    for spec in true:
        assert rows[spec]["bound"] is None and abs(rows[spec]["elo"] - true[spec]) < 60
    n = 50
    lost_all = [{"a": "z", "b": "anchor", "wins_a": 0, "wins_b": n, "draws": 0}]
    one = by_spec(T.fit_ratings(["anchor", "z"], lost_all, "anchor"))
    p = 1 - math.exp(-(1.959964**2 / 2) / n)
    assert abs(one["z"]["hi"] - (1000 + 400 * math.log10(p / (1 - p)))) < 0.5, one["z"]


def test_fit_group_separation_note():
    pairings = [
        {"a": "anchor", "b": "x", "wins_a": 20, "wins_b": 0, "draws": 0},
        {"a": "x", "b": "random", "wins_a": 15, "wins_b": 5, "draws": 0},
        {"a": "anchor", "b": "random", "wins_a": 20, "wins_b": 0, "draws": 0},
        {"a": "anchor", "b": "y", "wins_a": 10, "wins_b": 10, "draws": 0},
    ]
    fit = T.fit_ratings(["anchor", "x", "random", "y"], pairings, "anchor")
    assert fit["separated"]
    assert any("set by the prior" in note and "{x, random}" in note for note in fit["notes"]), fit["notes"]


def test_fit_unrated_players():
    pairings = [
        {"a": "anchor", "b": "a", "wins_a": 10, "wins_b": 10, "draws": 0},
        {"a": "c", "b": "d", "wins_a": 5, "wins_b": 5, "draws": 0},
    ]
    fit = T.fit_ratings(["anchor", "a", "b", "c", "d"], pairings, "anchor")
    rows = by_spec(fit)
    for spec in "bcd":
        assert rows[spec]["elo"] is None and rows[spec]["rank"] is None
    assert rows["a"]["rank"] in (1, 2) and [r["spec"] for r in fit["players"][2:]] == ["b", "c", "d"]
    assert any(note.startswith("Unrated") for note in fit["notes"])


def test_wilson_matches_match_result():
    from catan.evaluate import MatchResult

    res = MatchResult(games=200, wins_a=146, wins_b=50, draws=4, wins_a_first=80, games_a_first=100,
                      mean_vp_a=14.0, mean_vp_b=10.0, mean_turns=80.0)
    assert np.allclose(T.wilson(res.win_rate_a, res.games), res.wilson())


def fake_checkpoint(directory: Path, step: int) -> Path:
    path = directory / "run_x" / f"ckpt_{step:06d}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(os.urandom(64))
    meta = {"net": {}, "params": 123, "iter": step, "kind": "factor", "obs_version": 2}
    Path(str(path) + ".json").write_text(json.dumps(meta))
    return path


def test_specs_are_canonical():
    with tempfile.TemporaryDirectory() as d:
        path = fake_checkpoint(Path(d), 120)
        bare = str(path)[: -len(".safetensors")]
        net = T.load_contestant("checkpoint:" + bare)
        assert net.spec == "checkpoint:" + str(path.resolve()) and net.kind == "checkpoint"
        assert net.name == "run_x@120" and net.obs_version == 2
        meta = net.meta()["checkpoint"]
        assert meta["iter"] == 120 and meta["params"] == 123 and meta["net"] == "factor" and len(meta["sha256"]) == 16
        assert T.load_contestant("checkpoint:" + bare + "?sample").name == "run_x@120 (sampled)"
        s = T.load_contestant(f"search:{bare}?dets=8&sims=64&c_puct=2.0")
        assert s.spec == f"search:{path.resolve()}?sims=64&c_puct=2&dets=8", s.spec
        assert s.config.sims == 64 and s.config.dets == 8 and s.config.c_puct == 2.0
        assert s.name == "run_x@120 + search 64 (c_puct 2, dets 8)"
        assert T.load_contestant(f"search:{bare}").config.sims == 1024
        assert T.load_contestant(f"search:{bare}?sims=64&setup_sims=64").setup_sims is None
        assert T.load_contestant(f"search:{bare}?sims=64&setup_sims=256").spec.endswith("?sims=64&setup_sims=256")
        for bad in (f"search:{bare}?sims=64&bogus=1", f"search:{bare}?seed=3", "nobody"):
            try:
                T.load_contestant(bad)
            except ValueError:
                continue
            raise AssertionError(f"{bad} should be rejected")
        try:
            T.load_contestant("checkpoint:" + d + "/missing")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a missing checkpoint should be rejected")


def test_player_specs_search_as_evaluated():
    from catan import players as P
    from catan.search import SearchConfig

    with tempfile.TemporaryDirectory() as d:
        bare = str(fake_checkpoint(Path(d), 120))[: -len(".safetensors")]
        for query in ("", "sims=2048", "sims=2048&dets=8", "sims=64&setup_sims=256&c_scale=0.05&pending=64"):
            overrides, setup_sims, bf16 = P.search_options(query)
            s = T.load_contestant(f"search:{bare}" + (f"?{query}" if query else ""))
            config = SearchConfig(**overrides)
            assert config == s.config, query
            assert (setup_sims or config.sims) == (s.setup_sims or s.config.sims) and not bf16, query
    assert P.search_options("sims=2048")[0] == {"sims": 2048}
    assert P.search_options("sims=8&bf16")[2]
    for bad in ("sims=64&bogus=1", "seed=3", "setup_rollouts=8", "main=raw"):
        try:
            P.search_options(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should be rejected")


def test_target_games_and_caps():
    data = {"config": {"games": 200, "caps": {"random": 41, "search": 100, "run_x@5": 30}}}
    bot = {"spec": "greedy", "name": "greedy", "kind": "bot"}
    rnd = {"spec": "random", "name": "random", "kind": "bot"}
    net = {"spec": "checkpoint:a", "name": "run_x@5", "kind": "checkpoint"}
    srch = {"spec": "search:a?sims=8", "name": "run_x@5 + search 8", "kind": "search"}
    assert T.target_games(data, bot, bot) == 200
    assert T.target_games(data, bot, rnd) == 42
    assert T.target_games(data, srch, bot) == 100
    assert T.target_games(data, srch, rnd) == 42
    assert T.target_games(data, net, bot) == 30
    assert T.chunk_seed(0, "a", "b", 3) == T.chunk_seed(0, "b", "a", 3) != T.chunk_seed(0, "a", "b", 4)
    assert T.chunk_seed(0, "a", "b", 0) != T.chunk_seed(1, "a", "b", 0)


class FakeNet(T.Contestant):

    kind = "checkpoint"

    def __init__(self, spec: str, version: int):
        self.spec = self.name = spec
        self.obs_version = version
        self.calls = 0

    def policy(self, num_envs, seed):
        dim = E.OBS_DIMS[self.obs_version].obs_dim

        def act(env, obs, mask, idx):
            assert obs.shape == (env.num_envs, dim), (obs.shape, dim)
            np.testing.assert_array_equal(obs[idx], env.obs_for(self.obs_version)[idx])
            self.calls += 1
            return env.bot_actions(E.BOT_GREEDY)[idx]

        return T.with_obs_version(act, self.obs_version)


def test_mixed_observation_versions():
    v1, v2 = FakeNet("net_v1", 1), FakeNet("net_v2", 2)
    for a, b in ((v1, v2), (v2, v1)):
        res = T.play_chunk(a, b, 4, seed=5, threads=2, config=E.Config())
        assert res.games == 4 and res.games_a_first == 2
    assert v1.calls > 0 and v2.calls > 0
    res = T.play_chunk(T.load_contestant("greedy"), v1, 2, seed=6, threads=2, config=E.Config())
    assert res.games == 2


class Interrupt(Exception):
    pass


def quiet(_msg: str):
    pass


def chunk_rows(data: dict) -> dict:
    return {(pr["a"], pr["b"]): [(c["index"], c["seed"], c["games"], c["wins_a"], c["wins_b"], c["draws"])
                                 for c in pr["chunks"]] for pr in data["pairings"]}


def test_resume_extend_and_reproduce():
    T.register("greedy_b", lambda: T.BotContestant("greedy_b", E.BOT_GREEDY))
    kw = dict(num_envs=4, threads=2, log=quiet)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.json"
        seen = []

        def stop_after_first(data, pr):
            seen.append(pr["games"])
            raise KeyboardInterrupt

        try:
            T.run_tournament(path, ["greedy", "random"], games=8, after_chunk=stop_after_first, **kw)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("the hook should have interrupted the run")
        data = T.load_tournament(path)
        (pr,) = data["pairings"]
        assert seen == [4] and data["status"] == "interrupted" and data["runs"][-1]["status"] == "interrupted"
        assert pr["games"] == 4 and len(pr["chunks"]) == 1 and pr["target"] == 8
        first_chunk = chunk_rows(data)

        data = T.run_tournament(path, **kw)
        (pr,) = data["pairings"]
        rows = chunk_rows(data)
        key = ("greedy", "random")
        assert rows[key][0] == first_chunk[key][0] and len(rows[key]) == 2 and pr["games"] == 8
        assert data["status"] == "complete" and len(data["runs"]) == 2 and data["runs"][-1]["games"] == 4
        assert pr["wins_a"] + pr["wins_b"] + pr["draws"] == 8 and pr["games_a_first"] == 4
        assert {r["spec"] for r in data["ratings"]["players"]} == {"greedy", "random"}

        fresh = T.run_tournament(Path(d) / "fresh.json", ["greedy", "random"], games=8, **kw)
        assert chunk_rows(fresh) == rows

        played = []
        data = T.run_tournament(path, ["greedy_b"], after_chunk=lambda d, pr: played.append((pr["a"], pr["b"])), **kw)
        rows2 = chunk_rows(data)
        assert rows2[key] == rows[key]
        assert sorted(set(played)) == [("greedy", "greedy_b"), ("greedy_b", "random")]
        assert all(len(rows2[k]) == 2 for k in rows2) and data["status"] == "complete"
        assert [p["spec"] for p in data["players"]] == ["greedy", "random", "greedy_b"]

        data = T.run_tournament(path, games=12, caps={"random": 8}, **kw)
        rows3 = chunk_rows(data)
        assert rows3[("greedy", "greedy_b")][:2] == rows2[("greedy", "greedy_b")]
        assert [c[0] for c in rows3[("greedy", "greedy_b")]] == [0, 1, 2]
        assert rows3[key] == rows[key] and rows3[("greedy_b", "random")] == rows2[("greedy_b", "random")]
        targets = {(p["a"], p["b"]): p["target"] for p in data["pairings"]}
        assert targets == {key: 8, ("greedy", "greedy_b"): 12, ("greedy_b", "random"): 8}
        assert data["config"]["games"] == 12 and data["config"]["caps"] == {"random": 8}

        before = path.read_bytes()
        T.run_tournament(path, ["greedy"], games=20, dry_run=True, **kw)
        assert path.read_bytes() == before
        for bad in ({"seed": 1}, {"config": E.Config(dice_mode=0)}, {"anchor": "nobody"}):
            try:
                T.run_tournament(path, **bad, **kw)
            except ValueError:
                continue
            raise AssertionError(f"{bad} should be refused on resume")
        report = T.report(T.load_tournament(path))
        assert "greedy_b" in report and "Head to head" in report


def test_lock_and_changed_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.json"
        with T._locked(path):
            try:
                T.run_tournament(path, ["greedy", "random"], games=2, log=quiet)
            except RuntimeError as e:
                assert "another process" in str(e)
            else:
                raise AssertionError("a locked tournament should be refused")
        ckpt = fake_checkpoint(Path(d), 3)
        net = T.load_contestant(f"checkpoint:{ckpt}")
        data = T.new_tournament("t", {**T.DEFAULTS, "caps": {}, "engine": vars(E.Config())})
        data["players"] = [{"spec": "greedy", "name": "greedy", "kind": "bot"},
                           {"spec": net.spec, "name": net.name, "kind": net.kind, **net.meta()}]
        T.save_tournament(data, path)
        ckpt.write_bytes(os.urandom(64))
        try:
            T.run_tournament(path, games=2, log=quiet)
        except RuntimeError as e:
            assert "checkpoint changed" in str(e)
        else:
            raise AssertionError("changed checkpoint bytes should be refused")


if __name__ == "__main__":
    import time

    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    only = sys.argv[1:]
    for name, fn in tests:
        if only and name not in only:
            continue
        t = time.time()
        fn()
        print(f"{name}: ok ({time.time() - t:.1f}s)", flush=True)
    print("all tournament tests passed")
