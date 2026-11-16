from __future__ import annotations

import glob
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from . import engine as E
from . import model as M
from .evaluate import MatchResult, bot_policy, play_match
from .gae import two_player_gae


def bucket(n: int) -> int:
    return max(64, 1 << (n - 1).bit_length())


class Pool:

    def __init__(self, directory: str, max_size: int, power: float, rng: np.random.Generator):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.entries: dict[int, dict] = {}
        self.max_size, self.power, self.rng = max_size, power, rng

    def path(self, sid: int) -> str:
        return os.path.join(self.dir, f"snap_{sid:06d}.safetensors")

    def add(self, sid: int, model, in_use: set[int]):
        model.save_weights(self.path(sid))
        self.entries[sid] = {"games": 0, "wins": 0.0}
        if len(self.entries) > self.max_size:
            newest = max(self.entries)
            cands = [s for s in self.entries if s != newest and s not in in_use]
            if cands:
                drop = max(cands, key=lambda s: self.win_rate(s))
                del self.entries[drop]
                os.remove(self.path(drop))

    def win_rate(self, sid: int) -> float:
        e = self.entries[sid]
        return (e["wins"] + 1) / (e["games"] + 2)

    def record(self, sid: int, result: float):
        if sid in self.entries:
            self.entries[sid]["games"] += 1
            self.entries[sid]["wins"] += result

    def sample(self, k: int) -> list[int]:
        ids = sorted(self.entries)
        w = np.array([(1 - self.win_rate(s)) ** self.power + 1e-3 for s in ids])
        k = min(k, len(ids))
        return [int(x) for x in self.rng.choice(ids, size=k, replace=False, p=w / w.sum())]

    def state(self) -> dict:
        return {str(k): v for k, v in self.entries.items()}

    def load_state(self, d: dict):
        self.entries = {int(k): v for k, v in d.items() if os.path.exists(self.path(int(k)))}


@dataclass
class LossConfig:
    clip: float = 0.2
    vf_coef: float = 1.0
    critic_coef: float = 1.0
    aux_coef: float = 0.25
    w_vp: float = 1.0
    w_turns: float = 0.5
    w_own_node: float = 1.0
    w_own_edge: float = 0.5
    w_opp_dev: float = 1.0
    max_grad_norm: float = 1.0


def masked_logits(logits, mask):
    return mx.where(mask, logits, mx.array(-1e9, logits.dtype))


def value_from_logit(logit):
    return mx.tanh(0.5 * logit)


def bce_with_logits(logit, target):
    return mx.maximum(logit, 0) - logit * target + mx.log1p(mx.exp(-mx.abs(logit)))


def make_policy_fn(model: nn.Module, critic: bool):

    def sample(logits, mask, gumbel):
        logits = masked_logits(logits.astype(mx.float32), mask)
        action = mx.argmax(logits + gumbel, axis=-1)
        logp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return action, mx.take_along_axis(logp_all, action[:, None], axis=-1)[:, 0]

    if critic:
        @partial(mx.compile, inputs=[model.state])
        def policy(obs, priv, mask, gumbel):
            logits, _, aux = model(obs, priv, aux=False)
            action, logp = sample(logits, mask, gumbel)
            return action, logp, value_from_logit(aux["critic"].astype(mx.float32))
    else:
        @partial(mx.compile, inputs=[model.state])
        def policy(obs, mask, gumbel):
            logits, v, _ = model(obs, None, aux=False)
            action, logp = sample(logits, mask, gumbel)
            return action, logp, value_from_logit(v.astype(mx.float32))

    return policy


def make_eval_fn(model: nn.Module):

    @partial(mx.compile, inputs=[model.state])
    def evaluate(obs):
        logits, v, _ = model(obs, None, aux=False)
        return logits.astype(mx.float32), value_from_logit(v.astype(mx.float32))

    return evaluate


def ppo_loss(model, obs, priv, mask, act, old_logp, adv, ret, t_vp, t_turns, t_node, t_edge, t_dev, w_final,
                ent_coef, t_logits, kick_coef, cfg: LossConfig):
    has_critic = getattr(model.cfg, "priv_critic", False)
    has_aux = getattr(model.cfg, "aux_heads", False)
    logits, v_logit, aux = model(obs, priv if has_critic else None, aux=has_aux)
    logits = masked_logits(logits, mask)
    logp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    logp = mx.take_along_axis(logp_all, act[:, None], axis=-1)[:, 0]
    log_ratio = logp - old_logp
    ratio = mx.exp(log_ratio)
    pg_loss = -mx.minimum(ratio * adv, mx.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
    entropy = -mx.where(mask, mx.exp(logp_all) * logp_all, 0.0).sum(-1).mean()
    target = mx.clip(0.5 * (ret + 1), 0.0, 1.0)
    v_loss = bce_with_logits(v_logit, target).mean()
    loss = pg_loss + cfg.vf_coef * v_loss - ent_coef * entropy
    c_loss = mx.array(0.0)
    if has_critic:
        c_loss = bce_with_logits(aux["critic"], target).mean()
        loss = loss + cfg.critic_coef * c_loss
    aux_loss = mx.array(0.0)
    if has_aux:
        ce = partial(nn.losses.cross_entropy, reduction="none")
        nf = mx.maximum(w_final.sum(), 1.0)
        fin = lambda x: (x * w_final).sum() / nf
        aux_loss = (cfg.w_vp * fin(ce(aux["vp_margin"], t_vp))
                    + cfg.w_turns * fin(ce(aux["turns_left"], t_turns))
                    + cfg.w_own_node * fin(ce(aux["own_node"], t_node).mean(-1))
                    + cfg.w_own_edge * fin(ce(aux["own_edge"], t_edge).mean(-1))
                    + cfg.w_opp_dev * ce(aux["opp_dev"], t_dev).mean())
        loss = loss + cfg.aux_coef * aux_loss
    t_lg = masked_logits(t_logits.astype(mx.float32), mask)
    t_logp = t_lg - mx.logsumexp(t_lg, axis=-1, keepdims=True)
    kick_kl = mx.where(mask, mx.exp(t_logp) * (t_logp - logp_all), 0.0).sum(-1).mean()
    loss = loss + kick_coef * kick_kl
    approx_kl = ((ratio - 1) - log_ratio).mean()
    clipfrac = (mx.abs(ratio - 1) > cfg.clip).astype(mx.float32).mean()
    return loss, (pg_loss, v_loss, c_loss, aux_loss, entropy, approx_kl, clipfrac, kick_kl)


METRICS = ["loss", "pg_loss", "v_loss", "critic_loss", "aux_loss", "entropy", "approx_kl", "clipfrac", "kick_kl",
           "grad_norm"]


def make_train_step(model: nn.Module, opt: optim.Optimizer, cfg: LossConfig):
    loss_and_grad = nn.value_and_grad(model, partial(ppo_loss, cfg=cfg))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(obs, priv, mask, act, old_logp, adv, ret, t_vp, t_turns, t_node, t_edge, t_dev, w_final, ent_coef,
             t_logits, kick_coef):
        (loss, aux), grads = loss_and_grad(model, obs, priv, mask, act, old_logp, adv, ret, t_vp, t_turns, t_node,
                                           t_edge, t_dev, w_final, ent_coef, t_logits, kick_coef)
        grads, gnorm = optim.clip_grad_norm(grads, cfg.max_grad_norm)
        opt.update(model, grads)
        return (loss, *aux, gnorm)

    return step


def game_end_targets(done: np.ndarray, player: np.ndarray, turn: np.ndarray, final_t: np.ndarray,
                     final_i: np.ndarray, final_rows: np.ndarray) -> dict[str, np.ndarray]:
    T, N = done.shape
    rec = np.full((T, N), -1, np.int64)
    lookup = {(int(t), int(i)): k for k, (t, i) in enumerate(zip(final_t, final_i))}
    cur = np.full(N, -1, np.int64)
    for t in range(T - 1, -1, -1):
        for i in np.flatnonzero(done[t]):
            cur[i] = lookup[(t, int(i))]
        rec[t] = cur
    out = {
        "t_vp": np.zeros((T, N), np.int32),
        "t_turns": np.zeros((T, N), np.int32),
        "t_node": np.zeros((T, N, E.NUM_NODES), np.int32),
        "t_edge": np.zeros((T, N, E.NUM_EDGES), np.int32),
        "w_final": (rec >= 0).astype(np.float32),
    }
    sel = np.nonzero(rec >= 0)
    if len(sel[0]):
        tg = E.final_targets(final_rows[rec[sel]], player[sel], turn[sel])
        out["t_vp"][sel] = M.vp_margin_class(tg["vp_margin"])
        out["t_turns"][sel] = M.turns_left_class(tg["turns_left"])
        out["t_node"][sel] = tg["node"]
        out["t_edge"][sel] = tg["edge"]
    return out


VP_ME, VP_PUB_OP = E.glob_index("vp_me"), E.glob_index("vp_pub_op")
ANCHOR = -2
BOT_ID = -100


@dataclass
class TrainConfig:
    run: str = "v2_run0"
    out_dir: str = "runs"
    seed: int = 0
    resume: int = 0
    net: str = "hex"
    net_cfg: str = "{}"
    num_envs: int = 4096
    env_threads: int = 10
    steps: int = 64
    iterations: int = 100_000
    lr: float = 3e-4
    lr_final: float = 3e-5
    lr_decay_iters: int = 0
    epochs: int = 2
    target_kl: float = 0.03
    minibatch: int = 16384
    ent_coef: float = 0.01
    ent_coef_final: float = 0.003
    ent_anneal_iters: int = 3000
    gamma: float = 1.0
    lam: float = 0.95
    shaping: float = 0.25
    shaping_anneal_iters: int = 600
    pool_frac: float = 0.25
    pool_max: int = 64
    snapshot_every: int = 20
    opp_active: int = 4
    opp_refresh: int = 10
    pfsp_power: float = 2.0
    anchor: str = ""
    anchor_frac: float = 0.0
    bots: str = ""
    bot_frac: float = 0.0
    init: str = ""
    adam_bias_correction: int = 1
    use_priv_critic: int = 1
    teacher: str = ""
    kick_coef: float = 1.0
    kick_iters: int = 300
    eval_every: int = 25
    eval_games: int = 400
    ckpt_every: int = 50
    dice_mode: int = 2
    loss: LossConfig = field(default_factory=LossConfig)


class Opponents:

    def __init__(self, pool: Pool, make_model, k: int, rng: np.random.Generator):
        self.pool, self.make_model, self.k, self.rng = pool, make_model, k, rng
        self.models: dict[int, tuple[nn.Module, object]] = {}
        self.users: dict[int, int] = defaultdict(int)
        self.active: list[int] = []

    def _load(self, sid: int):
        if sid not in self.models:
            m = self.make_model()
            m.load_weights(self.pool.path(sid))
            mx.eval(m.parameters())
            self.models[sid] = (m, make_policy_fn(m, critic=False))

    def refresh(self):
        self.active = self.pool.sample(self.k)
        newest = max(self.pool.entries)
        if newest not in self.active:
            self.active[-1] = newest
        for sid in self.active:
            self._load(sid)
        self._gc()

    def assign(self) -> int:
        w = np.array([(1 - self.pool.win_rate(s)) ** self.pool.power + 1e-3 for s in self.active])
        sid = int(self.rng.choice(self.active, p=w / w.sum()))
        self.users[sid] += 1
        return sid

    def release(self, sid: int):
        self.users[sid] -= 1
        self._gc()

    def _gc(self):
        for sid in list(self.models):
            if sid not in self.active and self.users[sid] <= 0:
                del self.models[sid]

    def policy(self, sid: int):
        return self.models[sid][1]


class Half:

    def __init__(self, n: int, seed: int, threads: int, config: E.Config, pool_n: int, rng: np.random.Generator):
        self.env = E.VecEnv(n, seed=seed, threads=threads, config=config, obs_version=2, priv=True)
        self.env.reset()
        self.n, self.pool_n, self.rng = n, pool_n, rng
        self.learner_seat = rng.integers(0, 2, size=n).astype(np.int32)
        self.opp = np.full(n, -1, np.int64)

    def opp_turn(self) -> np.ndarray:
        p = self.pool_n
        return np.flatnonzero(self.env.player[:p] != self.learner_seat[:p])


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        mx.random.seed(cfg.seed)
        self.dir = os.path.join(cfg.out_dir, cfg.run)
        os.makedirs(self.dir, exist_ok=True)
        net_cfg = json.loads(cfg.net_cfg)
        self.make_model = lambda: M.make(cfg.net, **net_cfg)
        self.model = self.make_model()
        mx.eval(self.model.parameters())
        if cfg.init and not cfg.resume:
            self.model.load_weights(cfg.init)
            mx.eval(self.model.parameters())
            print(f"[init] weights from {cfg.init}")
        self.critic = bool(getattr(self.model.cfg, "priv_critic", False)) and bool(cfg.use_priv_critic)
        self.opt = optim.Adam(learning_rate=cfg.lr, bias_correction=bool(cfg.adam_bias_correction))
        self.opt.init(self.model.trainable_parameters())
        self.it = 0
        self.pool = Pool(os.path.join(self.dir, "pool"), cfg.pool_max, cfg.pfsp_power, self.rng)
        if cfg.resume:
            self._resume()
        else:
            with open(os.path.join(self.dir, "config.json"), "w") as f:
                json.dump(asdict(cfg), f, indent=1)
            self.pool.add(0, self.model, set())
        self.train_step = make_train_step(self.model, self.opt, cfg.loss)
        self.policy = make_policy_fn(self.model, critic=self.critic)
        self.opps = Opponents(self.pool, self.make_model, cfg.opp_active, self.rng)
        self.opps.refresh()
        from .search import load_evaluator

        self.anchors = []
        self.anchor_env_based: list[bool] = []
        for a in filter(None, cfg.anchor.split(",")):
            self.anchors.append(load_evaluator(a))
            self.anchor_env_based.append(False)
        self.anchor = self.anchors[0] if self.anchors else None
        self.bot_kinds = [E.BOTS[b] for b in cfg.bots.split(",") if b]
        self.teacher = load_evaluator(cfg.teacher) if cfg.teacher else None
        env_cfg = E.Config(dice_mode=cfg.dice_mode)
        half = cfg.num_envs // 2
        pool_n = int(round(cfg.pool_frac * half))
        self.halves = [
            Half(half, cfg.seed * 2 + h + 1000 * self.it, cfg.env_threads, env_cfg, pool_n,
                 np.random.default_rng(cfg.seed + 17 * h + self.it))
            for h in range(2)
        ]
        for hf in self.halves:
            for i in range(hf.pool_n):
                hf.opp[i] = self._assign()
        self.metrics_f = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        print(f"[init] {cfg.net} params={M.num_params(self.model):,} critic={self.critic} "
              f"aux={getattr(self.model.cfg, 'aux_heads', False)} envs={cfg.num_envs} pool_n/half={pool_n} "
              f"it={self.it} dir={self.dir}")

    def _assign(self) -> int:
        u = self.rng.random()
        if self.anchors and u < self.cfg.anchor_frac:
            return ANCHOR - int(self.rng.integers(len(self.anchors)))
        if self.bot_kinds and u < self.cfg.anchor_frac + self.cfg.bot_frac:
            return BOT_ID - self.bot_kinds[int(self.rng.integers(len(self.bot_kinds)))]
        return self.opps.assign()

    def save_checkpoint(self):
        tag = f"{self.it:06d}"
        M.save(self.model, os.path.join(self.dir, f"ckpt_{tag}.safetensors"), {"iter": self.it})
        mx.save_safetensors(os.path.join(self.dir, f"opt_{tag}.safetensors"), dict(tree_flatten(self.opt.state)))
        with open(os.path.join(self.dir, f"trainer_{tag}.json"), "w") as f:
            json.dump({"iter": self.it, "pool": self.pool.state()}, f)

    def _resume(self):
        ckpts = sorted(glob.glob(os.path.join(self.dir, "trainer_*.json")))
        if not ckpts:
            raise FileNotFoundError(f"no checkpoint to resume in {self.dir}")
        with open(ckpts[-1]) as f:
            st = json.load(f)
        tag = f"{st['iter']:06d}"
        self.model.load_weights(os.path.join(self.dir, f"ckpt_{tag}.safetensors"))
        opt_state = mx.load(os.path.join(self.dir, f"opt_{tag}.safetensors"))
        self.opt.state = tree_unflatten(list(opt_state.items()))
        mx.eval(self.model.parameters(), self.opt.state)
        self.pool.load_state(st["pool"])
        self.it = st["iter"]
        print(f"[resume] iter {self.it}, pool {len(self.pool.entries)} snapshots")

    def _lr(self) -> float:
        c = self.cfg
        if not c.lr_decay_iters:
            return c.lr
        f = min(1.0, self.it / c.lr_decay_iters)
        return c.lr_final + 0.5 * (c.lr - c.lr_final) * (1 + math.cos(math.pi * f))

    def _ent_coef(self) -> float:
        c = self.cfg
        f = min(1.0, self.it / max(1, c.ent_anneal_iters))
        return c.ent_coef + (c.ent_coef_final - c.ent_coef) * f

    def _kick_coef(self) -> float:
        c = self.cfg
        if self.teacher is None or not c.kick_coef:
            return 0.0
        return c.kick_coef * max(0.0, 1.0 - self.it / max(1, c.kick_iters))

    def _shaping_coef(self) -> float:
        c = self.cfg
        if not c.shaping:
            return 0.0
        return c.shaping * max(0.0, 1.0 - self.it / max(1, c.shaping_anneal_iters))

    def _infer(self, h: int):
        half = self.halves[h]
        x16 = mx.array(half.env.obs).astype(mx.float16)
        p16 = mx.array(half.env.priv).astype(mx.float16)
        m = mx.array(half.env.mask).astype(mx.bool_)
        g = mx.random.gumbel(shape=m.shape)
        out = self.policy(x16, p16, m, g) if self.critic else self.policy(x16, m, g)
        recoded: dict[int, np.ndarray] = {}

        def obs_in(version: int) -> np.ndarray:
            if version not in recoded:
                recoded[version] = half.env.obs_for(version)
            return recoded[version]

        t_logits = None
        if self._kick_coef() > 0:
            tv = self.teacher.obs_version
            xt = x16 if tv == 2 else mx.array(obs_in(tv)).astype(mx.float16)
            t_logits = self.teacher._forward(xt)[0].astype(mx.float16)
        groups = []
        if half.pool_n:
            idx = half.opp_turn()
            sids = half.opp[idx]
            for sid in np.unique(sids):
                sel = idx[sids == sid]
                padded = np.concatenate([sel, np.full(bucket(len(sel)) - len(sel), sel[0])])
                j = mx.array(padded)
                if sid <= BOT_ID:
                    groups.append((sel, half.env.bot_actions_idx(BOT_ID - int(sid), sel)))
                    continue
                if sid <= ANCHOR:
                    k = ANCHOR - int(sid)
                    anchor = self.anchors[k]
                    if self.anchor_env_based[k]:
                        lp = anchor.env_logprobs(half.env, sel, half.env.mask)
                        groups.append((sel, np.argmax(lp + self.rng.gumbel(size=lp.shape), axis=1).astype(np.int32)))
                        continue
                    if anchor.obs_version == 2:
                        xa = x16[j]
                    else:
                        xa = mx.array(obs_in(anchor.obs_version)[padded]).astype(mx.float16)
                    lg, _ = anchor._forward(xa)
                    lg = mx.where(m[j], lg.astype(mx.float32), -1e9)
                    groups.append((sel, mx.argmax(lg + g[j], axis=-1)))
                else:
                    res = self.opps.policy(int(sid))(x16[j], m[j], g[j])
                    groups.append((sel, res[0]))
        extra = [t_logits] if t_logits is not None else []
        mx.async_eval(out, x16, p16, *extra, *[r for _, r in groups])
        return x16, p16, m, out, groups, t_logits

    def _finish(self, h: int, fut, buf: dict, t: int, stats: dict):
        half = self.halves[h]
        x16, p16, m, (a, logp, v), groups, t_logits = fut
        a = np.array(a).astype(np.int32)
        logp = np.array(logp)
        v = np.array(v)
        learner = np.ones(half.n, bool)
        for sel, a_opp in groups:
            a[sel] = np.array(a_opp)[: len(sel)]
            learner[sel] = False
        actor = half.env.player.copy()
        sl = slice(h * half.n, (h + 1) * half.n)
        buf["obs"][t].append(x16)
        buf["priv"][t].append(p16)
        if t_logits is not None:
            buf["t_logits"][t].append(t_logits)
        buf["mask"][t].append(m)
        buf["act"][t, sl] = a
        buf["logp"][t, sl] = logp
        buf["val"][t, sl] = v
        buf["player"][t, sl] = actor
        buf["turn"][t, sl] = half.env.turn
        buf["learner"][t, sl] = learner
        if self.cfg.shaping:
            obs = half.env.obs
            buf["phi"][t, sl] = (obs[:, VP_ME] - obs[:, VP_PUB_OP]) * self._shaping_coef()
        _, _, _, done, info = half.env.step(a)
        buf["done"][t, sl] = done
        for i in np.flatnonzero(done):
            k = h * half.n + i
            buf["finals"].append((t, k, half.env.final[i].copy()))
            w = int(info[i, 0])
            out = -1.0 if w < 0 else (1.0 if w == actor[i] else -1.0)
            buf["outcome"][t, k] = out
            buf["outcome_other"][t, k] = -1.0 if w < 0 else -out
            stats["games"] += 1
            stats["turns"] += int(info[i, 3])
            stats["truncated"] += int(info[i, 5])
            if i < half.pool_n:
                won = float(w == half.learner_seat[i])
                if half.opp[i] <= BOT_ID:
                    stats["bot_games"] += 1
                    stats["bot_wins"] += won
                elif half.opp[i] <= ANCHOR:
                    stats["anchor_games"] += 1
                    stats["anchor_wins"] += won
                else:
                    self.pool.record(int(half.opp[i]), won)
                    self.opps.release(int(half.opp[i]))
                half.opp[i] = self._assign()
                half.learner_seat[i] = self.rng.integers(0, 2)
                stats["pool_games"] += 1
                stats["pool_wins"] += won
            else:
                stats["seat0_wins"] += float(w == 0)
                stats["mirror_games"] += 1

    def collect(self):
        c = self.cfg
        T, N = c.steps, c.num_envs
        buf = {
            "obs": [[] for _ in range(T)],
            "priv": [[] for _ in range(T)],
            "t_logits": [[] for _ in range(T)],
            "mask": [[] for _ in range(T)],
            "act": np.zeros((T, N), np.int32),
            "logp": np.zeros((T, N), np.float32),
            "val": np.zeros((T, N), np.float32),
            "player": np.zeros((T, N), np.int32),
            "turn": np.zeros((T, N), np.int32),
            "learner": np.zeros((T, N), bool),
            "done": np.zeros((T, N), bool),
            "outcome": np.zeros((T, N), np.float32),
            "outcome_other": np.zeros((T, N), np.float32),
            "phi": np.zeros((T, N), np.float32),
            "finals": [],
        }
        stats = dict(games=0, turns=0, truncated=0, pool_games=0, pool_wins=0.0, seat0_wins=0.0, mirror_games=0,
                     anchor_games=0, anchor_wins=0.0, bot_games=0, bot_wins=0.0)
        fut = [self._infer(0), None]
        for t in range(T):
            fut[1] = self._infer(1)
            self._finish(0, fut[0], buf, t, stats)
            if t + 1 < T:
                fut[0] = self._infer(0)
            self._finish(1, fut[1], buf, t, stats)
        last_v = []
        for hf in self.halves:
            x16 = mx.array(hf.env.obs).astype(mx.float16)
            m = mx.array(hf.env.mask).astype(mx.bool_)
            g = mx.zeros(m.shape)
            if self.critic:
                last_v.append(np.array(self.policy(x16, mx.array(hf.env.priv).astype(mx.float16), m, g)[2]))
            else:
                last_v.append(np.array(self.policy(x16, m, g)[2]))
        last_p = np.concatenate([hf.env.player for hf in self.halves])
        return buf, stats, np.concatenate(last_v), last_p

    def update(self, buf, last_v, last_p):
        c = self.cfg
        T, N = c.steps, c.num_envs
        adv, ret = two_player_gae(
            buf["val"], buf["player"], buf["done"], buf["outcome"], last_v, last_p,
            gamma=c.gamma, lam=c.lam, shaping=buf["phi"] if c.shaping else None,
            outcome_other=buf["outcome_other"],
        )
        fins = buf["finals"]
        tg = game_end_targets(
            buf["done"], buf["player"], buf["turn"], np.array([f[0] for f in fins], np.int64),
            np.array([f[1] for f in fins], np.int64),
            np.stack([f[2] for f in fins]) if fins else np.zeros((0, E.FINAL_DIM), np.int32),
        )
        obs = mx.concatenate([mx.concatenate(buf["obs"][t], 0) for t in range(T)], 0)
        priv = mx.concatenate([mx.concatenate(buf["priv"][t], 0) for t in range(T)], 0)
        mask = mx.concatenate([mx.concatenate(buf["mask"][t], 0) for t in range(T)], 0)
        t_dev = mx.array(M.opp_dev_class(np.array(priv.astype(mx.float32))).astype(np.int32))
        flat = lambda x: mx.array(x.reshape(T * N, *x.shape[2:]))
        t_vp, t_turns, t_node, t_edge, w_final = (flat(tg[k]) for k in ("t_vp", "t_turns", "t_node", "t_edge", "w_final"))
        idx = np.flatnonzero(buf["learner"].reshape(-1))
        adv_f = adv.reshape(-1)
        adv_n = mx.array((adv_f - adv_f[idx].mean()) / (adv_f[idx].std() + 1e-8))
        ret_m = mx.array(ret.reshape(-1))
        act_m = mx.array(buf["act"].reshape(-1))
        logp_m = mx.array(buf["logp"].reshape(-1))
        ent_coef = mx.array(self._ent_coef())
        kick = all(len(x) for x in buf["t_logits"])
        kick_coef = mx.array(self._kick_coef() if kick else 0.0)
        if kick:
            t_logits = mx.concatenate([mx.concatenate(buf["t_logits"][t], 0) for t in range(T)], 0)
        else:
            t_zero = mx.zeros((c.minibatch, E.NUM_ACTIONS), mx.float16)
        self.opt.learning_rate = mx.array(self._lr())
        sums = np.zeros(len(METRICS))
        n_mb = epochs_run = 0
        mb = c.minibatch
        for _ in range(c.epochs):
            perm = self.rng.permutation(idx)
            ep_kl, ep_n = 0.0, 0
            for s in range(0, len(perm) - mb + 1, mb):
                j = mx.array(perm[s : s + mb])
                out = self.train_step(obs[j], priv[j], mask[j], act_m[j], logp_m[j], adv_n[j], ret_m[j], t_vp[j],
                                      t_turns[j], t_node[j], t_edge[j], t_dev[j], w_final[j], ent_coef,
                                      t_logits[j] if kick else t_zero, kick_coef)
                vals = np.array([float(o) for o in out])
                sums += vals
                ep_kl += vals[METRICS.index("approx_kl")]
                ep_n += 1
                n_mb += 1
            epochs_run += 1
            if c.target_kl and ep_n and ep_kl / ep_n > c.target_kl:
                break
        v = buf["val"].reshape(-1)[idx]
        r = ret.reshape(-1)[idx]
        ev = 1 - np.var(r - v) / (np.var(r) + 1e-8)
        out = {k: float(x / max(1, n_mb)) for k, x in zip(METRICS, sums)}
        out.update(explained_var=float(ev), samples=int(len(idx)), minibatches=n_mb, epochs_run=epochs_run,
                   aux_coverage=float(tg["w_final"].reshape(-1)[idx].mean()))
        return out

    def model_policy(self, greedy: bool = True):
        model = self.model

        def act(env, obs, mask, idx):
            logits, _, _ = model(mx.array(obs[idx]).astype(mx.float16), None, aux=False)
            logits = masked_logits(logits.astype(mx.float32), mx.array(mask[idx]).astype(mx.bool_))
            if not greedy:
                logits = logits + mx.random.gumbel(shape=logits.shape)
            return np.array(mx.argmax(logits, axis=-1)).astype(np.int32)

        return act

    def evaluate(self) -> dict:
        c = self.cfg
        res: MatchResult = play_match(
            self.model_policy(greedy=True), bot_policy(E.BOT_GREEDY), c.eval_games, num_envs=256,
            seed=10_000 + self.it, threads=c.env_threads, config=E.Config(dice_mode=c.dice_mode), obs_version=2,
        )
        lo, hi = res.wilson()
        return {"vs_greedy": res.win_rate_a, "vs_greedy_lo": lo, "vs_greedy_hi": hi,
                "vs_greedy_vp": res.mean_vp_a, "vs_greedy_turns": res.mean_turns}

    def train(self):
        c = self.cfg
        while self.it < c.iterations:
            t0 = time.perf_counter()
            buf, stats, last_v, last_p = self.collect()
            t1 = time.perf_counter()
            upd = self.update(buf, last_v, last_p)
            t2 = time.perf_counter()
            self.it += 1
            row = {
                "iter": self.it,
                "time": time.time(),
                "rollout_sps": c.steps * c.num_envs / (t1 - t0),
                "train_sps": upd["samples"] * upd["epochs_run"] / (t2 - t1),
                "iter_s": t2 - t0,
                "games": stats["games"],
                "mean_turns": stats["turns"] / max(1, stats["games"]),
                "truncated": stats["truncated"],
                "seat0_wr": stats["seat0_wins"] / max(1, stats["mirror_games"]),
                "pool_wr": stats["pool_wins"] / max(1, stats["pool_games"]),
                "anchor_games": stats["anchor_games"],
                "anchor_wr": stats["anchor_wins"] / max(1, stats["anchor_games"]),
                "bot_games": stats["bot_games"],
                "bot_wr": stats["bot_wins"] / max(1, stats["bot_games"]),
                "pool_size": len(self.pool.entries),
                "lr": self._lr(),
                "ent_coef": self._ent_coef(),
                "shaping": self._shaping_coef(),
                "kick_coef": self._kick_coef(),
                **upd,
            }
            if self.it % c.snapshot_every == 0:
                in_use = {int(s) for hf in self.halves for s in hf.opp[: hf.pool_n]}
                self.pool.add(self.it, self.model, in_use | set(self.opps.active))
            if self.it % c.opp_refresh == 0:
                self.opps.refresh()
            if c.eval_every and self.it % c.eval_every == 0:
                te = time.perf_counter()
                row.update(self.evaluate())
                row["eval_s"] = time.perf_counter() - te
            if c.ckpt_every and self.it % c.ckpt_every == 0:
                self.save_checkpoint()
            self.metrics_f.write(json.dumps(row, default=lambda o: o.item()) + "\n")
            self.metrics_f.flush()
            msg = (
                f"it {self.it:5d} | {row['iter_s']:.1f}s roll {row['rollout_sps'] / 1e3:.0f}k/s train {row['train_sps'] / 1e3:.0f}k/s"
                f" | games {row['games']} turns {row['mean_turns']:.0f} s0 {row['seat0_wr']:.2f} pool {row['pool_wr']:.2f}"
                f" anchor {row['anchor_wr']:.2f}/{row['anchor_games']} bots {row['bot_wr']:.2f}/{row['bot_games']}"
                f" | pg {row['pg_loss']:+.3f} v {row['v_loss']:.3f} c {row['critic_loss']:.3f} aux {row['aux_loss']:.3f}"
                f" ({100 * row['aux_coverage']:.0f}%) ent {row['entropy']:.2f} kl {row['approx_kl']:.4f}"
                f" cf {row['clipfrac']:.2f} ev {row['explained_var']:.2f} ep {row['epochs_run']}"
                + (f" kick {row['kick_coef']:.2f}/{row['kick_kl']:.3f}" if row["kick_coef"] else "")
            )
            if "vs_greedy" in row:
                msg += f" | vs greedy {100 * row['vs_greedy']:.1f}% [{100 * row['vs_greedy_lo']:.0f}-{100 * row['vs_greedy_hi']:.0f}]"
            print(msg, flush=True)
