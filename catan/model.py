from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from . import engine as E
from . import kernels as K

D = E.OBS_V2
NN, NE, NT = D.num_nodes, D.num_edges, D.num_tiles
N_GLOBAL_ACTIONS = E.NUM_ACTIONS - E.A_BUYDEV
assert N_GLOBAL_ACTIONS == 50
VP_BINS = 31
OPP_DEV_CLASSES = 4
TURN_BIN_EDGES = np.array([0, 2, 4, 6, 9, 12, 16, 21, 28, 37, 50, 70])
N_DEV = len(E.DEV_CARDS)
N_AUX_GLOBAL = VP_BINS + N_DEV * OPP_DEV_CLASSES + len(TURN_BIN_EDGES)


def vp_margin_class(margin: np.ndarray) -> np.ndarray:
    return np.clip(margin, -15, 15) + 15


def opp_dev_class(priv: np.ndarray) -> np.ndarray:
    s1, s2 = E.LAYOUT["priv"]["opp_dev"], E.LAYOUT["priv"]["opp_dev_new"]
    counts = np.rint((priv[:, s1] + priv[:, s2]) * 5).astype(np.int64)
    return np.minimum(counts, OPP_DEV_CLASSES - 1)


def turns_left_class(turns_left: np.ndarray) -> np.ndarray:
    return np.searchsorted(TURN_BIN_EDGES, np.maximum(turns_left, 0), side="right") - 1


_TOPO = E.topology()
EDGE_NODES = np.asarray(_TOPO["edge_nodes"], np.int32).reshape(NE, 2)
TILE_NODES = np.asarray(_TOPO["tile_nodes"], np.int32).reshape(NT, 6)


def _tables() -> dict[str, np.ndarray]:
    nbr = [[] for _ in range(NN)]
    for e, (a, b) in enumerate(EDGE_NODES):
        nbr[a].append((b, e))
        nbr[b].append((a, e))
    tiles = [[] for _ in range(NN)]
    for t, ring in enumerate(TILE_NODES):
        for n in ring:
            tiles[n].append(t)
    nb_node = np.zeros((NN, 3), np.int32)
    nb_edge = np.zeros((NN, 3), np.int32)
    nb_mask = np.zeros((NN, 3), np.float32)
    nt_idx = np.zeros((NN, 3), np.int32)
    nt_mask = np.zeros((NN, 3), np.float32)
    for v in range(NN):
        for k, (u, e) in enumerate(nbr[v]):
            nb_node[v, k], nb_edge[v, k], nb_mask[v, k] = u, e, 1
        for k, t in enumerate(tiles[v]):
            nt_idx[v, k], nt_mask[v, k] = t, 1
    g2 = np.zeros((2 * NE, NN), np.float32)
    s2 = np.zeros((NN, 2 * NE), np.float32)
    deg = nb_mask.sum(1)
    for e, (a, b) in enumerate(EDGE_NODES):
        g2[e, b], g2[NE + e, a] = 1, 1
        s2[a, e], s2[b, NE + e] = 1 / deg[a], 1 / deg[b]
    a_nt = np.zeros((NN, NT), np.float32)
    for t, ring in enumerate(TILE_NODES):
        a_nt[ring, t] = 1
    a_tn = a_nt.T / 6.0
    a_nt = a_nt / a_nt.sum(1, keepdims=True)
    gab = np.zeros((NE, NN), np.float32)
    gab[np.arange(NE), EDGE_NODES[:, 0]] = 1
    gab[np.arange(NE), EDGE_NODES[:, 1]] = 1
    return dict(nb_node=nb_node, nb_edge=nb_edge, nb_mask=nb_mask, nb_deg=deg[:, None], nt_idx=nt_idx,
                nt_mask=nt_mask, nt_deg=nt_mask.sum(1)[:, None], g2=g2, s2=s2, a_nt=a_nt, a_tn=a_tn, gab=gab)


TABLES = _tables()


def split_obs(obs: mx.array):
    B = obs.shape[0]
    i0, i1, i2 = D.node_size, D.node_size + D.edge_size, D.glob_offset
    return (obs[:, :i0].reshape(B, NN, D.f_node), obs[:, i0:i1].reshape(B, NE, D.f_edge),
            obs[:, i1:i2].reshape(B, NT, D.f_tile), obs[:, i2:])


class DenseOps:

    axis = 0

    def __init__(self):
        self.m = {k: mx.array(TABLES[k]) for k in ("g2", "s2", "a_nt", "a_tn", "gab")}
        self.k = K.Fused({**TABLES, "tile_nodes": TILE_NODES, "edge_nodes": EDGE_NODES})

    @staticmethod
    def mix(a, x):
        k, b, d = x.shape
        return (a.astype(x.dtype) @ x.reshape(k, b * d)).reshape(a.shape[0], b, d)

    def entities(self, x):
        return x.transpose(1, 0, 2)

    def batch_major(self, x):
        return x.swapaxes(0, 1)

    def bcast(self, g):
        return g[None]

    def edge_messages(self, ze):
        return ze

    def node_msgs(self, p, ze):
        return self.mix(self.m["s2"], nn.gelu(self.mix(self.m["g2"], p) + mx.concatenate([ze, ze], 0)))

    def tile_to_node(self, q):
        return self.mix(self.m["a_nt"], q)

    def node_to_tile(self, r):
        return self.mix(self.m["a_tn"], r)

    def edge_ends(self, a):
        return self.mix(self.m["gab"], a)


class GatherOps:

    axis = 1

    def __init__(self):
        t = TABLES
        self.nb_node = mx.array(t["nb_node"].reshape(-1))
        self.nb_edge = mx.array(t["nb_edge"].reshape(-1))
        self.nb_w = mx.array((t["nb_mask"] / t["nb_deg"])[None, :, :, None])
        self.nt_idx = mx.array(t["nt_idx"].reshape(-1))
        self.nt_w = mx.array((t["nt_mask"] / t["nt_deg"])[None, :, :, None])
        self.tn_idx = mx.array(TILE_NODES.reshape(-1))
        self.ea = mx.array(EDGE_NODES[:, 0])
        self.eb = mx.array(EDGE_NODES[:, 1])

    @staticmethod
    def take(x, idx, n, k):
        return mx.take(x, idx, axis=1).reshape(x.shape[0], n, k, x.shape[-1])

    def entities(self, x):
        return x

    def batch_major(self, x):
        return x

    def bcast(self, g):
        return g[:, None]

    def edge_messages(self, ze):
        return self.take(ze, self.nb_edge, NN, 3)

    def node_msgs(self, p, zm):
        return (nn.gelu(self.take(p, self.nb_node, NN, 3) + zm) * self.nb_w.astype(p.dtype)).sum(2)

    def tile_to_node(self, q):
        return (self.take(q, self.nt_idx, NN, 3) * self.nt_w.astype(q.dtype)).sum(2)

    def node_to_tile(self, r):
        return self.take(r, self.tn_idx, NT, 6).mean(2)

    def edge_ends(self, a):
        return mx.take(a, self.ea, axis=1) + mx.take(a, self.eb, axis=1)


def _ln_reference(x, w, b, eps: float):
    c = x - x.mean(-1, keepdims=True)
    return c * mx.rsqrt((c * c).mean(-1, keepdims=True) + eps) * w + b


class LayerNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.bias = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x, shift=None):
        if K.available(x):
            s = mx.zeros_like(self.bias) if shift is None else shift
            return K.layer_norm(self.eps)(x, self.weight, self.bias, s)
        return _ln_reference(x if shift is None else x + shift, self.weight, self.bias, self.eps)


def _zero(layer: nn.Linear):
    layer.weight = mx.zeros_like(layer.weight)
    if "bias" in layer:
        layer.bias = mx.zeros_like(layer.bias)


class _Heads(nn.Module):

    def __init__(self, width: int, aux_heads: bool, priv_critic: bool, critic_detach: bool):
        super().__init__()
        self.o_glob = nn.Linear(width, N_GLOBAL_ACTIONS)
        self.o_value = nn.Linear(width, 1)
        _zero(self.o_glob)
        _zero(self.o_value)
        self.aux_heads, self.priv_critic, self.critic_detach = aux_heads, priv_critic, critic_detach
        if aux_heads:
            self.o_aux = nn.Linear(width, N_AUX_GLOBAL)
            _zero(self.o_aux)
        if priv_critic:
            self.c_priv = nn.Linear(E.F_PRIV, width)
            self.o_critic = nn.Linear(width, 1)
            _zero(self.o_critic)

    def __call__(self, z, priv, aux: bool, out: dict):
        if self.aux_heads and aux:
            a = self.o_aux(z)
            i0, i1 = VP_BINS, VP_BINS + N_DEV * OPP_DEV_CLASSES
            out["vp_margin"] = a[:, :i0]
            out["opp_dev"] = a[:, i0:i1].reshape(-1, N_DEV, OPP_DEV_CLASSES)
            out["turns_left"] = a[:, i1:]
        if self.priv_critic and priv is not None:
            zc = mx.stop_gradient(z) if self.critic_detach else z
            out["critic"] = self.o_critic(nn.gelu(zc + self.c_priv(priv.astype(z.dtype))))[:, 0]
        return self.o_glob(z), self.o_value(z)[:, 0]


@dataclass
class HexConfig:
    d: int = 64
    dg: int = 128
    hid: int = 64
    blocks: int = 4
    global_every: int = 2
    head: int = 144
    aux_heads: bool = True
    priv_critic: bool = True
    critic_detach: bool = False
    layout: str = "dense"


class HexBlock(nn.Module):
    def __init__(self, d: int, dg: int, hid: int, update_global: bool):
        super().__init__()
        self.ln_n, self.ln_t, self.ln_g = LayerNorm(d), LayerNorm(d), LayerNorm(dg)
        self.self_n = nn.Linear(d, hid)
        self.msg_n = nn.Linear(d, hid, bias=False)
        self.tile_n = nn.Linear(d, hid, bias=False)
        self.self_t = nn.Linear(d, hid)
        self.node_t = nn.Linear(d, hid, bias=False)
        self.glob = nn.Linear(dg, hid, bias=False)
        self.out_n, self.out_t = nn.Linear(hid, d), nn.Linear(hid, d)
        _zero(self.out_n)
        _zero(self.out_t)
        self.update_global = update_global
        if update_global:
            self.ln_pool = LayerNorm(4 * d)
            self.up_g = nn.Linear(4 * d, dg)
            _zero(self.up_g)

    def __call__(self, hn, ht, g, zm, ops):
        an, at, ag = self.ln_n(hn), self.ln_t(ht), self.ln_g(g)
        gb = ops.bcast(self.glob(ag))
        un = self.self_n(an) + ops.node_msgs(self.msg_n(an), zm) + ops.tile_to_node(self.tile_n(at)) + gb
        ut = self.self_t(at) + ops.node_to_tile(self.node_t(an)) + gb
        hn = hn + self.out_n(nn.gelu(un))
        ht = ht + self.out_t(nn.gelu(ut))
        if self.update_global:
            ax = ops.axis
            pool = mx.concatenate([hn.mean(ax), hn.max(ax), ht.mean(ax), ht.max(ax)], -1)
            g = g + self.up_g(nn.gelu(self.ln_pool(pool)))
        return hn, ht, g

    def fused(self, hn, ht, g, sn, st, zm, ops):
        k, b, d = hn.shape
        an, at, ag = self.ln_n(hn, sn), self.ln_t(ht, st), self.ln_g(g)
        gb = self.glob(ag)
        wn = mx.concatenate([self.self_n.weight, self.msg_n.weight, self.node_t.weight], 0).T
        wt = mx.concatenate([self.self_t.weight, self.tile_n.weight], 0).T
        y = (an.reshape(k * b, d) @ wn).reshape(k, b, -1)
        t = (at.reshape(-1, d) @ wt).reshape(ht.shape[0], b, -1)
        un, ut = ops.k.block(y, t, zm, gb, self.self_n.bias, self.self_t.bias)
        hn = mx.addmm(hn, un, self.out_n.weight.T)
        ht = mx.addmm(ht, ut, self.out_t.weight.T)
        sn, st = sn + self.out_n.bias, st + self.out_t.bias
        if self.update_global:
            pool = mx.concatenate([hn.mean(0) + sn, hn.max(0) + sn, ht.mean(0) + st, ht.max(0) + st], -1)
            g = g + self.up_g(nn.gelu(self.ln_pool(pool)))
        return hn, ht, g, sn, st


class HexNet(nn.Module):
    def __init__(self, cfg: HexConfig | None = None):
        super().__init__()
        self.cfg = c = cfg or HexConfig()
        d, dg, hid = c.d, c.dg, c.hid
        self.emb_n = nn.Linear(D.f_node, d)
        self.emb_t = nn.Linear(D.f_tile, d)
        self.emb_e = nn.Linear(D.f_edge, hid)
        self.emb_g1, self.ln_g0, self.emb_g2 = nn.Linear(D.f_glob, dg), LayerNorm(dg), nn.Linear(dg, dg)
        self.blocks = [HexBlock(d, dg, hid, (i + 1) % c.global_every == 0) for i in range(c.blocks)]
        self.ln_n, self.ln_t, self.ln_g = LayerNorm(d), LayerNorm(d), LayerNorm(dg)
        self.h_glob = nn.Linear(dg, d, bias=False)
        n_node, n_edge = (2 + 5, 1 + 3) if c.aux_heads else (2, 1)
        self.h_node, self.o_node = nn.Linear(d, d), nn.Linear(d, n_node)
        self.h_edge, self.h_edgef, self.o_edge = nn.Linear(d, d), nn.Linear(hid, d, bias=False), nn.Linear(d, n_edge)
        self.h_tile, self.o_tile = nn.Linear(d, d), nn.Linear(d, 1)
        for layer in (self.o_node, self.o_edge, self.o_tile):
            _zero(layer)
        self.ln_pool = LayerNorm(4 * d)
        self.t1, self.tln, self.t2 = nn.Linear(dg + 4 * d, c.head), LayerNorm(c.head), nn.Linear(c.head, c.head)
        self.heads = _Heads(c.head, c.aux_heads, c.priv_critic, c.critic_detach)
        self._ops = DenseOps() if c.layout == "dense" else GatherOps()

    def __call__(self, obs, priv=None, aux: bool = True):
        ops = self._ops
        xn, xe, xt, xg = split_obs(obs.astype(self.emb_n.weight.dtype))
        hn, ht = self.emb_n(ops.entities(xn)), self.emb_t(ops.entities(xt))
        ze = self.emb_e(ops.entities(xe))
        zm = ops.edge_messages(ze)
        g = self.emb_g2(self.ln_g0(nn.gelu(self.emb_g1(xg))))
        if isinstance(ops, DenseOps) and K.available(hn):
            sn = st = mx.zeros((self.cfg.d,), hn.dtype)
            for blk in self.blocks:
                hn, ht, g, sn, st = blk.fused(hn, ht, g, sn, st, zm, ops)
            an, at, ag = self.ln_n(hn, sn), self.ln_t(ht, st), self.ln_g(g)
            c = self.h_glob(ag)
            k, b, d = an.shape
            p = (an.reshape(k * b, d) @ mx.concatenate([self.h_node.weight, self.h_edge.weight], 0).T).reshape(k, b, -1)
            node, edge = ops.k.readouts(p, ze @ self.h_edgef.weight.T, c, self.h_node.bias, self.o_node.weight,
                                        self.o_node.bias, self.h_edge.bias, self.o_edge.weight, self.o_edge.bias)
            tile = ops.k.readout(at @ self.h_tile.weight.T, c, self.h_tile.bias, self.o_tile.weight, self.o_tile.bias)
        else:
            for blk in self.blocks:
                hn, ht, g = blk(hn, ht, g, zm, ops)
            an, at, ag = self.ln_n(hn), self.ln_t(ht), self.ln_g(g)
            c = ops.bcast(self.h_glob(ag))
            node = ops.batch_major(self.o_node(nn.gelu(self.h_node(an) + c)))
            edge = ops.batch_major(self.o_edge(nn.gelu(self.h_edge(ops.edge_ends(an)) + self.h_edgef(ze) + c)))
            tile = ops.batch_major(self.o_tile(nn.gelu(self.h_tile(at) + c)))
        ax = ops.axis
        pool = self.ln_pool(mx.concatenate([an.mean(ax), an.max(ax), at.mean(ax), at.max(ax)], -1))
        z = nn.gelu(self.t2(self.tln(nn.gelu(self.t1(mx.concatenate([ag, pool], -1))))))
        out: dict = {}
        glob_logits, value = self.heads(z, priv, aux, out)
        logits = mx.concatenate([node[..., 0], node[..., 1], edge[..., 0], tile[..., 0], glob_logits], -1)
        if self.cfg.aux_heads and aux:
            out["own_node"] = node[..., 2:]
            out["own_edge"] = edge[..., 1:]
        return logits, value, out


@dataclass
class FactorConfig:
    node_hidden: int = 32
    node_code: int = 8
    edge_hidden: int = 8
    edge_code: int = 4
    tile_hidden: int = 16
    tile_code: int = 8
    glob_hidden: int = 128
    width: int = 256
    layers: int = 2
    ptr: int = 32
    aux_heads: bool = True
    priv_critic: bool = True
    critic_detach: bool = False


class FactorNet(nn.Module):
    def __init__(self, cfg: FactorConfig | None = None):
        super().__init__()
        self.cfg = c = cfg or FactorConfig()
        self.enc_n1, self.enc_n2 = nn.Linear(D.f_node, c.node_hidden), nn.Linear(c.node_hidden, c.node_code)
        self.enc_e1, self.enc_e2 = nn.Linear(D.f_edge, c.edge_hidden), nn.Linear(c.edge_hidden, c.edge_code)
        self.enc_t1, self.enc_t2 = nn.Linear(D.f_tile, c.tile_hidden), nn.Linear(c.tile_hidden, c.tile_code)
        self.enc_g = nn.Linear(D.f_glob, c.glob_hidden)
        flat = NN * c.node_code + NE * c.edge_code + NT * c.tile_code + c.glob_hidden
        self.proj = nn.Linear(flat, c.width)
        self.trunk_ln = [LayerNorm(c.width) for _ in range(c.layers)]
        self.trunk = [nn.Linear(c.width, c.width) for _ in range(c.layers)]
        for layer in self.trunk:
            _zero(layer)
        self.ln_out = LayerNorm(c.width)
        self.ctx = nn.Linear(c.width, 3 * c.ptr, bias=False)
        n_node, n_edge = (2 + 5, 1 + 3) if c.aux_heads else (2, 1)
        self.p_node, self.o_node = nn.Linear(c.node_hidden, c.ptr), nn.Linear(c.ptr, n_node)
        self.p_edge = nn.Linear(c.edge_hidden, c.ptr)
        self.p_ends = nn.Linear(c.node_hidden, c.ptr, bias=False)
        self.o_edge = nn.Linear(c.ptr, n_edge)
        self.p_tile, self.o_tile = nn.Linear(c.tile_hidden, c.ptr), nn.Linear(c.ptr, 1)
        for layer in (self.o_node, self.o_edge, self.o_tile):
            _zero(layer)
        self.heads = _Heads(c.width, c.aux_heads, c.priv_critic, c.critic_detach)
        self._ea = mx.array(EDGE_NODES[:, 0])
        self._eb = mx.array(EDGE_NODES[:, 1])

    def __call__(self, obs, priv=None, aux: bool = True):
        c = self.cfg
        xn, xe, xt, xg = split_obs(obs.astype(self.enc_n1.weight.dtype))
        B = xn.shape[0]
        en, ee, et = nn.gelu(self.enc_n1(xn)), nn.gelu(self.enc_e1(xe)), nn.gelu(self.enc_t1(xt))
        flat = mx.concatenate([self.enc_n2(en).reshape(B, -1), self.enc_e2(ee).reshape(B, -1),
                               self.enc_t2(et).reshape(B, -1), nn.gelu(self.enc_g(xg))], -1)
        h = self.proj(flat)
        for ln, layer in zip(self.trunk_ln, self.trunk):
            h = h + layer(nn.gelu(ln(h)))
        z = self.ln_out(h)
        ctx = self.ctx(z)[:, None, :]
        cn, ce, ct = ctx[..., : c.ptr], ctx[..., c.ptr : 2 * c.ptr], ctx[..., 2 * c.ptr :]
        node = self.o_node(nn.gelu(self.p_node(en) + cn))
        ends = mx.take(en, self._ea, axis=1) + mx.take(en, self._eb, axis=1)
        edge = self.o_edge(nn.gelu(self.p_edge(ee) + self.p_ends(ends) + ce))
        tile = self.o_tile(nn.gelu(self.p_tile(et) + ct))
        out: dict = {}
        glob_logits, value = self.heads(nn.gelu(z), priv, aux, out)
        logits = mx.concatenate([node[..., 0], node[..., 1], edge[..., 0], tile[..., 0], glob_logits], -1)
        if c.aux_heads and aux:
            out["own_node"] = node[..., 2:]
            out["own_edge"] = edge[..., 1:]
        return logits, value, out


NETS = {"hex": (HexNet, HexConfig), "factor": (FactorNet, FactorConfig)}


def make(kind: str, **cfg) -> nn.Module:
    cls, cfg_cls = NETS[kind]
    return cls(cfg_cls(**cfg))


def num_params(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def param_breakdown(model: nn.Module) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, v in tree_flatten(model.parameters()):
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] in ("blocks", "heads", "trunk", "trunk_ln") else parts[0]
        out[key] = out.get(key, 0) + v.size
    return out


def save(model: nn.Module, path: str, meta: dict | None = None):
    model.save_weights(path)
    kind = next(k for k, (cls, _) in NETS.items() if isinstance(model, cls))
    with open(path + ".json", "w") as f:
        json.dump({"kind": kind, "net": asdict(model.cfg), "params": num_params(model), "obs_version": 2,
                   **(meta or {})}, f, indent=1)


def load(path: str) -> nn.Module:
    with open(path + ".json") as f:
        info = json.load(f)
    model = make(info["kind"], **info["net"])
    model.load_weights(path)
    mx.eval(model.parameters())
    return model


if __name__ == "__main__":
    for kind in NETS:
        for flags in ({}, {"aux_heads": False, "priv_critic": False}):
            m = make(kind, **flags)
            mx.eval(m.parameters())
            print(f"{kind:6s} {str(flags or 'all heads'):45s} {num_params(m):,} params")
            if not flags:
                for k, v in param_breakdown(m).items():
                    print(f"    {k:12s} {v:8,}")
