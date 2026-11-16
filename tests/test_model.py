from __future__ import annotations

import os
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from catan import engine as E
from catan import model as M
from test_features import collect_positions, map_state, symmetries


def randomize(model, seed=0, scale=0.2):
    rng = np.random.default_rng(seed)
    params = [(k, mx.array(rng.normal(size=v.shape).astype(np.float32) * scale)) for k, v in tree_flatten(model.parameters())]
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())


def positions(n=6):
    pos = collect_positions(4, seed=7)
    return pos[:: max(1, len(pos) // n)][:n]


def test_shapes_and_sizes():
    pos = positions(4)
    obs = mx.array(np.stack([g.obs() for g in pos]))
    priv = mx.array(np.stack([g.priv() for g in pos]))
    B = obs.shape[0]
    for kind in M.NETS:
        for aux_heads in (True, False):
            for crit in (True, False):
                m = M.make(kind, aux_heads=aux_heads, priv_critic=crit)
                mx.eval(m.parameters())
                assert M.num_params(m) < 500_000, (kind, M.num_params(m))
                logits, value, aux = m(obs, priv)
                assert logits.shape == (B, E.NUM_ACTIONS) and value.shape == (B,)
                assert float(mx.abs(logits).max()) == 0.0 and float(mx.abs(value).max()) == 0.0
                assert ("critic" in aux) == crit
                if crit:
                    assert aux["critic"].shape == (B,)
                if aux_heads:
                    assert aux["vp_margin"].shape == (B, M.VP_BINS)
                    assert aux["opp_dev"].shape == (B, 5, M.OPP_DEV_CLASSES)
                    assert aux["turns_left"].shape == (B, len(M.TURN_BIN_EDGES))
                    assert aux["own_node"].shape == (B, E.NUM_NODES, 5)
                    assert aux["own_edge"].shape == (B, E.NUM_EDGES, 3)
                _, _, aux2 = m(obs, None, aux=False)
                assert aux2 == {}


def test_hexnet_layouts_agree():
    pos = positions(6)
    obs = mx.array(np.stack([g.obs() for g in pos]))
    priv = mx.array(np.stack([g.priv() for g in pos]))
    a = M.HexNet(M.HexConfig(layout="dense"))
    b = M.HexNet(M.HexConfig(layout="gather"))
    randomize(a)
    b.update(a.parameters())
    la, va, xa = a(obs, priv)
    lb, vb, xb = b(obs, priv)
    np.testing.assert_allclose(np.array(la), np.array(lb), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(va), np.array(vb), rtol=1e-4, atol=1e-4)
    for k in xa:
        np.testing.assert_allclose(np.array(xa[k]), np.array(xb[k]), rtol=1e-4, atol=1e-4, err_msg=k)


def test_hexnet_gradients_agree():
    import mlx.nn as nn

    pos = positions(6)
    obs = mx.array(np.stack([g.obs() for g in pos]))
    priv = mx.array(np.stack([g.priv() for g in pos]))
    weights = mx.array(np.random.default_rng(1).normal(size=(len(pos), E.NUM_ACTIONS)).astype(np.float32))
    a = M.HexNet(M.HexConfig(layout="dense"))
    b = M.HexNet(M.HexConfig(layout="gather"))
    randomize(a)
    b.update(a.parameters())

    def loss(model):
        logits, value, aux = model(obs, priv)
        return (logits * weights).mean() + (value * value).mean() + sum((v * v).mean() for v in aux.values())

    ga = dict(tree_flatten(nn.value_and_grad(a, loss)(a)[1]))
    gb = dict(tree_flatten(nn.value_and_grad(b, loss)(b)[1]))
    assert ga.keys() == gb.keys()
    for k in ga:
        x, y = np.array(ga[k]), np.array(gb[k])
        np.testing.assert_allclose(x, y, rtol=2e-3, atol=2e-4 * max(1.0, float(np.abs(y).max())), err_msg=k)


def test_hexnet_equivariance():
    syms = symmetries()
    net = M.HexNet()
    randomize(net, seed=1)
    h = E.Game(seed=0)
    for g in positions(4):
        st = g.state()
        obs, priv = [g.obs()], [g.priv()]
        for npm, epm, tpm in syms:
            h.set_state(map_state(st, npm, epm, tpm))
            obs.append(h.obs())
            priv.append(h.priv())
        logits, value, aux = net(mx.array(np.stack(obs)), mx.array(np.stack(priv)))
        logits, value = np.array(logits), np.array(value)
        aux = {k: np.array(v) for k, v in aux.items()}
        for s, (npm, epm, tpm) in enumerate(syms, start=1):
            l0, l1 = logits[0], logits[s]
            for lo, n, perm in ((E.A_SETTLE, 54, npm), (E.A_CITY, 54, npm), (E.A_ROAD, 72, epm), (E.A_ROBBER, 19, tpm)):
                np.testing.assert_allclose(l1[lo + perm], l0[lo : lo + n], rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(l1[E.A_BUYDEV :], l0[E.A_BUYDEV :], rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(value[s], value[0], rtol=1e-3, atol=1e-3)
            for k in ("vp_margin", "opp_dev", "turns_left", "critic"):
                np.testing.assert_allclose(aux[k][s], aux[k][0], rtol=1e-3, atol=1e-3, err_msg=k)
            np.testing.assert_allclose(aux["own_node"][s][npm], aux["own_node"][0], rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(aux["own_edge"][s][epm], aux["own_edge"][0], rtol=1e-3, atol=1e-3)


def test_save_load(tmp="/tmp"):
    path = os.path.join(os.environ.get("TMPDIR", tmp), "catan_model_test.safetensors")
    obs = mx.array(np.stack([g.obs() for g in positions(2)]))
    for kind in M.NETS:
        m = M.make(kind, aux_heads=False)
        randomize(m, seed=3)
        M.save(m, path, {"iter": 1})
        m2 = M.load(path)
        np.testing.assert_allclose(np.array(m(obs)[0]), np.array(m2(obs)[0]), rtol=1e-6, atol=1e-6)
    os.remove(path)
    os.remove(path + ".json")


if __name__ == "__main__":
    test_shapes_and_sizes()
    test_hexnet_layouts_agree()
    test_hexnet_gradients_agree()
    test_hexnet_equivariance()
    test_save_load()
    print("model tests passed")
