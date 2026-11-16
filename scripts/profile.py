from __future__ import annotations

import argparse
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from catan import engine as E
from catan import model as M
from catan import ppo as P

NOAUX = dict(aux_heads=False, priv_critic=False)
MAKERS = {
    "hex": lambda: M.HexNet(M.HexConfig(blocks=6, **NOAUX)),
    "hex_gather": lambda: M.HexNet(M.HexConfig(blocks=6, layout="gather", **NOAUX)),
    "factor": lambda: M.FactorNet(M.FactorConfig(**NOAUX)),
}


def rate(fn, secs: float, n_items: int) -> float:
    for _ in range(3):
        fn()
    n, t0 = 0, time.perf_counter()
    while n < 3 or time.perf_counter() - t0 < secs:
        fn()
        n += 1
    return n * n_items / (time.perf_counter() - t0)


def matmul_flops(model, obs) -> float:
    count = [0]
    lin_call, mix = nn.Linear.__call__, M.DenseOps.mix

    def lin(self, x):
        count[0] += 2 * x.size // x.shape[-1] * self.weight.size
        return lin_call(self, x)

    def mix_counted(a, x):
        count[0] += 2 * a.shape[0] * x.size
        return mix(a, x)

    available = M.K.available
    nn.Linear.__call__, M.DenseOps.mix, M.K.available = lin, staticmethod(mix_counted), lambda x: False
    try:
        model(obs[:1], None, aux=False)
    finally:
        nn.Linear.__call__, M.DenseOps.mix, M.K.available = lin_call, staticmethod(mix), available
    return float(count[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--secs", type=float, default=1.5)
    ap.add_argument("--models", default="hex,hex_gather")
    ap.add_argument("--bf16", type=int, default=0)
    ap.add_argument("--infer_batches", default="256,1024,4096,16384")
    ap.add_argument("--train_batches", default="4096,16384")
    ap.add_argument("--kernels", type=int, default=1, help="0 runs the network on MLX's built-in kernels only")
    args = ap.parse_args()
    M.K.ENABLED = bool(args.kernels)
    mx.random.seed(0)
    env = E.VecEnv(16384, seed=0, threads=10)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(60):
        env.step((rng.random(env.mask.shape) * env.mask).argmax(1).astype(np.int32))
    obs, mask = env.obs.copy(), env.mask.copy().astype(bool)
    env.close()

    names = args.models.split(",")
    nets, policy, step = {}, {}, {}
    for k in names:
        nets[k] = MAKERS[k]()
        mx.eval(nets[k].parameters())
        print(f"{k:12s} {M.num_params(nets[k]):>9,} params  {matmul_flops(nets[k], mx.array(obs)) / 1e6:6.2f} MFLOP/sample")
        opt = optim.Adam(learning_rate=1e-6)
        opt.init(nets[k].trainable_parameters())
        step[k] = P.make_train_step(nets[k], opt, P.LossConfig())
    for k in names:
        policy[k] = P.make_policy_fn(nets[k], critic=False)
        if args.bf16:
            net = MAKERS[k]()
            net.set_dtype(mx.bfloat16)
            mx.eval(net.parameters())
            policy[k + "_bf16"] = P.make_policy_fn(net, critic=False)

    infer = {k: {} for k in policy}
    for b in (int(s) for s in args.infer_batches.split(",")):
        x, m = mx.array(obs[:b]).astype(mx.float16), mx.array(mask[:b])
        g = mx.random.gumbel(shape=m.shape)
        mx.eval(x, m, g)
        for _ in range(args.reps):
            for k, p in policy.items():
                infer[k].setdefault(b, []).append(rate(lambda: mx.eval(p(x, m, g)), args.secs, b))
    train = {k: {} for k in step}
    for mb in (int(s) for s in args.train_batches.split(",")):
        x, m = mx.array(obs[:mb]).astype(mx.float16), mx.array(mask[:mb])
        act = mx.array((rng.random((mb, E.NUM_ACTIONS)) * mask[:mb]).argmax(1).astype(np.int32))
        adv = mx.array(rng.normal(size=mb).astype(np.float32))
        ret = mx.array(rng.uniform(-1, 1, mb).astype(np.float32))
        z = mx.zeros((mb,))
        aux_t = [mx.zeros(s, mx.int32) for s in (mb, mb, (mb, 54), (mb, 72), (mb, 5))]
        a = (x, None, m, act, z - 5.0, adv, ret, *aux_t, z, mx.array(0.01), mx.zeros((mb, E.NUM_ACTIONS), mx.float16), mx.array(0.0))
        for _ in range(args.reps):
            for k, s in step.items():
                train[k].setdefault(mb, []).append(rate(lambda: mx.eval(s(*a)), args.secs * 2, mb))

    base = names[0]
    for title, table, unit in (("Inference (rollout policy, fp16 obs)", infer, "b"), ("Train step (compiled)", train, "mb")):
        print(f"\n{title}, samples/s, median of {args.reps} interleaved reps:")
        for k, d in table.items():
            cells = [f"{unit}={n:5d} {np.median(v) / 1e3:6.1f}k ({np.median(v) / np.median(table[base][n]):4.2f}x)" for n, v in d.items()]
            print(f"  {k:16s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
