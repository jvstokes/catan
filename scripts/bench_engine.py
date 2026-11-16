import sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from catan import engine as E

def bench(n, threads, steps=300):
    env = E.VecEnv(n, seed=1, threads=threads)
    obs, mask, player = env.reset()
    rng = np.random.default_rng(0)
    t_env = 0.0; games = 0; decisions = 0
    for _ in range(steps):
        acts = (rng.random(mask.shape, dtype=np.float32) * mask).argmax(1).astype(np.int32)
        t0 = time.perf_counter()
        obs, mask, player, done, info = env.step(acts)
        t_env += time.perf_counter() - t0
        games += int(done.sum())
    env.close()
    return n * steps / t_env, games / t_env

for n, th in [(1024, 1), (1024, 4), (4096, 8), (4096, 12), (8192, 12), (16384, 16)]:
    sps, gps = bench(n, th)
    print(f"envs={n:6d} threads={th:2d}: {sps/1e3:8.1f}k decisions/s  {gps:7.1f} games/s")
