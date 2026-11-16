# Kernel profile and custom kernels

This note records how the network's forward pass was profiled on an M4 Max and which GPU kernels
were replaced, in three rounds. All numbers are for the released network at a batch of 4,096
positions, measured on one day.

## Method

`mx.compile` gives no per-kernel timings, so one HexBlock (block 1, which includes the game-vector
update) was run one operation at a time on real activations, with `mx.eval` after each operation.
Each time is the median of 40 runs. Timing operations in isolation overstates the block: the
isolated times sum to more than the compiled block takes, because compilation fuses neighboring
element-wise operations. The shares are still a fair guide to where the time goes. The whole forward
pass (six blocks, embeddings and heads, compiled) was timed separately for each configuration.

| configuration | one block, isolated ops | whole forward pass | positions / s |
|---|---|---|---|
| built-in kernels | 15.05 ms | 61.5 ms | 67,000 |
| custom LayerNorm | 11.97 ms | 40.8 ms | 100,000 |
| custom LayerNorm and NodeMessages | 8.76 ms | 32.6 ms | 126,000 |
| fused update kernels | 5.67 ms | 25.5 ms | 161,000 |
| fused update kernels, 16-bit | 4.12 ms | 14.9 ms | 276,000 |

The traces below share one time axis. Rows are the three kinds of state a block updates.

## Built-in kernels

![Trace of one block with built-in kernels](../media/kernel_trace_builtin.svg)

| kernel | calls | total ms | share |
|---|---|---|---|
| LayerNorm | 4 | 4.31 | 29% |
| Add | 6 | 4.04 | 27% |
| Linear | 9 | 2.60 | 17% |
| MatMul | 4 | 2.03 | 13% |
| GELU | 4 | 1.57 | 10% |
| Pool | 1 | 0.50 | 3% |
| **all** | 28 | **15.05** | |

Matrix multiplies (Linear and MatMul) are 31% of the block. LayerNorm on the corner tensor
(54 x 4,096 x 64) takes 2.9 ms, seven times a Linear on the same tensor.

## Custom LayerNorm

![Trace of one block with the LayerNorm kernel](../media/kernel_trace_ln_kernel.svg)

| kernel | calls | total ms | share |
|---|---|---|---|
| Add | 6 | 4.04 | 34% |
| Linear | 9 | 2.53 | 21% |
| MatMul | 4 | 2.04 | 17% |
| GELU | 4 | 1.56 | 13% |
| LayerNorm | 4 | 1.30 | 11% |
| Pool | 1 | 0.49 | 4% |
| **all** | 28 | **11.97** | |

The kernel (`_LN_FWD` in `catan/kernels.py`) runs one GPU thread per vector. The thread loops over
the vector three times: once for the mean, once for the variance, once to write
`(x - mean) * rsqrt(var + eps) * weight + bias`. Each vector is read and written once in a single
launch. The arithmetic is done in float32 whatever the storage type.

Over the whole forward pass this saves 20.7 ms: about 3 ms in each of the six blocks, plus the
layer norms in the embedding and the heads.

## Custom NodeMessages

![Trace of one block with both kernels](../media/kernel_trace_both_kernels.svg)

| kernel | calls | total ms | share |
|---|---|---|---|
| Linear | 9 | 2.60 | 30% |
| Add | 5 | 2.23 | 26% |
| LayerNorm | 4 | 1.32 | 15% |
| NodeMessages | 1 | 0.73 | 8% |
| GELU | 3 | 0.72 | 8% |
| MatMul | 2 | 0.65 | 7% |
| Pool | 1 | 0.51 | 6% |
| **all** | 25 | **8.76** | |

The message into a corner is the mean over its neighbors of `gelu(p[neighbor] + z[edge])`. With
built-in kernels this is four operations: a multiply by a 144 x 54 matrix that copies each corner
onto its directed edges, an add of the edge embedding, a GELU on the 144 x 4,096 x 64 result, and a
multiply by a 54 x 144 matrix that averages back. The kernel (since absorbed into `node_update`) runs one thread per
output element. It reads the corner's three neighbor and edge indices from a table, adds, applies
GELU and accumulates. No 144-row intermediate is written and nothing is multiplied by zero. GELU
uses a polynomial approximation of erf with an absolute error below 1.5e-7.

## Fusing the whole layer

![Trace of one block with the fused update kernels](../media/kernel_trace_fused.svg)

| kernel | calls | total ms | share |
|---|---|---|---|
| Linear | 6 | 2.14 | 38% |
| NodeUpdate and TileUpdate | 2 | 1.43 | 25% |
| LayerNorm | 4 | 1.34 | 24% |
| Pool | 1 | 0.50 | 9% |
| GELU | 1 | 0.13 | 2% |
| Add | 1 | 0.12 | 2% |
| **all** | 15 | **5.67** | |

After the two kernels above, additions were 26% of a block and GELU 8%: operations with almost no
arithmetic that each read a full tensor and write it back. The third round removes them
(`catan/kernels.py`, `HexBlock.fused`). The block goes from 25 kernels to 15.

- **One multiply per input.** The three Linear layers that read the normalized corner tensor
  (`self_n`, `msg_n`, `node_t`) are concatenated into one 64 to 192 multiply, and the two that read
  the tile tensor into one 64 to 128 multiply.
- **`node_update`.** One thread per output element reads its own term, the three neighbor messages
  (as in the message kernel, which it replaces), its tiles' term and the game term, adds them,
  applies GELU and writes once. `tile_update` does the same for tiles.
- **Residual in the multiply.** The output Linear and the residual add are one `mx.addmm`. Its bias
  is not added to the tensor: it is carried as a 64-number shift that the next LayerNorm kernel adds
  while reading, so no extra pass over the tensor is needed.
- **Readout kernels.** For the corner, road and tile heads, one thread per output logit computes
  `sum_h W[j, h] * gelu(pre[h]) + b[j]` directly and writes the logits batch-major. The hidden
  tensor and the transpose are never written.

## Gradients

Every kernel has a hand-written backward kernel, registered with `mx.custom_function`. The block's
backward pass is five kernels: the two pre-activation gradients, then the gradients of the merged
multiplies' outputs and of the edge embedding. LayerNorm's backward kernel is one thread per vector
and writes two outputs, the input gradient and the term that sums to the weight gradient.

This matters more than it looks. With the forward pass fused and the backward pass left to the
plain formulas, training fell from 28,500 to 21,000 samples a second, because the gradient had to
recompute the whole layer through the unfused path. With backward kernels it is 40,500.

## What did not work

| Attempt | Result |
|---|---|
| `node_update` with one thread per vector, looping over its 64 outputs | 14.6 ms against 1.1 ms with one thread per output element |
| A hand-written 64 to 192 multiply, one thread per output | 7.9 ms against 0.8 ms for MLX's multiply |
| LayerNorm and the multiply in one kernel | 10.3 ms against 1.3 ms for the two separately |
| Folding LayerNorm's scale and bias into the next multiply's weights | no change end to end (23.5 and 23.7 ms) |
| Expecting fewer kernels to cut the fixed cost of a call | a one-position call is about 1.0 ms before and after |

So a single kernel per layer is not the goal. The multiply stays with the library, and the kernels
around it do everything else in one pass each.

## Half precision

`model.set_dtype(mx.float16)` (or `load_evaluator(ckpt, dtype=mx.float16)`) runs the same kernels in
16-bit. A forward pass takes 14.9 ms instead of 25.5 ms.

![Trace of one block with the fused update kernels in 16-bit](../media/kernel_trace_fused16.svg)
 Logits differ from 32-bit by up to 0.05
and the highest-rated move differs in 7 of 8,192 positions, so it is not the default.

## Checks

- The fused network on 8,192 real positions against the previous one: logits within 2e-5, the same
  highest-rated move in every position.
- Gradients of all 164 parameter tensors against the previous network: within 3e-6 relative.
- `tests/test_model.py` compares outputs and gradients of the fused path with the lookup layout,
  which uses only built-in operations.
- A 100-game search match plays out identically with either version.
- Off the GPU, or for dtypes other than float32 and float16, the network runs the plain formulas.

## Results

All five configurations measured back to back on one day, 4,096 positions a call. Timings move by
about 5% with temperature.

| | forward pass | positions / s | training, samples / s |
|---|---|---|---|
| MLX built-in kernels | 61.5 ms | 67,000 | 21,800 |
| + LayerNorm kernel | 40.8 ms | 100,000 | 24,800 |
| + neighbor-message kernel | 32.6 ms | 126,000 | 28,500 |
| + fused layer, heads and backward kernels | 25.5 ms | 161,000 | 40,500 |
| + half precision | 14.9 ms | 276,000 | not measured |

Search at 256 simulations went from 54,900 to 66,700 simulations a second with the fused kernels.
`mx.compile` now adds about 1% to the forward pass, against about 20% with built-in kernels.

## What is left

A block is now two LayerNorm kernels, two multiplies, two update kernels and two `addmm` calls.
Further gains would come from half precision, or from changing the model: RMS norm in place of
LayerNorm is about 20% cheaper per call and needs no custom kernel, but needs retraining.

## Try it yourself

`CATAN_KERNELS=0` in the environment, or `--kernels 0` on the profile script, runs the network on
MLX's built-in kernels only, the starting point for writing your own. The profile script times the
whole rollout policy, so its numbers differ from the table above: on the same machine it reports
about 90,000 positions a second with built-in kernels and 175,000 with the custom ones.

```
python scripts/profile.py --models hex --kernels 0
python scripts/profile.py --models hex
```

The plain formulas are `HexBlock.__call__` in `catan/model.py`, the fused path is `HexBlock.fused`,
and `test_hexnet_gradients_agree` in `tests/test_model.py` checks any new kernel against them.
