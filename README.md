# Catan

I trained the #1 ranked catan model in the world on my macbook.
- AlphaZero-style RL is core training phase, after PPO self play
- With custom Metal kernels, it runs over twice as fast as stock MLX
- It beats VINCO, the next-best model in 74/100 games
- It’s also smaller, at ~487,000 parameters

Here’s the process, code, and weights so you can too

## Introduction

Catan has such a strong following because it’s a perfect combination of strategy and luck. The board is different each game, and each dice role can change the outcome. But in the midst of that chaos, you still need long-term strategic planning, which feels more like real life than chess or poker.

Last month, Distributed cognition launched Vinco, a model trained specifically for 1v1 catan. But the comparisons were against frontier langauge models, which don’t make sense because this isn’t a language task. So in [*I could do that*](https://www.youtube.com/watch?v=9aGRHOpMRUg&t=279s) fashion, I made my own.

![The search choosing the first settlement](media/search_opening.gif)

Fig 1. How the model forcasts the impact of decisions across 2000+ simulations to find the most strategic opening move for this board.

## The game

As a brief background of catan: Basically, your goal is to develop your settlement faster than others. You score points by acquiring resources and using those resources to building roads, settlements, and cities. Your rate of acquisition depends on where you build, so it’s a self-reinforcement loop: More building yields more resources, which unlocks more building. Early strategy becomes incredibly important: Even in your first move, you have to forecast the optimal position to start and where to expand.

The model’s job is to take in the board and player state, and rate the next best moves.

![One decision](media/one_decision.svg)

*Figure 2. One decision. Blue has one wheat, which pays for a settlement at A or a development card but not both. without search, the model estimates that a building a settlement at A is the right decision because it leads to faster resource production, even though a robber on sq.6 temporarily takes all resources from that square.* 

## Training the model

We want the model to use both system 1 and system 2 thinking, just like people. Roughly, this means: 1. Given a state, can I instinctually tell what moves are good? and 2. Suppose I take each move, what might the rest of the game look like, across the distribution of future turns and luck?

The obvious choice for training this is the same way AlphaZero is trained: RL with self play, guided by search. In short, the model searches many moves in the future (system 2) and trains the model to estimate the win distribution just from that state (system 1).

But then I remembered the dice: **Unlike AlphaZero, Catan has randomness in each turn, so you’d have to condition not only on opponent moves, but also the dice at each step**. This felt computationally less tractable on a laptop, and when initializing the model the value head is so bad that the search is noisy. **I’d rather just let the model play each game through to the end, so that we get more bits of true feedback (W/L) per unit of computation** initially. So I used a different strategy, in two stages:

1. **Bootstrap with PPO self-play.** The model plays itself for hundreds of millions of decisions. The only reward is winning or losing: there is no reward model and no separate critic.

2. **Refine with AlphaZero-style search.** About 9,000 games, with a 256-simulation search choosing every move. The model is trained to predict what the search concluded.

![PPO first, then search-guided RL](media/search_vs_ppo.svg)

*fig 3: Our method starts with PPO to get more initial signal, then refines with search guided RL.*

With this method, we gained a lot of early data and ended up with a value head that closely matched the true outcome distribution. This basically means that our model is good at forecasting the future, even in the face of noise.

![Predicted against actual win rate](media/calibration.svg)

*Figure 4. Predicted chance of winning against the share of those positions actually won: 794,934 positions from 4,096 games. Value predictions are near perfect.* 

## The model

The model is a graph neural network, wired like the board. in Each layer a corner updates its vector from its neighboring corners, the roads between them, and the tiles it touches.

![Corners, edges and tiles](media/board_graph.svg)

*Figure 5. A mini board and it’s relevant objects for teh model*

I chose this over a transformer for a few reasons:

1. The most relevant information for a tile is local, so I’d rather spend flops here.
2. This doesn’t have to learn positional embeddings, because the layout is built in
3. Each corner can then learn the same weights, so 487,000 params are enough.

In this architecture, because each layer only passes information to its direct neighbors, the depth of the network corresponds to how far the news travels between corner vectors. beyond 6 layers the performance boost was diminishing.

![How far information travels in six layers](media/reach.svg)

*Figure 6. Distance in edges from the corner marked 0, on the full board. Each layer moves information one edge further, so six layers reach the 27 numbered corners directly. The rest are reached through the tiles and the game vector.*

separate heads learn the the score for each of the 249 possible moves, which after a softmax gives us our win probabilities per move.

![The network end to end](media/architecture.svg)

*Figure 7. The full network. Figure 8 shows one of its six layers.*

![One HexBlock](media/hexblock.svg)

*Figure 8. One HexBlock. a\_n, a\_t and a\_g are the layer-normalized inputs. A corner's update sums four terms: itself; messages from neighboring corners; its tiles (A\_nt); and the game vector. A tile's update sums itself, its six corners (A\_tn) and the game vector. Every second block, the game vector is updated from the mean and max of the new corner and tile vectors.*

## The search

Before each move, the model searches: it tries 16 candidate moves, plays each forward about 2,000 times in total, and keeps dropping the weaker half. Because Catan has dice, the search branches on every possible roll, weighted by its odds. Because the opponent's cards are hidden, it repeats the search over four hands they might hold.

![One search](media/search_tree.svg)

*Figure 9. One search. From our move, the tree branches on every dice outcome and on the opponent's replies. At the end of each line the model rates the position.*

![A full game of the model against itself](media/selfplay_game.gif)

*A full game of the model against itself in 30 seconds, 2,048 simulations per decision. Each side's search tree grows beside the board while it decides, and the chart below tracks who the model thinks is winning.*

## Making it fast on a Mac

Self-play needs hundreds of millions of model evaluations, so the speed of execution is super important. A goal with this project is that it can be trained on consumer hardware, and also to get more reps in optimizing Metal kernels. hope it helps!

The first step is of course to **batch everything**. The optimal batch size of course depends on your hardware. The initial linear growth is the fixed overhead of calling the model irrespective of batching, and it levels off once GPU capacity becomes the bottleneck. If you have fewer GPU cores or memory speed, your throughput and optimal batch size will level off lower.

![Throughput against batch size](media/batch_scaling.svg)

*Figure 10. Network throughput against batch size. Throughput grows linearly with the batch (dashed line) and levels off near 1,024 positions a call, reaching 170,000 positions a second.*

**Next we can get speedups by writing the board's wiring as a matrix.** The most repeated step is "each corner sums its neighbors' vectors". It can be written as index lookups, or as one multiplication by a fixed 54 by 54 matrix with a 1 where two corners are neighbors. The matrix form does nearly twice the arithmetic, because most of the matrix is zeros, and it is 52% faster, because one large multiplication suits a GPU better than many small lookups.

![Lookups and one matrix multiply](media/message_passing.svg)

*Figure 11. The two forms on the six corners of one tile. Left: corner 1 reads its neighbor list and adds vectors 2 and 6; this repeats for every corner of every game in the batch. Right: one multiplication by the adjacency matrix computes every corner's sum at once. The matrix never changes, because the board has the same shape in every game.*

![The two forms compared](media/layout_benchmark.svg)

*Figure 12. The matrix form does 1.87 times the arithmetic and runs 1.52 times faster at inference and 1.36 times faster in training.*

## Kernel Optimization

Next, the fun part. This was the profile of each hexblock forward pass when starting with default MLX kernels.

![One layer with built-in kernels](media/kernel_trace_builtin.svg)

*Figure 13. One layer with MLX's built-in kernels, each operation timed alone at 4,096 positions. Rows are the corner, tile and game vectors. LayerNorm on the corners is the widest box.*

**LayerNorm:** The largest single cost, 30%, was layer normalization: MLX's built-in layernorm is optimized for comparatively large vectors, say 4096 dim, where it’s worthwhile to split the vector across gpu threads, gaining parallelism at the cost of syncronization. But our network is tiny, at 64 dim. So I set one gpu thread per vector, which computes the mean, spread, and writes the result. It’s 5x faster!

![One layer with the layer-norm kernel](media/kernel_trace_ln_kernel.svg)

*Figure 14. After the layer-norm kernel: 12.0 ms, from 15.1 ms.* \[*future work; most language models use RMSnorm instead of LayerNorm, which drops the spread term and enables more fusion. How much faster might we get for this?*\]

**Neighbor messages:** Each corner needs the average of its neighbors' vectors, each combined with the road between them. Stock MLX did this in four operations: copy every corner's vector onto its 144 directed roads, add each road's vector, apply GELU, then average back onto the 54 corners. That writes three tensors nearly three times the size of the corner tensor and reads each one back. Fusing all four takes this from 4.0 ms to 0.7 ms.

![One layer with the layer-norm and neighbor-message kernels](media/kernel_trace_both_kernels.svg)

*Figure 15. After the neighbor-message kernel: 8.8 ms. A quarter of what is left is additions.*

**The whole layer:** Additions and GELU do almost no arithmetic, but each reads the whole tensor from memory and writes it back. Three fusions remove those passes:

- **Linear multiplies:** Three linear layers read the same corner vectors. We can fuse this into a multiply with a 3x larger output.
- **One update:** A corner's update was the message kernel, a tile-averaging multiply, three additions and a GELU. One kernel now does all of it and writes once.
- **Skip connection:** The output multiply and the "old plus update" addition become one operation.

**The backward pass:** Training runs every operation backwards to get gradients. MLX can't differentiate a custom kernel, so without help it runs the original ops. We write a matching backwards kernel for each forward, so training went from 28,500 to 40,500 samples a second.

![One layer with the fused kernels](media/kernel_trace_fused.svg)

*Figure 16. After fusing the layer: 5.7 ms, in 15 kernels where there were 28.*

![One forward pass after each step](media/kernel_steps.svg)

*Figure 17. One forward pass of 4,096 positions after each step.* 

The custom kernels are numerically identical to before. Against stock MLX it is 2.4 times faster at inference and 1.9 times faster in training.

The full profile, and what didn't work, is in [docs/kernels.md](docs/kernels.md).

## Other optimizations

**Compile the graphs.** By default MLX is lazy. `mx.compile` traces the function once, replays the cached graph and fuses the small elementwise ops into single kernels, so time is spent on compute instead of overhead.

**Overlap the game with the network.** The trainer splits its games into two halves and submits them with `mx.async_eval`. While the GPU evaluates one half, the CPU steps the other. This adds about 14%.

![One step of 4,096 games](media/rollout_timeline.svg)

*Figure 18. One step of 4,096 games drawn to scale. Overlapping reduces idle gpu time.*

| Version | Positions / s | Gain from this step |
|---|---|---|
| Obvious MLX: neighbor lookups, no compile, one position per call | 940 |  |
| + batch 4,096 positions per call | 42,000 | 45× |
| + `mx.compile` | 50,000 | 1.2× |
| + board wiring as a matrix | 67,000 | 1.3× |
| + custom kernels | 171,000 | 2.5× |

From baseline, ours is almost 200x faster. Much of that is batching, which will change based on hardware.

## Playing against VINCO

Finally, we run against VINCO, the model that inspired this work, at [catan.dcog.com](https://catan.dcog.com). It wins 74/100 games, and climbs to the top of the leaderboard.

![The catan.dcog.com leaderboard](media/leaderboard.svg)

## Future work

If you want to build on this work to train an even better model, here are a couple threads worth exploring:

- **Guessing the opponent's hand.** The search samples four hands the opponent might hold, almost at random. Could a learned model infer the hand from how they have played, and would the search play better for it?
- **AlphaZero first, no PPO.** I bootstrapped with PPO because search is expensive on a laptop. With more compute, does a pure search-trained model end up stronger?
- **Attention.** The network only passes information between neighbors. Would a layer or two of attention on top help with long-range plans, like two road networks about to meet?
- **Modeling the opponent.** Can your model learn how the opponent is playing, to alter strategy to counter it?
- **RMS norm instead of layer norm.** I wrote a custom kernel because MLX's built-in layer norm was the slowest operation in the model. MLX's built-in RMS norm is already faster than my kernel on the same data, with no custom code. The released weights were trained with layer norm, so switching means retraining. Does the model play as well with it?

## Run it

You need an Apple silicon Mac, Python 3.12 and a C++ compiler.

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
engine/build.sh
.venv/bin/python -m pytest -q tests/
.venv/bin/python scripts/eval_search.py --ckpt weights/catan.safetensors --sims 256 --games 100 --opponents greedy
```

The last command plays the model with search against a scripted bot. The training commands and the full feature list are in [docs/reference.md](docs/reference.md), and the kernel work is in [docs/kernels.md](docs/kernels.md).

The code and the weights are released under the MIT license ([LICENSE](LICENSE)).
