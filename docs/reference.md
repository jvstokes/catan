# Catan

This is a 487,335-parameter network for two-player Catan. Playing with search, it beats VINCO,
Distributed Cognition's ~0.5M-parameter 1v1 model (https://distributed.inc/research/solving-1v1-catan/):
56 wins in 77 ranked games on https://catan.dcog.com (73%).

![The leaderboard on catan.dcog.com after those games](../media/leaderboard.svg)

*Figure 1. The ranked leaderboard on catan.dcog.com after those games, redrawn from the site. The
model played on my account, which started at 3200 and ended at 3201. VINCO is fixed at 3000. A "p"
marks a provisional rating. The account's record there counts two wins outside the 77 recorded games.*

The game and the search are C++. The network, its training and its inference run on a MacBook with MLX.

One search choosing the first settlement ([video](../media/search_opening.mp4)):

[![The search choosing the first settlement](../media/search_opening.gif)](../media/search_opening.mp4)

## The game

Two players race to 15 points. Points come from settlements and cities built on the corners of the
board, from the longest chain of roads, from the most knights played, and from victory cards.

A turn is a dice roll, then any number of actions, then passing. A player has 249 possible actions
in total. On a given turn only a few are legal: the ones the player can afford, in the places their
roads reach.

![The 249 actions by kind](../media/moves.svg)

*Figure 2. The 249 actions by kind. Settlements and cities are one action per corner (54), roads
one per edge (72), robber moves one per tile (19). Bank trades are one per pair of resources.
Development-card plays are the knight, road building, 15 year-of-plenty picks and 5 monopolies.
Discards (after a 7) are one per resource.*

The model answers one question a couple of hundred times a game: given the board and my hand, which
legal action is best? Figure 3 is one instance from a game the model played against itself.

![One real decision with the model's rating of each option](../media/one_decision.svg)

*Figure 3. One decision. Blue has one wheat, which pays for a settlement at A or a development
card but not both. The bars are the released model's output for this position before any search:
it favors the settlement, considers ending the turn or buying a card, and rules out all nine
roads (dashed). It rates Blue's chance of winning at 52%. Black is the opponent; the dark disc is
the robber.*

## How it learns

The model uses no outside data. It learned from its own games.

**Instinct.** The model looks at a position once and outputs a rating for every legal action and
a chance of winning. Figure 3 shows exactly this output.

**Search.** Before each move, the player imagines about 2,000 continuations, dice included, and
asks the model who is winning at the end of each. It plays the action that held up. This overrules
the model's first choice at about one decision in four.

**Practice.** The model plays against itself with the search switched on. Each move the search
chose becomes a training example: the model is trained to rate that move highest without searching.
The next search then starts from a better instinct.

![The practice loop](../media/practice_loop.svg)

*Figure 4. One move of practice. The model's instinct suggests moves, the search checks them by
playing forward, the move that held up is recorded, and the model is trained toward it.*

**The win estimate is trained like a forecaster.** The model says "70%" at a position and later
sees whether that player won. Across all positions it calls 70%, about 70% should be won. Figure 5
shows that this holds.

![Predicted against actual win rate](../media/calibration.svg)

*Figure 5. Predicted chance of winning against the share of those positions actually won:
794,934 positions from 4,096 games of the released model against itself, in ten groups by
prediction. A perfect forecaster lies on the dashed line.*

**It learns from the search, not from results.** One game of Catan is mostly decided by dice. Over
one stretch of 71 games against VINCO, 24 of our 25 losses had the dice against us by the model's
own accounting. So the training target for each move is what the search concluded about that move,
not who won the game. The opponent's cards are hidden, so the search samples several hands they
might hold and searches each.

## The dice

The dice make this harder than chess or Go in three ways. None of them makes the method wrong,
because luck is fair: over many games it favors neither player, so the better player still wins
more often. The dice cost games, not correctness. Each fix below replaces one roll that happened
with the average over the rolls that could have happened.

**A result says little about how well a game was played.** A win in chess means the winner played
better. A win in Catan often means the winner rolled better. Scored against results, the model's
win estimate at the opening placements is barely better than a coin flip. The fix is the training
target described above: the search has already averaged over the dice, so what it concluded about
a move is a much steadier signal than who won.

**The search has to branch on every roll.** A roll has 11 possible totals, so the tree widens much
faster than in a game without chance and each line gets fewer simulations. The search weights every
outcome by its exact probability instead of sampling one roll. The site's dice are "balanced", with
odds that shift with the rolls so far, and the engine reproduces those odds exactly.

**Small improvements are hard to measure.** Two players 2 points of win rate apart need thousands of
games to tell apart. I ran nine search settings for 400 games each, and chance alone explained the
differences between them. So I price the luck in every game (`catan/luck.py`). At each roll, card
draw and steal, the model's win estimate after the outcome that came, minus its average over all
the outcomes that could have come, is that event's luck. A game's result minus its total luck
measures the same win rate with less noise: in a 2,000-game match one adjusted game was worth about
1.7 plain ones.

## The model

The model is a graph neural network (`catan/model.py`). I chose this over a transformer because
the board already is a graph, and a network wired like the board does not have to learn the board's
layout. It also reuses the same weights at every corner, so it learns what a good settlement spot
looks like once instead of 54 times. That is why 487,335 parameters are enough.

The board has 54 corners, 72 edges and 19 tiles. The model holds a vector of 64 numbers for each
corner and each tile, and one vector of 128 numbers for the rest of the game state (hands, bank,
development cards, dice).

![Corners, edges and tiles](../media/board_graph.svg)

*Figure 6. The graph, shown on 7 of the 19 tiles. A corner is where a settlement or city goes. It
has two or three neighbors, each one edge (a road slot) away, and touches up to three tiles.*

**Input.** The position as the player to move sees it: the board, both players' buildings, their
own hand, and what is public about the opponent. The opponent's hidden cards are not included.

None of the input sizes was chosen as a number. Each is the count of facts the model is told about
one corner, one edge, one tile, or the game. A fact with several possible values takes one slot per
value: a tile's number token is one of ten (2 to 12 without 7), so it takes ten slots, and exactly
one of them is set. The input is already numeric, so there are no token embeddings.

Each corner has 38 features:

| Features | What they say |
| --- | --- |
| 4 | whose settlement or city is here, if any |
| 1 | a settlement is allowed here (nothing on this corner or next to it) |
| 2 | each player's roads touch this corner |
| 6 | the port here, by type |
| 9 | what a building here would produce: by resource (5), in total with and without the robber's tile (2), how many tiles are land (1), how many different resources (1) |
| 1 | the robber is on a neighboring tile |
| 2 | each player could settle here now |
| 10 | how many roads each player is away from here: 0, 1, 2, 3, or 4 and more |
| 1 | the chance the next roll pays this corner |
| 2 | how much a settlement here would shorten each player's longest road |

Each edge has 8 features:

| Features | What they say |
| --- | --- |
| 2 | whose road is here, if any |
| 2 | each player could build a road here now |
| 2 | how much a road here would lengthen each player's longest road |
| 2 | the edge is on the coast; the edge carries a port |

Each tile has 28 features:

| Features | What they say |
| --- | --- |
| 6 | the resource, or desert |
| 11 | the number token (10) and how often it is rolled (1) |
| 1 | the robber is here |
| 2 | how much each player has built around the tile |
| 2 | how much each player loses if the tile is robbed |
| 4 | the robber may move here; I could steal by moving it here; the opponent could steal from me; it would block my own production |
| 2 | the chance of this number on my next roll and on the opponent's |

The game has 230 features:

| Features | What they say |
| --- | --- |
| 18 | both hands by resource, hand sizes, the bank and the size of the card deck |
| 21 | development cards: mine by type, those played by each player, how many the opponent holds |
| 9 | points, who holds Longest Road and Largest Army, road lengths |
| 6 | settlements, cities and roads each player has left to build |
| 27 | where we are in the turn: phase, whose turn, whether the dice are rolled, pending discards, what I traded for this turn |
| 10 | each player's trade rate for each resource |
| 28 | the state of the balanced dice |
| 14 | the last roll, who is protected from the robber, points still needed to win |
| 22 | the odds of each total on my next roll and on the opponent's |
| 20 | each player's production by resource, with and without the robber |
| 12 | each player's best open settlement spot and number of spots, within 0, 1 and 2 new roads |
| 24 | for a road, settlement, city and development card: how many cards each player is short, and how many rolls until they can afford it |
| 13 | what the opponent's hidden cards probably are, and the odds of my next draw |
| 6 | points each player could gain right now, and how far each is from Longest Road and Largest Army |

Many of these are facts a person reads off the board at a glance but a small network would need
many layers to work out: how many roads away a corner is, what a road does to the longest road, the
odds of the next roll. The game code computes them exactly, so the network's capacity goes to
judgment and not to counting. Every feature is checked against a separate implementation in
`tests/test_features.py`. `docs/model.md` lists each one by name.

One linear layer per kind maps the features to the vectors above.

**Size.** The total had a ceiling: VINCO has about 0.5M parameters, and I wanted to beat it with
fewer. The other sizes were picked to fit under that ceiling, not found by a sweep.

- 6 layers: enough for information to cross half the board corner to corner (Figure 7).
- 64 numbers per corner and tile: almost all of the network's work is repeated at 54 corners and 19
  tiles, so this width sets both the cost of a forward pass and the parameter count.
- 128 numbers for the game: there is one game vector against 73 corner and tile vectors, so making
  it wider costs little, and it carries the 230 game features.

Where the 487,335 parameters are:

| Parameters | Part |
| --- | --- |
| 51,264 | the input layers (most of it the 230 game features into 128) |
| 326,016 | the 6 layers |
| 25,540 | the heads that score settlements, cities, roads and robber moves |
| 84,515 | the trunk that scores the other 50 actions and the win probability |

**Layers.** The model has 6 layers. In each, a corner's vector is updated from its neighboring
corners (with the road between them, if any), from the tiles it touches, and from the game vector.
A tile's vector is updated from its six corners. Every second layer, the game vector is updated
from a summary of all corners and tiles.

![How far information travels in six layers](../media/reach.svg)

*Figure 7. Distance in edges from the corner marked 0, on the full board. Each layer moves
information one edge further, so six layers reach the 27 numbered corners directly. The rest are
reached through the tiles and the game vector.*

**Output.** A score for each of the 249 actions and one win probability. Each action is scored
from the place it happens: settlements and cities from the corner's vector, roads from the two
corners at the road's ends, robber moves from the tile's vector, and the rest from the game vector.
Illegal actions are masked before the softmax.

![The network end to end](../media/architecture.svg)

*Figure 8. The network. Per-kind linear layers embed the corner, edge, tile and game features
(x) into h_n, z_e, h_t and g. Six HexBlocks update h_n, h_t and g; the edge embeddings z_e are
inputs to every block and are not updated. After a LayerNorm, three heads score the board actions,
each also conditioned on g. A trunk MLP over g and the mean and max of h_n and h_t gives the
remaining 50 action scores and the value v(s), the probability of winning.*

![One HexBlock](../media/hexblock.svg)

*Figure 9. One HexBlock. a_n, a_t and a_g are the layer-normalized inputs. A corner's update sums
four terms: itself; messages from neighboring corners (G copies each corner onto its directed
edges, the edge embedding z_e is added, sigma is GELU, and S averages a corner's incoming edges);
its tiles (A_nt); and the game vector. A tile's update sums itself, its six corners (A_tn) and the
game vector. G, S and A are fixed matrices given by the board. Every second block, the game vector
is updated from the mean and max of the new corner and tile vectors. Output layers start at zero,
so a block starts as the identity.*

Because the weights are shared across corners and tiles, the model is equivariant under the board's
12 rotations and reflections: rotate the board and the output rotates with it.

## The search

The search is Gumbel MCTS. I chose it because it
improves on the model's policy with as few as 256 simulations. It samples 16 candidate actions,
simulates each forward, asks the model for a value at the end of each simulation, and drops the
weaker half of the candidates each round. In play it runs 2,048 simulations a move.

Catan needs two additions to the standard algorithm. Dice, card draws and steals are chance nodes:
the tree branches on every outcome, weighted by its probability. The opponent's hidden cards are
determinized: each search runs over 4 sampled worlds consistent with what has been seen.

![One search tree](../media/search_tree.svg)

*Figure 10. One search. From our move, the tree branches on every dice outcome and on the
opponent's replies. At the end of each line the model rates the position.*

## Making it fast on a Mac

Self-play needs hundreds of millions of model evaluations, so evaluation speed sets how much
training fits in a day. On an M4 Max the network is 86% of the work and the game 14%. The work
below is about using the GPU well.

**Batch everything.** A network call costs about 1 ms whether it holds one position or sixteen. The
game is a vectorized C++ environment (`engine/catan.cpp`): thousands of games step in parallel on
CPU threads and write their positions into one array for the GPU. The search does the same across
hundreds of trees.

![Network throughput against batch size](../media/batch_scaling.svg)

*Figure 11. Network throughput against batch size. Throughput grows linearly with the batch (dashed
line) and levels off near 1,024 positions a call, reaching 170,000 positions a second: 180 times the
one-at-a-time rate.*

**Write the board's wiring as a matrix.** The most repeated step is "each corner sums its
neighbors' vectors". It can be written as index lookups, or as one multiplication by a fixed 54 by
54 matrix with a 1 where two corners are neighbors. With MLX's built-in operations the matrix form
wins: it does nearly twice the arithmetic, because most of the matrix is zeros, and it is 52%
faster, because one large multiplication suits a GPU better than many small lookups.

![Message passing as index lookups and as one matrix multiply](../media/message_passing.svg)

*Figure 12. The two forms on the six corners of one tile. Left: corner 1 reads its neighbor list
and adds vectors 2 and 6; this repeats for every corner of every game in the batch. Right: one
multiplication by the adjacency matrix computes every corner's sum at once. Row 1 has ones in
columns 2 and 6, so it gives the same result. The matrix never changes, because the board has the
same shape in every game.*

![Arithmetic and throughput of the two forms](../media/layout_benchmark.svg)

*Figure 13. Both forms on the released network with built-in operations, with identical outputs.
The matrix form does 1.87 times the arithmetic and runs 1.52 times faster at inference and 1.36
times faster in training.*

**Write custom kernels.** I timed each operation in one layer (Figure 14). Matrix multiplies were
only a third of the time. The rest was layer normalization and operations that do almost no
arithmetic, such as additions and GELU, each reading the whole tensor from memory and writing it
back.

![Trace of one layer with built-in kernels](../media/kernel_trace_builtin.svg)

*Figure 14. One layer with MLX's built-in kernels, each operation timed alone at 4,096 positions.
Rows are the corner, tile and game vectors. LayerNorm on the corners is the widest box.*

I replaced them with custom Metal kernels (`catan/kernels.py`), in four steps. Each trace below is
the same layer on the same time axis.

**1. Layer normalization.** MLX's built-in version was the slowest single operation. One GPU thread
per vector computes the mean and variance and writes the result.

![Trace of one layer with the layer-norm kernel](../media/kernel_trace_ln_kernel.svg)

*Figure 15. After the layer-norm kernel: 12.0 ms, from 15.1 ms.*

**2. Neighbor messages.** "Each corner averages its neighbors" was four operations and a large
intermediate. One kernel does it with three table lookups per output.

![Trace of one layer with the layer-norm and neighbor-message kernels](../media/kernel_trace_both_kernels.svg)

*Figure 16. After the neighbor-message kernel: 8.8 ms. A quarter of what is left is additions.*

**3. The whole layer.** The three linear layers that read a corner's vector are merged into one
multiply. One kernel then adds the four terms of a corner's update, applies GELU and writes once.
The output heads are fused the same way.

**4. The backward pass.** Each kernel gets a hand-written gradient kernel, so training speeds up
too.

![Trace of one layer with the fused update kernels](../media/kernel_trace_fused.svg)

*Figure 17. After fusing the layer: 5.7 ms, in 15 kernels where there were 28.*

![Time for one forward pass at each step](../media/kernel_steps.svg)

*Figure 18. One whole forward pass of 4,096 positions after each step, measured back to back. The
last bar also computes in 16-bit: faster again, but it picks a different move in 7 of 8,192
positions, so it is an option and not the default.*

The fused network matches the original to 2e-5 and picks the same move in all 8,192 positions I
compared. Its gradients match to rounding. What I learned:

- **Moving data costs more than arithmetic.** Every step that helped did so by writing fewer
  intermediate tensors, not by computing less.
- **Use one GPU thread per output number.** The same fused kernel with one thread per vector, each
  looping over 64 numbers, was 13 times slower.
- **Leave matrix multiplies to the library.** A hand-written multiply was 10 times slower than
  MLX's, so a single kernel for the whole layer is slower than several kernels around a multiply.
- **Fuse the backward pass too.** With only the forward pass fused, training got slower, because
  the gradient had to recompute everything through the plain formulas.
- **Fusing does not shrink the fixed cost of a call.** A one-position call takes about 1 ms before
  and after.

The full profile, and what did not work, is in [docs/kernels.md](kernels.md).

**Compile the graphs.** The policy, the training step and the search's evaluator are wrapped in
`mx.compile`. With built-in kernels this was about 20% faster than uncompiled. With the fused
kernels it adds 1%, because the fusion is already done by hand. Batches are padded to powers of two
so only a few shapes are compiled.

**Overlap the game with the network.** The trainer splits its games into two halves and submits
them with `mx.async_eval`. While the GPU evaluates one half, the CPU steps the other. This adds
about 14%.

![One rollout step of 4,096 games as CPU and GPU timelines](../media/rollout_timeline.svg)

*Figure 19. One step of 4,096 games, drawn to scale from measured durations. Sequential: the GPU
evaluates all games, then waits while the CPU steps them. Overlapped: the GPU always has one half
to evaluate. Evaluating 4,096 positions takes 26 ms and stepping the games 4 ms.*

Result, against MLX's built-in kernels: 161,000 positions a second through the network (2.4 times
faster), 67,000 search simulations a second end to end, and 40,000 samples a second in training
(1.9 times faster).

## Training

Training is reinforcement learning. The only reward is the game's result: +1 for a win, -1 for a
loss. There is no reward model and no separate critic network. The critic is the model's own
win-probability output.

![The three training stages](../media/training_stages.svg)

*Figure 20. The three stages. Stage 1: the model plays itself, older copies and scripted bots for
hundreds of millions of decisions. Stage 2: about 9,000 games (1.1 million positions) played with
a 256-simulation search at every move. Stage 3: 200,000 short games for the opening and 90,000
late positions, each played out 8 times.*

**1. Self-play PPO.** The model plays itself, older copies of itself and four scripted bots.
Actions that led to wins are made more likely and actions that led to losses less likely. I started
here because it needs nothing but the rules. It plateaus.

```
scripts/train.py --run ppo --net hex --net_cfg '{"blocks": 6, "aux_heads": false, "priv_critic": false}' \
  --bots greedy,devrush,city,road --bot_frac 0.1
```

**2. Search self-play (AlphaZero-style).** I added this stage because the search plays better than
the model's policy, so its choices are better training targets than the model's own. Games are
played with a 256-simulation search at every move. The policy is trained toward the search's
preference. The value is trained toward a blend of the search's later values in the same game and
the final result, because the final result alone is mostly dice.

![The search self-play loop](../media/training_loop.svg)

*Figure 21. The loop. The network supplies priors and leaf values to the search. Each decision of a
search game yields one training row: the position s, the search's policy pi', and the return G.
Gradient steps on those rows update the network.*

The policy target is the network's prior sharpened by the search's value `Q` of each action. The
value target is TD(lambda) over the search's values `V` along the game, ending at the result.

```math
\pi'(a) \propto \exp\big(\log p_\theta(a) + Q(a)/\tau\big), \qquad
G_t = (1-\lambda)\,V_t + \lambda\,G_{t+1}, \qquad
L = \mathrm{KL}(\pi' \,\|\, p_\theta) + \mathrm{BCE}(v_\theta, G)
```

with tau = 0.04 and lambda = 0.97.

```
scripts/azero.py generate --ckpt <stage 1 checkpoint> --out runs/az/r1 --games 10000 --sims 256
scripts/azero.py train --ckpt <stage 1 checkpoint> --data runs/az/r1 --out runs/az/r1.safetensors --lam 0.97 --lr 3e-5 --epochs 2
```

**3. Value fine-tune.** I added this stage because the win estimate was least accurate in the
opening, where the search depends on it most. With the policy held fixed, the value is trained on
positions labeled by play: 200,000 short games for the opening (`scripts/opening_value.py`) and
90,000 late positions each played to the end 8 times (`scripts/late_values.py`).

## Play

`weights/policy.txt` is the full player (`catan.players.load_player`): the network inside a
2,048-simulation search, opening settlements chosen by rollouts, and rollout checks of a few move
kinds.

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
engine/build.sh && .venv/bin/python -m pytest -q tests/
.venv/bin/python scripts/eval_search.py --ckpt weights/catan.safetensors --sims 256 --games 100 --opponents greedy
```

Needs an Apple silicon Mac, Python 3.12 and a C++17 compiler. Rules are colonist.io ranked 1v1: 15 VP,
no player trading, friendly robber, balanced dice. Distributed's terms require contacting
terms@distributed.inc before running automated clients against catan.dcog.com.

The code and the weights are released under the MIT license ([LICENSE](../LICENSE)).
