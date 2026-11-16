# Observation, networks and trainer

Where things live:

| piece | file |
| --- | --- |
| Observation, privileged features, game-end record | `engine/catan.cpp` (`write_obs`, `write_priv`, `write_final`, `FEATURE_LAYOUT`) |
| bindings: dims, named feature slices, VecEnv outputs, `final_targets` | `catan/engine.py` |
| HexNet (graph) and FactorNet (factorized) | `catan/model.py` |
| Loss, train step, policies, aux-target backfill, Trainer | `catan/ppo.py`, `scripts/train.py` |
| back-to-back benchmark | `scripts/profile.py` |
| tests | `tests/test_features.py`, `tests/test_model.py`, `tests/test_ppo.py` |

## 1. Observation

The flat observation is `[nodes 54x38 | edges 72x8 | tiles 19x28 | global 230]`, 3,390 floats (v1:
1,883), always from the deciding player's view ("me"; "op" is the other player). `catan.engine.LAYOUT`
maps every name below to its slice. The v1 encoding is still available (`VecEnv(obs_version=1)`,
`Game.obs(version=1)`, `VecEnv.obs_for(1)`) so v1 checkpoints keep working.

`tests/test_features.py` checks every feature against an independent Python implementation on 547
positions from mixed random and greedy play. It also checks that the whole observation, the
privileged block and the legal mask permute consistently under all 12 board symmetries, on 174
positions.

### Node (38)

| idx | name | meaning | scale |
| --- | --- | --- | --- |
| 0-3 | `own_me_settle` `own_me_city` `own_op_settle` `own_op_city` | occupancy | 0/1 |
| 4 | `open` | no building on or next to the node (distance rule) | 0/1 |
| 5-6 | `road_me` `road_op` | touches that player's road | 0/1 |
| 7-12 | `port` | port type: brick, wood, sheep, wheat, ore, 3:1 | one-hot |
| 13-17 | `pips` | pips per resource of the adjacent tiles (robber ignored) | /10 |
| 18 | `pips_total` | total pips | /15 |
| 19 | `robber_adj` | robber on an adjacent tile | 0/1 |
| 20-21 | `settle_ok_me` `settle_ok_op` | **new** could settle here now, cost aside: open and on the player's network (any open spot in setup) | 0/1 |
| 22-26, 27-31 | `dist_me` `dist_op` | **new** roads to build before the player's network touches the node: 0, 1, 2, 3, 4+/blocked (paths avoid opponent roads and buildings) | one-hot |
| 32 | `pips_live` | **new** total pips without the robber's tile | /15 |
| 33 | `land_tiles` | **new** adjacent land tiles (coast vs inland) | /3 |
| 34 | `res_kinds` | **new** distinct resources produced | /3 |
| 35 | `p_pay_next` | **new** probability the next roll pays this node (next roller's balanced-dice distribution, robber excluded) | prob |
| 36 | `lr_cut_op` | **new** loss in op's longest road if I settle here (exact) | /5 |
| 37 | `lr_cut_me` | **new** loss in my longest road if op settles here | /5 |

### Edge (8)

| idx | name | meaning | scale |
| --- | --- | --- | --- |
| 0-1 | `road_me` `road_op` | road owner | 0/1 |
| 2-3 | `conn_me` `conn_op` | could build a road here now, cost aside | 0/1 |
| 4-5 | `dlr_me` `dlr_op` | **new** gain in that player's longest road from a road here (exact, incl. joins and cycles) | /5 |
| 6 | `coastal` | **new** | 0/1 |
| 7 | `port_edge` | **new** the coastal edge carrying a port | 0/1 |

### Tile (28)

| idx | name | meaning | scale |
| --- | --- | --- | --- |
| 0-5 | `res` | resource incl. desert | one-hot |
| 6 | `pips` | | /5 |
| 7-16 | `number` | 2, 3, 4, 5, 6, 8, 9, 10, 11, 12 | one-hot |
| 17 | `robber` | | 0/1 |
| 18-19 | `bld_me` `bld_op` | building levels on the tile | /4 |
| 20-21 | `prod_me` `prod_op` | **new** production each player loses if robbed: pips x building levels | /10 |
| 22 | `robber_ok` | **new** the robber may move here now (friendly-robber rule; same for either mover) | 0/1 |
| 23 | `steal_me` | **new** robbing here lets me steal (op present, not protected, holds cards) | 0/1 |
| 24 | `steal_op` | **new** op robbing here could steal from me | 0/1 |
| 25 | `hurts_me` | **new** robbing here blocks my own production | 0/1 |
| 26-27 | `p_num_me` `p_num_op` | **new** probability of the tile's number on my / op's next roll (balanced dice) | prob |

### Global (230)

Indices 0-122 are v1's global features 0-122 in the same order. `vp_me` is still 39 and `vp_pub_op`
is still 41, and `E.glob_index(name)` gives the flat index. v1's actions-used feature (v1 index 123)
is dropped, because truncation is now a loss for both players. v1's next-roll distribution is
replaced by `roll_me`/`roll_op` plus `i_roll_next`.

| idx | name | meaning | scale |
| --- | --- | --- | --- |
| 0-9 | `res_me` `res_op` | hands by resource | /10 |
| 10-11 | `hand_me` `hand_op` | hand sizes | /20 |
| 12-21 | `dev_me` `dev_new_me` | my playable / bought-this-turn dev cards | /5 |
| 22 | `dev_hidden_op` | op's hidden dev-card count | /5 |
| 23-32 | `played_me` `played_op` | played dev cards by type | /5 |
| 33-38 | `deck` `bank` | deck size /25, bank by resource /19 | |
| 39-41 | `vp_me` `vp_pub_me` `vp_pub_op` | my true VP, public VPs | /15 |
| 42-47 | `lr_*` `la_*` `road_len_*` | LR / LA holders, road lengths /15 | |
| 48-53 | `left_me` `left_op` | settlements /5, cities /4, roads /15 left | |
| 54-70 | `phase` `dev_played` `free_roads` `discard_me` `my_turn` `seat0` `turn` `setup_step` | turn state (turn /100) | |
| 71-80 | `ratio_me` `ratio_op` | trade ratios, (4 - ratio) / 2 | |
| 81-108 | `balanced` `dice_pairs` `dice_recent` `dice_cards` `streak_*` `sevens_*` | balanced-dice state | |
| 109-122 | `last_roll` `prot_me` `prot_op` `vp_to_win` | last roll, friendly-robber protection, VP still needed | |
| 123-144 | `roll_me` `roll_op` | **new** distribution of my / op's next roll, 2..12 (balanced dice; the later roller's ignores the intermediate roll) | prob |
| 145 | `i_roll_next` | **new** the next roll is mine | 0/1 |
| 146 | `has_rolled` | **new** the player whose turn it is has rolled | 0/1 |
| 147 | `discard_op` | **new** op's pending discards | /10 |
| 148-149 | `over_limit_me` `over_limit_op` | **new** hand above the discard limit | 0/1 |
| 150-154 | `traded_me` | **new** resources I obtained by trade this turn (cannot be given back) | 0/1 |
| 155-174 | `prod_me` `prod_raw_me` `prod_op` `prod_raw_op` | **new** production per resource (pips x level) with the robber's tile excluded / included | /20 |
| 175-186 | `spot_best_*` `spot_n_*` | **new** best open spot (pips /15) and open-spot count (/10, capped) within 0 / 1 / 2 new roads, me then op | |
| 187-198 | `need_me` `need_trade_me` `eta_me` | **new** for road, settlement, city, dev card: cards missing / build size; still missing after trading surplus at my ratios; rolls until affordable at my expected production with trades (/20; 1 = 20+ or never) | |
| 199-210 | `need_op` `need_trade_op` `eta_op` | **new** same for op | |
| 211-215 | `opp_dev_exp` | **new** expected op hidden dev cards by type (belief below) | /5 |
| 216-220 | `draw_odds` | **new** probability my next dev draw is each type | prob |
| 221 | `opp_vp_exp` | **new** expected op true VP | /15 |
| 222-223 | `opp_win_in1` `opp_win_in2` | **new** P(op's true VP >= 14), P(>= 13) | prob |
| 224-225 | `vp_gain_me` `vp_gain_op` | **new** most VP gainable now from the hand: cities, settlements on open network spots (up to 2, plus 1 needing one road), LR via one road, plus 2 x P(knight) for LA | /5 |
| 226-229 | `army_need_*` `road_need_*` | **new** knights still needed for Largest Army (/5), roads still needed for Longest Road (lower bound, /10) | |

**Belief.** Op's hidden cards are a uniform draw from the cards I have not seen (initial deck minus
my cards, minus both players' played cards), conditioned on op not already holding enough VP cards
to have won. The literal "probability op's hidden VP cards already reach a win" is always 0 at any
decision point: VP cards count immediately on op's own turn, and op's VP cannot rise during my turn.
So it is replaced by the within-1 and within-2 probabilities. `tests/test_features.py` checks the
belief against exact hypergeometric sums and a Monte Carlo of random deals.

Values are mostly in [0, ~2]. The exceptions are v1-era features with no cap (`turn`/100 and
`sevens_*`/5), which grow without bound in long random games.

### Privileged block (21): `VecEnv(priv=True).priv`, `Game.priv()`. Critic and targets only, never the actor

| idx | name | meaning | scale |
| --- | --- | --- | --- |
| 0-4 | `opp_dev` | op's playable hidden dev cards by type | /5 |
| 5-9 | `opp_dev_new` | op's dev cards bought this turn | /5 |
| 10-14 | `deck_comp` | deck composition by type | /5 |
| 15-19 | `deck_top` | the next card to be drawn | one-hot |
| 20 | `opp_vp` | op's true total VP | /15 |

### Game-end record: `VecEnv.final` (FINAL_DIM = 134), written when a game ends

This is `info` (8 values) followed by the final occupancy per node (0 empty, 1 seat-0 settlement,
2 seat-0 city, 3 seat-1 settlement, 4 seat-1 city) and per edge (0 empty, 1 seat 0, 2 seat 1).
Seats are absolute. `E.final_targets(rows, player, turn)` converts it to one player's view: VP
margin, node and edge ownership classes, win, and turns left. `VecEnv.turn` gives the turn of every
pending decision. The new outputs come from `venv_step_ex`/`venv_reset_ex`; `venv_step`/`venv_reset`
keep their old C signatures.

### Engine cost

Standalone C++ timing, single thread, per position (`scripts/bench_obs.cpp`):

| encoding | random-play positions | greedy-play positions |
| --- | --- | --- |
| observation | 5.7 us | 4.8 us |
| privileged block | 0.05 us | 0.05 us |

- About 60% of the observation cost is the per-player road network (BFS distances, components,
  longest-road deltas). The exact recompute for cycle-closing roads is about 1 us per position in
  random play and 0.1 us in greedy play.
- A full env step (apply, forced moves, mask, observation) is about 7 us of CPU.
- One trainer half of 2,048 envs is about 1.4 ms of work across 10 free cores. Against that, a
  HexNet forward over the same half takes about 45 ms and a FactorNet forward about 5 ms on the
  shared GPU. So the engine is not the bottleneck for HexNet, but could share the bottleneck with
  FactorNet when cores are busy.
- Multi-threaded Python-level measurements were too noisy to quote: load average ran 20-50 from
  other jobs.
- For search, budget about 5 us of CPU per leaf position.

## 2. Networks (`catan/model.py`)

Both nets share the interface `model(obs, priv=None, aux=True) -> (logits [B, 249], value_logit [B],
aux dict)`. `aux["critic"]` is present when the net has a privileged critic and `priv` is passed.
The aux heads (`aux_heads`) and the critic (`priv_critic`) are config switches. catanrl-v2 found that
aux heads predicting hidden cards gave no gain in 2p, so the switches let both be compared or turned
off. All policy, value and residual outputs start at zero, so the initial policy is uniform over
legal moves and P(win) = 0.5.

Heads common to both:
- **Pointer heads.** Settle and city logits per node, a road logit per edge from its two endpoint
  states plus its own features, and a robber logit per tile. Each adds a projection of the global
  context.
- **Global head** for the other 50 actions.
- **Public win logit**, trained with BCE. It uses no hidden information, so it can serve search.
- **Aux heads.** VP margin as a 31-way softmax over -15..15. Op's hidden cards per type as
  5 x {0, 1, 2, 3+}. Turns left in 12 bins. Final ownership per node (5 classes) and per edge (3).
- **Privileged critic.** `GELU(z + W priv) -> win logit`.

### HexNet: 391,631 params with all heads (378,663 without aux heads and critic); 11.7 MFLOP/sample of weight matmuls

- Tokens: 54 nodes and 19 tiles at d = 64, plus a global stream of 128.
- Edges are not tokens. A fixed per-edge embedding z_e (Linear 8 -> 64) is added into each
  node-to-node message, and also feeds the road head.
- Four pre-LN residual blocks, each a sum of per-source projections:
  `u_v = W_s LN(h_v) + mean_u GELU(W_m LN(h_u) + z_uv) + mean_t W_t LN(h_t) + W_g LN(g)`, then
  `h_v += W_o GELU(u_v)`. Tiles do the same from their 6 nodes.
- After blocks 2 and 4 the global stream adds `W GELU(LN([mean, max of nodes; mean, max of tiles]))`.
- Topology ops run entity-major as one GEMM each, with fixed 0/1 matrices (`layout="dense"`, the
  default). `layout="gather"` (batch-major index gathers) computes the same outputs, about 20-30%
  slower. The dense layout adds about 9.5 MFLOP/sample of multiplications by structural zeros, for
  21.2 MFLOP in total.
- Equivariant end to end: engine observation -> logits, values and aux outputs under all 12 board
  symmetries (`tests/test_model.py`).

| component | params |
| --- | --- |
| node / tile / edge embeddings | 2,496 / 1,856 / 576 |
| global embedding (230 -> 128 -> LN -> 128) | 46,336 |
| blocks 1 and 3 (no global update) | 2 x 37,632 |
| blocks 2 and 4 (with global update) | 2 x 71,040 |
| final LNs, global context projection | 512 + 8,192 |
| node / edge / tile heads (hidden 64) | 4,615 / 8,516 / 4,225 |
| global trunk ([g, pools] 384 -> 144 -> LN -> 144) | 512 + 55,440 + 288 + 20,880 |
| global actions / value | 7,250 / 145 |
| aux (31 + 20 + 12 from the trunk; ownership outputs sit in the node / edge heads) | 9,135 |
| privileged critic | 3,313 |

### FactorNet: 484,235 params with all heads (461,891 without); 1.47 MFLOP/sample

- Shared per-entity encoders, with no message passing: node 38 -> 32 -> 8, edge 8 -> 8 -> 4,
  tile 28 -> 16 -> 8. The global vector is encoded 230 -> 128.
- The 872 entity codes and the global code (1,000 values) feed `Linear(1000 -> 256)`, then two
  pre-LN residual layers of 256.
- Pointer heads score each entity from its 32/8/16-wide pre-compression embedding plus a 32-wide
  projection of the trunk. Road logits also see their endpoint nodes' embeddings.
- It relies on the engine's relational features (distances, reachability, production, LR deltas) in
  place of message passing.
- It is not symmetry-equivariant, because entity codes are concatenated in a fixed order. Training it
  would likely benefit from random-symmetry augmentation. The permutations are in
  `tests/test_features.symmetries()`. Permuting an observation is exact (verified), and so is
  permuting masks and actions.

| component | params |
| --- | --- |
| entity encoders (node, edge, tile) | 1,512 + 108 + 600 |
| global encoder | 29,568 |
| projection 1000 -> 256 | 256,256 |
| 2 residual layers (+ LNs) | 132,608 + 512 |
| trunk context for pointer heads (256 -> 3 x 32) | 24,576 |
| node / edge / tile heads | 1,287 / 1,444 / 577 |
| global actions / value | 12,850 / 257 |
| aux | 16,191 |
| privileged critic | 5,889 |

## 3. Throughput

`scripts/profile.py --models hex,hex_gather,factor [--bf16 1]` times inference and the compiled training
step across batch sizes. The README has the numbers for the released network.

## 4. Trainer notes (`catan/ppo.py`)

1. **Env outputs.** Use `VecEnv(..., priv=True)`. Per step, store
   fp16 obs, `env.priv`, mask, acting player and `env.turn`, all read before stepping. On every done
   step, keep `(t, env, env.final[i].copy())`.
2. **Values are win logits.** GAE uses `v = tanh(logit / 2)` in [-1, 1]. Both value heads use BCE
   toward `clip((lambda-return + 1) / 2, 0, 1)`, with no value clipping. With potential shaping on,
   shaped returns can leave [-1, 1] and get clipped. That is transient while the v1-style shaping
   anneals; catanrl-v2 used no shaping.
3. **Privileged critic.** Rollout values and the bootstrap value come from `aux["critic"]`
   (`make_policy_fn(model, critic=True)` takes priv). The public head learns the same targets from
   public inputs, and is what search and evaluation use (`make_eval_fn`). Snapshot opponents use the
   public policy.
4. **Aux targets.**
   - Op's hidden cards are a per-step target: `model.opp_dev_class(priv)`.
   - VP margin, turns left and ownership exist only once a game ends. `game_end_targets()` backfills
     them for every step of a game that finished inside the rollout, from the acting player's view,
     and sets `w_final = 0` for the rest. The loss averages these heads over `w_final` steps only.
   - Coverage is the fraction of learner steps whose game ends inside the rollout, so it grows with
     steps per env. Without longer rollouts the targets lean toward late-game positions. Prefer
     e.g. 256 steps x 1024 envs over 64 x 4096 for the same batch.
   - A later option is to store compact engine states (`venv_get_state`, about 2 KB) for subsampled
     steps, and re-encode them when their game ends.
5. **Loss weights** (`LossConfig`): `vf_coef 1`, `critic_coef 1`, and `aux_coef 0.25` scaling the
   per-head weights (vp 1, turns 0.5, node ownership 1, edge ownership 0.5, opp dev 1). On a fixed
   batch, Adam at 1e-3 was unstable for HexNet; 3e-4, the v1 default, was fine.
6. **Eval and pool.** `play_match(..., obs_version=2)`. Pool snapshots are nets loaded through
   `model.make`.
