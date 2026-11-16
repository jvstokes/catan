#include "catan.cpp"

#include <chrono>
#include <cstdio>

using clk = std::chrono::steady_clock;

template <typename F>
double time_ns(const std::vector<Game>& states, F&& fn) {
  auto t0 = clk::now();
  for (const Game& s : states) fn(s);
  auto t1 = clk::now();
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / states.size();
}

int main(int argc, char** argv) {
  build_topo();
  const bool greedy = argc > 1 && argv[1][0] == 'g';
  std::vector<Game> states;
  Game g{};
  g.cfg = Config();
  g.rng = 12345;
  reset_game(g);
  uint64_t rng = 42;
  while (states.size() < 20000) {
    auto_forced(g);
    if (g.phase == P_OVER) {
      reset_game(g);
      continue;
    }
    states.push_back(g);
    apply_action(g, greedy ? greedy_action(g, rng) : random_action(g, rng));
  }
  static float obs[OBS_DIM];
  static float obs1[OBS_DIM_V1];
  static float priv[F_PRIV];
  volatile double sink = 0;
  for (int rep = 0; rep < 2; rep++) {
    double t_v1 = time_ns(states, [&](const Game& s) { write_obs_v1(s, s.decision, obs1); sink += obs1[7]; });
    double t_v2 = time_ns(states, [&](const Game& s) { write_obs(s, s.decision, obs); sink += obs[7]; });
    double t_priv = time_ns(states, [&](const Game& s) { write_priv(s, s.decision, priv); sink += priv[3]; });
    double t_mask = time_ns(states, [&](const Game& s) { uint8_t m[NUM_ACTIONS]; sink += legal_mask(s, m); });
    double t_net = time_ns(states, [&](const Game& s) {
      RoadNet R;
      road_net(s, s.decision, s.phase <= P_SETUP_ROAD, R);
      sink += R.dlr[3];
    });
    double t_bel = time_ns(states, [&](const Game& s) { sink += belief(s, s.decision).vp; });
    double t_roll = time_ns(states, [&](const Game& s) {
      double d[11];
      next_roll_dist(s, s.decision, d);
      sink += d[3];
    });
    double t_eta = time_ns(states, [&](const Game& s) {
      double rate[NR] = {0.1, 0.2, 0.1, 0.3, 0.05};
      for (int b = 0; b < 4; b++) sink += rolls_to_afford(s.pl[s.decision], BUILD_COST[b], rate);
    });
    double t_gain = time_ns(states, [&](const Game& s) {
      RoadNet R;
      road_net(s, s.decision, s.phase <= P_SETUP_ROAD, R);
      sink += vp_gain(s, s.decision, R, 0.5);
    });
    double t_cut = time_ns(states, [&](const Game& s) {
      RoadNet R;
      road_net(s, s.decision, s.phase <= P_SETUP_ROAD, R);
      for (int n = 0; n < NN; n++)
        if (R.settle_ok[n]) sink += lr_cut(s, s.decision, n);
    });
    double t_lr = time_ns(states, [&](const Game& s) { sink += longest_road(s, s.decision); });
    std::printf(
        "%s states=%zu  v1 %.0f ns | v2 %.0f ns | priv %.0f | mask %.0f | road_net(1 player) %.0f | belief %.0f | "
        "roll_dist %.0f | eta x4 %.0f | road_net+vp_gain %.0f | road_net+lr_cut %.0f | longest_road %.0f\n",
        greedy ? "greedy" : "random", states.size(), t_v1, t_v2, t_priv, t_mask, t_net, t_bel, t_roll, t_eta, t_gain,
        t_cut, t_lr);
  }
  return sink == 12345.678;
}
