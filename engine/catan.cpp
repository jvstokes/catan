#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))

namespace {

constexpr int NT = 19, NN = 54, NE = 72, NR = 5, ND = 5, NPORT = 9, NCOAST = 30;
constexpr int DESERT = 5, GENERIC_PORT = 5;
constexpr int KNIGHT = 0, VPCARD = 1, ROADB = 2, YOP = 3, MONO = 4;

constexpr int A_SETTLE = 0, A_CITY = 54, A_ROAD = 108, A_ROBBER = 180, A_BUYDEV = 199,
              A_TRADE = 200, A_KNIGHT = 220, A_ROADB = 221, A_YOP = 222, A_MONO = 237,
              A_ROLL = 242, A_END = 243, A_DISCARD = 244, NUM_ACTIONS = 249;

enum : int8_t {
  P_SETUP_SETTLE = 0,
  P_SETUP_ROAD = 1,
  P_PRE_ROLL = 2,
  P_MAIN = 3,
  P_DISCARD = 4,
  P_ROBBER = 5,
  P_FREE_ROAD = 6,
  P_OVER = 7
};
constexpr int NUM_PHASES = 7;

constexpr int F_NODE = 38, F_EDGE = 8, F_TILE = 28, F_GLOB = 230;
constexpr int OBS_DIM = NN * F_NODE + NE * F_EDGE + NT * F_TILE + F_GLOB;
constexpr int F_PRIV = 21;
constexpr int F_NODE_V1 = 20, F_EDGE_V1 = 4, F_TILE_V1 = 20, F_GLOB_V1 = 135;
constexpr int OBS_DIM_V1 = NN * F_NODE_V1 + NE * F_EDGE_V1 + NT * F_TILE_V1 + F_GLOB_V1;
constexpr int INFO_DIM = 8;
constexpr int FINAL_DIM = INFO_DIM + NN + NE;
constexpr int CFG_DIM = 8;

const int8_t COST_ROAD[NR] = {1, 1, 0, 0, 0};
const int8_t COST_SETTLE[NR] = {1, 1, 1, 1, 0};
const int8_t COST_CITY[NR] = {0, 0, 0, 2, 3};
const int8_t COST_DEV[NR] = {0, 0, 1, 1, 1};
const int8_t DICE_PAIRS[11] = {1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
const int8_t PIPS[13] = {0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1};
const int8_t NUMBER_SLOT[13] = {-1, -1, 0, 1, 2, 3, 4, -1, 5, 6, 7, 8, 9};
const int8_t SETUP_ORDER[4] = {0, 1, 1, 0};
const int8_t PORT_GAPS[NPORT] = {3, 3, 4, 3, 3, 4, 3, 3, 4};

constexpr int BD_MIN_CARDS_BEFORE_RESHUFFLE = 13;
constexpr double BD_RECENT_REDUCTION = 0.34;
constexpr double BD_STREAK_REDUCTION = 0.4;
constexpr int BD_RECENT_MEMORY = 5;

struct Topo {
  int8_t tile_nodes[NT][6];
  int8_t node_tiles[NN][3];
  int8_t node_ntiles[NN];
  int8_t node_nodes[NN][3];
  int8_t node_edges[NN][3];
  int8_t node_nnodes[NN];
  int8_t edge_nodes[NE][2];
  int8_t edge_ntiles[NE];
  int8_t tile_tiles[NT][6];
  int8_t tile_ntiles[NT];
  double tile_xy[NT][2];
  double node_xy[NN][2];
  int8_t coast[NCOAST];
  int8_t yop[15][2];
  int8_t trade_give[20], trade_get[20];
  bool built = false;
};
Topo T;
std::mutex topo_mu;

void build_topo() {
  std::lock_guard<std::mutex> lk(topo_mu);
  if (T.built) return;
  std::vector<std::pair<int, int>> ax;
  for (int r = -2; r <= 2; r++)
    for (int q = -2; q <= 2; q++) {
      int s = -q - r;
      if (std::abs(s) <= 2) ax.push_back({q, r});
    }
  std::map<std::pair<long, long>, int> nmap;
  int nn = 0;
  for (int t = 0; t < NT; t++) {
    int q = ax[t].first, r = ax[t].second;
    double cx = std::sqrt(3.0) * (q + r / 2.0), cy = 1.5 * r;
    T.tile_xy[t][0] = cx;
    T.tile_xy[t][1] = cy;
    for (int k = 0; k < 6; k++) {
      double a = (60.0 * k - 90.0) * M_PI / 180.0;
      double x = cx + std::cos(a), y = cy + std::sin(a);
      auto key = std::make_pair(std::lround(x * 1000), std::lround(y * 1000));
      auto it = nmap.find(key);
      int id;
      if (it == nmap.end()) {
        id = nn++;
        nmap[key] = id;
        T.node_xy[id][0] = x;
        T.node_xy[id][1] = y;
      } else {
        id = it->second;
      }
      T.tile_nodes[t][k] = (int8_t)id;
    }
  }
  std::memset(T.node_tiles, -1, sizeof(T.node_tiles));
  std::memset(T.node_nodes, -1, sizeof(T.node_nodes));
  std::memset(T.node_edges, -1, sizeof(T.node_edges));
  std::memset(T.node_ntiles, 0, sizeof(T.node_ntiles));
  std::memset(T.node_nnodes, 0, sizeof(T.node_nnodes));
  std::memset(T.edge_ntiles, 0, sizeof(T.edge_ntiles));
  for (int t = 0; t < NT; t++)
    for (int k = 0; k < 6; k++) {
      int n = T.tile_nodes[t][k];
      T.node_tiles[n][T.node_ntiles[n]++] = (int8_t)t;
    }
  std::map<std::pair<int, int>, int> emap;
  int ne = 0;
  for (int t = 0; t < NT; t++)
    for (int k = 0; k < 6; k++) {
      int a = T.tile_nodes[t][k], b = T.tile_nodes[t][(k + 1) % 6];
      auto key = std::make_pair(std::min(a, b), std::max(a, b));
      auto it = emap.find(key);
      int e;
      if (it == emap.end()) {
        e = ne++;
        emap[key] = e;
        T.edge_nodes[e][0] = (int8_t)key.first;
        T.edge_nodes[e][1] = (int8_t)key.second;
      } else {
        e = it->second;
      }
      T.edge_ntiles[e]++;
    }
  for (int e = 0; e < NE; e++) {
    int a = T.edge_nodes[e][0], b = T.edge_nodes[e][1];
    T.node_nodes[a][T.node_nnodes[a]] = (int8_t)b;
    T.node_edges[a][T.node_nnodes[a]++] = (int8_t)e;
    T.node_nodes[b][T.node_nnodes[b]] = (int8_t)a;
    T.node_edges[b][T.node_nnodes[b]++] = (int8_t)e;
  }
  std::memset(T.tile_tiles, -1, sizeof(T.tile_tiles));
  std::memset(T.tile_ntiles, 0, sizeof(T.tile_ntiles));
  for (int a = 0; a < NT; a++)
    for (int b = 0; b < NT; b++) {
      if (a == b) continue;
      int shared = 0;
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) shared += T.tile_nodes[a][i] == T.tile_nodes[b][j];
      if (shared == 2) T.tile_tiles[a][T.tile_ntiles[a]++] = (int8_t)b;
    }
  std::vector<std::pair<double, int>> coast;
  for (int e = 0; e < NE; e++)
    if (T.edge_ntiles[e] == 1) {
      int a = T.edge_nodes[e][0], b = T.edge_nodes[e][1];
      double mx = (T.node_xy[a][0] + T.node_xy[b][0]) / 2, my = (T.node_xy[a][1] + T.node_xy[b][1]) / 2;
      coast.push_back({std::atan2(my, mx), e});
    }
  std::sort(coast.begin(), coast.end());
  for (int i = 0; i < NCOAST; i++) T.coast[i] = (int8_t)coast[i].second;
  int k = 0;
  for (int a = 0; a < NR; a++)
    for (int b = a; b < NR; b++) {
      T.yop[k][0] = (int8_t)a;
      T.yop[k][1] = (int8_t)b;
      k++;
    }
  k = 0;
  for (int g = 0; g < NR; g++)
    for (int t = 0; t < NR; t++)
      if (g != t) {
        T.trade_give[k] = (int8_t)g;
        T.trade_get[k] = (int8_t)t;
        k++;
      }
  T.built = true;
}

inline int trade_index(int give, int get) { return give * 4 + (get < give ? get : get - 1); }

inline uint64_t next_u64(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
inline double next_double(uint64_t& s) { return (double)(next_u64(s) >> 11) * (1.0 / 9007199254740992.0); }
inline int next_int(uint64_t& s, int n) { return (int)(((next_u64(s) >> 32) * (uint64_t)n) >> 32); }
template <typename X>
void shuffle(X* a, int n, uint64_t& s) {
  for (int i = n - 1; i > 0; i--) std::swap(a[i], a[next_int(s, i + 1)]);
}

thread_local int forced_outcome = -1;

struct Config {
  int32_t vp_to_win = 15;
  int32_t discard_limit = 9;
  int32_t friendly_robber = 1;
  int32_t friendly_min_vp = 3;
  int32_t dice_mode = 1;
  int32_t max_actions = 3000;
  int32_t port_offset_random = 1;
  int32_t auto_forced = 1;
};

struct Dice {
  int8_t pairs_left[11];
  int8_t cards_left;
  int8_t recent[BD_RECENT_MEMORY + 1];
  int8_t nrecent;
  int8_t recent_count[11];
  int8_t streak_player;
  int8_t streak_count;
  int8_t sevens[2];
  int8_t rolled[2];
};

struct Player {
  int8_t res[NR];
  int8_t dev[ND];
  int8_t dev_new[ND];
  int8_t played[ND];
  int8_t settlements_left, cities_left, roads_left;
  int8_t road_len;
  int8_t ratio[NR];
  int8_t n_settle, n_city;
  int8_t traded_for[NR];
};

struct Game {
  int8_t tile_res[NT], tile_num[NT];
  int8_t node_port[NN];
  int8_t node_owner[NN], node_level[NN];
  int8_t edge_owner[NE];
  int8_t robber;
  Player pl[2];
  int8_t bank[NR];
  int8_t deck[25];
  int8_t deck_n;
  int8_t phase, cur, decision;
  int8_t setup_step, last_settle;
  int8_t dev_played;
  int8_t free_roads, ret_phase;
  int8_t discard_left[2];
  int8_t lr_holder, la_holder;
  int8_t winner, truncated;
  int8_t last_roll;
  int8_t balanced;
  int16_t turn;
  int32_t nactions;
  int32_t ndecisions[2];
  Dice dice;
  uint64_t rng;
  Config cfg;
};

inline int total_res(const Player& p) {
  int s = 0;
  for (int r = 0; r < NR; r++) s += p.res[r];
  return s;
}
inline int public_vp(const Game& g, int p) {
  return g.pl[p].n_settle + 2 * g.pl[p].n_city + (g.lr_holder == p ? 2 : 0) + (g.la_holder == p ? 2 : 0);
}
inline int total_vp(const Game& g, int p) {
  return public_vp(g, p) + g.pl[p].dev[VPCARD] + g.pl[p].dev_new[VPCARD];
}
inline bool is_protected(const Game& g, int p) {
  return g.cfg.friendly_robber && public_vp(g, p) < g.cfg.friendly_min_vp;
}
inline bool can_afford(const Player& p, const int8_t* cost) {
  for (int r = 0; r < NR; r++)
    if (p.res[r] < cost[r]) return false;
  return true;
}
inline void pay(Game& g, int p, const int8_t* cost) {
  for (int r = 0; r < NR; r++) {
    g.pl[p].res[r] -= cost[r];
    g.bank[r] += cost[r];
  }
}

void gen_board(Game& g) {
  int8_t tiles[NT] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, DESERT};
  shuffle(tiles, NT, g.rng);
  std::memcpy(g.tile_res, tiles, NT);
  int8_t nums[18] = {2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12};
  for (int attempt = 0; attempt < 1000; attempt++) {
    shuffle(nums, 18, g.rng);
    int k = 0;
    for (int t = 0; t < NT; t++) g.tile_num[t] = g.tile_res[t] == DESERT ? 0 : nums[k++];
    bool ok = true;
    for (int t = 0; t < NT && ok; t++) {
      if (g.tile_num[t] != 6 && g.tile_num[t] != 8) continue;
      for (int i = 0; i < T.tile_ntiles[t]; i++) {
        int u = T.tile_tiles[t][i];
        if (g.tile_num[u] == 6 || g.tile_num[u] == 8) {
          ok = false;
          break;
        }
      }
    }
    if (ok) break;
  }
  int8_t ptypes[NPORT] = {0, 1, 2, 3, 4, GENERIC_PORT, GENERIC_PORT, GENERIC_PORT, GENERIC_PORT};
  shuffle(ptypes, NPORT, g.rng);
  int pos = g.cfg.port_offset_random ? next_int(g.rng, NCOAST) : 0;
  std::memset(g.node_port, -1, NN);
  for (int i = 0; i < NPORT; i++) {
    int e = T.coast[pos % NCOAST];
    g.node_port[T.edge_nodes[e][0]] = ptypes[i];
    g.node_port[T.edge_nodes[e][1]] = ptypes[i];
    pos += PORT_GAPS[i];
  }
  for (int t = 0; t < NT; t++)
    if (g.tile_res[t] == DESERT) g.robber = (int8_t)t;
}

void reset_dice(Dice& d) {
  std::memcpy(d.pairs_left, DICE_PAIRS, 11);
  d.cards_left = 36;
  d.nrecent = 0;
  std::memset(d.recent, 0, sizeof(d.recent));
  std::memset(d.recent_count, 0, sizeof(d.recent_count));
  d.streak_player = -1;
  d.streak_count = 0;
  d.sevens[0] = d.sevens[1] = 0;
  d.rolled[0] = d.rolled[1] = 0;
}

void reset_pieces(Game& g) {
  std::memset(g.node_owner, -1, NN);
  std::memset(g.node_level, 0, NN);
  std::memset(g.edge_owner, -1, NE);
  for (int p = 0; p < 2; p++) {
    Player& P = g.pl[p];
    std::memset(&P, 0, sizeof(Player));
    P.settlements_left = 5;
    P.cities_left = 4;
    P.roads_left = 15;
    for (int r = 0; r < NR; r++) P.ratio[r] = 4;
  }
  for (int r = 0; r < NR; r++) g.bank[r] = 19;
  int k = 0;
  for (int i = 0; i < 14; i++) g.deck[k++] = KNIGHT;
  for (int i = 0; i < 5; i++) g.deck[k++] = VPCARD;
  for (int i = 0; i < 2; i++) g.deck[k++] = ROADB;
  for (int i = 0; i < 2; i++) g.deck[k++] = YOP;
  for (int i = 0; i < 2; i++) g.deck[k++] = MONO;
  shuffle(g.deck, 25, g.rng);
  g.deck_n = 25;
  g.phase = P_SETUP_SETTLE;
  g.cur = g.decision = 0;
  g.setup_step = 0;
  g.last_settle = -1;
  g.dev_played = 0;
  g.free_roads = 0;
  g.ret_phase = P_MAIN;
  g.discard_left[0] = g.discard_left[1] = 0;
  g.lr_holder = g.la_holder = -1;
  g.winner = -1;
  g.truncated = 0;
  g.last_roll = 0;
  g.turn = 0;
  g.nactions = 0;
  g.ndecisions[0] = g.ndecisions[1] = 0;
  g.balanced = (int8_t)(g.cfg.dice_mode == 2 ? next_int(g.rng, 2) : (g.cfg.dice_mode == 1 ? 1 : 0));
  reset_dice(g.dice);
}

void reset_game(Game& g) {
  gen_board(g);
  reset_pieces(g);
}

inline bool settle_spot_free(const Game& g, int n) {
  if (g.node_owner[n] >= 0) return false;
  for (int i = 0; i < T.node_nnodes[n]; i++)
    if (g.node_owner[T.node_nodes[n][i]] >= 0) return false;
  return true;
}
inline bool node_touches_road(const Game& g, int n, int p) {
  for (int i = 0; i < T.node_nnodes[n]; i++)
    if (g.edge_owner[T.node_edges[n][i]] == p) return true;
  return false;
}
inline bool road_connectable(const Game& g, int e, int p) {
  if (g.edge_owner[e] >= 0) return false;
  for (int j = 0; j < 2; j++) {
    int n = T.edge_nodes[e][j];
    if (g.node_owner[n] == p) return true;
    if (g.node_owner[n] >= 0) continue;
    for (int i = 0; i < T.node_nnodes[n]; i++) {
      int e2 = T.node_edges[n][i];
      if (e2 != e && g.edge_owner[e2] == p) return true;
    }
  }
  return false;
}
inline bool any_road_connectable(const Game& g, int p) {
  for (int e = 0; e < NE; e++)
    if (road_connectable(g, e, p)) return true;
  return false;
}
inline bool tile_has_player(const Game& g, int t, int p) {
  for (int k = 0; k < 6; k++)
    if (g.node_owner[T.tile_nodes[t][k]] == p) return true;
  return false;
}

int road_dfs(const int8_t* node_owner, const int8_t* edge_owner, int p, int u, bool* used) {
  int best = 0;
  for (int i = 0; i < T.node_nnodes[u]; i++) {
    int e = T.node_edges[u][i];
    if (edge_owner[e] != p || used[e]) continue;
    int v = T.node_nodes[u][i];
    used[e] = true;
    int len = 1;
    if (node_owner[v] < 0 || node_owner[v] == p) len += road_dfs(node_owner, edge_owner, p, v, used);
    used[e] = false;
    if (len > best) best = len;
  }
  return best;
}
int longest_road(const int8_t* node_owner, const int8_t* edge_owner, int p) {
  bool used[NE] = {};
  int best = 0;
  for (int n = 0; n < NN; n++) {
    bool touches = false;
    for (int i = 0; i < T.node_nnodes[n] && !touches; i++) touches = edge_owner[T.node_edges[n][i]] == p;
    if (!touches) continue;
    int l = road_dfs(node_owner, edge_owner, p, n, used);
    if (l > best) best = l;
  }
  return best;
}
int longest_road(const Game& g, int p) { return longest_road(g.node_owner, g.edge_owner, p); }
void update_longest_road(Game& g) {
  int l0 = longest_road(g, 0), l1 = longest_road(g, 1);
  g.pl[0].road_len = (int8_t)l0;
  g.pl[1].road_len = (int8_t)l1;
  int h = g.lr_holder;
  if (h >= 0) {
    int lh = g.pl[h].road_len, lo = g.pl[1 - h].road_len;
    if (lh >= 5 && lh >= lo) return;
    if (lo >= 5 && lo > lh)
      g.lr_holder = (int8_t)(1 - h);
    else
      g.lr_holder = -1;
  } else {
    if (l0 >= 5 && l0 > l1)
      g.lr_holder = 0;
    else if (l1 >= 5 && l1 > l0)
      g.lr_holder = 1;
  }
}
void update_largest_army(Game& g, int p) {
  int k = g.pl[p].played[KNIGHT];
  if (k < 3) return;
  if (g.la_holder < 0 || (g.la_holder != p && k > g.pl[g.la_holder].played[KNIGHT])) g.la_holder = (int8_t)p;
}

void add_port(Game& g, int p, int n) {
  int port = g.node_port[n];
  if (port < 0) return;
  Player& P = g.pl[p];
  if (port == GENERIC_PORT) {
    for (int r = 0; r < NR; r++)
      if (P.ratio[r] > 3) P.ratio[r] = 3;
  } else {
    P.ratio[port] = 2;
  }
}

double seven_adjust(const Dice& d, int p) {
  int size = (d.rolled[0] || p == 0) + (d.rolled[1] || p == 1);
  int total7 = d.sevens[0] + d.sevens[1];
  double imbalance = 1.0;
  if (total7 >= size) {
    double ideal = 1.0 / size;
    double pct = (double)d.sevens[p] / total7;
    imbalance = 1.0 + (ideal - pct) / ideal;
  }
  double streak = BD_STREAK_REDUCTION * d.streak_count * (d.streak_player == p ? -1.0 : 1.0);
  double adj = imbalance + streak;
  if (adj < 0) adj = 0;
  if (adj > 2) adj = 2;
  return adj;
}
void balanced_weights(const Dice& d, int p, double* w) {
  const int8_t* pairs = d.pairs_left;
  int cards = d.cards_left;
  if (cards < BD_MIN_CARDS_BEFORE_RESHUFFLE) {
    pairs = DICE_PAIRS;
    cards = 36;
  }
  for (int i = 0; i < 11; i++) {
    w[i] = (double)pairs[i] / cards;
    w[i] *= 1.0 - d.recent_count[i] * BD_RECENT_REDUCTION;
    if (w[i] < 0) w[i] = 0;
  }
  w[5] *= seven_adjust(d, p);
}
void next_roll_dist(const Game& g, int roller, double* out) {
  if (!g.balanced) {
    for (int i = 0; i < 11; i++) out[i] = DICE_PAIRS[i] / 36.0;
    return;
  }
  balanced_weights(g.dice, roller, out);
  double s = 0;
  for (int i = 0; i < 11; i++) s += out[i];
  for (int i = 0; i < 11; i++) out[i] = s > 0 ? out[i] / s : DICE_PAIRS[i] / 36.0;
}
int roll_dice(Game& g, int p) {
  if (!g.balanced) {
    int total = 2 + next_int(g.rng, 6) + next_int(g.rng, 6);
    return forced_outcome >= 0 ? forced_outcome : total;
  }
  Dice& d = g.dice;
  d.rolled[p] = 1;
  if (d.cards_left < BD_MIN_CARDS_BEFORE_RESHUFFLE) {
    std::memcpy(d.pairs_left, DICE_PAIRS, 11);
    d.cards_left = 36;
  }
  double w[11];
  balanced_weights(d, p, w);
  double tot = 0;
  for (int i = 0; i < 11; i++) tot += w[i];
  double target = next_double(g.rng) * tot;
  int pick = -1;
  for (int i = 0; i < 11; i++) {
    if (w[i] > 0 && target <= w[i]) {
      pick = i;
      break;
    }
    target -= w[i];
  }
  if (pick < 0)
    for (int i = 10; i >= 0; i--)
      if (w[i] > 0) {
        pick = i;
        break;
      }
  if (forced_outcome >= 0) pick = forced_outcome - 2;
  d.pairs_left[pick]--;
  d.cards_left--;
  d.recent[d.nrecent++] = (int8_t)pick;
  d.recent_count[pick]++;
  if (d.nrecent > BD_RECENT_MEMORY) {
    d.recent_count[d.recent[0]]--;
    for (int i = 1; i < d.nrecent; i++) d.recent[i - 1] = d.recent[i];
    d.nrecent--;
  }
  if (pick == 5) {
    d.sevens[p]++;
    if (d.streak_player == p) {
      d.streak_count++;
    } else {
      d.streak_player = (int8_t)p;
      d.streak_count = 1;
    }
  }
  return pick + 2;
}

void produce(Game& g, int roll) {
  int owed[2][NR] = {};
  for (int t = 0; t < NT; t++) {
    if (g.tile_num[t] != roll || t == g.robber || g.tile_res[t] == DESERT) continue;
    for (int k = 0; k < 6; k++) {
      int n = T.tile_nodes[t][k];
      int o = g.node_owner[n];
      if (o >= 0) owed[o][g.tile_res[t]] += g.node_level[n];
    }
  }
  for (int r = 0; r < NR; r++) {
    int tot = owed[0][r] + owed[1][r];
    if (tot == 0) continue;
    if (tot <= g.bank[r]) {
      for (int p = 0; p < 2; p++) g.pl[p].res[r] += owed[p][r];
      g.bank[r] -= tot;
    } else if ((owed[0][r] > 0) != (owed[1][r] > 0)) {
      int p = owed[0][r] > 0 ? 0 : 1;
      int give = std::min<int>(owed[p][r], g.bank[r]);
      g.pl[p].res[r] += give;
      g.bank[r] -= give;
    }
  }
}

void steal(Game& g, int thief, int victim) {
  int n = total_res(g.pl[victim]);
  if (n == 0) return;
  int k = next_int(g.rng, n);
  if (forced_outcome >= 0) {
    k = 0;
    for (int r = 0; r < forced_outcome; r++) k += g.pl[victim].res[r];
  }
  for (int r = 0; r < NR; r++) {
    if (k < g.pl[victim].res[r]) {
      g.pl[victim].res[r]--;
      g.pl[thief].res[r]++;
      return;
    }
    k -= g.pl[victim].res[r];
  }
}

int dev_play_mask(const Game& g, uint8_t* m) {
  if (g.dev_played) return 0;
  const Player& P = g.pl[g.cur];
  int cnt = 0;
  if (P.dev[KNIGHT] > 0) {
    m[A_KNIGHT] = 1;
    cnt++;
  }
  if (P.dev[ROADB] > 0 && P.roads_left > 0 && any_road_connectable(g, g.cur)) {
    m[A_ROADB] = 1;
    cnt++;
  }
  if (P.dev[YOP] > 0) {
    int found = 0;
    for (int i = 0; i < 15; i++) {
      int a = T.yop[i][0], b = T.yop[i][1];
      bool ok = a == b ? g.bank[a] >= 2 : (g.bank[a] >= 1 && g.bank[b] >= 1);
      if (ok) {
        m[A_YOP + i] = 1;
        found++;
      }
    }
    if (!found) {
      for (int i = 0; i < 15; i++) {
        int a = T.yop[i][0], b = T.yop[i][1];
        if (a == b && g.bank[a] >= 1) {
          m[A_YOP + i] = 1;
          found++;
        }
      }
    }
    cnt += found;
  }
  if (P.dev[MONO] > 0) {
    for (int r = 0; r < NR; r++) m[A_MONO + r] = 1;
    cnt += NR;
  }
  return cnt;
}

int robber_mask(const Game& g, uint8_t* m) {
  int cnt = 0;
  bool prot[2] = {is_protected(g, 0), is_protected(g, 1)};
  for (int t = 0; t < NT; t++) {
    if (t == g.robber) continue;
    if ((prot[0] && tile_has_player(g, t, 0)) || (prot[1] && tile_has_player(g, t, 1))) continue;
    m[A_ROBBER + t] = 1;
    cnt++;
  }
  if (!cnt)
    for (int t = 0; t < NT; t++)
      if (t != g.robber) {
        m[A_ROBBER + t] = 1;
        cnt++;
      }
  return cnt;
}

int legal_mask(const Game& g, uint8_t* m) {
  std::memset(m, 0, NUM_ACTIONS);
  int cnt = 0;
  int p = g.decision;
  const Player& P = g.pl[p];
  switch (g.phase) {
    case P_SETUP_SETTLE:
      for (int n = 0; n < NN; n++)
        if (settle_spot_free(g, n)) {
          m[A_SETTLE + n] = 1;
          cnt++;
        }
      break;
    case P_SETUP_ROAD:
      for (int i = 0; i < T.node_nnodes[g.last_settle]; i++) {
        int e = T.node_edges[g.last_settle][i];
        if (g.edge_owner[e] < 0) {
          m[A_ROAD + e] = 1;
          cnt++;
        }
      }
      break;
    case P_PRE_ROLL:
      m[A_ROLL] = 1;
      cnt++;
      cnt += dev_play_mask(g, m);
      break;
    case P_MAIN:
      m[A_END] = 1;
      cnt++;
      if (P.roads_left > 0 && can_afford(P, COST_ROAD))
        for (int e = 0; e < NE; e++)
          if (road_connectable(g, e, p)) {
            m[A_ROAD + e] = 1;
            cnt++;
          }
      if (P.settlements_left > 0 && can_afford(P, COST_SETTLE))
        for (int n = 0; n < NN; n++)
          if (settle_spot_free(g, n) && node_touches_road(g, n, p)) {
            m[A_SETTLE + n] = 1;
            cnt++;
          }
      if (P.cities_left > 0 && can_afford(P, COST_CITY))
        for (int n = 0; n < NN; n++)
          if (g.node_owner[n] == p && g.node_level[n] == 1) {
            m[A_CITY + n] = 1;
            cnt++;
          }
      if (g.deck_n > 0 && can_afford(P, COST_DEV)) {
        m[A_BUYDEV] = 1;
        cnt++;
      }
      for (int give = 0; give < NR; give++) {
        if (P.res[give] < P.ratio[give] || P.traded_for[give]) continue;
        for (int get = 0; get < NR; get++)
          if (get != give && g.bank[get] > 0) {
            m[A_TRADE + trade_index(give, get)] = 1;
            cnt++;
          }
      }
      cnt += dev_play_mask(g, m);
      break;
    case P_DISCARD:
      for (int r = 0; r < NR; r++)
        if (P.res[r] > 0) {
          m[A_DISCARD + r] = 1;
          cnt++;
        }
      break;
    case P_ROBBER:
      cnt += robber_mask(g, m);
      break;
    case P_FREE_ROAD:
      for (int e = 0; e < NE; e++)
        if (road_connectable(g, e, p)) {
          m[A_ROAD + e] = 1;
          cnt++;
        }
      break;
    default:
      break;
  }
  return cnt;
}

void check_win(Game& g) {
  if (g.phase == P_OVER) return;
  if (total_vp(g, g.cur) >= g.cfg.vp_to_win) {
    g.winner = g.cur;
    g.phase = P_OVER;
  }
}

void end_turn(Game& g) {
  Player& P = g.pl[g.cur];
  for (int i = 0; i < ND; i++) {
    P.dev[i] += P.dev_new[i];
    P.dev_new[i] = 0;
  }
  std::memset(P.traded_for, 0, NR);
  g.dev_played = 0;
  g.cur = (int8_t)(1 - g.cur);
  g.decision = g.cur;
  g.phase = P_PRE_ROLL;
  g.turn++;
}

void enter_robber(Game& g, int8_t ret) {
  g.phase = P_ROBBER;
  g.decision = g.cur;
  g.ret_phase = ret;
}

void finish_discard(Game& g, int p) {
  if (p == g.cur && g.discard_left[1 - g.cur] > 0) {
    g.decision = (int8_t)(1 - g.cur);
    return;
  }
  enter_robber(g, P_MAIN);
}

void do_roll(Game& g) {
  int total = roll_dice(g, g.cur);
  g.last_roll = (int8_t)total;
  if (total == 7) {
    for (int q = 0; q < 2; q++) {
      int n = total_res(g.pl[q]);
      g.discard_left[q] = (int8_t)(n > g.cfg.discard_limit ? n / 2 : 0);
    }
    if (g.discard_left[g.cur] > 0) {
      g.phase = P_DISCARD;
      g.decision = g.cur;
    } else if (g.discard_left[1 - g.cur] > 0) {
      g.phase = P_DISCARD;
      g.decision = (int8_t)(1 - g.cur);
    } else {
      enter_robber(g, P_MAIN);
    }
  } else {
    produce(g, total);
    g.phase = P_MAIN;
  }
}

void place_settlement(Game& g, int p, int n) {
  g.node_owner[n] = (int8_t)p;
  g.node_level[n] = 1;
  g.pl[p].settlements_left--;
  g.pl[p].n_settle++;
  add_port(g, p, n);
}

void apply_action(Game& g, int a) {
  g.nactions++;
  g.ndecisions[g.decision]++;
  const int p = g.decision;
  Player& P = g.pl[p];
  if (a >= A_SETTLE && a < A_CITY) {
    int n = a - A_SETTLE;
    if (g.phase == P_SETUP_SETTLE) {
      place_settlement(g, p, n);
      g.last_settle = (int8_t)n;
      if (g.setup_step >= 2)
        for (int i = 0; i < T.node_ntiles[n]; i++) {
          int t = T.node_tiles[n][i];
          int r = g.tile_res[t];
          if (r != DESERT && g.bank[r] > 0) {
            P.res[r]++;
            g.bank[r]--;
          }
        }
      g.phase = P_SETUP_ROAD;
    } else {
      pay(g, p, COST_SETTLE);
      place_settlement(g, p, n);
      update_longest_road(g);
    }
  } else if (a >= A_CITY && a < A_ROAD) {
    int n = a - A_CITY;
    pay(g, p, COST_CITY);
    g.node_level[n] = 2;
    P.cities_left--;
    P.settlements_left++;
    P.n_settle--;
    P.n_city++;
  } else if (a >= A_ROAD && a < A_ROBBER) {
    int e = a - A_ROAD;
    g.edge_owner[e] = (int8_t)p;
    P.roads_left--;
    if (g.phase == P_SETUP_ROAD) {
      g.setup_step++;
      if (g.setup_step == 4) {
        g.phase = P_PRE_ROLL;
        g.cur = g.decision = 0;
        g.turn = 0;
      } else {
        g.phase = P_SETUP_SETTLE;
        g.cur = g.decision = SETUP_ORDER[g.setup_step];
      }
      update_longest_road(g);
    } else if (g.phase == P_FREE_ROAD) {
      update_longest_road(g);
      g.free_roads--;
      if (g.free_roads <= 0 || P.roads_left <= 0 || !any_road_connectable(g, p)) g.phase = g.ret_phase;
    } else {
      pay(g, p, COST_ROAD);
      update_longest_road(g);
    }
  } else if (a >= A_ROBBER && a < A_BUYDEV) {
    int t = a - A_ROBBER;
    g.robber = (int8_t)t;
    int victim = 1 - g.cur;
    if (tile_has_player(g, t, victim) && !is_protected(g, victim)) steal(g, g.cur, victim);
    g.phase = g.ret_phase;
    g.decision = g.cur;
  } else if (a == A_BUYDEV) {
    pay(g, p, COST_DEV);
    int card = g.deck[--g.deck_n];
    P.dev_new[card]++;
  } else if (a >= A_TRADE && a < A_KNIGHT) {
    int i = a - A_TRADE;
    int give = T.trade_give[i], get = T.trade_get[i];
    P.res[give] -= P.ratio[give];
    g.bank[give] += P.ratio[give];
    P.res[get]++;
    g.bank[get]--;
    P.traded_for[get] = 1;
  } else if (a == A_KNIGHT) {
    P.dev[KNIGHT]--;
    P.played[KNIGHT]++;
    g.dev_played = 1;
    update_largest_army(g, p);
    enter_robber(g, g.phase);
  } else if (a == A_ROADB) {
    P.dev[ROADB]--;
    P.played[ROADB]++;
    g.dev_played = 1;
    g.free_roads = 2;
    g.ret_phase = g.phase;
    g.phase = P_FREE_ROAD;
  } else if (a >= A_YOP && a < A_MONO) {
    int i = a - A_YOP;
    P.dev[YOP]--;
    P.played[YOP]++;
    g.dev_played = 1;
    for (int j = 0; j < 2; j++) {
      int r = T.yop[i][j];
      if (g.bank[r] > 0) {
        P.res[r]++;
        g.bank[r]--;
      }
    }
  } else if (a >= A_MONO && a < A_ROLL) {
    int r = a - A_MONO;
    P.dev[MONO]--;
    P.played[MONO]++;
    g.dev_played = 1;
    Player& O = g.pl[1 - p];
    P.res[r] += O.res[r];
    O.res[r] = 0;
  } else if (a == A_ROLL) {
    do_roll(g);
  } else if (a == A_END) {
    end_turn(g);
  } else if (a >= A_DISCARD && a < NUM_ACTIONS) {
    int r = a - A_DISCARD;
    P.res[r]--;
    g.bank[r]++;
    g.discard_left[p]--;
    if (g.discard_left[p] == 0) finish_discard(g, p);
  }
  check_win(g);
  if (g.phase != P_OVER && g.nactions >= g.cfg.max_actions) {
    g.truncated = 1;
    g.winner = -1;
    g.phase = P_OVER;
  }
}

void auto_forced(Game& g) {
  uint8_t m[NUM_ACTIONS];
  while (g.phase != P_OVER) {
    int cnt = legal_mask(g, m);
    if (cnt != 1) return;
    int a = 0;
    while (!m[a]) a++;
    const int p = g.decision;
    apply_action(g, a);
    g.ndecisions[p]--;
  }
}

void write_obs_v1(const Game& g, int me, float* o) {
  std::memset(o, 0, OBS_DIM_V1 * sizeof(float));
  const int op = 1 - me;
  const Player& M = g.pl[me];
  const Player& O = g.pl[op];
  float* on = o;
  float* oe = on + NN * F_NODE_V1;
  float* ot = oe + NE * F_EDGE_V1;
  float* og = ot + NT * F_TILE_V1;

  for (int n = 0; n < NN; n++) {
    float* f = on + n * F_NODE_V1;
    int ow = g.node_owner[n], lv = g.node_level[n];
    if (ow == me)
      f[lv == 2 ? 1 : 0] = 1;
    else if (ow == op)
      f[lv == 2 ? 3 : 2] = 1;
    f[4] = settle_spot_free(g, n);
    f[5] = node_touches_road(g, n, me);
    f[6] = node_touches_road(g, n, op);
    if (g.node_port[n] >= 0) f[7 + g.node_port[n]] = 1;
    for (int i = 0; i < T.node_ntiles[n]; i++) {
      int t = T.node_tiles[n][i];
      if (g.tile_res[t] != DESERT) {
        f[13 + g.tile_res[t]] += PIPS[g.tile_num[t]] / 10.0f;
        f[18] += PIPS[g.tile_num[t]] / 15.0f;
      }
      if (t == g.robber) f[19] = 1;
    }
  }
  for (int e = 0; e < NE; e++) {
    float* f = oe + e * F_EDGE_V1;
    f[0] = g.edge_owner[e] == me;
    f[1] = g.edge_owner[e] == op;
    f[2] = road_connectable(g, e, me);
    f[3] = road_connectable(g, e, op);
  }
  for (int t = 0; t < NT; t++) {
    float* f = ot + t * F_TILE_V1;
    f[g.tile_res[t]] = 1;
    if (g.tile_res[t] != DESERT) {
      f[6] = PIPS[g.tile_num[t]] / 5.0f;
      f[7 + NUMBER_SLOT[g.tile_num[t]]] = 1;
    }
    f[17] = t == g.robber;
    for (int k = 0; k < 6; k++) {
      int n = T.tile_nodes[t][k];
      if (g.node_owner[n] == me) f[18] += g.node_level[n] / 4.0f;
      if (g.node_owner[n] == op) f[19] += g.node_level[n] / 4.0f;
    }
  }

  float* f = og;
  int k = 0;
  for (int r = 0; r < NR; r++) f[k++] = M.res[r] / 10.0f;
  for (int r = 0; r < NR; r++) f[k++] = O.res[r] / 10.0f;
  f[k++] = total_res(M) / 20.0f;
  f[k++] = total_res(O) / 20.0f;
  for (int i = 0; i < ND; i++) f[k++] = M.dev[i] / 5.0f;
  for (int i = 0; i < ND; i++) f[k++] = M.dev_new[i] / 5.0f;
  int opp_hidden = 0;
  for (int i = 0; i < ND; i++) opp_hidden += O.dev[i] + O.dev_new[i];
  f[k++] = opp_hidden / 5.0f;
  for (int i = 0; i < ND; i++) f[k++] = M.played[i] / 5.0f;
  for (int i = 0; i < ND; i++) f[k++] = O.played[i] / 5.0f;
  f[k++] = g.deck_n / 25.0f;
  for (int r = 0; r < NR; r++) f[k++] = g.bank[r] / 19.0f;
  f[k++] = total_vp(g, me) / 15.0f;
  f[k++] = public_vp(g, me) / 15.0f;
  f[k++] = public_vp(g, op) / 15.0f;
  f[k++] = g.lr_holder == me;
  f[k++] = g.lr_holder == op;
  f[k++] = g.la_holder == me;
  f[k++] = g.la_holder == op;
  f[k++] = M.road_len / 15.0f;
  f[k++] = O.road_len / 15.0f;
  f[k++] = M.settlements_left / 5.0f;
  f[k++] = M.cities_left / 4.0f;
  f[k++] = M.roads_left / 15.0f;
  f[k++] = O.settlements_left / 5.0f;
  f[k++] = O.cities_left / 4.0f;
  f[k++] = O.roads_left / 15.0f;
  if (g.phase < NUM_PHASES) f[k + g.phase] = 1;
  k += NUM_PHASES;
  f[k++] = g.dev_played;
  f[k++] = g.free_roads / 2.0f;
  f[k++] = g.discard_left[me] / 10.0f;
  f[k++] = g.cur == me;
  f[k++] = me == 0;
  f[k++] = g.turn / 100.0f;
  if (g.phase <= P_SETUP_ROAD && g.setup_step < 4) f[k + g.setup_step] = 1;
  k += 4;
  for (int r = 0; r < NR; r++) f[k++] = (4 - M.ratio[r]) / 2.0f;
  for (int r = 0; r < NR; r++) f[k++] = (4 - O.ratio[r]) / 2.0f;
  f[k++] = g.balanced;
  const Dice& d = g.dice;
  for (int i = 0; i < 11; i++) f[k++] = g.balanced ? d.pairs_left[i] / 6.0f : 0;
  for (int i = 0; i < 11; i++) f[k++] = g.balanced ? d.recent_count[i] / 3.0f : 0;
  f[k++] = g.balanced ? d.cards_left / 36.0f : 0;
  f[k++] = (g.balanced && d.streak_player == me) ? d.streak_count / 3.0f : 0;
  f[k++] = (g.balanced && d.streak_player == op) ? d.streak_count / 3.0f : 0;
  f[k++] = d.sevens[me] / 5.0f;
  f[k++] = d.sevens[op] / 5.0f;
  if (g.last_roll >= 2) f[k + g.last_roll - 2] = 1;
  k += 11;
  f[k++] = is_protected(g, me);
  f[k++] = is_protected(g, op);
  f[k++] = (g.cfg.vp_to_win - total_vp(g, me)) / 15.0f;
  f[k++] = (float)g.nactions / g.cfg.max_actions;
  bool before_roll = g.phase == P_PRE_ROLL || ((g.phase == P_ROBBER || g.phase == P_FREE_ROAD) && g.ret_phase == P_PRE_ROLL);
  int roller = before_roll ? g.cur : (g.phase <= P_SETUP_ROAD ? 0 : 1 - g.cur);
  double dist[11];
  next_roll_dist(g, roller, dist);
  for (int i = 0; i < 11; i++) f[k++] = (float)dist[i];
}

void write_info(const Game& g, int32_t* info) {
  info[0] = g.winner;
  info[1] = total_vp(g, 0);
  info[2] = total_vp(g, 1);
  info[3] = g.turn;
  info[4] = g.nactions;
  info[5] = g.truncated;
  info[6] = g.ndecisions[0];
  info[7] = g.ndecisions[1];
}

void write_final(const Game& g, int32_t* out) {
  write_info(g, out);
  for (int n = 0; n < NN; n++)
    out[INFO_DIM + n] = g.node_owner[n] < 0 ? 0 : 1 + 2 * g.node_owner[n] + (g.node_level[n] - 1);
  for (int e = 0; e < NE; e++) out[INFO_DIM + NN + e] = g.edge_owner[e] + 1;
}

const char* FEATURE_LAYOUT =
    "node="
    "own_me_settle:1,own_me_city:1,own_op_settle:1,own_op_city:1,open:1,road_me:1,road_op:1,port:6,pips:5,"
    "pips_total:1,robber_adj:1,settle_ok_me:1,settle_ok_op:1,dist_me:5,dist_op:5,pips_live:1,land_tiles:1,"
    "res_kinds:1,p_pay_next:1,lr_cut_op:1,lr_cut_me:1;"
    "edge=road_me:1,road_op:1,conn_me:1,conn_op:1,dlr_me:1,dlr_op:1,coastal:1,port_edge:1;"
    "tile=res:6,pips:1,number:10,robber:1,bld_me:1,bld_op:1,prod_me:1,prod_op:1,robber_ok:1,steal_me:1,"
    "steal_op:1,hurts_me:1,p_num_me:1,p_num_op:1;"
    "glob="
    "res_me:5,res_op:5,hand_me:1,hand_op:1,dev_me:5,dev_new_me:5,dev_hidden_op:1,played_me:5,played_op:5,"
    "deck:1,bank:5,vp_me:1,vp_pub_me:1,vp_pub_op:1,lr_me:1,lr_op:1,la_me:1,la_op:1,road_len_me:1,"
    "road_len_op:1,left_me:3,left_op:3,phase:7,dev_played:1,free_roads:1,discard_me:1,my_turn:1,seat0:1,"
    "turn:1,setup_step:4,ratio_me:5,ratio_op:5,balanced:1,dice_pairs:11,dice_recent:11,dice_cards:1,"
    "streak_me:1,streak_op:1,sevens_me:1,sevens_op:1,last_roll:11,prot_me:1,prot_op:1,vp_to_win:1,"
    "roll_me:11,roll_op:11,i_roll_next:1,has_rolled:1,discard_op:1,over_limit_me:1,over_limit_op:1,"
    "traded_me:5,prod_me:5,prod_raw_me:5,prod_op:5,prod_raw_op:5,spot_best_me:3,spot_n_me:3,"
    "spot_best_op:3,spot_n_op:3,need_me:4,need_trade_me:4,eta_me:4,need_op:4,need_trade_op:4,eta_op:4,"
    "opp_dev_exp:5,draw_odds:5,opp_vp_exp:1,opp_win_in1:1,opp_win_in2:1,vp_gain_me:1,vp_gain_op:1,"
    "army_need_me:1,army_need_op:1,road_need_me:1,road_need_op:1;"
    "priv=opp_dev:5,opp_dev_new:5,deck_comp:5,deck_top:5,opp_vp:1";

const int8_t* const BUILD_COST[4] = {COST_ROAD, COST_SETTLE, COST_CITY, COST_DEV};
const int BUILD_CARDS[4] = {2, 4, 5, 3};

inline bool nodes_adjacent(int a, int b) {
  for (int i = 0; i < T.node_nnodes[a]; i++)
    if (T.node_nodes[a][i] == b) return true;
  return false;
}

inline double binom(int n, int k) {
  struct Table {
    double c[26][26] = {};
    Table() {
      for (int n = 0; n < 26; n++) {
        c[n][0] = 1;
        for (int k = 1; k <= n; k++) c[n][k] = c[n - 1][k - 1] + (k < n ? c[n - 1][k] : 0.0);
      }
    }
  };
  static const Table tab;
  return (n < 0 || k < 0 || k > n || n > 25) ? 0.0 : tab.c[n][k];
}

struct RoadNet {
  int8_t dist[NN];
  uint8_t settle_ok[NN];
  uint8_t conn[NE];
  int8_t dlr[NE];
};

void road_net(const Game& g, int p, bool setup, RoadNet& R) {
  const int q = 1 - p;
  std::memset(R.dist, 99, NN);
  int8_t queue[NN];
  int qh = 0, qt = 0;
  for (int n = 0; n < NN; n++)
    if (g.node_owner[n] != q && (g.node_owner[n] == p || node_touches_road(g, n, p))) {
      R.dist[n] = 0;
      queue[qt++] = (int8_t)n;
    }
  while (qh < qt) {
    const int u = queue[qh++];
    for (int i = 0; i < T.node_nnodes[u]; i++) {
      const int v = T.node_nodes[u][i];
      if (g.edge_owner[T.node_edges[u][i]] >= 0 || g.node_owner[v] == q || R.dist[v] <= R.dist[u] + 1) continue;
      R.dist[v] = (int8_t)(R.dist[u] + 1);
      queue[qt++] = (int8_t)v;
    }
  }
  for (int n = 0; n < NN; n++) R.settle_ok[n] = settle_spot_free(g, n) && (setup || R.dist[n] == 0);
  int8_t comp[NN];
  std::memset(comp, -1, NN);
  int ncomp = 0;
  for (int s = 0; s < NN; s++) {
    if (comp[s] >= 0 || g.node_owner[s] == q || !node_touches_road(g, s, p)) continue;
    int8_t stack[NN];
    int sp = 0;
    stack[sp++] = (int8_t)s;
    comp[s] = (int8_t)ncomp;
    while (sp) {
      const int u = stack[--sp];
      for (int i = 0; i < T.node_nnodes[u]; i++) {
        const int v = T.node_nodes[u][i];
        if (g.edge_owner[T.node_edges[u][i]] != p || g.node_owner[v] == q || comp[v] >= 0) continue;
        comp[v] = (int8_t)ncomp;
        stack[sp++] = (int8_t)v;
      }
    }
    ncomp++;
  }
  int8_t half[NN];
  std::memset(half, -1, NN);
  auto half_len = [&](int x) -> int {
    if (g.node_owner[x] == q) return 0;
    if (half[x] < 0) {
      bool used[NE] = {};
      half[x] = (int8_t)road_dfs(g.node_owner, g.edge_owner, p, x, used);
    }
    return half[x];
  };
  const int L = g.pl[p].road_len;
  for (int e = 0; e < NE; e++) {
    R.conn[e] = road_connectable(g, e, p);
    R.dlr[e] = 0;
    if (!R.conn[e]) continue;
    const int a = T.edge_nodes[e][0], b = T.edge_nodes[e][1];
    int len;
    if (comp[a] >= 0 && comp[a] == comp[b]) {
      int8_t eo[NE];
      std::memcpy(eo, g.edge_owner, NE);
      eo[e] = (int8_t)p;
      len = longest_road(g.node_owner, eo, p);
    } else {
      len = std::max(L, 1 + half_len(a) + half_len(b));
    }
    R.dlr[e] = (int8_t)(len - L);
  }
}

int lr_cut(const Game& g, int p, int n) {
  const int q = 1 - p;
  int qroads = 0;
  for (int i = 0; i < T.node_nnodes[n]; i++) qroads += g.edge_owner[T.node_edges[n][i]] == q;
  if (qroads < 2) return 0;
  int8_t no[NN];
  std::memcpy(no, g.node_owner, NN);
  no[n] = (int8_t)p;
  return g.pl[q].road_len - longest_road(no, g.edge_owner, q);
}

struct Belief {
  double opp[ND];
  double draw[ND];
  double vp;
  double within1, within2;
  double knight;
};

Belief belief(const Game& g, int me) {
  static const int INIT[ND] = {14, 5, 2, 2, 2};
  const int op = 1 - me;
  const Player& M = g.pl[me];
  const Player& O = g.pl[op];
  int pool[ND], ptot = 0, h = 0;
  for (int i = 0; i < ND; i++) {
    pool[i] = INIT[i] - M.dev[i] - M.dev_new[i] - M.played[i] - O.played[i];
    ptot += pool[i];
    h += O.dev[i] + O.dev_new[i];
  }
  const int V = pool[VPCARD], NV = ptot - V, K = pool[KNIGHT];
  const int pub = public_vp(g, op), xmax = g.cfg.vp_to_win - 1 - pub;
  const int lo = std::max(0, h - NV), hi = std::min(h, V);
  double w[ND + 1] = {}, tot = 0;
  for (int pass = 0; pass < 2 && tot <= 0; pass++)
    for (int x = lo; x <= hi; x++) {
      w[x] = (pass == 0 && x > xmax) ? 0.0 : binom(V, x) * binom(NV, h - x);
      tot += w[x];
    }
  Belief B{};
  if (tot <= 0) return B;
  double ex = 0, no_knight = 0;
  for (int x = lo; x <= hi; x++) {
    const double px = w[x] / tot;
    ex += x * px;
    if (pub + x >= g.cfg.vp_to_win - 1) B.within1 += px;
    if (pub + x >= g.cfg.vp_to_win - 2) B.within2 += px;
    const double c = binom(NV, h - x);
    no_knight += px * (c > 0 ? binom(NV - K, h - x) / c : 1.0);
  }
  B.opp[VPCARD] = ex;
  for (int i = 0; i < ND; i++)
    if (i != VPCARD) B.opp[i] = NV > 0 ? (h - ex) * pool[i] / NV : 0.0;
  const int deck = ptot - h;
  for (int i = 0; i < ND; i++) B.draw[i] = deck > 0 ? std::max(0.0, pool[i] - B.opp[i]) / deck : 0.0;
  B.vp = pub + ex;
  B.knight = 1.0 - no_knight;
  return B;
}

inline int missing_cards(const int8_t* res, const int8_t* cost) {
  int miss = 0;
  for (int r = 0; r < NR; r++) miss += std::max(0, cost[r] - res[r]);
  return miss;
}
inline int missing_after_trades(const int8_t* res, const int8_t* cost, const int8_t* ratio, const int8_t* traded_for) {
  int miss = 0, trades = 0;
  for (int r = 0; r < NR; r++) {
    if (res[r] < cost[r])
      miss += cost[r] - res[r];
    else if (!traded_for[r])
      trades += (res[r] - cost[r]) / ratio[r];
  }
  return std::max(0, miss - trades);
}
int rolls_to_afford(const Player& P, const int8_t* cost, const double* rate) {
  if (missing_after_trades(P.res, cost, P.ratio, P.traded_for) == 0) return 0;
  for (int t = 1; t < 20; t++) {
    double miss = 0, trades = 0;
    for (int r = 0; r < NR; r++) {
      const double h = P.res[r] + t * rate[r];
      if (h < cost[r])
        miss += cost[r] - h;
      else
        trades += (h - cost[r]) / P.ratio[r];
    }
    if (miss <= trades + 1e-9) return t;
  }
  return 20;
}

float vp_gain(const Game& g, int p, const RoadNet& R, double knight) {
  if (g.phase <= P_SETUP_ROAD || g.phase == P_OVER) return 0;
  const Player& P = g.pl[p];
  const int q = 1 - p;
  int spots[NN], n0 = 0;
  bool spot1 = false;
  for (int n = 0; n < NN; n++) {
    if (!settle_spot_free(g, n)) continue;
    if (R.dist[n] == 0)
      spots[n0++] = n;
    else if (R.dist[n] == 1)
      spot1 = true;
  }
  int s0max = std::min(n0, 1);
  for (int i = 0; i < n0 && s0max < 2; i++)
    for (int j = i + 1; j < n0; j++)
      if (!nodes_adjacent(spots[i], spots[j])) {
        s0max = 2;
        break;
      }
  bool lr_ok = false;
  if (g.lr_holder != p)
    for (int e = 0; e < NE && !lr_ok; e++)
      lr_ok = R.conn[e] && P.road_len + R.dlr[e] >= 5 && P.road_len + R.dlr[e] > g.pl[q].road_len;
  int best = 0;
  for (int lr = 0; lr <= (int)lr_ok; lr++)
    for (int s1 = 0; s1 <= (int)spot1; s1++)
      for (int s0 = 0; s0 <= s0max; s0++)
        for (int c = 0; c <= 4; c++) {
          const int s = s0 + s1, roads = s1 + lr;
          if (s > P.settlements_left || roads > P.roads_left || c > P.cities_left || c > P.n_settle + s) continue;
          int8_t cost[NR];
          for (int r = 0; r < NR; r++)
            cost[r] = (int8_t)(c * COST_CITY[r] + s * COST_SETTLE[r] + roads * COST_ROAD[r]);
          if (missing_after_trades(P.res, cost, P.ratio, P.traded_for) > 0) continue;
          best = std::max(best, c + s + 2 * lr);
        }
  const int k = P.played[KNIGHT] + 1;
  const bool la_ok = g.la_holder != p && k >= 3 && (g.la_holder < 0 || k > g.pl[g.la_holder].played[KNIGHT]);
  return (float)(best + (la_ok ? 2.0 * knight : 0.0));
}

void write_obs(const Game& g, int me, float* o) {
  std::memset(o, 0, OBS_DIM * sizeof(float));
  const int op = 1 - me;
  const Player& M = g.pl[me];
  const Player& O = g.pl[op];
  float* on = o;
  float* oe = on + NN * F_NODE;
  float* ot = oe + NE * F_EDGE;
  float* og = ot + NT * F_TILE;
  const bool setup = g.phase <= P_SETUP_ROAD;
  RoadNet net[2];
  road_net(g, me, setup, net[0]);
  road_net(g, op, setup, net[1]);
  const bool before_roll =
      g.phase == P_PRE_ROLL || ((g.phase == P_ROBBER || g.phase == P_FREE_ROAD) && g.ret_phase == P_PRE_ROLL);
  const int roller = before_roll ? g.cur : (setup ? 0 : 1 - g.cur);
  double roll_me[11], roll_op[11];
  next_roll_dist(g, me, roll_me);
  next_roll_dist(g, op, roll_op);
  const double* roll_next = roller == me ? roll_me : roll_op;
  const bool prot_me = is_protected(g, me), prot_op = is_protected(g, op);
  uint8_t robber_ok[NUM_ACTIONS] = {};
  robber_mask(g, robber_ok);

  double prod_live[2][NR] = {}, prod_raw[2][NR] = {};
  for (int t = 0; t < NT; t++) {
    float* f = ot + t * F_TILE;
    const int res = g.tile_res[t], num = g.tile_num[t];
    const bool land = res != DESERT;
    int lv[2] = {0, 0};
    for (int k = 0; k < 6; k++) {
      const int n = T.tile_nodes[t][k], ow = g.node_owner[n];
      if (ow == me) lv[0] += g.node_level[n];
      if (ow == op) lv[1] += g.node_level[n];
    }
    const int pip = land ? PIPS[num] : 0;
    f[res] = 1;
    if (land) {
      f[6] = pip / 5.0f;
      f[7 + NUMBER_SLOT[num]] = 1;
    }
    f[17] = t == g.robber;
    f[18] = lv[0] / 4.0f;
    f[19] = lv[1] / 4.0f;
    f[20] = pip * lv[0] / 10.0f;
    f[21] = pip * lv[1] / 10.0f;
    f[22] = robber_ok[A_ROBBER + t];
    f[23] = lv[1] > 0 && !prot_op && total_res(O) > 0;
    f[24] = lv[0] > 0 && !prot_me && total_res(M) > 0;
    f[25] = land && lv[0] > 0;
    if (land) {
      f[26] = (float)roll_me[num - 2];
      f[27] = (float)roll_op[num - 2];
      for (int s = 0; s < 2; s++) {
        prod_raw[s][res] += pip * lv[s];
        if (t != g.robber) prod_live[s][res] += pip * lv[s];
      }
    }
  }

  int pips_total[NN];
  for (int n = 0; n < NN; n++) {
    float* f = on + n * F_NODE;
    const int ow = g.node_owner[n], lv = g.node_level[n];
    if (ow == me)
      f[lv == 2 ? 1 : 0] = 1;
    else if (ow == op)
      f[lv == 2 ? 3 : 2] = 1;
    f[4] = settle_spot_free(g, n);
    f[5] = node_touches_road(g, n, me);
    f[6] = node_touches_road(g, n, op);
    if (g.node_port[n] >= 0) f[7 + g.node_port[n]] = 1;
    int pips = 0, live = 0, kinds = 0, seen_res = 0, seen_num = 0;
    double pay = 0;
    for (int i = 0; i < T.node_ntiles[n]; i++) {
      const int t = T.node_tiles[n][i], res = g.tile_res[t];
      if (t == g.robber) f[19] = 1;
      if (res == DESERT) continue;
      const int num = g.tile_num[t], pip = PIPS[num];
      f[13 + res] += pip / 10.0f;
      pips += pip;
      if (!(seen_res >> res & 1)) {
        seen_res |= 1 << res;
        kinds++;
      }
      if (t != g.robber) {
        live += pip;
        if (!(seen_num >> num & 1)) {
          seen_num |= 1 << num;
          pay += roll_next[num - 2];
        }
      }
    }
    pips_total[n] = pips;
    f[18] = pips / 15.0f;
    f[20] = net[0].settle_ok[n];
    f[21] = net[1].settle_ok[n];
    f[22 + std::min<int>(net[0].dist[n], 4)] = 1;
    f[27 + std::min<int>(net[1].dist[n], 4)] = 1;
    f[32] = live / 15.0f;
    f[33] = T.node_ntiles[n] / 3.0f;
    f[34] = kinds / 3.0f;
    f[35] = (float)pay;
    if (net[0].settle_ok[n]) f[36] = lr_cut(g, me, n) / 5.0f;
    if (net[1].settle_ok[n]) f[37] = lr_cut(g, op, n) / 5.0f;
  }

  for (int e = 0; e < NE; e++) {
    float* f = oe + e * F_EDGE;
    const int a = T.edge_nodes[e][0], b = T.edge_nodes[e][1];
    const bool coastal = T.edge_ntiles[e] == 1;
    f[0] = g.edge_owner[e] == me;
    f[1] = g.edge_owner[e] == op;
    f[2] = net[0].conn[e];
    f[3] = net[1].conn[e];
    f[4] = net[0].dlr[e] / 5.0f;
    f[5] = net[1].dlr[e] / 5.0f;
    f[6] = coastal;
    f[7] = coastal && g.node_port[a] >= 0 && g.node_port[b] >= 0;
  }

  float* f = og;
  int k = 0;
  for (int r = 0; r < NR; r++) f[k++] = M.res[r] / 10.0f;
  for (int r = 0; r < NR; r++) f[k++] = O.res[r] / 10.0f;
  f[k++] = total_res(M) / 20.0f;
  f[k++] = total_res(O) / 20.0f;
  for (int i = 0; i < ND; i++) f[k++] = M.dev[i] / 5.0f;
  for (int i = 0; i < ND; i++) f[k++] = M.dev_new[i] / 5.0f;
  int opp_hidden = 0;
  for (int i = 0; i < ND; i++) opp_hidden += O.dev[i] + O.dev_new[i];
  f[k++] = opp_hidden / 5.0f;
  for (int i = 0; i < ND; i++) f[k++] = M.played[i] / 5.0f;
  for (int i = 0; i < ND; i++) f[k++] = O.played[i] / 5.0f;
  f[k++] = g.deck_n / 25.0f;
  for (int r = 0; r < NR; r++) f[k++] = g.bank[r] / 19.0f;
  f[k++] = total_vp(g, me) / 15.0f;
  f[k++] = public_vp(g, me) / 15.0f;
  f[k++] = public_vp(g, op) / 15.0f;
  f[k++] = g.lr_holder == me;
  f[k++] = g.lr_holder == op;
  f[k++] = g.la_holder == me;
  f[k++] = g.la_holder == op;
  f[k++] = M.road_len / 15.0f;
  f[k++] = O.road_len / 15.0f;
  f[k++] = M.settlements_left / 5.0f;
  f[k++] = M.cities_left / 4.0f;
  f[k++] = M.roads_left / 15.0f;
  f[k++] = O.settlements_left / 5.0f;
  f[k++] = O.cities_left / 4.0f;
  f[k++] = O.roads_left / 15.0f;
  if (g.phase < NUM_PHASES) f[k + g.phase] = 1;
  k += NUM_PHASES;
  f[k++] = g.dev_played;
  f[k++] = g.free_roads / 2.0f;
  f[k++] = g.discard_left[me] / 10.0f;
  f[k++] = g.cur == me;
  f[k++] = me == 0;
  f[k++] = g.turn / 100.0f;
  if (setup && g.setup_step < 4) f[k + g.setup_step] = 1;
  k += 4;
  for (int r = 0; r < NR; r++) f[k++] = (4 - M.ratio[r]) / 2.0f;
  for (int r = 0; r < NR; r++) f[k++] = (4 - O.ratio[r]) / 2.0f;
  f[k++] = g.balanced;
  const Dice& d = g.dice;
  for (int i = 0; i < 11; i++) f[k++] = g.balanced ? d.pairs_left[i] / 6.0f : 0;
  for (int i = 0; i < 11; i++) f[k++] = g.balanced ? d.recent_count[i] / 3.0f : 0;
  f[k++] = g.balanced ? d.cards_left / 36.0f : 0;
  f[k++] = (g.balanced && d.streak_player == me) ? d.streak_count / 3.0f : 0;
  f[k++] = (g.balanced && d.streak_player == op) ? d.streak_count / 3.0f : 0;
  f[k++] = d.sevens[me] / 5.0f;
  f[k++] = d.sevens[op] / 5.0f;
  if (g.last_roll >= 2) f[k + g.last_roll - 2] = 1;
  k += 11;
  f[k++] = prot_me;
  f[k++] = prot_op;
  f[k++] = (g.cfg.vp_to_win - total_vp(g, me)) / 15.0f;
  for (int i = 0; i < 11; i++) f[k++] = (float)roll_me[i];
  for (int i = 0; i < 11; i++) f[k++] = (float)roll_op[i];
  f[k++] = roller == me;
  f[k++] = !setup && !before_roll && g.phase != P_OVER;
  f[k++] = g.discard_left[op] / 10.0f;
  f[k++] = total_res(M) > g.cfg.discard_limit;
  f[k++] = total_res(O) > g.cfg.discard_limit;
  for (int r = 0; r < NR; r++) f[k++] = M.traded_for[r];
  for (int s = 0; s < 2; s++) {
    for (int r = 0; r < NR; r++) f[k++] = (float)(prod_live[s][r] / 20.0);
    for (int r = 0; r < NR; r++) f[k++] = (float)(prod_raw[s][r] / 20.0);
  }
  for (int s = 0; s < 2; s++) {
    float best[3] = {0, 0, 0};
    int cnt[3] = {0, 0, 0};
    for (int n = 0; n < NN; n++) {
      if (!settle_spot_free(g, n)) continue;
      const int dn = setup ? 0 : net[s].dist[n];
      for (int j = dn; j < 3; j++) {
        best[j] = std::max(best[j], pips_total[n] / 15.0f);
        cnt[j]++;
      }
    }
    for (int j = 0; j < 3; j++) f[k++] = best[j];
    for (int j = 0; j < 3; j++) f[k++] = std::min(cnt[j], 10) / 10.0f;
  }
  for (int s = 0; s < 2; s++) {
    const Player& P = s == 0 ? M : O;
    double rate[NR];
    for (int r = 0; r < NR; r++) rate[r] = prod_live[s][r] / 36.0;
    for (int b = 0; b < 4; b++) f[k++] = missing_cards(P.res, BUILD_COST[b]) / (float)BUILD_CARDS[b];
    for (int b = 0; b < 4; b++)
      f[k++] = missing_after_trades(P.res, BUILD_COST[b], P.ratio, P.traded_for) / (float)BUILD_CARDS[b];
    for (int b = 0; b < 4; b++) f[k++] = rolls_to_afford(P, BUILD_COST[b], rate) / 20.0f;
  }
  const Belief B = belief(g, me);
  for (int i = 0; i < ND; i++) f[k++] = (float)(B.opp[i] / 5.0);
  for (int i = 0; i < ND; i++) f[k++] = (float)B.draw[i];
  f[k++] = (float)(B.vp / 15.0);
  f[k++] = (float)B.within1;
  f[k++] = (float)B.within2;
  const double knight_me =
      g.cur == me ? (M.dev[KNIGHT] > 0 && !g.dev_played) : (M.dev[KNIGHT] + M.dev_new[KNIGHT] > 0);
  const double knight_op = g.cur == op && g.dev_played ? 0.0 : B.knight;
  f[k++] = vp_gain(g, me, net[0], knight_me) / 5.0f;
  f[k++] = vp_gain(g, op, net[1], knight_op) / 5.0f;
  for (int s = 0; s < 2; s++) {
    const int p = s == 0 ? me : op;
    int need = 0;
    if (g.la_holder != p)
      need = std::max(3, g.la_holder >= 0 ? g.pl[g.la_holder].played[KNIGHT] + 1 : 3) - g.pl[p].played[KNIGHT];
    f[k++] = std::min(std::max(need, 0), 5) / 5.0f;
  }
  for (int s = 0; s < 2; s++) {
    const int p = s == 0 ? me : op;
    int need = 0;
    if (g.lr_holder != p) need = std::max(5, g.pl[1 - p].road_len + 1) - g.pl[p].road_len;
    f[k++] = std::min(std::max(need, 0), 10) / 10.0f;
  }
}

void write_priv(const Game& g, int me, float* o) {
  std::memset(o, 0, F_PRIV * sizeof(float));
  const int op = 1 - me;
  const Player& O = g.pl[op];
  int k = 0;
  for (int i = 0; i < ND; i++) o[k++] = O.dev[i] / 5.0f;
  for (int i = 0; i < ND; i++) o[k++] = O.dev_new[i] / 5.0f;
  int cnt[ND] = {};
  for (int j = 0; j < g.deck_n; j++) cnt[g.deck[j]]++;
  for (int i = 0; i < ND; i++) o[k++] = cnt[i] / 5.0f;
  if (g.deck_n > 0) o[k + g.deck[g.deck_n - 1]] = 1;
  k += ND;
  o[k++] = total_vp(g, op) / 15.0f;
}

constexpr int BOT_RANDOM = 0, BOT_GREEDY = 1, BOT_DEVRUSH = 2, BOT_CITY = 3, BOT_ROAD = 4, NUM_BOTS = 5;
const double RES_W[NR] = {1.0, 1.0, 0.85, 1.15, 1.15};

struct BotStyle {
  double res_w[NR];
  double w_prod, w_distinct, w_reach, w_road_len, w_knights_played, w_knight_held, w_dev_held;
  double buy_dev_bonus, city_ready, settle_ready, dev_ready;
  bool eager_knight;
};
const BotStyle STYLES[NUM_BOTS] = {
    {{1.0, 1.0, 0.85, 1.15, 1.15}, 0.9, 1.5, 1.2, 0.25, 0.6, 1.0, 1.4, 2.2, 3.0, 2.5, 0.8, false},
    {{1.0, 1.0, 0.85, 1.15, 1.15}, 0.9, 1.5, 1.2, 0.25, 0.6, 1.0, 1.4, 2.2, 3.0, 2.5, 0.8, false},
    {{0.8, 0.8, 1.2, 1.3, 1.3}, 0.9, 1.2, 0.8, 0.15, 2.0, 1.6, 1.8, 6.0, 3.0, 1.5, 2.5, true},
    {{0.7, 0.7, 0.7, 1.45, 1.55}, 1.1, 1.0, 0.8, 0.15, 0.6, 1.0, 1.2, 1.5, 6.5, 1.5, 0.6, false},
    {{1.45, 1.45, 0.8, 0.9, 0.75}, 0.9, 1.5, 1.8, 1.2, 0.4, 0.8, 1.2, 1.2, 2.0, 3.0, 0.4, false},
};

double spot_value(const Game& g, int n, const double* res_w = RES_W) {
  double v = 0;
  for (int i = 0; i < T.node_ntiles[n]; i++) {
    int t = T.node_tiles[n][i];
    if (g.tile_res[t] != DESERT) v += PIPS[g.tile_num[t]] * res_w[g.tile_res[t]];
  }
  if (g.node_port[n] >= 0) v += 1.0;
  return v;
}

double greedy_value(const Game& g, int p, const BotStyle& S = STYLES[BOT_GREEDY]) {
  const int op = 1 - p;
  if (g.phase == P_OVER) return g.winner == p ? 1e6 : (g.winner == op ? -1e6 : 0);
  const Player& P = g.pl[p];
  double v = 10.0 * total_vp(g, p);
  double prod[NR] = {}, oprod = 0;
  for (int n = 0; n < NN; n++) {
    int o = g.node_owner[n];
    if (o < 0) continue;
    for (int i = 0; i < T.node_ntiles[n]; i++) {
      int t = T.node_tiles[n][i];
      if (t == g.robber || g.tile_res[t] == DESERT) continue;
      double x = PIPS[g.tile_num[t]] * g.node_level[n];
      if (o == p)
        prod[g.tile_res[t]] += x;
      else
        oprod += x * S.res_w[g.tile_res[t]];
    }
  }
  double ptot = 0;
  int distinct = 0;
  for (int r = 0; r < NR; r++) {
    ptot += prod[r] * S.res_w[r];
    distinct += prod[r] > 0;
    if (P.ratio[r] == 2) v += 0.15 * prod[r];
  }
  v += S.w_prod * ptot + S.w_distinct * distinct - 0.35 * oprod;
  int reach = 0, reach1 = 0;
  double best = 0, best1 = 0;
  for (int n = 0; n < NN; n++) {
    if (!settle_spot_free(g, n)) continue;
    if (node_touches_road(g, n, p)) {
      reach++;
      best = std::max(best, spot_value(g, n, S.res_w));
      continue;
    }
    for (int i = 0; i < T.node_nnodes[n]; i++) {
      int e = T.node_edges[n][i], m = T.node_nodes[n][i];
      if (g.edge_owner[e] < 0 && g.node_owner[m] != op && (node_touches_road(g, m, p) || g.node_owner[m] == p)) {
        reach1++;
        best1 = std::max(best1, spot_value(g, n, S.res_w));
        break;
      }
    }
  }
  if (P.settlements_left > 0)
    v += S.w_reach * std::min(reach, 2) + 0.4 * std::min(reach1, 3) + 0.15 * best + 0.08 * best1;
  v += S.w_road_len * P.road_len + S.w_knights_played * P.played[KNIGHT];
  v += S.w_knight_held * (P.dev[KNIGHT] + P.dev_new[KNIGHT]);
  for (int i = ROADB; i < ND; i++) v += S.w_dev_held * (P.dev[i] + P.dev_new[i]);
  int tot = total_res(P);
  for (int r = 0; r < NR; r++) v += 0.25 * std::min<int>(P.res[r], 4);
  if (tot > g.cfg.discard_limit) v -= 0.6 * (tot - g.cfg.discard_limit);
  if (P.cities_left > 0 && P.n_settle > 0 && can_afford(P, COST_CITY)) v += S.city_ready;
  if (P.settlements_left > 0 && reach > 0 && can_afford(P, COST_SETTLE)) v += S.settle_ready;
  if (g.deck_n > 0 && can_afford(P, COST_DEV)) v += S.dev_ready;
  return v;
}

int random_action(const Game& g, uint64_t& rng) {
  uint8_t m[NUM_ACTIONS];
  int cnt = legal_mask(g, m);
  int k = next_int(rng, cnt);
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a] && k-- == 0) return a;
  return A_END;
}

int greedy_action(const Game& g, uint64_t& rng, const BotStyle& S = STYLES[BOT_GREEDY]) {
  uint8_t m[NUM_ACTIONS];
  legal_mask(g, m);
  const int p = g.decision;
  if (g.phase == P_PRE_ROLL) {
    if (m[A_KNIGHT]) {
      bool blocked = tile_has_player(g, g.robber, p) && g.tile_res[g.robber] != DESERT;
      int k = g.pl[p].played[KNIGHT] + 1;
      bool army = g.la_holder != p && k >= 3 && (g.la_holder < 0 || k > g.pl[g.la_holder].played[KNIGHT]);
      bool eager = S.eager_knight && !is_protected(g, 1 - p);
      if (blocked || army || eager) return A_KNIGHT;
    }
    return A_ROLL;
  }
  int best_a = -1;
  double best_v = -1e18;
  Game c;
  for (int a = 0; a < NUM_ACTIONS; a++) {
    if (!m[a]) continue;
    double v;
    if (a == A_BUYDEV) {
      c = g;
      pay(c, p, COST_DEV);
      v = greedy_value(c, p, S) + S.buy_dev_bonus;
    } else if (a == A_END) {
      v = greedy_value(g, p, S);
    } else {
      c = g;
      c.rng = 0x1234567ULL + (uint64_t)a;
      apply_action(c, a);
      v = greedy_value(c, p, S);
      if (a == A_ROADB) v += 2.0;
      if (a == A_KNIGHT) v += 0.5;
    }
    v += 1e-3 * next_double(rng);
    if (v > best_v) {
      best_v = v;
      best_a = a;
    }
  }
  return best_a;
}

int bot_action(const Game& g, int kind, uint64_t& rng) {
  if (kind <= BOT_RANDOM || kind >= NUM_BOTS) return random_action(g, rng);
  return greedy_action(g, rng, STYLES[kind]);
}

void determinize(Game& g, int observer, uint64_t& rng) {
  const int opp = 1 - observer;
  Player& O = g.pl[opp];
  const Player& M = g.pl[observer];
  int pool[ND] = {14, 5, 2, 2, 2};
  int hid_old = 0, hid_new = 0;
  for (int i = 0; i < ND; i++) {
    pool[i] -= M.dev[i] + M.dev_new[i] + M.played[i] + O.played[i];
    hid_old += O.dev[i];
    hid_new += O.dev_new[i];
  }
  int8_t cards[25];
  int n = 0;
  for (int i = 0; i < ND; i++)
    for (int k = 0; k < pool[i]; k++) cards[n++] = (int8_t)i;
  const int pub = public_vp(g, opp);
  for (int attempt = 0; attempt < 64; attempt++) {
    shuffle(cards, n, rng);
    int vp = 0;
    for (int k = 0; k < hid_old + hid_new; k++) vp += cards[k] == VPCARD;
    if (pub + vp < g.cfg.vp_to_win) break;
  }
  std::memset(O.dev, 0, ND);
  std::memset(O.dev_new, 0, ND);
  int k = 0;
  for (; k < hid_old; k++) O.dev[cards[k]]++;
  for (; k < hid_old + hid_new; k++) O.dev_new[cards[k]]++;
  g.deck_n = (int8_t)(n - k);
  for (int j = 0; j < g.deck_n; j++) g.deck[j] = cards[k + j];
}

void determinize_vp(Game& g, int observer, uint64_t& rng, const double* prob, int n) {
  const int opp = 1 - observer;
  Player& O = g.pl[opp];
  const Player& M = g.pl[observer];
  int pool[ND] = {14, 5, 2, 2, 2};
  int hid_old = 0, hid_new = 0;
  for (int i = 0; i < ND; i++) {
    pool[i] -= M.dev[i] + M.dev_new[i] + M.played[i] + O.played[i];
    hid_old += O.dev[i];
    hid_new += O.dev_new[i];
  }
  const int h = hid_old + hid_new;
  int8_t other[25];
  int no = 0;
  for (int i = 0; i < ND; i++)
    if (i != VPCARD)
      for (int k = 0; k < pool[i]; k++) other[no++] = (int8_t)i;
  const int pub = public_vp(g, opp);
  const int lo = std::max(0, h - no);
  const int hi = std::min(std::min(h, pool[VPCARD]), std::min(n - 1, g.cfg.vp_to_win - 1 - pub));
  double tot = 0;
  for (int x = lo; x <= hi; x++) tot += std::max(0.0, prob[x]);
  if (h == 0 || hi < lo || !(tot > 0)) {
    determinize(g, observer, rng);
    return;
  }
  double u = next_double(rng) * tot;
  int x = lo;
  for (; x < hi; x++) {
    u -= std::max(0.0, prob[x]);
    if (u < 0) break;
  }
  shuffle(other, no, rng);
  std::memset(O.dev, 0, ND);
  std::memset(O.dev_new, 0, ND);
  for (int k = 0; k < h; k++) {
    const int c = k < x ? VPCARD : other[k - x];
    (k < hid_old ? O.dev : O.dev_new)[c]++;
  }
  int8_t deck[25];
  int nd = 0;
  for (int k = h - x; k < no; k++) deck[nd++] = other[k];
  for (int k = 0; k < pool[VPCARD] - x; k++) deck[nd++] = (int8_t)VPCARD;
  shuffle(deck, nd, rng);
  g.deck_n = (int8_t)nd;
  for (int j = 0; j < nd; j++) g.deck[j] = deck[j];
}

const char* STATE_LAYOUT =
    "tile_res:19,tile_num:19,node_port:54,node_owner:54,node_level:54,edge_owner:72,robber:1,"
    "p0_res:5,p0_dev:5,p0_dev_new:5,p0_played:5,p0_settlements_left:1,p0_cities_left:1,p0_roads_left:1,"
    "p0_road_len:1,p0_ratio:5,p0_n_settle:1,p0_n_city:1,p0_traded_for:5,"
    "p1_res:5,p1_dev:5,p1_dev_new:5,p1_played:5,p1_settlements_left:1,p1_cities_left:1,p1_roads_left:1,"
    "p1_road_len:1,p1_ratio:5,p1_n_settle:1,p1_n_city:1,p1_traded_for:5,"
    "bank:5,deck:25,deck_n:1,phase:1,cur:1,decision:1,setup_step:1,last_settle:1,dev_played:1,"
    "free_roads:1,ret_phase:1,discard_left:2,lr_holder:1,la_holder:1,winner:1,truncated:1,last_roll:1,"
    "balanced:1,turn:1,nactions:1,"
    "dice_pairs_left:11,dice_cards_left:1,dice_recent:6,dice_nrecent:1,dice_recent_count:11,"
    "dice_streak_player:1,dice_streak_count:1,dice_sevens:2,dice_rolled:2";

template <typename X>
void put(int32_t*& o, const X* a, int n) {
  for (int i = 0; i < n; i++) *o++ = (int32_t)a[i];
}
template <typename X>
void get(const int32_t*& o, X* a, int n) {
  for (int i = 0; i < n; i++) a[i] = (X)*o++;
}

template <typename F>
void visit_state(Game& g, F&& f) {
  f(g.tile_res, NT);
  f(g.tile_num, NT);
  f(g.node_port, NN);
  f(g.node_owner, NN);
  f(g.node_level, NN);
  f(g.edge_owner, NE);
  f(&g.robber, 1);
  for (int p = 0; p < 2; p++) {
    Player& P = g.pl[p];
    f(P.res, NR);
    f(P.dev, ND);
    f(P.dev_new, ND);
    f(P.played, ND);
    f(&P.settlements_left, 1);
    f(&P.cities_left, 1);
    f(&P.roads_left, 1);
    f(&P.road_len, 1);
    f(P.ratio, NR);
    f(&P.n_settle, 1);
    f(&P.n_city, 1);
    f(P.traded_for, NR);
  }
  f(g.bank, NR);
  f(g.deck, 25);
  f(&g.deck_n, 1);
  f(&g.phase, 1);
  f(&g.cur, 1);
  f(&g.decision, 1);
  f(&g.setup_step, 1);
  f(&g.last_settle, 1);
  f(&g.dev_played, 1);
  f(&g.free_roads, 1);
  f(&g.ret_phase, 1);
  f(g.discard_left, 2);
  f(&g.lr_holder, 1);
  f(&g.la_holder, 1);
  f(&g.winner, 1);
  f(&g.truncated, 1);
  f(&g.last_roll, 1);
  f(&g.balanced, 1);
  f(&g.turn, 1);
  f(&g.nactions, 1);
  Dice& d = g.dice;
  f(d.pairs_left, 11);
  f(&d.cards_left, 1);
  f(d.recent, BD_RECENT_MEMORY + 1);
  f(&d.nrecent, 1);
  f(d.recent_count, 11);
  f(&d.streak_player, 1);
  f(&d.streak_count, 1);
  f(d.sevens, 2);
  f(d.rolled, 2);
}

int state_size() {
  Game g{};
  int n = 0;
  visit_state(g, [&](auto*, int k) { n += k; });
  return n;
}

class ThreadPool {
 public:
  explicit ThreadPool(int n) {
    for (int i = 0; i < n; i++) workers_.emplace_back([this] { loop(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  void parallel_for(int n, const std::function<void(int)>& fn) {
    if (workers_.empty() || n <= 1) {
      for (int i = 0; i < n; i++) fn(i);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      fn_ = &fn;
      n_items_ = n;
      next_.store(0);
      active_ = (int)workers_.size();
      gen_++;
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return active_ == 0; });
  }

 private:
  void loop() {
    uint64_t seen = 0;
    while (true) {
      const std::function<void(int)>* fn;
      int n;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        fn = fn_;
        n = n_items_;
      }
      int i;
      while ((i = next_.fetch_add(1)) < n) (*fn)(i);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--active_ == 0) done_cv_.notify_one();
      }
    }
  }
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  const std::function<void(int)>* fn_ = nullptr;
  int n_items_ = 0;
  std::atomic<int> next_{0};
  int active_ = 0;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

struct VecEnv {
  std::vector<Game> games;
  ThreadPool* pool = nullptr;
  int chunk = 32;
  int obs_version = 2;
  int nvp = 0;
  double vp_prob[26];

  template <typename F>
  void for_each(F&& fn) {
    const int n = (int)games.size(), nchunks = (n + chunk - 1) / chunk;
    auto run = [&](int c) {
      for (int i = c * chunk; i < std::min(n, (c + 1) * chunk); i++) fn(i);
    };
    if (pool)
      pool->parallel_for(nchunks, run);
    else
      for (int c = 0; c < nchunks; c++) run(c);
  }
};

struct Outputs {
  float* obs;
  uint8_t* mask;
  int32_t* player;
  float* priv;
  int32_t* turn;
};

Config make_config(const int32_t* c) {
  Config cfg;
  if (c) {
    cfg.vp_to_win = c[0];
    cfg.discard_limit = c[1];
    cfg.friendly_robber = c[2];
    cfg.friendly_min_vp = c[3];
    cfg.dice_mode = c[4];
    cfg.max_actions = c[5];
    cfg.port_offset_random = c[6];
    cfg.auto_forced = c[7];
  }
  return cfg;
}

void write_obs_version(const Game& g, int me, int version, float* out) {
  if (version == 1)
    write_obs_v1(g, me, out);
  else
    write_obs(g, me, out);
}

void emit(const VecEnv& v, const Game& g, int i, const Outputs& out) {
  const int dim = v.obs_version == 1 ? OBS_DIM_V1 : OBS_DIM;
  if (out.obs) write_obs_version(g, g.decision, v.obs_version, out.obs + (size_t)i * dim);
  if (out.mask) legal_mask(g, out.mask + (size_t)i * NUM_ACTIONS);
  if (out.player) out.player[i] = g.decision;
  if (out.priv) write_priv(g, g.decision, out.priv + (size_t)i * F_PRIV);
  if (out.turn) out.turn[i] = g.turn;
}

}

API int catan_obs_dim() { return OBS_DIM; }
API int catan_obs_v1_dim() { return OBS_DIM_V1; }
API int catan_priv_dim() { return F_PRIV; }
API int catan_final_dim() { return FINAL_DIM; }
API int catan_num_actions() { return NUM_ACTIONS; }
API int catan_info_dim() { return INFO_DIM; }
API int catan_cfg_dim() { return CFG_DIM; }
API int catan_state_size() { return state_size(); }
API const char* catan_state_layout() { return STATE_LAYOUT; }
API const char* catan_feature_layout() { return FEATURE_LAYOUT; }
API void catan_feature_dims(int32_t* out) {
  out[0] = NN;
  out[1] = F_NODE;
  out[2] = NE;
  out[3] = F_EDGE;
  out[4] = NT;
  out[5] = F_TILE;
  out[6] = F_GLOB;
}
API void catan_feature_dims_v1(int32_t* out) {
  out[0] = NN;
  out[1] = F_NODE_V1;
  out[2] = NE;
  out[3] = F_EDGE_V1;
  out[4] = NT;
  out[5] = F_TILE_V1;
  out[6] = F_GLOB_V1;
}
API void catan_topology(int32_t* tile_nodes, int32_t* edge_nodes, double* node_xy, double* tile_xy, int32_t* coast) {
  build_topo();
  for (int t = 0; t < NT; t++)
    for (int k = 0; k < 6; k++) tile_nodes[t * 6 + k] = T.tile_nodes[t][k];
  for (int e = 0; e < NE; e++)
    for (int j = 0; j < 2; j++) edge_nodes[e * 2 + j] = T.edge_nodes[e][j];
  for (int n = 0; n < NN; n++)
    for (int j = 0; j < 2; j++) node_xy[n * 2 + j] = T.node_xy[n][j];
  for (int t = 0; t < NT; t++)
    for (int j = 0; j < 2; j++) tile_xy[t * 2 + j] = T.tile_xy[t][j];
  for (int i = 0; i < NCOAST; i++) coast[i] = T.coast[i];
}

API void* venv_create(int n, uint64_t seed, const int32_t* cfg, int nthreads) {
  build_topo();
  VecEnv* v = new VecEnv();
  v->games.resize(n);
  Config c = make_config(cfg);
  for (int i = 0; i < n; i++) {
    Game& g = v->games[i];
    g.cfg = c;
    g.rng = seed * 0x9E3779B97F4A7C15ULL + (uint64_t)i * 0xD1B54A32D192ED03ULL + 1;
    next_u64(g.rng);
    reset_game(g);
  }
  if (nthreads > 1) v->pool = new ThreadPool(nthreads);
  return v;
}

API void venv_free(void* p) {
  VecEnv* v = (VecEnv*)p;
  delete v->pool;
  delete v;
}

API void venv_set_obs_version(void* p, int version) { ((VecEnv*)p)->obs_version = version == 1 ? 1 : 2; }
API int venv_obs_version(void* p) { return ((VecEnv*)p)->obs_version; }

API void venv_reset_ex(void* p, float* obs, uint8_t* mask, int32_t* player, float* priv, int32_t* turn) {
  VecEnv* v = (VecEnv*)p;
  const Outputs out{obs, mask, player, priv, turn};
  v->for_each([&](int i) {
    Game& g = v->games[i];
    reset_game(g);
    if (g.cfg.auto_forced) auto_forced(g);
    emit(*v, g, i, out);
  });
}
API void venv_reset(void* p, float* obs, uint8_t* mask, int32_t* player) {
  venv_reset_ex(p, obs, mask, player, nullptr, nullptr);
}

API void venv_step_ex(void* p, const int32_t* actions, float* obs, uint8_t* mask, int32_t* player, int32_t* done,
                      int32_t* info, float* priv, int32_t* final_state, int32_t* turn) {
  VecEnv* v = (VecEnv*)p;
  const Outputs out{obs, mask, player, priv, turn};
  v->for_each([&](int i) {
    Game& g = v->games[i];
    apply_action(g, actions[i]);
    if (g.cfg.auto_forced) auto_forced(g);
    done[i] = g.phase == P_OVER;
    if (done[i]) {
      write_info(g, info + (size_t)i * INFO_DIM);
      if (final_state) write_final(g, final_state + (size_t)i * FINAL_DIM);
      reset_game(g);
      if (g.cfg.auto_forced) auto_forced(g);
    }
    emit(*v, g, i, out);
  });
}
API void venv_step(void* p, const int32_t* actions, float* obs, uint8_t* mask, int32_t* player, int32_t* done,
                   int32_t* info) {
  venv_step_ex(p, actions, obs, mask, player, done, info, nullptr, nullptr, nullptr);
}

API void venv_obs(void* p, int version, float* obs) {
  VecEnv* v = (VecEnv*)p;
  const int dim = version == 1 ? OBS_DIM_V1 : OBS_DIM;
  v->for_each([&](int i) {
    const Game& g = v->games[i];
    write_obs_version(g, g.decision, version, obs + (size_t)i * dim);
  });
}

API void venv_get_state(void* p, int i, int32_t* out) {
  VecEnv* v = (VecEnv*)p;
  int32_t* o = out;
  visit_state(v->games[i], [&](auto* a, int k) { put(o, a, k); });
}

API void venv_set_states(void* p, const int32_t* idx, int n, const int32_t* states, const uint64_t* seeds,
                         const int32_t* observers, float* obs, uint8_t* mask, int32_t* player, int32_t* turn) {
  VecEnv* v = (VecEnv*)p;
  const Outputs out{obs, mask, player, nullptr, turn};
  const size_t ss = (size_t)state_size();
  const int chunk = 8, nchunks = (n + chunk - 1) / chunk;
  auto fn = [&](int c) {
    for (int j = c * chunk; j < std::min(n, (c + 1) * chunk); j++) {
      Game& g = v->games[idx[j]];
      const int32_t* o = states + (size_t)j * ss;
      visit_state(g, [&](auto* a, int k) { get(o, a, k); });
      g.rng = seeds[j] * 0x9E3779B97F4A7C15ULL + 4242;
      next_u64(g.rng);
      if (observers && observers[j] >= 0) {
        if (v->nvp > 0)
          determinize_vp(g, observers[j], g.rng, v->vp_prob, v->nvp);
        else
          determinize(g, observers[j], g.rng);
      }
      if (g.cfg.auto_forced) auto_forced(g);
      emit(*v, g, idx[j], out);
    }
  };
  if (v->pool)
    v->pool->parallel_for(nchunks, fn);
  else
    for (int c = 0; c < nchunks; c++) fn(c);
}

API void venv_set_vp_belief(void* p, const double* prob, int n) {
  VecEnv* v = (VecEnv*)p;
  v->nvp = std::max(0, std::min(n, 26));
  for (int x = 0; x < v->nvp; x++) v->vp_prob[x] = prob[x];
}

API void* game_new(uint64_t seed, const int32_t* cfg) {
  build_topo();
  Game* g = new Game();
  g->cfg = make_config(cfg);
  g->rng = seed * 0x9E3779B97F4A7C15ULL + 12345;
  next_u64(g->rng);
  reset_game(*g);
  return g;
}
API void game_free(void* p) { delete (Game*)p; }
API void* game_clone(void* p) { return new Game(*(Game*)p); }
API void game_copy(void* dst, void* src) { *(Game*)dst = *(Game*)src; }
API void game_reset(void* p) { reset_game(*(Game*)p); }
API void game_reset_pieces(void* p) { reset_pieces(*(Game*)p); }
API void game_seed(void* p, uint64_t seed) {
  Game* g = (Game*)p;
  g->rng = seed * 0x9E3779B97F4A7C15ULL + 777;
  next_u64(g->rng);
}
API int game_legal(void* p, uint8_t* mask) { return legal_mask(*(Game*)p, mask); }
API void game_apply(void* p, int a) { apply_action(*(Game*)p, a); }
API void game_auto_forced(void* p) { auto_forced(*(Game*)p); }
API void game_obs(void* p, int player, float* out) { write_obs(*(Game*)p, player, out); }
API void game_obs_v1(void* p, int player, float* out) { write_obs_v1(*(Game*)p, player, out); }
API void game_priv(void* p, int player, float* out) { write_priv(*(Game*)p, player, out); }
API void game_info(void* p, int32_t* info) { write_info(*(Game*)p, info); }
API void game_final(void* p, int32_t* out) { write_final(*(Game*)p, out); }
API int game_decision(void* p) { return ((Game*)p)->decision; }
API int game_phase(void* p) { return ((Game*)p)->phase; }
API int game_winner(void* p) { return ((Game*)p)->winner; }
API int game_public_vp(void* p, int player) { return public_vp(*(Game*)p, player); }
API int game_total_vp(void* p, int player) { return total_vp(*(Game*)p, player); }
API int game_longest_road(void* p, int player) { return longest_road(*(Game*)p, player); }
API void game_next_roll_dist(void* p, int roller, double* out) { next_roll_dist(*(Game*)p, roller, out); }
API void game_get_state(void* p, int32_t* out) {
  int32_t* o = out;
  visit_state(*(Game*)p, [&](auto* a, int k) { put(o, a, k); });
}
API void game_set_state(void* p, const int32_t* in) {
  const int32_t* o = in;
  visit_state(*(Game*)p, [&](auto* a, int k) { get(o, a, k); });
}
API void game_set_config(void* p, const int32_t* cfg) { ((Game*)p)->cfg = make_config(cfg); }

API void venv_bot_actions(void* p, int kind, int32_t* actions) {
  VecEnv* v = (VecEnv*)p;
  int n = (int)v->games.size();
  int nchunks = (n + v->chunk - 1) / v->chunk;
  auto fn = [&](int c) {
    for (int i = c * v->chunk; i < std::min(n, (c + 1) * v->chunk); i++) {
      Game& g = v->games[i];
      actions[i] = bot_action(g, kind, g.rng);
    }
  };
  if (v->pool)
    v->pool->parallel_for(nchunks, fn);
  else
    for (int c = 0; c < nchunks; c++) fn(c);
}
API void venv_bot_actions_idx(void* p, int kind, const int32_t* idx, int n, int32_t* out) {
  VecEnv* v = (VecEnv*)p;
  const int chunk = 8;
  int nchunks = (n + chunk - 1) / chunk;
  auto fn = [&](int c) {
    for (int j = c * chunk; j < std::min(n, (c + 1) * chunk); j++) {
      Game& g = v->games[idx[j]];
      out[j] = bot_action(g, kind, g.rng);
    }
  };
  if (v->pool)
    v->pool->parallel_for(nchunks, fn);
  else
    for (int c = 0; c < nchunks; c++) fn(c);
}
API int game_bot_action(void* p, int kind) {
  Game* g = (Game*)p;
  return bot_action(*g, kind, g->rng);
}
API double game_greedy_value(void* p, int player) { return greedy_value(*(Game*)p, player); }
API void game_determinize(void* p, int observer, uint64_t seed) {
  uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 99;
  next_u64(rng);
  determinize(*(Game*)p, observer, rng);
}

namespace {

constexpr int MAX_OUTCOMES = 11;

int chance_kind(const Game& g, int a) {
  if (a == A_ROLL) return g.phase == P_PRE_ROLL ? 1 : 0;
  if (a == A_BUYDEV) return g.phase == P_MAIN && g.deck_n > 0 ? 2 : 0;
  if (a >= A_ROBBER && a < A_BUYDEV && g.phase == P_ROBBER) {
    const int victim = 1 - g.cur;
    if (tile_has_player(g, a - A_ROBBER, victim) && !is_protected(g, victim) && total_res(g.pl[victim]) > 0)
      return 3;
  }
  return 0;
}

int chance_outcomes(const Game& g, int a, int8_t* code, double* prob) {
  int n = 0;
  switch (chance_kind(g, a)) {
    case 1: {
      double d[11];
      next_roll_dist(g, g.cur, d);
      for (int i = 0; i < 11; i++)
        if (d[i] > 0) {
          code[n] = (int8_t)(i + 2);
          prob[n++] = d[i];
        }
      break;
    }
    case 2: {
      int cnt[ND] = {};
      for (int j = 0; j < g.deck_n; j++) cnt[g.deck[j]]++;
      for (int c = 0; c < ND; c++)
        if (cnt[c]) {
          code[n] = (int8_t)c;
          prob[n++] = (double)cnt[c] / g.deck_n;
        }
      break;
    }
    case 3: {
      const Player& V = g.pl[1 - g.cur];
      const int tot = total_res(V);
      for (int r = 0; r < NR; r++)
        if (V.res[r]) {
          code[n] = (int8_t)r;
          prob[n++] = (double)V.res[r] / tot;
        }
      break;
    }
    default:
      break;
  }
  return n;
}

bool outcome_possible(const Game& g, int a, int outcome) {
  int8_t code[MAX_OUTCOMES];
  double prob[MAX_OUTCOMES];
  const int n = chance_outcomes(g, a, code, prob);
  for (int k = 0; k < n; k++)
    if (code[k] == outcome) return true;
  return false;
}

void apply_action_outcome(Game& g, int a, int outcome) {
  const int kind = chance_kind(g, a);
  if (kind == 2) {
    for (int j = g.deck_n - 1; j >= 0; j--)
      if (g.deck[j] == outcome) {
        std::swap(g.deck[j], g.deck[g.deck_n - 1]);
        break;
      }
    apply_action(g, a);
  } else if (kind != 0) {
    forced_outcome = outcome;
    apply_action(g, a);
    forced_outcome = -1;
  } else {
    apply_action(g, a);
  }
}

const char* SEARCH_CFG_LAYOUT =
    "sims,c_puct,gumbel,gumbel_m,gumbel_scale,c_visit,c_scale,dets,pending,seed,threads,"
    "dirichlet_alpha,dirichlet_frac,fpu_reduction,chance_sampled,obs_version";

struct SearchCfg {
  int sims = 256;
  double c_puct = 1.5;
  int gumbel = 1;
  int gumbel_m = 16;
  double gumbel_scale = 1.0;
  double c_visit = 50.0;
  double c_scale = 0.1;
  int dets = 4;
  int pending = 16;
  uint64_t seed = 0;
  int threads = 1;
  double dirichlet_alpha = 0;
  double dirichlet_frac = 0.25;
  double fpu_reduction = 0.0;
  int chance_sampled = 0;
  int obs_version = 2;
};
constexpr int SEARCH_CFG_DIM = 16;

void cfg_to_array(const SearchCfg& c, double* o) {
  const double v[SEARCH_CFG_DIM] = {(double)c.sims,    c.c_puct,        (double)c.gumbel,  (double)c.gumbel_m,
                                    c.gumbel_scale,    c.c_visit,       c.c_scale,         (double)c.dets,
                                    (double)c.pending, (double)c.seed,  (double)c.threads, c.dirichlet_alpha,
                                    c.dirichlet_frac,  c.fpu_reduction, (double)c.chance_sampled,
                                    (double)c.obs_version};
  std::memcpy(o, v, sizeof(v));
}

SearchCfg cfg_from_array(const double* v) {
  SearchCfg c;
  if (!v) return c;
  c.sims = std::max(0, (int)v[0]);
  c.c_puct = v[1];
  c.gumbel = v[2] != 0;
  c.gumbel_m = std::max(1, (int)v[3]);
  c.gumbel_scale = v[4];
  c.c_visit = v[5];
  c.c_scale = v[6];
  c.dets = std::max(0, (int)v[7]);
  c.pending = std::max(1, (int)v[8]);
  c.seed = (uint64_t)v[9];
  c.threads = std::max(1, (int)v[10]);
  c.dirichlet_alpha = v[11];
  c.dirichlet_frac = v[12];
  c.fpu_reduction = v[13];
  c.chance_sampled = v[14] != 0;
  c.obs_version = v[15] == 1 ? 1 : 2;
  return c;
}

enum : int8_t { NK_LEAF = 0, NK_DECISION = 1, NK_CHANCE = 2, NK_TERMINAL = 3 };

struct SNode {
  int32_t parent = -1;
  int32_t game = -1;
  int32_t first_edge = 0;
  int32_t visits = 0;
  int32_t vloss = 0;
  int16_t num_edges = 0;
  int16_t action = -1;
  int8_t kind = NK_LEAF;
  int8_t player = -1;
  int8_t pending = 0;
  int8_t forced = 0;
  float tv = 0;
  double w0 = 0;
};

struct SEdge {
  int32_t child;
  float prior;
  int16_t action;
};

struct World {
  std::vector<SNode> nodes;
  std::vector<SEdge> edges;
  std::vector<Game> games;
  void clear() {
    nodes.clear();
    edges.clear();
    games.clear();
  }
};

struct SLeaf {
  int32_t world;
  int32_t node;
  int32_t sim;
};

struct Search {
  bool active = false, done = true, root_ready = false;
  int root_player = 0, observer = 0;
  int nroot = 0;
  int16_t root_action[NUM_ACTIONS];
  double root_prior[NUM_ACTIONS];
  double root_puct[NUM_ACTIONS];
  double root_logp[NUM_ACTIONS];
  double gnoise[NUM_ACTIONS];
  double root_value = 0;
  int nworlds = 0;
  int nvp = 0;
  double vp_prob[26];
  double opp_puct = 1;
  std::vector<World> worlds;
  std::vector<int32_t> gseq;
  std::vector<uint8_t> gwait;
  uint64_t rng = 0;
  uint64_t roots_set = 0;
  int issued = 0, completed = 0, inflight = 0;
  int chosen = -1;
  std::vector<SLeaf> leaves;
  int row0 = 0;
  int64_t evals = 0, collisions = 0, waits = 0, depth_sum = 0;
  int max_depth = 0;
  bool trace = false;
  std::vector<int32_t> tr_world, tr_edge, tr_node, tr_nodes;
  std::vector<float> tr_value;
};

struct SearchPool {
  SearchCfg cfg;
  std::vector<Search> s;
  ThreadPool* pool = nullptr;
  ~SearchPool() { delete pool; }
  void each(const std::function<void(int)>& fn) {
    const int n = (int)s.size();
    if (pool)
      pool->parallel_for(n, fn);
    else
      for (int i = 0; i < n; i++) fn(i);
  }
};

inline double uniform_open(uint64_t& rng) {
  return ((double)(next_u64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
inline double sample_gumbel(uint64_t& rng) { return -std::log(-std::log(uniform_open(rng))); }
double sample_normal(uint64_t& rng) {
  return std::sqrt(-2.0 * std::log(uniform_open(rng))) * std::cos(2.0 * M_PI * uniform_open(rng));
}
double sample_gamma(uint64_t& rng, double a) {
  if (a < 1) return sample_gamma(rng, a + 1) * std::pow(uniform_open(rng), 1.0 / a);
  const double d = a - 1.0 / 3, c = 1.0 / std::sqrt(9 * d);
  for (;;) {
    const double x = sample_normal(rng);
    double v = 1 + c * x;
    if (v <= 0) continue;
    v = v * v * v;
    const double u = uniform_open(rng);
    if (u < 1 - 0.0331 * x * x * x * x || std::log(u) < 0.5 * x * x + d * (1 - v + std::log(v))) return d * v;
  }
}

double node_value0(const World& W, int c, int& visits) {
  visits = W.nodes[c].visits;
  if (visits == 0) return 0.0;
  for (;;) {
    const SNode& n = W.nodes[c];
    if (n.kind != NK_DECISION || !n.forced) break;
    const int ch = W.edges[n.first_edge].child;
    if (ch < 0 || W.nodes[ch].visits == 0) break;
    c = ch;
  }
  const SNode& n = W.nodes[c];
  if (n.kind == NK_TERMINAL) return n.tv;
  if (n.kind == NK_CHANCE) {
    double mass = 0, v = 0;
    for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) {
      const int ch = W.edges[e].child;
      if (ch < 0 || W.nodes[ch].visits == 0) continue;
      mass += W.edges[e].prior;
      v += W.edges[e].prior * W.nodes[ch].w0 / W.nodes[ch].visits;
    }
    if (mass > 0) return v / mass;
  }
  return n.w0 / n.visits;
}

int make_state_node(World& W, int parent, const Game& g) {
  const int idx = (int)W.nodes.size();
  W.nodes.emplace_back();
  SNode& n = W.nodes.back();
  n.parent = parent;
  if (g.phase == P_OVER) {
    n.kind = NK_TERMINAL;
    n.tv = g.winner == 0 ? 1.f : (g.winner == 1 ? -1.f : 0.f);
    return idx;
  }
  uint8_t m[NUM_ACTIONS];
  const int cnt = legal_mask(g, m);
  if (cnt == 0) {
    n.kind = NK_TERMINAL;
    return idx;
  }
  n.player = g.decision;
  n.game = (int)W.games.size();
  W.games.push_back(g);
  n.first_edge = (int)W.edges.size();
  n.num_edges = (int16_t)cnt;
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a]) W.edges.push_back({-1, cnt == 1 ? 1.f : 0.f, (int16_t)a});
  if (cnt == 1) {
    n.kind = NK_DECISION;
    n.forced = 1;
  }
  return idx;
}

int expand_edge(World& W, int node, int e) {
  const SNode n = W.nodes[node];
  const int a = W.edges[e].action;
  int child;
  if (n.kind == NK_CHANCE) {
    Game g = W.games[n.game];
    apply_action_outcome(g, n.action, a);
    child = make_state_node(W, node, g);
  } else {
    int8_t code[MAX_OUTCOMES];
    double prob[MAX_OUTCOMES];
    const int no = chance_outcomes(W.games[n.game], a, code, prob);
    if (no >= 2) {
      child = (int)W.nodes.size();
      W.nodes.emplace_back();
      SNode& c = W.nodes.back();
      c.parent = node;
      c.kind = NK_CHANCE;
      c.game = n.game;
      c.action = (int16_t)a;
      c.first_edge = (int)W.edges.size();
      c.num_edges = (int16_t)no;
      for (int k = 0; k < no; k++) W.edges.push_back({-1, (float)prob[k], (int16_t)code[k]});
    } else {
      Game g = W.games[n.game];
      apply_action_outcome(g, a, no == 1 ? code[0] : -1);
      child = make_state_node(W, node, g);
    }
  }
  W.edges[e].child = child;
  return child;
}

int select_child(const World& W, int node, const SearchCfg& cfg, double scale = 1.0) {
  const SNode& n = W.nodes[node];
  const double sg = n.player == 0 ? 1.0 : -1.0;
  double total = 0;
  for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) {
    const int c = W.edges[e].child;
    if (c >= 0) total += W.nodes[c].visits + W.nodes[c].vloss;
  }
  const double fpu = (n.visits > 0 ? sg * n.w0 / n.visits : 0.0) - cfg.fpu_reduction;
  const double sq = scale * cfg.c_puct * std::sqrt(total + 1.0);
  int best = n.first_edge;
  double best_score = -1e300;
  for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) {
    const SEdge& ed = W.edges[e];
    double q = fpu;
    int nv = 0;
    if (ed.child >= 0) {
      int cn;
      const double v = node_value0(W, ed.child, cn);
      const int vl = W.nodes[ed.child].vloss;
      nv = cn + vl;
      if (nv > 0) q = (sg * v * cn - vl) / nv;
    }
    const double score = q + sq * ed.prior / (1.0 + nv);
    if (score > best_score) {
      best_score = score;
      best = e;
    }
  }
  return best;
}

int select_outcome(Search& s, const World& W, int node, const SearchCfg& cfg) {
  const SNode& n = W.nodes[node];
  int best = n.first_edge + n.num_edges - 1;
  if (cfg.chance_sampled) {
    double u = next_double(s.rng);
    for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) {
      u -= W.edges[e].prior;
      if (u < 0) {
        best = e;
        break;
      }
    }
  } else {
    double best_score = -1;
    for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) {
      const int c = W.edges[e].child;
      const int cnt = c < 0 ? 0 : W.nodes[c].visits + W.nodes[c].vloss;
      const double score = W.edges[e].prior / (cnt + 1.0);
      if (score > best_score) {
        best_score = score;
        best = e;
      }
    }
  }
  const int c = W.edges[best].child;
  return c >= 0 && W.nodes[c].kind == NK_LEAF && W.nodes[c].pending ? -1 : best;
}

enum { D_LEAF, D_TERMINAL, D_COLLISION };
struct Descent {
  int stop, node, depth;
};

Descent descend(Search& s, World& W, int root_edge, const SearchCfg& cfg) {
  int node = 0, e = W.nodes[0].first_edge + root_edge, depth = 0;
  for (;;) {
    int c = W.edges[e].child;
    if (c < 0) c = expand_edge(W, node, e);
    node = c;
    depth++;
    const SNode& n = W.nodes[node];
    if (n.kind == NK_TERMINAL) return {D_TERMINAL, node, depth};
    if (n.kind == NK_LEAF) return {n.pending ? D_COLLISION : D_LEAF, node, depth};
    if (n.kind == NK_CHANCE) {
      e = select_outcome(s, W, node, cfg);
      if (e < 0) return {D_COLLISION, node, depth};
    } else {
      e = n.forced ? n.first_edge : select_child(W, node, cfg, n.player != s.root_player ? s.opp_puct : 1.0);
    }
  }
}

void add_vloss(World& W, int node, int delta) {
  for (int c = node; c > 0; c = W.nodes[c].parent) W.nodes[c].vloss += delta;
}

void backup(World& W, int node, double v0, bool in_flight) {
  for (int c = node; c >= 0; c = W.nodes[c].parent) {
    SNode& n = W.nodes[c];
    n.visits++;
    n.w0 += v0;
    if (in_flight && c > 0) n.vloss--;
  }
}

void root_edge_stats(const Search& s, int i, int& n, int& vl, double& q) {
  n = vl = 0;
  double sum = 0;
  const double sg = s.root_player == 0 ? 1.0 : -1.0;
  for (int d = 0; d < s.nworlds; d++) {
    const World& W = s.worlds[d];
    const int c = W.edges[W.nodes[0].first_edge + i].child;
    if (c < 0) continue;
    int cn;
    const double v = node_value0(W, c, cn);
    vl += W.nodes[c].vloss;
    n += cn;
    sum += cn * sg * v;
  }
  q = n > 0 ? sum / n : 0.0;
}

void root_stats(const Search& s, int* n, int* vl, double* q) {
  for (int i = 0; i < s.nroot; i++) root_edge_stats(s, i, n[i], vl[i], q[i]);
}

void halving_schedule(int m, int sims, std::vector<int32_t>& seq, std::vector<uint8_t>& wait) {
  seq.clear();
  wait.clear();
  if (m <= 1) {
    for (int k = 0; k < sims; k++) {
      seq.push_back(k);
      wait.push_back(0);
    }
    return;
  }
  const int log2max = (int)std::ceil(std::log2((double)m));
  std::vector<int> visits(m, 0);
  int considered = m, prev = m;
  bool first = true;
  while ((int)seq.size() < sims) {
    const int extra = std::max(1, sims / (log2max * considered));
    const bool shrink = !first && considered < prev;
    for (int j = 0; j < extra; j++) {
      for (int i = 0; i < considered; i++) {
        seq.push_back(visits[i]);
        wait.push_back(shrink && j == 0 && i == 0);
      }
      for (int i = 0; i < considered; i++) visits[i]++;
    }
    first = false;
    prev = considered;
    considered = std::max(2, considered / 2);
  }
  seq.resize(sims);
  wait.resize(sims);
}

void gumbel_sigma(const Search& s, const SearchCfg& cfg, const int* n, const double* q, double* sigma) {
  int sum_n = 0, max_n = 0;
  double mass = 0, wq = 0;
  for (int i = 0; i < s.nroot; i++) {
    sum_n += n[i];
    max_n = std::max(max_n, n[i]);
    if (n[i] > 0) {
      const double p = std::max(s.root_prior[i], 1e-300);
      mass += p;
      wq += p * q[i];
    }
  }
  const double vmix = mass > 0 ? (s.root_value + sum_n * wq / mass) / (sum_n + 1) : s.root_value;
  double lo = 1e300, hi = -1e300;
  for (int i = 0; i < s.nroot; i++) {
    sigma[i] = n[i] > 0 ? q[i] : vmix;
    lo = std::min(lo, sigma[i]);
    hi = std::max(hi, sigma[i]);
  }
  const double range = std::max(hi - lo, 1e-8), scale = (cfg.c_visit + max_n) * cfg.c_scale;
  for (int i = 0; i < s.nroot; i++) sigma[i] = scale * (sigma[i] - lo) / range;
}

int gumbel_select(Search& s, const SearchCfg& cfg) {
  const int k = s.issued;
  if (k >= (int)s.gseq.size()) return -1;
  if (s.gwait[k] && s.inflight > 0) {
    s.waits++;
    return -1;
  }
  int n[NUM_ACTIONS], vl[NUM_ACTIONS];
  double q[NUM_ACTIONS], sigma[NUM_ACTIONS];
  root_stats(s, n, vl, q);
  gumbel_sigma(s, cfg, n, q, sigma);
  const int target = s.gseq[k];
  int best = -1, fallback = 0;
  double best_score = -1e300, fallback_score = -1e300;
  for (int i = 0; i < s.nroot; i++) {
    const double score = s.gnoise[i] + s.root_logp[i] + sigma[i];
    if (n[i] + vl[i] == target && score > best_score) {
      best_score = score;
      best = i;
    }
    if (score > fallback_score) {
      fallback_score = score;
      fallback = i;
    }
  }
  return best >= 0 ? best : fallback;
}

int puct_root_select(const Search& s, const SearchCfg& cfg) {
  if (s.issued >= cfg.sims) return -1;
  int n[NUM_ACTIONS], vl[NUM_ACTIONS];
  double q[NUM_ACTIONS];
  root_stats(s, n, vl, q);
  double total = 0, w = 0, v = 0;
  for (int i = 0; i < s.nroot; i++) total += n[i] + vl[i];
  for (int d = 0; d < s.nworlds; d++) {
    w += s.worlds[d].nodes[0].visits;
    v += s.worlds[d].nodes[0].w0;
  }
  const double root_q = (s.root_player == 0 ? 1.0 : -1.0) * (w > 0 ? v / w : 0.0);
  const double fpu = root_q - cfg.fpu_reduction, sq = cfg.c_puct * std::sqrt(total + 1.0);
  int best = 0;
  double best_score = -1e300;
  for (int i = 0; i < s.nroot; i++) {
    const int nv = n[i] + vl[i];
    const double qq = nv == 0 ? fpu : (q[i] * n[i] - vl[i]) / nv;
    const double score = qq + sq * s.root_puct[i] / (1.0 + nv);
    if (score > best_score) {
      best_score = score;
      best = i;
    }
  }
  return best;
}

int pick_world(const Search& s, int i) {
  int best = 0, best_n = 1 << 30;
  for (int t = 0; t < s.nworlds; t++) {
    const int d = (t + s.issued) % s.nworlds;
    const World& W = s.worlds[d];
    const int c = W.edges[W.nodes[0].first_edge + i].child;
    const int cnt = c < 0 ? 0 : W.nodes[c].visits + W.nodes[c].vloss;
    if (cnt < best_n) {
      best_n = cnt;
      best = d;
    }
  }
  return best;
}

int choose_action(const Search& s, const SearchCfg& cfg) {
  if (s.nroot == 0) return -1;
  int n[NUM_ACTIONS], vl[NUM_ACTIONS];
  double q[NUM_ACTIONS], sigma[NUM_ACTIONS];
  root_stats(s, n, vl, q);
  int best = 0;
  if (cfg.gumbel) {
    gumbel_sigma(s, cfg, n, q, sigma);
    int max_n = 0;
    for (int i = 0; i < s.nroot; i++) max_n = std::max(max_n, n[i]);
    double best_score = -1e300;
    for (int i = 0; i < s.nroot; i++) {
      const double score = s.gnoise[i] + s.root_logp[i] + sigma[i];
      if (n[i] == max_n && score > best_score) {
        best_score = score;
        best = i;
      }
    }
  } else {
    for (int i = 1; i < s.nroot; i++)
      if (n[i] > n[best] || (n[i] == n[best] && s.root_prior[i] > s.root_prior[best])) best = i;
  }
  return s.root_action[best];
}

void maybe_finish(Search& s, const SearchCfg& cfg) {
  if (!s.done && s.root_ready && s.inflight == 0 && s.issued >= cfg.sims) {
    s.done = true;
    s.chosen = choose_action(s, cfg);
  }
}

void softmax_priors(const float* logits, const int16_t* actions, int n, double* prior) {
  double mx = -1e300;
  for (int k = 0; k < n; k++) {
    const double x = logits[actions[k]];
    if (std::isfinite(x)) mx = std::max(mx, x);
  }
  double tot = 0;
  for (int k = 0; k < n; k++) {
    const double x = logits[actions[k]];
    prior[k] = std::isfinite(x) && mx > -1e300 ? std::exp(x - mx) : 0.0;
    tot += prior[k];
  }
  for (int k = 0; k < n; k++) prior[k] = tot > 0 ? prior[k] / tot : 1.0 / n;
}

void init_root(Search& s, const SearchCfg& cfg, const float* logits, double v) {
  s.inflight = 0;
  s.root_ready = true;
  s.evals++;
  softmax_priors(logits, s.root_action, s.nroot, s.root_prior);
  for (int i = 0; i < s.nroot; i++) {
    s.root_logp[i] = std::log(std::max(s.root_prior[i], 1e-300));
    s.root_puct[i] = s.root_prior[i];
  }
  s.root_value = v;
  const double v0 = s.root_player == 0 ? v : -v;
  for (int d = 0; d < s.nworlds; d++) {
    World& W = s.worlds[d];
    SNode& r = W.nodes[0];
    for (int i = 0; i < s.nroot; i++) W.edges[r.first_edge + i].prior = (float)s.root_prior[i];
    r.kind = NK_DECISION;
    r.visits = 1;
    r.w0 = v0;
  }
  if (cfg.gumbel) {
    for (int i = 0; i < s.nroot; i++) s.gnoise[i] = cfg.gumbel_scale * sample_gumbel(s.rng);
    halving_schedule(std::min(cfg.gumbel_m, s.nroot), cfg.sims, s.gseq, s.gwait);
  } else if (cfg.dirichlet_alpha > 0 && cfg.dirichlet_frac > 0) {
    double eta[NUM_ACTIONS], tot = 0;
    for (int i = 0; i < s.nroot; i++) tot += eta[i] = sample_gamma(s.rng, cfg.dirichlet_alpha);
    for (int i = 0; i < s.nroot; i++)
      s.root_puct[i] = (1 - cfg.dirichlet_frac) * s.root_prior[i] +
                       cfg.dirichlet_frac * (tot > 0 ? eta[i] / tot : 1.0 / s.nroot);
  }
}

void search_gather(Search& s, const SearchCfg& cfg) {
  s.leaves.clear();
  if (!s.active || s.done) return;
  if (!s.root_ready) {
    if (s.inflight == 0) {
      s.leaves.push_back({-1, 0, -1});
      s.inflight = 1;
    }
    return;
  }
  for (int k = 0; k < cfg.pending && s.issued < cfg.sims; k++) {
    const int i = cfg.gumbel ? gumbel_select(s, cfg) : puct_root_select(s, cfg);
    if (i < 0) break;
    const int d = pick_world(s, i);
    World& W = s.worlds[d];
    const Descent r = descend(s, W, i, cfg);
    if (r.stop == D_COLLISION) {
      s.collisions++;
      break;
    }
    const int sim = s.issued++;
    s.depth_sum += r.depth;
    s.max_depth = std::max(s.max_depth, r.depth);
    if (s.trace) {
      s.tr_world.push_back(d);
      s.tr_edge.push_back(i);
      s.tr_node.push_back(r.node);
      s.tr_nodes.push_back((int32_t)W.nodes.size());
      s.tr_value.push_back(NAN);
    }
    if (r.stop == D_TERMINAL) {
      const double tv = W.nodes[r.node].tv;
      backup(W, r.node, tv, false);
      if (s.trace) s.tr_value[sim] = (float)(s.root_player == 0 ? tv : -tv);
      s.completed++;
      continue;
    }
    W.nodes[r.node].pending = 1;
    add_vloss(W, r.node, 1);
    s.inflight++;
    s.leaves.push_back({d, r.node, sim});
  }
  maybe_finish(s, cfg);
}

void search_write_rows(const Search& s, int idx, int obs_version, float* obs, uint8_t* mask,
                       int32_t* row_search) {
  const size_t dim = obs_version == 1 ? OBS_DIM_V1 : OBS_DIM;
  for (size_t j = 0; j < s.leaves.size(); j++) {
    const SLeaf& L = s.leaves[j];
    const size_t row = (size_t)s.row0 + j;
    const World& W = s.worlds[L.world < 0 ? 0 : L.world];
    const SNode& n = W.nodes[L.node];
    const Game& g = W.games[n.game];
    if (obs) write_obs_version(g, L.world < 0 ? s.root_player : n.player, obs_version, obs + row * dim);
    if (mask) {
      uint8_t* m = mask + row * NUM_ACTIONS;
      std::memset(m, 0, NUM_ACTIONS);
      for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) m[W.edges[e].action] = 1;
    }
    if (row_search) row_search[row] = idx;
  }
}

void search_absorb(Search& s, const SearchCfg& cfg, const float* logits, const float* values) {
  double prior[NUM_ACTIONS];
  int16_t acts[NUM_ACTIONS];
  for (size_t j = 0; j < s.leaves.size(); j++) {
    const SLeaf& L = s.leaves[j];
    const size_t row = (size_t)s.row0 + j;
    const float* lg = logits + row * NUM_ACTIONS;
    double v = values[row];
    v = std::isfinite(v) ? std::max(-1.0, std::min(1.0, v)) : 0.0;
    if (L.world < 0) {
      init_root(s, cfg, lg, v);
      continue;
    }
    World& W = s.worlds[L.world];
    SNode& n = W.nodes[L.node];
    for (int k = 0; k < n.num_edges; k++) acts[k] = W.edges[n.first_edge + k].action;
    softmax_priors(lg, acts, n.num_edges, prior);
    for (int k = 0; k < n.num_edges; k++) W.edges[n.first_edge + k].prior = (float)prior[k];
    n.kind = NK_DECISION;
    n.pending = 0;
    const double v0 = n.player == 0 ? v : -v;
    backup(W, L.node, v0, true);
    if (s.trace && L.sim >= 0) s.tr_value[L.sim] = (float)(s.root_player == 0 ? v0 : -v0);
    s.inflight--;
    s.completed++;
    s.evals++;
  }
  s.leaves.clear();
  maybe_finish(s, cfg);
}

int opp_hidden_cards(const Game& g, int observer) {
  const Player& O = g.pl[1 - observer];
  int n = 0;
  for (int i = 0; i < ND; i++) n += O.dev[i] + O.dev_new[i];
  return n;
}

int set_root(SearchPool& P, int i, const Game& real, int observer) {
  Search& s = P.s[i];
  const SearchCfg& cfg = P.cfg;
  s.active = true;
  s.done = false;
  s.root_ready = false;
  s.issued = s.completed = s.inflight = 0;
  s.chosen = -1;
  s.leaves.clear();
  s.evals = s.collisions = s.waits = s.depth_sum = 0;
  s.max_depth = 0;
  s.gseq.clear();
  s.gwait.clear();
  s.tr_world.clear();
  s.tr_edge.clear();
  s.tr_node.clear();
  s.tr_nodes.clear();
  s.tr_value.clear();
  s.rng = cfg.seed * 0x9E3779B97F4A7C15ULL + (uint64_t)i * 0xD1B54A32D192ED03ULL +
          s.roots_set++ * 0x94D049BB133111EBULL + 1;
  next_u64(s.rng);
  s.observer = observer;
  s.root_player = real.decision;
  s.nroot = 0;
  s.nworlds = 0;
  if (real.phase == P_OVER) {
    s.done = true;
    return 0;
  }
  uint8_t m[NUM_ACTIONS];
  legal_mask(real, m);
  for (int a = 0; a < NUM_ACTIONS; a++)
    if (m[a]) s.root_action[s.nroot++] = (int16_t)a;
  if (s.nroot <= 1) {
    s.done = true;
    s.chosen = s.nroot ? s.root_action[0] : -1;
    return s.nroot;
  }
  s.nworlds = cfg.dets == 0 || opp_hidden_cards(real, observer) == 0 ? 1 : cfg.dets;
  if ((int)s.worlds.size() < s.nworlds) s.worlds.resize(s.nworlds);
  for (int d = 0; d < s.nworlds; d++) {
    World& W = s.worlds[d];
    W.clear();
    Game g = real;
    for (int attempt = 0; attempt < 16; attempt++) {
      g = real;
      g.rng = next_u64(s.rng);
      if (cfg.dets == 0) break;
      if (s.nvp > 0)
        determinize_vp(g, observer, s.rng, s.vp_prob, s.nvp);
      else
        determinize(g, observer, s.rng);
      uint8_t wm[NUM_ACTIONS];
      legal_mask(g, wm);
      if (std::memcmp(wm, m, NUM_ACTIONS) == 0) break;
      if (attempt == 15) {
        g = real;
        g.rng = next_u64(s.rng);
      }
    }
    W.games.push_back(g);
    W.nodes.emplace_back();
    SNode& r = W.nodes.back();
    r.kind = NK_LEAF;
    r.player = (int8_t)s.root_player;
    r.game = 0;
    r.first_edge = 0;
    r.num_edges = (int16_t)s.nroot;
    for (int k = 0; k < s.nroot; k++) W.edges.push_back({-1, 0.f, s.root_action[k]});
  }
  return s.nroot;
}

}

API int game_chance_outcomes(void* p, int a, int32_t* codes, double* probs) {
  int8_t c[MAX_OUTCOMES];
  double pr[MAX_OUTCOMES];
  const int n = chance_outcomes(*(Game*)p, a, c, pr);
  for (int k = 0; k < n; k++) {
    codes[k] = c[k];
    probs[k] = pr[k];
  }
  return n;
}

API int game_apply_outcome(void* p, int a, int outcome) {
  Game& g = *(Game*)p;
  if (chance_kind(g, a) != 0 && !outcome_possible(g, a, outcome)) return -1;
  apply_action_outcome(g, a, outcome);
  return 0;
}

API const char* search_cfg_layout() { return SEARCH_CFG_LAYOUT; }
API int search_cfg_dim() { return SEARCH_CFG_DIM; }
API void search_cfg_defaults(double* out) { cfg_to_array(SearchCfg(), out); }

API void* search_create(int n, const double* cfg) {
  build_topo();
  SearchPool* P = new SearchPool();
  P->cfg = cfg_from_array(cfg);
  P->s.resize(n);
  if (P->cfg.threads > 1 && n > 1) P->pool = new ThreadPool(P->cfg.threads);
  return P;
}
API void search_free(void* p) { delete (SearchPool*)p; }
API int search_size(void* p) { return (int)((SearchPool*)p)->s.size(); }
API int search_max_rows(void* p) {
  SearchPool* P = (SearchPool*)p;
  return (int)P->s.size() * P->cfg.pending;
}
API void search_configure(void* p, const double* cfg) {
  SearchPool* P = (SearchPool*)p;
  const int threads = P->cfg.threads;
  P->cfg = cfg_from_array(cfg);
  P->cfg.threads = threads;
}

API int search_set_root(void* p, int i, void* game, int observer) {
  return set_root(*(SearchPool*)p, i, *(Game*)game, observer);
}
API void search_set_roots_venv(void* p, void* venv, const int32_t* env_idx, int n) {
  SearchPool* P = (SearchPool*)p;
  VecEnv* v = (VecEnv*)venv;
  for (int j = 0; j < (int)P->s.size(); j++) {
    if (j < n) {
      const Game& g = v->games[env_idx[j]];
      set_root(*P, j, g, g.decision);
    } else {
      P->s[j].active = false;
      P->s[j].done = true;
    }
  }
}
API void search_set_vp_belief(void* p, int i, const double* prob, int n) {
  Search& s = ((SearchPool*)p)->s[i];
  s.nvp = std::max(0, std::min(n, 26));
  for (int x = 0; x < s.nvp; x++) s.vp_prob[x] = prob[x];
}
API void search_set_opp_puct(void* p, int i, double scale) {
  ((SearchPool*)p)->s[i].opp_puct = scale > 0 ? scale : 1.0;
}
API void search_deactivate(void* p, int i) {
  Search& s = ((SearchPool*)p)->s[i];
  s.active = false;
  s.done = true;
  s.leaves.clear();
}

API int search_collect(void* p, float* obs, uint8_t* mask, int32_t* row_search) {
  SearchPool* P = (SearchPool*)p;
  const SearchCfg& cfg = P->cfg;
  int rows = 0;
  for (;;) {
    P->each([&](int i) { search_gather(P->s[i], cfg); });
    rows = 0;
    bool running = false;
    for (Search& s : P->s) {
      s.row0 = rows;
      rows += (int)s.leaves.size();
      running |= s.active && !s.done;
    }
    if (rows || !running) break;
  }
  if (rows) P->each([&](int i) { search_write_rows(P->s[i], i, P->cfg.obs_version, obs, mask, row_search); });
  return rows;
}

API void search_apply(void* p, const float* logits, const float* values) {
  SearchPool* P = (SearchPool*)p;
  const SearchCfg& cfg = P->cfg;
  P->each([&](int i) { search_absorb(P->s[i], cfg, logits, values); });
}

API int search_done(void* p, int i) { return ((SearchPool*)p)->s[i].done; }
API int search_num_running(void* p) {
  int n = 0;
  for (const Search& s : ((SearchPool*)p)->s) n += s.active && !s.done;
  return n;
}

API int search_result(void* p, int i, int32_t* visits, float* q, float* policy) {
  SearchPool* P = (SearchPool*)p;
  const Search& s = P->s[i];
  if (visits) std::memset(visits, 0, NUM_ACTIONS * sizeof(int32_t));
  if (q)
    for (int a = 0; a < NUM_ACTIONS; a++) q[a] = NAN;
  if (policy) std::memset(policy, 0, NUM_ACTIONS * sizeof(float));
  if (!s.root_ready || s.nroot == 0) {
    if (policy && s.chosen >= 0) policy[s.chosen] = 1;
    return s.chosen;
  }
  int n[NUM_ACTIONS], vl[NUM_ACTIONS];
  double qq[NUM_ACTIONS], sigma[NUM_ACTIONS];
  root_stats(s, n, vl, qq);
  int tot = 0;
  for (int k = 0; k < s.nroot; k++) {
    const int a = s.root_action[k];
    tot += n[k];
    if (visits) visits[a] = n[k];
    if (q && n[k] > 0) q[a] = (float)qq[k];
  }
  if (policy) {
    if (P->cfg.gumbel) {
      gumbel_sigma(s, P->cfg, n, qq, sigma);
      double mx = -1e300, z = 0;
      for (int k = 0; k < s.nroot; k++) mx = std::max(mx, s.root_logp[k] + sigma[k]);
      for (int k = 0; k < s.nroot; k++) z += std::exp(s.root_logp[k] + sigma[k] - mx);
      for (int k = 0; k < s.nroot; k++)
        policy[s.root_action[k]] = (float)(std::exp(s.root_logp[k] + sigma[k] - mx) / z);
    } else {
      for (int k = 0; k < s.nroot; k++)
        policy[s.root_action[k]] = (float)(tot > 0 ? (double)n[k] / tot : s.root_prior[k]);
    }
  }
  return s.chosen;
}

API void search_stats(void* p, int i, double* out) {
  const Search& s = ((SearchPool*)p)->s[i];
  int64_t nodes = 0, chance = 0, bytes = 0;
  double w = 0, v = 0;
  for (int d = 0; d < s.nworlds; d++) {
    const World& W = s.worlds[d];
    nodes += (int64_t)W.nodes.size();
    for (const SNode& n : W.nodes) chance += n.kind == NK_CHANCE;
    bytes += (int64_t)(W.nodes.capacity() * sizeof(SNode) + W.edges.capacity() * sizeof(SEdge) +
                       W.games.capacity() * sizeof(Game));
    if (!W.nodes.empty()) {
      w += W.nodes[0].visits;
      v += W.nodes[0].w0;
    }
  }
  const double sg = s.root_player == 0 ? 1.0 : -1.0;
  const double o[12] = {(double)s.completed,
                        (double)s.evals,
                        (double)nodes,
                        (double)chance,
                        (double)s.nworlds,
                        (double)s.max_depth,
                        s.issued ? (double)s.depth_sum / s.issued : 0.0,
                        (double)s.collisions,
                        (double)s.waits,
                        s.root_value,
                        w > 0 ? sg * v / w : 0.0,
                        (double)bytes};
  std::memcpy(out, o, sizeof(o));
}

API int search_check(void* p, int i) {
  const Search& s = ((SearchPool*)p)->s[i];
  if (s.inflight != 0) return 1;
  int64_t root_visits = 0;
  for (int d = 0; d < s.nworlds; d++) {
    const World& W = s.worlds[d];
    for (int k = 0; k < (int)W.nodes.size(); k++) {
      const SNode& n = W.nodes[k];
      if (n.vloss != 0) return 2;
      if (n.pending) return 3;
      if (std::fabs(n.w0) > n.visits + 1e-6) return 7;
      if (n.kind == NK_TERMINAL) continue;
      if (n.kind == NK_LEAF) {
        if (s.root_ready || k != 0) return 5;
        continue;
      }
      int64_t sum = 0;
      for (int e = n.first_edge; e < n.first_edge + n.num_edges; e++) {
        const int c = W.edges[e].child;
        if (c < 0) continue;
        if (W.nodes[c].parent != k) return 4;
        sum += W.nodes[c].visits;
      }
      const int own = n.kind == NK_DECISION && !n.forced ? 1 : 0;
      if (n.visits != own + sum) return 6;
      if (k == 0) root_visits += sum;
    }
  }
  if (s.root_ready && root_visits != s.completed) return 8;
  return 0;
}

API int search_world_state(void* p, int i, int world, int32_t* out) {
  Search& s = ((SearchPool*)p)->s[i];
  if (world < 0 || world >= s.nworlds || s.worlds[world].games.empty()) return -1;
  int32_t* o = out;
  visit_state(s.worlds[world].games[0], [&](auto* a, int k) { put(o, a, k); });
  return 0;
}

API void search_trace_enable(void* p, int i, int on) { ((SearchPool*)p)->s[i].trace = on != 0; }

API int search_trace(void* p, int i, int32_t* world, int32_t* edge, int32_t* node, int32_t* nodes, float* value) {
  const Search& s = ((SearchPool*)p)->s[i];
  const int n = (int)s.tr_world.size();
  for (int k = 0; k < n; k++) {
    if (world) world[k] = s.tr_world[k];
    if (edge) edge[k] = s.tr_edge[k];
    if (node) node[k] = s.tr_node[k];
    if (nodes) nodes[k] = s.tr_nodes[k];
    if (value) value[k] = s.tr_value[k];
  }
  return n;
}

API int search_root(void* p, int i, int32_t* action, double* prior, double* gumbel, double* info) {
  const Search& s = ((SearchPool*)p)->s[i];
  const bool g = ((SearchPool*)p)->cfg.gumbel;
  for (int k = 0; k < s.nroot; k++) {
    if (action) action[k] = s.root_action[k];
    if (prior) prior[k] = s.root_ready ? s.root_prior[k] : NAN;
    if (gumbel) gumbel[k] = !s.root_ready ? NAN : g ? s.gnoise[k] : 0.0;
  }
  if (info) {
    info[0] = s.root_player;
    info[1] = s.root_ready ? s.root_value : NAN;
  }
  return s.nroot;
}

API int search_tree(void* p, int i, int world, int32_t* parent, int32_t* action, int8_t* kind, int8_t* player,
                    int32_t* visits, float* w0) {
  const Search& s = ((SearchPool*)p)->s[i];
  if (world < 0 || world >= s.nworlds) return -1;
  const World& W = s.worlds[world];
  const int n = (int)W.nodes.size();
  if (action) {
    for (int k = 0; k < n; k++) action[k] = -1;
    for (const SNode& nd : W.nodes)
      for (int e = nd.first_edge; e < nd.first_edge + nd.num_edges; e++)
        if (nd.kind != NK_TERMINAL && W.edges[e].child >= 0) action[W.edges[e].child] = W.edges[e].action;
  }
  for (int k = 0; k < n; k++) {
    const SNode& nd = W.nodes[k];
    if (parent) parent[k] = nd.parent;
    if (kind) kind[k] = nd.kind;
    if (player) player[k] = nd.player;
    if (visits) visits[k] = nd.visits;
    if (w0) w0[k] = (float)nd.w0;
  }
  return n;
}
