// Browser port (WebAssembly) of the trained agents: AZ net + MCTS, TD-CNN /
// TD-linear + negamax, minimax and the rule-based agent. Mirrors c4/board.py,
// c4/agents/** move for move. All values are from the side to move.
#include <wasm_simd128.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#define EXPORT(n) __attribute__((export_name(n)))
typedef uint64_t u64;
static const int W = 7, H = 6, H1 = 7, CELLS = 42, C = 64;
static const int ORDER[7] = {3, 2, 4, 1, 5, 0, 6};
static const int CENTER[7] = {1, 2, 3, 4, 3, 2, 1};

struct Board {
  u64 pos = 0, mask = 0; int n = 0;
  bool can(int c) const { return !(mask & (1ULL << (c * H1 + H - 1))); }
  u64 bit(int c) const { return (mask + (1ULL << (c * H1))) & (63ULL << (c * H1)); }
  static bool align(u64 p) {
    for (int s : {1, H1, H1 - 1, H1 + 1}) { u64 m = p & (p >> s); if (m & (m >> (2 * s))) return true; }
    return false;
  }
  bool wins(int c) const { return align(pos | bit(c)); }
  bool oppWins(int c) const { return align((mask ^ pos) | bit(c)); }
  Board play(int c) const { Board b; b.pos = pos ^ mask; b.mask = mask | bit(c); b.n = n + 1; return b; }
  int result() const { if (align(mask ^ pos)) return -1; return n == CELLS ? 0 : 2; }  // 2: not over
};

static std::vector<u64> windows;
static void initWindows() {
  if (!windows.empty()) return;
  auto add = [](int c, int r, int dc, int dr) { u64 m = 0; for (int k = 0; k < 4; k++) m |= 1ULL << ((c + k * dc) * H1 + r + k * dr); windows.push_back(m); };
  for (int r = 0; r < H; r++) for (int c = 0; c < 4; c++) add(c, r, 1, 0);
  for (int c = 0; c < W; c++) for (int r = 0; r < 3; r++) add(c, r, 0, 1);
  for (int c = 0; c < 4; c++) for (int r = 0; r < 3; r++) add(c, r, 1, 1);
  for (int c = 0; c < 4; c++) for (int r = 3; r < H; r++) add(c, r, 1, -1);
}

// Weight layout is produced by export_weights.py. Conv kernels are stored
// [k][in][out] so the output-channel loop vectorises; feature maps are HWC.
static float *AZ, *TD, *LIN;
static const int PW = W + 2;
typedef float Map[(H + 2) * PW * C];

static void conv3(const float *in, int ci, const float *&w, float *out) {
  const float *ker = w, *bias = w + 9 * ci * C; w = bias + C;
  for (int r = 1; r <= H; r++) for (int c = 1; c <= W; c++) {
    v128_t acc[C / 4];
    for (int o = 0; o < C / 4; o++) acc[o] = wasm_v128_load(bias + 4 * o);
    const float *k = ker;
    for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) {
      int rr = r + dr, cc = c + dc;
      if (rr < 1 || rr > H || cc < 1 || cc > W) { k += ci * C; continue; }
      const float *x = in + (rr * PW + cc) * ci;
      for (int i = 0; i < ci; i++, k += C) {
        if (x[i] == 0.f) continue;
        v128_t v = wasm_f32x4_splat(x[i]);
        for (int o = 0; o < C / 4; o++) acc[o] = wasm_f32x4_add(acc[o], wasm_f32x4_mul(v, wasm_v128_load(k + 4 * o)));
      }
    }
    float *y = out + (r * PW + c) * C;
    for (int o = 0; o < C / 4; o++) wasm_v128_store(y + 4 * o, acc[o]);
  }
}
static void relu(float *x) {
  v128_t z = wasm_f32x4_splat(0.f);
  for (int i = 0; i < (H + 2) * PW * C; i += 4) wasm_v128_store(x + i, wasm_f32x4_max(z, wasm_v128_load(x + i)));
}
static void planes(const Board &b, float *in) {
  memset(in, 0, sizeof(float) * (H + 2) * PW * 3);
  for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) {
    u64 bit = 1ULL << (c * H1 + r); float *x = in + ((r + 1) * PW + c + 1) * 3;
    if (b.pos & bit) x[0] = 1; else if (b.mask & bit) x[1] = 1;
    x[2] = 1;
  }
}
static float dot(const float *a, const float *b, int n) { float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }

static Map A, B, D; static float IN[(H + 2) * PW * 3];
static float azEval(const Board &b, double *policy) {
  const float *w = AZ;
  planes(b, IN); conv3(IN, 3, w, A); relu(A);
  for (int k = 0; k < 5; k++) {
    conv3(A, C, w, B); relu(B); conv3(B, C, w, D);
    for (int i = 0; i < (H + 2) * PW * C; i++) A[i] += D[i];
    relu(A);
  }
  float p[84], v[42], h[32];
  auto conv1 = [&](int co, float *out) {
    for (int o = 0; o < co; o++) for (int r = 0; r < H; r++) for (int c = 0; c < W; c++) {
      float s = dot(w + o * C, A + ((r + 1) * PW + c + 1) * C, C) + w[co * C + o];
      out[o * CELLS + r * W + c] = s > 0 ? s : 0;
    }
    w += co * C + co;
  };
  conv1(2, p);
  double logit[7], mx = -1e30, sum = 0;
  for (int i = 0; i < 7; i++) { logit[i] = dot(w + i * 84, p, 84) + w[7 * 84 + i]; if (b.can(i) && logit[i] > mx) mx = logit[i]; }
  w += 7 * 84 + 7;
  for (int i = 0; i < 7; i++) sum += policy[i] = b.can(i) ? exp(logit[i] - mx) : 0;
  for (int i = 0; i < 7; i++) policy[i] /= sum;
  conv1(1, v);
  for (int i = 0; i < 32; i++) { float s = dot(w + i * 42, v, 42) + w[32 * 42 + i]; h[i] = s > 0 ? s : 0; }
  w += 32 * 42 + 32;
  return tanhf(dot(w, h, 32) + w[32]);
}

static float tdEval(const Board &b) {
  const float *w = TD;
  planes(b, IN); conv3(IN, 3, w, A); relu(A);
  conv3(A, C, w, B); relu(B); conv3(B, C, w, A); relu(A); conv3(A, C, w, B); relu(B);
  // fc1 is stored for a [row][col][channel] input
  static float flat[CELLS * C]; float h[128];
  for (int r = 0; r < H; r++) memcpy(flat + r * W * C, B + ((r + 1) * PW + 1) * C, sizeof(float) * W * C);
  for (int i = 0; i < 128; i++) {
    const float *k = w + i * CELLS * C; v128_t a = wasm_f32x4_splat(0.f);
    for (int j = 0; j < CELLS * C; j += 4) a = wasm_f32x4_add(a, wasm_f32x4_mul(wasm_v128_load(k + j), wasm_v128_load(flat + j)));
    float t[4]; wasm_v128_store(t, a); float s = t[0] + t[1] + t[2] + t[3] + w[128 * CELLS * C + i];
    h[i] = s > 0 ? s : 0;
  }
  w += 128 * CELLS * C + 128;
  return tanhf(dot(w, h, 128) + w[128]);
}

static void counts(const Board &b, int o[4]) {  // my2 my3 opp2 opp3
  o[0] = o[1] = o[2] = o[3] = 0; u64 opp = b.mask ^ b.pos;
  for (u64 m : windows) {
    int a = __builtin_popcountll(b.pos & m), e = __builtin_popcountll(opp & m);
    if (a && e) continue;
    if (!e) { if (a == 2) o[0]++; else if (a == 3) o[1]++; } else { if (e == 2) o[2]++; else if (e == 3) o[3]++; }
  }
}
static float linEval(const Board &b) {
  int o[4]; counts(b, o); u64 opp = b.mask ^ b.pos; float s = LIN[18];
  for (int i = 0; i < 4; i++) s += LIN[i] * o[i];
  for (int c = 0; c < 7; c++) { u64 m = 63ULL << (c * H1); s += LIN[4 + c] * __builtin_popcountll(b.pos & m) + LIN[11 + c] * __builtin_popcountll(opp & m); }
  return tanhf(s);
}
static double handEval(const Board &b) {
  int o[4]; counts(b, o); u64 opp = b.mask ^ b.pos; int s = 2 * o[0] + 8 * o[1] - 2 * o[2] - 8 * o[3];
  for (int c = 0; c < 7; c++) { u64 m = 63ULL << (c * H1); s += CENTER[c] * (__builtin_popcountll(b.pos & m) - __builtin_popcountll(opp & m)); }
  return s;
}
enum { MINIMAX = 0, TDLIN = 1, TDCNN = 2 };
static double negamax(const Board &b, int d, double al, double be, int kind) {
  int r = b.result();
  if (r != 2) return kind == MINIMAX ? (r ? -(1000000.0 - b.n) : 0) : r;
  if (!d) return kind == MINIMAX ? handEval(b) : kind == TDLIN ? linEval(b) : tdEval(b);
  double best = -INFINITY;
  for (int c : ORDER) if (b.can(c)) {
    double s = -negamax(b.play(c), d - 1, -be, -al, kind);
    if (s > best) best = s;
    if (best > al) al = best;
    if (al >= be) break;
  }
  return best;
}

struct Node { Board b; double P, Wt; int N, parent, child[7], term; bool exp; };
static std::vector<Node> T;
static double expand(int i) {
  double p[7]; double v = azEval(T[i].b, p);
  for (int c = 0; c < 7; c++) if (T[i].b.can(c)) {
    Node n; n.b = T[i].b.play(c); n.P = p[c]; n.Wt = 0; n.N = 0; n.parent = i; n.exp = false; n.term = n.b.result();
    for (int &x : n.child) x = -1;
    T.push_back(n); T[i].child[c] = (int)T.size() - 1;
  }
  T[i].exp = true; return v;
}

static int movesBuf[42]; static double out[24]; static Board cur;
extern "C" {
EXPORT("alloc") void *alloc_(int n) { return malloc(n); }
EXPORT("set_weights") void set_weights(float *a, float *t, float *l) { AZ = a; TD = t; LIN = l; initWindows(); }
EXPORT("moves_ptr") int *moves_ptr() { return movesBuf; }
EXPORT("out_ptr") double *out_ptr() { return out; }
EXPORT("load") void load(int n) { initWindows(); cur = Board(); for (int i = 0; i < n; i++) cur = cur.play(movesBuf[i]); }
// out[0..6] visits, out[7..13] root Q (or raw policy when sims == 0), out[14] raw value
EXPORT("az") void az(int sims) {
  double p[7]; out[14] = azEval(cur, p);
  if (!sims) { for (int c = 0; c < 7; c++) { out[c] = 0; out[7 + c] = p[c]; } return; }
  T.clear(); T.reserve(sims * 7 + 16);
  Node r; r.b = cur; r.P = r.Wt = 0; r.N = 0; r.parent = -1; r.term = 2; r.exp = false; for (int &x : r.child) x = -1;
  T.push_back(r); expand(0);
  for (int s = 0; s < sims; s++) {
    int i = 0;
    while (T[i].exp && T[i].term == 2) {
      double sq = sqrt((double)T[i].N), best = -INFINITY; int bi = -1;
      for (int c = 0; c < 7; c++) if (T[i].child[c] >= 0) {
        const Node &k = T[T[i].child[c]];
        double sc = (k.N ? -(k.Wt / k.N) : 0.0) + 2.0 * k.P * sq / (1 + k.N);
        if (sc > best) { best = sc; bi = T[i].child[c]; }
      }
      i = bi;
    }
    double v = T[i].term != 2 ? T[i].term : expand(i);
    for (int k = i; k >= 0; k = T[k].parent) { T[k].N++; T[k].Wt += v; v = -v; }
  }
  for (int c = 0; c < 7; c++) { int k = T[0].child[c]; out[c] = k < 0 ? 0 : T[k].N; out[7 + c] = k < 0 || !T[k].N ? 0 : -(T[k].Wt / T[k].N); }
}
EXPORT("search") void search(int kind, int depth) {
  for (int c = 0; c < 7; c++) if (cur.can(c)) out[c] = -negamax(cur.play(c), depth - 1, -INFINITY, INFINITY, kind);
}
}
