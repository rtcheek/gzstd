#pragma once
// gzdeep: the parse of --max.  Given every match worth having at every position (the cards'
// candidate lists), it finds the cheapest way to write a tile, at the prices the tile's own
// blocks turn out to have.  See "HOW IT PARSES" below.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace gzdeep {
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int32_t i32;

struct Cand { u32 off, len; };
// ll literals, then ml bytes from `off` back.  ml 0: literals only, and the next one's follow
// them, in this block or the next.
struct Seq { u32 ll, ml, off; };
struct Lists { const u32 * at; const Cand * c; };   // position i's candidates: c[at[i]..at[i+1]), by length
// How many states a position keeps, pass by pass, after the starts' own at one, which settle
// the prices; each wider one finds offsets worth repeating that the last let go.
constexpr int PLAN[] = { 8, 8, 16, 32 };
struct Params {
  const int * plan = PLAN;
  int passes = (int)(sizeof PLAN / sizeof *PLAN);
  int more = 12;                                 // of the widest, as long as each
  double enough = 0.995;                         // makes the tile that much smaller (0.998: 0.04% on system files, for 28% more time)
  int starts = 4;                                // passes from each start
  double blend = 0.1;                            // of the tile's average block, in each block's prices
  int slack = 28;                                // bits past the best state's that another may cost
  u32 nice = 256;                                // past this length a match is taken whole
  // Where a block may end: every so many bytes of the tile, inside a run of literals or else
  // with the next sequence; after the last pass, half that, and four times it in the starts,
  // which want prices alone.  MEASURED on five 8 MiB samples, against 4096 with a blend of 0.25:
  // 0.03 to 0.2%.  (v0.19.19; until then so many bytes from the last one's end, which drifts:
  // where a counter's next byte turns over, the block began a row late, and its literals, all
  // one byte but the first, took a bit each: 82,280 bytes for 8 MiB of a 32-bit counter, now 9,464.)
  u32 atom = 1024;
  u32 maxBlock = 128u << 10;
};
constexpr int BIT = 256;                         // prices are 1/256 bit
constexpr u32 CAPPED = 1024;                     // a candidate's length at most; the parse goes on from there
constexpr u32 LONGEST = 60000;                   // no match longer, and no run of literals past LITRUN
constexpr u32 RING = 65536;                      // positions the walk holds at once: more than LONGEST
constexpr u32 LITRUN = 32768;                    // in one Seq: with Params::atom they fit a block

constexpr u8 LLbits[36] = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,6,7,8,9,10,11,12,13,14,15,16 };
constexpr u8 MLbits[53] = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,4,5,7,8,9,10,11,12,13,14,15,16 };
constexpr u8 LLtab[64] = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,16,17,17,18,18,19,19,20,20,20,20,21,21,21,21,
  22,22,22,22,22,22,22,22,23,23,23,23,23,23,23,23,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24 };
inline u32 hb(u32 v) { return 31 - (u32)__builtin_clz(v); }
inline u32 ll_code(u32 l) { return l > 63 ? std::min(hb(l) + 19, 35u) : LLtab[l]; }
inline u32 ml_code(u32 m)                        // of ml - 3
{
  if (m < 32) return m;
  if (m < 40) return 32 + ((m - 32) >> 1);
  if (m < 48) return 36 + ((m - 40) >> 2);
  if (m < 64) return 38 + ((m - 48) >> 3);
  if (m < 96) return 40 + ((m - 64) >> 4);
  if (m < 128) return 42;
  return hb(m) + 36;
}
struct Stats {
  double lit[256], ll[36], ml[53], of[32];
  static constexpr int N = 256 + 36 + 53 + 32;
  void zero() { std::memset(this, 0, sizeof *this); }
  void add(const Stats & o, double w = 1) { double * a = lit; const double * b = o.lit; for (int i = 0; i < N; ++i) a[i] += b[i] * w; }
};
struct Prices {
  i32 lit[256], ll[36], ml[53], of[32];
  i32 soon[36];                                  // what may still come off: ll less the least of it and those after
};

struct State { i32 cost, rank; u32 rep[3]; u32 ll, ml, off; u32 from; };   // from: the state it came from, at p-1 or p-ml

// log2 and pow of a double have a new version in glibc 2.29, and the release has to start on
// 2.28 (RHEL 8): scripts/build-portable.sh refused v0.19.16 for these two.  The float ones'
// newest is 2.27's, and 24 bits are plenty for a price in 256ths of a bit.  Not the long double
// ones, whose version is older still: the block splitter calls log2 all the time, and log2l
// takes eight times as long (27 ns, 3.5).
inline double log2_of(double x) { return log2f((float)x); }
inline double pow_of(double x, double y) { return powf((float)x, (float)y); }

// The entropy of n counts, in bits, and each symbol's price.  One the counts lack costs as
// half an occurrence would; and with fewer than 32, or none, the prices are those of 32, or
// what a pass did not use would come out free.
inline double entropy(const double * c, int n, i32 * out, double extraCap = 1e9)
{
  double s = 0, b = 0;
  for (int i = 0; i < n; ++i) s += c[i];
  const double ls = log2_of(s + 1e-9), least = log2_of(std::max(s, 32.0));
  for (int i = 0; i < n; ++i) {
    const double x = log2_of(c[i] > 0 ? c[i] : 0.5);
    if (c[i] > 0) b += c[i] * (ls - x);
    if (out) out[i] = (i32)(std::max(0.02, std::min(least - x, extraCap)) * BIT + 0.5);
  }
  return b;
}
// Ways to one position are compared without what a longer run of literals would take off the price of
// the one they have: a length that never occurs has no price but a guess (gzlv_parse.h, price_growth).
// MEASURED, 11 kinds of data, 2 to 8 MiB each: none larger, records and CSV 0.3 to 0.4% smaller, a
// column of numbers 39%, system files 0.1%.  Of rows some are (parse, below).
inline void price_growth(Prices & r) { i32 low = r.ll[35]; for (int k = 36; k-- > 0; ) { low = std::min(low, r.ll[k]); r.soon[k] = r.ll[k] - low; } }
inline void extra_bits(Prices & r)
{
  for (int k = 0; k < 36; ++k) r.ll[k] += LLbits[k] * BIT;
  for (int k = 0; k < 53; ++k) r.ml[k] += MLbits[k] * BIT;
  for (int k = 0; k < 32; ++k) r.of[k] += k * BIT;
  price_growth(r);
}
// What a block with these counts takes, its header with it: its literals raw, all one or
// Huffman coded, at a bit each or more; each kind of code all one, by a table of its own, or at
// worst by the format's.
// (Called for every run of atoms a block could be: n log n from a table.)
struct NLogN {
  static constexpr int N = 4096;
  double of[N];
  NLogN() { of[0] = 0; for (int i = 1; i < N; ++i) of[i] = i * std::log2f((float)i); }
  double operator()(double n) const { return n < N ? of[(int)n] : n * log2_of(n); }
};
inline double block_bits(const Stats & s, u32 bytes)
{
  static const NLogN nlogn;
  const auto sum = [](const double * c, int n, int & kinds, double & each) {
    double all = 0, e = 0; int k = 0;
    for (int i = 0; i < n; ++i) if (c[i] > 0) { all += c[i]; ++k; e += nlogn(c[i]); }
    kinds = k; each = e;
    return all;
  };
  double each, bits = 64; int used;                // its header, and what its tables come to over the estimate
  const double lits = sum(s.lit, 256, used, each);
  const int head = lits < 32 ? 8 : lits < 4096 ? 16 : 24;
  bits += used < 2 ? head + 8 * used : std::min(lits * 8 + head, std::max((nlogn(lits) - each) * 1.006, lits) + used * 3 + 64);
  const auto codes = [&](const double * c, int n, const u8 * extra) {
    int kinds;
    const double all = sum(c, n, kinds, each);
    if (kinds) bits += kinds == 1 ? 8 : std::min(nlogn(all) - each + kinds * 5 + 12, all * 6);
    for (int i = 0; i < n; ++i) bits += c[i] * (extra ? extra[i] : i);
    return all;
  };
  const double ns = codes(s.ll, 36, LLbits); codes(s.ml, 53, MLbits); codes(s.of, 32, nullptr);
  bits += !ns ? 8 : ns < 128 ? 16 : ns < 0x7f00 ? 24 : 32;
  return std::min(bits, bytes * 8.0 + 24);
}
// zstd's repeat offsets: the code of `off` behind `ll` literals, and rep[] after it.
inline u32 use_offset(u32 rep[3], u32 off, u32 ll)
{
  u32 k;                                         // 0..2 the rep taken, 3: rep[0]-1, 4: none
  if (ll) k = off == rep[0] ? 0 : off == rep[1] ? 1 : off == rep[2] ? 2 : 4;
  else k = off == rep[1] ? 1 : off == rep[2] ? 2 : rep[0] > 1 && off == rep[0] - 1 ? 3 : 4;
  const u32 code = k == 4 ? off + 3 : ll ? k + 1 : k;
  if (k == 1) { rep[1] = rep[0]; rep[0] = off; }
  else if (k >= 2) { rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = off; }
  return code;
}

inline u32 common(const u8 * a, const u8 * b, u32 most)
{
  u32 l = 0;
  for (; l + 8 <= most; l += 8) {
    u64 x, y;
    std::memcpy(&x, a + l, 8); std::memcpy(&y, b + l, 8);
    if (x != y) return l + ((u32)__builtin_ctzll(x ^ y) >> 3);
  }
  while (l < most && a[l] == b[l]) ++l;
  return l;
}

// A stretch of a tile, and the one or two distances its rows are best copied at.
constexpr u32 CELL = 16384;
struct Pick { u32 off[2]; };

struct Baseline {
  std::vector<Seq> seqs;
  std::vector<u32> cuts;
};

struct Work {
  std::vector<State> st; std::vector<u8> cnt;    // the positions from here to a longest match on
  std::vector<u64> trace;                        // the states worth extending, position by position,
  std::vector<u32> tail;                         // as the way back needs them; and where each one's begin
  std::vector<Seq> seqs, best, pieces;
  std::vector<u32> cut, bestCut;                 // the blocks: ends, in bytes; and in sequences
  std::vector<u32> cutSeq, bestCutSeq;
  std::vector<Prices> pr;
  std::vector<Stats> atoms; std::vector<u32> atomEnd, atomSeq;
  Stats all;                                     // the tile's
  std::vector<Pick> pick;                        // how each CELL is best copied by rows (regular)
  bool plain = false;                            // compare ways by cost alone, without price_growth
  Baseline baseline;                            // the best parse before the regular start, if replaced
};

// Sequences as the writer takes them: no run of literals past LITRUN, and no two matches where one does.
static void tidy(std::vector<Seq> & q)
{
  size_t more = 0;
  for (const Seq & e : q) more += (e.ll - (e.ll > 0)) / LITRUN;
  if (more) {                                    // long runs of literals, in pieces: the last not empty
    size_t from = q.size(); q.resize(from + more);
    for (size_t to = q.size(); from--;) {
      Seq e = q[from];
      const u32 cut = (e.ll - (e.ll > 0)) / LITRUN;
      e.ll -= cut * LITRUN;
      q[--to] = e;
      for (u32 k = 0; k < cut; ++k) q[--to] = Seq{ LITRUN, 0, 0 };
    }
  }
  size_t o = 0;                                  // neighbours at one distance are one match
  for (size_t i = 0; i < q.size(); ++i) {
    if (o && q[i].ml && !q[i].ll && q[o - 1].ml && q[o - 1].off == q[i].off && q[o - 1].ml + q[i].ml <= LONGEST) q[o - 1].ml += q[i].ml;
    else q[o++] = q[i];
  }
  q.resize(o);
}

// HOW IT PARSES
// One pass walks the tile once: at each position it holds the cheapest ways to have got there
// (`states`, no two with the same three repeat offsets), and extends each by a literal, by the
// repeat offsets, and by every candidate at every length.  The prices are those of the block
// the position fell in on the pass before.  The pass's sequences are then cut into blocks where
// that makes them smallest, each block's statistics give its new prices, and the next pass
// runs.  Some of the average block's statistics go into each block's prices (`blend`): without
// it the parse settles where a code it does not use looks dear for want of use.
template<int K>
static void pass(const u8 * s, u32 n, size_t hist, u32 window, const Lists & L, const Params & P, const std::vector<Prices> & pr,
                 const std::vector<u32> & cut, Work & w)
{
  constexpr u32 M = RING - 1;
  w.st.resize((size_t)RING * K); w.cnt.assign(RING, 0); w.trace.clear(); w.tail.resize((size_t)n + 1);
  State * const S = w.st.data(); u8 * const C = w.cnt.data(); u32 * const T = w.tail.data();
  // A way back: the match's length (16 bits, 0 a literal), its distance (32), the state before it.
  auto back = [](const State & a) { return (u64)a.off << 32 | (u64)a.from << 16 | a.ml; };
  S[0] = State{ 0, 0, { 0, 0, 0 }, 0, 0, 0, 0 }; C[0] = 1;
  const Prices * R = &pr[0];
  auto put = [&](u32 q, i32 cost, const u32 rep[3], u32 ll, u32 ml, u32 off, u32 from) {
    q &= M;
    State * t = S + (size_t)q * K; u32 c = C[q];
    const i32 rank = cost - R->soon[ll_code(ll)];
    if constexpr (K == 1) {
      if (c && rank >= t[0].rank) return;
      C[q] = 1; t[0] = State{ cost, rank, { rep[0], rep[1], rep[2] }, ll, ml, off, from };
    } else {
      if (c == K && rank >= t[K - 1].rank) return;
      u32 i = 0;
      while (i < c && t[i].rank <= rank) {
        if (t[i].rep[0] == rep[0] && t[i].rep[1] == rep[1] && t[i].rep[2] == rep[2]) return;   // as good already
        ++i;
      }
      u32 e = i;                                 // the first at or past i with these offsets, or the end
      while (e < c && !(t[e].rep[0] == rep[0] && t[e].rep[1] == rep[1] && t[e].rep[2] == rep[2])) ++e;
      if (e == c) { if (c < K) C[q] = (u8)(c + 1); else e = K - 1; }
      for (u32 j = e; j > i; --j) t[j] = t[j - 1];
      t[i] = State{ cost, rank, { rep[0], rep[1], rep[2] }, ll, ml, off, from };
    }
  };
  size_t b = 0;
  for (u32 p = 0; p < n; ++p) {
    while (b + 1 < cut.size() && p >= cut[b]) { ++b; R = &pr[std::min(b, pr.size() - 1)]; }
    if (!(p & 0xffff) && p) {                    // keep the sums small
      const i32 m = S[(size_t)(p & M) * K].cost;
      const u32 e = (u32)std::min<u64>(n, (u64)p + LONGEST);
      for (u32 q = p; q <= e; ++q) for (u32 k = 0; k < C[q & M]; ++k) { State & x = S[(size_t)(q & M) * K + k]; x.cost -= m; x.rank -= m; }
    }
    const State * at = S + (size_t)(p & M) * K;
    // States past what a repeat offset can win back go no further.
    u32 have = C[p & M];
    while (have > 1 && at[have - 1].rank > at[0].rank + P.slack * BIT) --have;
    T[p] = (u32)w.trace.size();
    for (u32 k = 0; k < have; ++k) w.trace.push_back(back(at[k]));
    const u32 room = std::min(n - p, LONGEST);
    u32 off[3 * K], len[3 * K], seen = 0;
    const Cand * cb = L.c + L.at[p], * ce = L.c + L.at[p + 1];
    for (u32 k = 0; k < have; ++k) {
      const State a = at[k];
      put(p + 1, a.cost + R->lit[s[p]] + R->ll[ll_code(a.ll + 1)] - R->ll[ll_code(a.ll)], a.rep, a.ll + 1, 0, 0, k);
      if (room < 4) continue;
      if (a.ml >= CAPPED && !a.ll) {             // the last match goes on: the same one, not another
        const u32 l = common(s + p, s + p - a.off, std::min(room, CAPPED));
        if (l > 2) put(p + l, a.cost, a.rep, 0, l, a.off, k);
      }
      const i32 base = a.cost + R->ll[0];
      u32 longest = 2;
      const u32 rc[3] = { a.ll ? a.rep[0] : a.rep[1], a.ll ? a.rep[1] : a.rep[2], a.ll ? a.rep[2] : a.rep[0] ? a.rep[0] - 1 : 0 };
      for (int r = 0; r < 3; ++r) {
        const u32 o = rc[r];
        if (!o || o > p + hist || o > window) continue;
        u32 l = 0, j = 0;                        // the states share most of their offsets
        while (j < seen && off[j] != o) ++j;
        if (j < seen) l = len[j];
        else { l = common(s + p, s + p - o, std::min(room, CAPPED)); off[seen] = o; len[seen++] = l; }
        if (l < 3) continue;
        u32 rep[3] = { a.rep[0], a.rep[1], a.rep[2] };
        const u32 code = use_offset(rep, o, a.ll);
        const i32 oc = base + R->of[hb(code)];
        for (u32 m = l > P.nice ? l : k > 1 && l > 11 ? l - 8 : 3; m <= l; ++m) put(p + m, oc + R->ml[ml_code(m - 3)], rep, 0, m, o, k);
        longest = std::max(longest, l);
      }
      u32 from = 3;
      for (const Cand * c = cb; c < ce; ++c) {
        const u32 l = std::min(c->len, room);
        if (l < from) continue;
        u32 rep[3] = { a.rep[0], a.rep[1], a.rep[2] };
        const u32 code = use_offset(rep, c->off, a.ll);
        const i32 oc = base + R->of[hb(code)];
        if (k > 1) break;
        for (u32 m = l > P.nice || k ? l : from; m <= l; ++m) put(p + m, oc + R->ml[ml_code(m - 3)], rep, 0, m, c->off, k);
        from = l + 1;
      }
      // The rows' distances (regular), as long as they go: a nearer copy hides them from the lists.
      if (k < 2 && !w.pick.empty()) for (const u32 o : w.pick[p / CELL].off) {
        if (!o) continue;
        const u32 l = common(s + p, s + p - o, std::min(room, CAPPED));
        if (l < 3) continue;
        u32 rep[3] = { a.rep[0], a.rep[1], a.rep[2] };
        const i32 oc = base + R->of[hb(use_offset(rep, o, a.ll))];
        for (u32 m = l > P.nice ? l : 3; m <= l; ++m) put(p + m, oc + R->ml[ml_code(m - 3)], rep, 0, m, o, k);
      }
    }
    C[p & M] = 0;                                // the slot is position p + RING's now
  }
  T[n] = (u32)w.trace.size();
  w.trace.push_back(back(S[(size_t)(n & M) * K]));
  // back from the end: the cheapest
  std::vector<Seq> & q = w.seqs; q.clear();
  u32 p = n, k = 0, lits = 0;                    // state 0 is the cheapest
  while (p) {
    const u64 a = w.trace[T[p] + k];
    const u32 ml = (u32)(a & 0xffff);
    k = (u32)(a >> 16) & 0xffff;
    if (!ml) { ++lits; --p; continue; }
    q.push_back(Seq{ lits, ml, (u32)(a >> 32) });   // the literals after this match, for now
    lits = 0; p -= ml;
  }
  // q holds (literals after, match), last first; turn it round to (literals before, match)
  std::reverse(q.begin(), q.end());
  u32 lead = lits;
  for (Seq & e : q) std::swap(e.ll, lead);
  q.push_back(Seq{ lead, 0, 0 });
  tidy(q);
}

// Cut w.seqs into blocks and price them.  Returns the bits of it all.
static double blocks(const u8 * s, u32 n, const Params & P, double blend, u32 atom, Work & w)
{
  w.atoms.clear(); w.atomEnd.clear(); w.atomSeq.clear();
  Stats z; z.zero();
  u32 rep[3] = { 0, 0, 0 }, p = 0, a = 0, run = 0;
  // An atom may end inside a run of literals: a Seq for those before it.
  std::vector<Seq> & pieces = w.pieces; pieces.clear();
  for (Seq q : w.seqs) {
    for (u32 e = p - p % atom + atom; e < p + q.ll; e += atom) { pieces.push_back(Seq{ e - p, 0, 0 }); q.ll -= e - p; p = e; }
    pieces.push_back(q); p += q.ll + q.ml;
  }
  w.seqs.swap(pieces); p = 0;
  for (size_t i = 0; i < w.seqs.size(); ++i) {
    const Seq & q = w.seqs[i];
    for (u32 k = 0; k < q.ll; ++k) z.lit[s[p + k]]++;
    run += q.ll;
    if (q.ml) { z.of[hb(use_offset(rep, q.off, run))]++; z.ll[ll_code(run)]++; z.ml[ml_code(q.ml - 3)]++; run = 0; }
    p += q.ll + q.ml;
    if (p / atom != a / atom || i + 1 == w.seqs.size()) { w.atoms.push_back(z); w.atomEnd.push_back(p); w.atomSeq.push_back((u32)i + 1); z.zero(); a = p; }
  }
  const size_t A = w.atoms.size();
  std::vector<double> cost(A + 1, 1e300); std::vector<u32> from(A + 1, 0);
  cost[0] = 0;
  for (size_t i = 0; i < A; ++i) {
    const u32 b0 = i ? w.atomEnd[i - 1] : 0;
    z.zero();
    for (size_t j = i; j < A && (w.atomEnd[j] - b0 <= P.maxBlock || j == i); ++j) {
      z.add(w.atoms[j]);
      const double c = cost[i] + block_bits(z, w.atomEnd[j] - b0);
      if (c < cost[j + 1]) { cost[j + 1] = c; from[j + 1] = (u32)i; }
    }
  }
  std::vector<u32> ends;
  for (size_t j = A; j; j = from[j]) ends.push_back((u32)j);
  std::reverse(ends.begin(), ends.end());
  w.cut.clear(); w.cutSeq.clear(); w.pr.clear();
  Stats & all = w.all; all.zero();
  for (const Stats & t : w.atoms) all.add(t);
  size_t i = 0;
  for (u32 e : ends) {
    z.zero();
    for (; i < e; ++i) z.add(w.atoms[i]);
    z.add(all, blend / (double)ends.size());
    Prices r;
    entropy(z.lit, 256, r.lit, 12); entropy(z.ll, 36, r.ll); entropy(z.ml, 53, r.ml); entropy(z.of, 32, r.of);
    extra_bits(r);
    w.pr.push_back(r); w.cut.push_back(w.atomEnd[e - 1]); w.cutSeq.push_back(w.atomSeq[e - 1]);
  }
  (void)n;
  return cost[A];
}

// Common codes made cheaper than they came out, and rare ones dearer: each count to the 1.3.
inline void sharpen(const Stats & from, std::vector<Prices> & pr)
{
  Stats t = from;
  const auto raise = [](double * c, int n) { for (int i = 0; i < n; ++i) if (c[i] > 0) c[i] = pow_of(c[i], 1.3); };
  raise(t.ll, 36); raise(t.ml, 53); raise(t.of, 32);
  Prices & r = pr[0];
  entropy(t.ll, 36, r.ll); entropy(t.ml, 53, r.ml); entropy(t.of, 32, r.of);
  extra_bits(r);
}

// REGULAR DATA (v0.19.18): counters, line numbers, rows with one in them.  At the right distance
// back, every row is the same copy and the same literal: a block of 32768 of them takes some 20
// bytes.  But that distance is far (256 KiB for a 4-byte counter), its copies are no longer than
// a near one's, so the cards' lists lack it, and no price says what a whole block of it saves.
// The cards' own levels have the same search (gzlv_rows.h); this is --max's, and in
// more shapes: rows of any width to ROW, any number of literal columns.  For each CELL:
//   rows       the widths at which half the bytes or more repeat;
//   distances  from a width, a column that changes comes round after k rows: k widths back
//              it is right, and a slower column wrong.  From there again, as far as the window;
//   copies     at one distance, literals where it is wrong; or at two in turn, in pieces of one
//              length as far as they go.
// What costs less than the parse so far replaces it there, and is one more start's.
constexpr u32 ROW = 512;
struct Copy { u32 at, len, off; };
struct Regular {
  const u8 * s; u32 n; size_t hist; u32 window;
  std::vector<Copy> next;                        // a shape's copies, somewhere
  std::vector<i32> cost; std::vector<u32> way, lits;       // turns' own

  bool reaches(u32 a, u32 d) const { return d <= window && d <= hist + a; }
  // The widths of the rows in [a, b), likeliest first.
  u32 widths(u32 a, u32 b, u32 * out) const
  {
    const u32 look = std::min(b - a, 4096u);
    u32 same[ROW + 1] = {}, got = 0;
    for (u32 w = 3; w <= ROW && reaches(a, w); ++w) {
      const u8 * x = s + a, * y = x - w; u32 c = 0;
      for (u32 i = 0; i < look; ++i) c += x[i] == y[i];
      same[w] = c;
    }
    while (got < 4) {
      u32 w = 0;
      for (u32 v = 3; v <= ROW; ++v) {           // a row twice over has to be better for it
        bool twice = false;
        for (u32 i = 0; i < got; ++i) twice |= v % out[i] == 0 && same[v] <= same[out[i]] + look / 32;
        if (!twice && same[v] * 2 >= look && same[v] > (w ? same[w] + look / 32 : 0)) w = v;
      }
      if (!w) break;
      out[got++] = w;
    }
    return got;
  }
  // The distances worth a try for rows of w bytes: w, and where its changing columns come round.
  void distances(u32 a, u32 b, u32 w, std::vector<u32> & d) const
  {
    constexpr u32 ROWS = 24;
    const u32 rows = (b - a) / w;
    d.assign(1, w);
    if (rows < 4) return;
    for (size_t i = 0; i < d.size() && d.size() < 16; ++i)
      for (u32 c = 0; c < w && d.size() < 16; ++c) {
        u32 at[ROWS]; bool moves = false;
        for (u32 r = 0; r < ROWS; ++r) { at[r] = a + (u32)((u64)r * rows / ROWS) * w + c; moves |= s[at[r]] != s[(ptrdiff_t)at[r] - (ptrdiff_t)d[i]]; }
        if (!moves) continue;
        for (u32 k = 2; k <= 256 && (u64)k * d[i] <= window && reaches(a, k * d[i]); ++k) {
          u32 r = 0;
          while (r < ROWS && s[at[r]] == s[(ptrdiff_t)at[r] - (ptrdiff_t)(k * d[i])]) ++r;
          if (r < ROWS) continue;
          if (std::find(d.begin(), d.end(), k * d[i]) == d.end()) d.push_back(k * d[i]);
          break;
        }
      }
  }
  void one(u32 a, u32 b, u32 d)
  {
    next.clear();
    for (u32 p = a; p + 3 <= b;) {
      const u32 l = common(s + p, s + p - d, std::min(b - p, LONGEST));
      if (l >= 3) next.push_back(Copy{ p, l, d });
      p += l + (l < LONGEST);
    }
  }
  // The bytes of [a, b) that a copy from d back has wrong, a bit each.
  void wrong(u32 a, u32 b, u32 d, std::vector<u64> & v) const
  {
    v.assign((b - a + 63) / 64, 0);
    for (u32 i = 0; i < b - a; ++i) v[i / 64] |= (u64)(s[a + i] != s[(ptrdiff_t)(a + i) - (ptrdiff_t)d]) << (i % 64);
  }
  // [a, b) copied from two distances in turn, in pieces of m bytes wherever that can be.  With
  // no literals between them the turns are free (a repeat offset's one code), and so is a
  // length that nearly all have: rows of 16 bytes with two columns that change are 4, 4, 4, 4
  // for some 0.03 bytes each, where 3, 3, 3, 7 take half a byte (v0.19.19; before, a row
  // was two pieces or none).  The cheapest cut, with a piece of another length, a literal and
  // a match behind one at a flat price each; `rare`: few pieces are of another length, and
  // their code is dear.  Into next; returns the price, in bits.
  u32 turns(u32 a, u32 b, u32 d0, u32 d1, u32 m, bool rare, bool list)
  {
    constexpr i32 SAME = 1, AFTER = 12, SWAP = 4, FAR = 1 << 30;   // quarter bits
    const i32 OTHER = rare ? 40 : 24, LIT = rare ? 8 : 24;
    const u32 n = b - a, d[2] = { d0, d1 };
    // c: the cheapest way to have copied up to here, last from d[x]; l: ...and then literals.
    // way: where the copy began, and what was before it: 0 the other distance's copy, 1 or 2
    // literals behind a copy from this one or the other.  run: literals since, for l.
    cost.resize(((size_t)n + 1) * 4); way.resize(((size_t)n + 1) * 2); lits.resize(((size_t)n + 1) * 2);
    i32 * const C = cost.data();
    struct Run { u32 from, at; i32 low; u8 what; } run[2] = { { 0, 0, FAR, 0 }, { 0, 0, FAR, 0 } };
    const auto open = [&](u32 p, u32 x, u8 & what) {       // the price of having a copy from d[x] begin at p
      const i32 * q = C + (size_t)p * 4;
      i32 v = q[1 - x]; what = 0;
      if (q[2 + x] + AFTER < v) { v = q[2 + x] + AFTER; what = 1; }
      if (q[3 - x] + AFTER + SWAP < v) { v = q[3 - x] + AFTER + SWAP; what = 2; }
      return v;
    };
    C[0] = C[1] = 0; C[2] = C[3] = FAR; lits[0] = lits[1] = 0;
    for (u32 p = 1; p <= n; ++p) {
      i32 * q = C + (size_t)p * 4;
      for (u32 x = 0; x < 2; ++x) {
        Run & r = run[x];
        q[x] = FAR;
        if (s[a + p - 1] != s[(ptrdiff_t)(a + p - 1) - (ptrdiff_t)d[x]] || p - r.from > LONGEST) r = Run{ p, 0, FAR, 0 };
        else if (p >= r.from + 3) {
          u8 what; i32 v = open(p - 3, x, what);
          if (v < r.low) { r.low = v; r.at = p - 3; r.what = what; }
          if (r.low < FAR) { q[x] = r.low + OTHER; way[(size_t)p * 2 + x] = r.at << 2 | r.what; }
          if (p >= r.from + m) {
            v = open(p - m, x, what);
            if (v + SAME < q[x]) { q[x] = v + SAME; way[(size_t)p * 2 + x] = (p - m) << 2 | what; }
          }
        }
        const i32 * o = q - 4;
        const bool more = o[2 + x] <= o[x];                // one more literal, or the first
        q[2 + x] = std::min((more ? o[2 + x] : o[x]) + LIT, FAR);
        lits[(size_t)p * 2 + x] = more ? lits[(size_t)(p - 1) * 2 + x] + 1 : 1;
      }
    }
    const i32 * e = C + (size_t)n * 4;
    u32 k = (u32)(std::min_element(e, e + 4) - e), p = n;
    const u32 total = (u32)e[k] / 4;
    if (!list) return total;
    next.clear();
    u32 x = k & 1;
    if (k >= 2) p -= lits[(size_t)p * 2 + x];
    while (p) {
      const u32 v = way[(size_t)p * 2 + x], from = v >> 2;
      next.push_back(Copy{ a + from, p - from, d[x] });
      p = from;
      if ((v & 3) != 1) x = 1 - x;
      if (v & 3) p -= lits[(size_t)p * 2 + x];
    }
    std::reverse(next.begin(), next.end());
    return total;
  }
  // The copies of a shape in [a, b), into next.
  struct Shape {
    u32 width, d0, d1, m; bool rare;
    bool operator==(const Shape & o) const { return width == o.width && d0 == o.d0 && d1 == o.d1 && m == o.m && rare == o.rare; }
  };
  static u32 pair_limit(u32 bytes, u32 width) { return bytes / width / 2; }
  bool copies(const Shape & h, u32 a, u32 b, bool check_pair = false)
  {
    if (!reaches(a, h.d0) || !reaches(a, h.d1)) return false;
    if (h.d1) {
      if (check_pair) {
        // Apply the same coverage limit when trying the shape on another cell.
        const u32 limit = pair_limit(b - a, h.width);
        const u8 * x = s + a, * y = x - h.d0, * z = x - h.d1;
        for (u32 i = 0, both = 0; i < b - a; ++i)
          if (x[i] != y[i] && x[i] != z[i] && ++both > limit) return false;
      }
      turns(a, b, h.d0, h.d1, h.m, h.rare, true);
    } else one(a, b, h.d0);
    return true;
  }
  double bits(u32 a, u32 b, const std::vector<Copy> & c) const
  {
    Stats z; z.zero();
    u32 rep[3] = { 0, 0, 0 }, p = a;
    for (const Copy & x : c) {
      const u32 ll = x.at - p;
      for (; p < x.at; ++p) z.lit[s[p]]++;
      z.ll[ll_code(ll)]++; z.ml[ml_code(x.len - 3)]++; z.of[hb(use_offset(rep, x.off, ll))]++;
      p += x.len;
    }
    for (; p < b; ++p) z.lit[s[p]]++;
    return block_bits(z, b - a);
  }
};

// Where rows cost less than w.best's parse: their copies in its place, in w.seqs, and their
// distances in w.pick.  False: nowhere.
static bool regular(const u8 * s, u32 n, size_t hist, u32 window, Work & w)
{
  Regular r{ s, n, hist, window, {}, {}, {}, {} };
  std::vector<Copy> old, out;
  u32 p = 0;
  for (const Seq & q : w.best) { p += q.ll; if (q.ml) old.push_back(Copy{ p, q.ml, q.off }); p += q.ml; }
  const auto cut = [&](size_t & k, u32 a, u32 b, std::vector<Copy> & to) {   // the parse's copies in [a, b)
    while (k < old.size() && old[k].at + old[k].len <= a) ++k;
    for (size_t j = k; j < old.size() && old[j].at < b; ++j) {
      const u32 x = std::max(old[j].at, a), y = std::min(old[j].at + old[j].len, b);
      if (y >= x + 3) to.push_back(Copy{ x, y - x, old[j].off });
    }
  };
  // Each cell's own best shape, and the ones most cells chose.
  typedef Regular::Shape Shape;
  const size_t cells = ((size_t)n + CELL - 1) / CELL;
  std::vector<double> had(cells);
  std::vector<std::pair<u32, Shape>> shapes;
  std::vector<u32> d; std::vector<Copy> tmp; std::vector<std::vector<u64>> off;
  size_t k = 0;
  for (size_t i = 0; i < cells; ++i) {
    const u32 a = (u32)i * CELL, b = std::min(n, a + CELL);
    tmp.clear(); cut(k, a, b, tmp);
    double low = had[i] = r.bits(a, b, tmp);
    if (low < 260 || b - a < 1024) continue;     // one match all through costs 170
    Shape best{ 0, 0, 0, 0, false };
    const auto take = [&](const Shape & h) {
      if (!r.copies(h, a, b)) return;
      const double c = r.bits(a, b, r.next);
      if (c < low) { low = c; best = h; }
    };
    u32 ws[4]; const u32 nw = r.widths(a, b, ws);
    for (u32 j = 0; j < nw; ++j) {
      const u32 width = ws[j];
      r.distances(a, b, width, d);
      d.erase(std::remove_if(d.begin(), d.end(), [&](u32 x) { return !r.reaches(a, x); }), d.end());
      for (const u32 x : d) take(Shape{ width, x, 0, 0, false });
      if (width < 6 || width > 128) continue;
      // Two in turn: the pairs that have the fewest bytes wrong at both, one of them near.
      if (off.size() < d.size()) off.resize(d.size());
      for (size_t x = 0; x < d.size(); ++x) r.wrong(a, b, d[x], off[x]);
      struct Pair { u32 both; u32 x, y; } top[3]; u32 got = 0;
      for (u32 x = 0; x < d.size(); ++x) for (u32 y = x + 1; y < d.size(); ++y) {
        if (std::min(d[x], d[y]) > 32 * width) continue;
        u32 both = 0;
        for (size_t q = 0; q < off[x].size(); ++q) both += (u32)__builtin_popcountll(off[x][q] & off[y][q]);
        if (both > r.pair_limit(b - a, width)) continue;
        u32 at = got;
        while (at && both < top[at - 1].both) --at;
        if (at == 3) continue;
        got = std::min(got + 1, 3u);
        for (u32 q = got - 1; q > at; --q) top[q] = top[q - 1];
        top[at] = Pair{ both, x, y };
      }
      // Try the rounded piece lengths for even divisions of a row into up to twelve parts.
      const u32 look = a + std::min(b - a, std::max(4096u, 32 * width));
      for (u32 t = 0; t < got; ++t) {
        u32 m = 0, least = ~0u;
        for (u32 parts = 2; parts <= 12 && width / parts + 1 >= 3; parts += 2)
          for (u32 v = width / parts; v <= width / parts + (width % parts != 0); ++v) {
            if (v < 3) continue;
            const u32 c = r.turns(a, look, d[top[t].x], d[top[t].y], v, false, false);
            if (c < least) { least = c; m = v; }
          }
        if (m) for (const bool rare : { false, true }) take(Shape{ width, d[top[t].x], d[top[t].y], m, rare });
      }
    }
    if (!best.width) continue;
    size_t at = 0;
    while (at < shapes.size() && !(shapes[at].second == best)) ++at;
    if (at == shapes.size()) shapes.emplace_back(0u, best);
    ++shapes[at].first;
  }
  if (shapes.empty()) return false;
  std::stable_sort(shapes.begin(), shapes.end(), [](const std::pair<u32, Shape> & x, const std::pair<u32, Shape> & y) { return x.first > y.first; });
  if (shapes.size() > 24) shapes.resize(24);
  // Then the cheapest way through the cells: a change of shape costs what a block does, and what
  // stays in one shape shares its block's codes.  Choice 0 is the parse as it was.
  constexpr double BLOCK = 200;
  const size_t C = shapes.size() + 1;
  std::vector<double> cost(C, 0), to(C);
  std::vector<u8> from(cells * C);
  for (size_t i = 0; i < cells; ++i) {
    const u32 a = (u32)i * CELL, b = std::min(n, a + CELL);
    const size_t low = (size_t)(std::min_element(cost.begin(), cost.end()) - cost.begin());
    for (size_t c = 0; c < C; ++c) {
      const bool stay = cost[c] <= cost[low] + BLOCK;
      from[i * C + c] = (u8)(stay ? c : low);
      const double own = !c ? had[i] : r.copies(shapes[c - 1].second, a, b, true) ? r.bits(a, b, r.next) : 1e15;
      to[c] = (stay ? cost[c] : cost[low] + BLOCK) + (c && own < 1e15 ? std::max(own - BLOCK, 0.0) : own);
    }
    cost.swap(to);
  }
  std::vector<u8> way(cells);
  size_t c = (size_t)(std::min_element(cost.begin(), cost.end()) - cost.begin());
  for (size_t i = cells; i--;) { way[i] = (u8)c; c = from[i * C + c]; }
  std::vector<Pick> pick(cells + 1, Pick{ { 0, 0 } });
  bool any = false;
  k = 0;
  for (size_t i = 0, j; i < cells; i = j) {
    for (j = i; j < cells && way[j] == way[i]; ++j) {}
    const u32 a = (u32)i * CELL, b = (u32)std::min<size_t>(n, j * CELL);
    if (way[i]) {
      const Shape & h = shapes[way[i] - 1u].second;
      if (r.copies(h, a, b)) {
        for (size_t q = i; q < j; ++q) pick[q] = Pick{ { h.d0, h.d1 } };
        out.insert(out.end(), r.next.begin(), r.next.end());
        any = true;
        continue;
      }
    }
    cut(k, a, b, out);
  }
  if (!any) return false;
  w.pick.swap(pick);
  w.seqs.clear(); p = 0;
  for (const Copy & c : out) { w.seqs.push_back(Seq{ c.at - p, c.len, c.off }); p = c.at + c.len; }
  w.seqs.push_back(Seq{ n - p, 0, 0 });
  tidy(w.seqs);
  return true;
}

// What a pass has to go by before anything is known of the matches, in bits: a literal (0: by
// its own frequency), a repeat and a new distance (their codes); and after how many passes the
// common codes are made cheaper than they came out.
struct Start { double lit, rep, dist; int sharp; };
constexpr Start STARTS[] = { { 0, 4.5, 4.5, 0 }, { 8, 4.5, 4.5, 2 }, { 3.5, 1.5, 4.5, 0 }, { 2, 1, 7, 0 } };

template<class Size>
static size_t parse_once(const u8 * s, u32 n, size_t hist, u32 window, const Lists & L, const Params & P, Work & w, Size size, std::vector<size_t> * log, bool & rows)
{
  size_t best = ~(size_t)0;
  bool saveBaseline = false;
  w.pick.clear();
  w.best.clear(); w.bestCut.clear(); w.bestCutSeq.clear();
  w.baseline.seqs.clear(); w.baseline.cuts.clear();
  const auto weigh = [&](u32 atom) {
    const double bits = blocks(s, n, P, P.blend, atom, w);
    const size_t z = size(w.seqs, w.cutSeq);
    if (log) log->push_back(z);
    if (z < best) {
      if (saveBaseline) {
        w.baseline.seqs = std::move(w.best);
        w.baseline.cuts = std::move(w.bestCutSeq);
        saveBaseline = false;
      }
      best = z; w.best = w.seqs; w.bestCut = w.cut; w.bestCutSeq = w.cutSeq;
    }
    return bits;
  };
  const auto run = [&](int states, u32 atom) {
    std::vector<Prices> pr = w.pr; const std::vector<u32> cut = w.cut;
    if (w.plain) for (Prices & x : pr) std::fill(x.soon, x.soon + 36, 0);
    switch (states) {
      case 1:  pass<1>(s, n, hist, window, L, P, pr, cut, w); break;
      case 8:  pass<8>(s, n, hist, window, L, P, pr, cut, w); break;
      case 16: pass<16>(s, n, hist, window, L, P, pr, cut, w); break;
      default: pass<32>(s, n, hist, window, L, P, pr, cut, w); break;
    }
    return weigh(atom);
  };
  // SEVERAL STARTS (STARTS).  The cheapest estimated block cost seeds the wider passes.
  // Prices and parse settle on each other, and from the bytes' own frequencies not always on
  // the best pair.  See k_parse (gzlv.cu), whose sample does the same.  MEASURED, 4 MiB of
  // 32-bit random walks, against zstd --max: 5.9% larger from one start, 1.9% smaller from the better of two.
  Stats f; f.zero();
  for (u32 i = 0; i < n; ++i) f.lit[s[i]] += 1;
  std::vector<Prices> kept; std::vector<u32> keptCut; double low = 1e300;
  for (const Start & from : STARTS) {
    Prices r;
    if (from.lit > 0) std::fill(r.lit, r.lit + 256, (i32)(from.lit * BIT)); else entropy(f.lit, 256, r.lit, 12);
    for (int k = 0; k < 36; ++k) r.ll[k] = (LLbits[k] + (k < 2 ? 3 : 5)) * BIT;
    for (int k = 0; k < 53; ++k) r.ml[k] = (MLbits[k] * 2 + (k < 8 ? 7 : 11)) * BIT / 2;
    for (int k = 0; k < 32; ++k) r.of[k] = (i32)(((k < 2 ? from.rep : from.dist) + k) * BIT);
    price_growth(r);
    w.pr.assign(1, r); w.cut.assign(1, n);
    for (int it = 0; it < P.starts; ++it) {
      const double bits = run(1, P.atom * 4);
      if (bits < low) { low = bits; kept = w.pr; keptCut = w.cut; }
      if (it < from.sharp) { w.pr.resize(1); w.cut.assign(1, n); sharpen(w.all, w.pr); }
    }
  }
  double reached = 1e300;                        // the wide passes' cheapest estimate
  const auto wide = [&] {
    w.pr = kept; w.cut = keptCut;
    for (int it = 0; it < P.passes + P.more; ++it) {
      const size_t before = best;
      reached = std::min(reached, run(P.plan[std::min(it, P.passes - 1)], it + 1 < P.passes ? P.atom : P.atom / 2));
      if (it + 1 >= P.passes && best > before * P.enough) break;
    }
  };
  wide();
  // Another start, for regular data alone, and the wide passes again from there: where the
  // cheaper start leads to the larger end, the other's is kept.  Not where it is less than 0.1%
  // below what the wide passes reached, as a few rows in a program are: MEASURED, 4 MiB of
  // programs, 0.09% for 1.6 times the time.
  rows = regular(s, n, hist, window, w);
  if (rows) {
    saveBaseline = best != ~(size_t)0;
    low = 1e300;
    double bits = weigh(P.atom);
    for (int it = 0;; ++it) {
      if (bits < low) { low = bits; kept = w.pr; keptCut = w.cut; }
      if (it == P.starts) break;
      bits = run(1, P.atom);
    }
    if (low < reached * 0.999) wide();
  }
  return best;
}

// Parse s[0..n), with `hist` bytes readable before it.  size() measures a parse as written.
// REGULAR DATA IS PARSED TWICE (v0.19.27), its ways compared with price_growth and without, each from
// the start, and the smaller kept: few prices settle such data, and either may lead to the better
// ones.  MEASURED, --hybrid --max, 4 MiB each, bytes with it / without / of the two: 20-byte rows
// 138,686 / 132,365 / 132,365, hexadecimal counters 1,764 / 1,589 / 1,551, 32-bit counters 4,683 /
// 8,400 / 4,683.  The second time takes as long as the first.
template<class Size>
static size_t parse(const u8 * s, u32 n, size_t hist, u32 window, const Lists & L, const Params & P, Work & w, Size size, std::vector<size_t> * log = nullptr)
{
  bool rows = false;
  w.plain = false;
  const size_t one = parse_once(s, n, hist, window, L, P, w, size, log, rows);
  if (!rows) return one;
  std::vector<Seq> best = std::move(w.best);
  std::vector<u32> cut = std::move(w.bestCut), cutSeq = std::move(w.bestCutSeq);
  Baseline baseline = std::move(w.baseline);
  w.plain = true;
  const size_t two = parse_once(s, n, hist, window, L, P, w, size, log, rows);
  w.plain = false;
  if (two < one) return two;
  w.best = std::move(best); w.bestCut = std::move(cut); w.bestCutSeq = std::move(cutSeq);
  w.baseline = std::move(baseline);
  return one;
}
}  // namespace gzdeep
