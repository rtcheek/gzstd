#pragma once
// gzdeep: the parse of --max.  Given every match worth having at every position (the cards'
// candidate lists), it finds the cheapest way to write a tile, at the prices the tile's own
// blocks turn out to have.  See "HOW IT PARSES" below.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
  int starts = 4;                                // passes from each of the two starts
  double blend = 0.1;                            // of the tile's average block, in each block's prices
  int slack = 28;                                // bits past the best state's that another may cost
  u32 nice = 256;                                // past this length a match is taken whole
  // Where a block may end: the first sequence past so many bytes; after the last pass, half
  // that.  MEASURED on five 8 MiB samples, against 4096 with a blend of 0.25: 0.03 to 0.2%.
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
struct Prices { i32 lit[256], ll[36], ml[53], of[32]; };

struct State { i32 cost; u32 rep[3]; u32 ll, ml, off; u32 from; };   // from: the state it came from, at p-1 or p-ml

// log2 and pow of a double have a new version in glibc 2.29, and the release has to start on
// 2.28 (RHEL 8): scripts/build-portable.sh refused v0.19.16 for these two.  The float ones'
// newest is 2.27's, and 24 bits are plenty for a price in 256ths of a bit.  Not the long double
// ones, whose version is older still: the block splitter calls log2 all the time, and log2l
// takes eight times as long (27 ns, 3.5).
inline double log2_of(double x) { return log2f((float)x); }
inline double pow_of(double x, double y) { return powf((float)x, (float)y); }

// The entropy of n counts, in bits, and each symbol's price.  One the counts lack costs as
// half an occurrence would.
inline double entropy(const double * c, int n, i32 * out, double extraCap = 1e9)
{
  double s = 0, b = 0;
  for (int i = 0; i < n; ++i) s += c[i];
  const double ls = log2_of(s + 1e-9);
  for (int i = 0; i < n; ++i) {
    const double p = ls - log2_of(c[i] > 0 ? c[i] : 0.5);
    if (c[i] > 0) b += c[i] * p;
    if (out) out[i] = (i32)(std::max(0.02, std::min(p, extraCap)) * BIT + 0.5);
  }
  return b;
}
inline void extra_bits(Prices & r)
{
  for (int k = 0; k < 36; ++k) r.ll[k] += LLbits[k] * BIT;
  for (int k = 0; k < 53; ++k) r.ml[k] += MLbits[k] * BIT;
  for (int k = 0; k < 32; ++k) r.of[k] += k * BIT;
}
inline double block_bits(const Stats & s, u32 bytes)
{
  double lits = 0, ns = 0, ex = 0; int used = 0, codes = 0;
  for (int i = 0; i < 256; ++i) { lits += s.lit[i]; used += s.lit[i] > 0; }
  for (int i = 0; i < 36; ++i) { ns += s.ll[i]; codes += s.ll[i] > 0; ex += s.ll[i] * LLbits[i]; }
  for (int i = 0; i < 53; ++i) { codes += s.ml[i] > 0; ex += s.ml[i] * MLbits[i]; }
  for (int i = 0; i < 32; ++i) { codes += s.of[i] > 0; ex += s.of[i] * i; }
  // the literals (a Huffman code, 0.6% over their entropy; its table) and the sequences
  const double l = lits ? std::min(lits * 8, entropy(s.lit, 256, nullptr) * 1.006 + used * 3.0 + 80) : 0;
  const double q = ns ? entropy(s.ll, 36, nullptr) + entropy(s.ml, 53, nullptr) + entropy(s.of, 32, nullptr) + ex + codes * 5.0 + 60 : 0;
  return std::min((double)bytes * 8, l + q + 40) + 24;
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

struct Work {
  std::vector<State> st; std::vector<u8> cnt;    // the positions from here to a longest match on
  std::vector<u64> trace;                        // the states worth extending, position by position,
  std::vector<u32> tail;                         // as the way back needs them; and where each one's begin
  std::vector<Seq> seqs, best;
  std::vector<u32> cut, bestCut;                 // the blocks: ends, in bytes; and in sequences
  std::vector<u32> cutSeq, bestCutSeq;
  std::vector<Prices> pr;
  std::vector<Stats> atoms; std::vector<u32> atomEnd, atomSeq;
  Stats all;                                     // the tile's
};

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
  S[0] = State{ 0, { 0, 0, 0 }, 0, 0, 0, 0 }; C[0] = 1;
  auto put = [&](u32 q, i32 cost, const u32 rep[3], u32 ll, u32 ml, u32 off, u32 from) {
    q &= M;
    State * t = S + (size_t)q * K; u32 c = C[q];
    if constexpr (K == 1) {
      if (c && cost >= t[0].cost) return;
      C[q] = 1; t[0] = State{ cost, { rep[0], rep[1], rep[2] }, ll, ml, off, from };
    } else {
      if (c == K && cost >= t[K - 1].cost) return;
      u32 i = 0;
      while (i < c && t[i].cost <= cost) {
        if (t[i].rep[0] == rep[0] && t[i].rep[1] == rep[1] && t[i].rep[2] == rep[2]) return;   // as good already
        ++i;
      }
      u32 e = i;                                 // the first at or past i with these offsets, or the end
      while (e < c && !(t[e].rep[0] == rep[0] && t[e].rep[1] == rep[1] && t[e].rep[2] == rep[2])) ++e;
      if (e == c) { if (c < K) C[q] = (u8)(c + 1); else e = K - 1; }
      for (u32 j = e; j > i; --j) t[j] = t[j - 1];
      t[i] = State{ cost, { rep[0], rep[1], rep[2] }, ll, ml, off, from };
    }
  };
  size_t b = 0;
  const Prices * R = &pr[0];
  for (u32 p = 0; p < n; ++p) {
    while (b + 1 < cut.size() && p >= cut[b]) { ++b; R = &pr[std::min(b, pr.size() - 1)]; }
    if (!(p & 0xffff) && p) {                    // keep the sums small
      const i32 m = S[(size_t)(p & M) * K].cost;
      const u32 e = (u32)std::min<u64>(n, (u64)p + LONGEST);
      for (u32 q = p; q <= e; ++q) for (u32 k = 0; k < C[q & M]; ++k) S[(size_t)(q & M) * K + k].cost -= m;
    }
    const State * at = S + (size_t)(p & M) * K;
    // States past what a repeat offset can win back go no further.
    u32 have = C[p & M];
    while (have > 1 && at[have - 1].cost > at[0].cost + P.slack * BIT) --have;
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

// Cut w.seqs into blocks and price them.  Returns the bits of it all.
static double blocks(const u8 * s, u32 n, const Params & P, double blend, u32 atom, Work & w)
{
  w.atoms.clear(); w.atomEnd.clear(); w.atomSeq.clear();
  Stats z; z.zero();
  u32 rep[3] = { 0, 0, 0 }, p = 0, a = 0, run = 0;
  for (size_t i = 0; i < w.seqs.size(); ++i) {
    const Seq & q = w.seqs[i];
    for (u32 k = 0; k < q.ll; ++k) z.lit[s[p + k]]++;
    run += q.ll;
    if (q.ml) { z.of[hb(use_offset(rep, q.off, run))]++; z.ll[ll_code(run)]++; z.ml[ml_code(q.ml - 3)]++; run = 0; }
    p += q.ll + q.ml;
    if (p - a >= atom || i + 1 == w.seqs.size()) { w.atoms.push_back(z); w.atomEnd.push_back(p); w.atomSeq.push_back((u32)i + 1); z.zero(); a = p; }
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

// Parse s[0..n), with `hist` bytes readable before it.  size() measures a parse as written.
template<class Size>
static size_t parse(const u8 * s, u32 n, size_t hist, u32 window, const Lists & L, const Params & P, Work & w, Size size, std::vector<size_t> * log = nullptr)
{
  size_t best = ~(size_t)0;
  const auto run = [&](int states, u32 atom) {
    const std::vector<Prices> pr = w.pr; const std::vector<u32> cut = w.cut;
    switch (states) {
      case 1:  pass<1>(s, n, hist, window, L, P, pr, cut, w); break;
      case 8:  pass<8>(s, n, hist, window, L, P, pr, cut, w); break;
      case 16: pass<16>(s, n, hist, window, L, P, pr, cut, w); break;
      default: pass<32>(s, n, hist, window, L, P, pr, cut, w); break;
    }
    const double bits = blocks(s, n, P, P.blend, atom, w);
    const size_t z = size(w.seqs, w.cutSeq);
    if (log) log->push_back(z);
    if (z < best) { best = z; w.best = w.seqs; w.bestCut = w.cut; w.bestCutSeq = w.cutSeq; }
    return bits;
  };
  // TWO STARTS (v0.19.16).  The cheapest estimated block cost seeds the wider passes.
  // Prices and parse settle on each other, and from the bytes' own frequencies not always on
  // the best pair.  See k_parse (gzlv.cu), whose sample does the same.  MEASURED, 4 MiB of
  // 32-bit random walks, against zstd --max: 5.9% larger from one start, 1.9% smaller from the better of two.
  Stats f; f.zero();
  for (u32 i = 0; i < n; ++i) f.lit[s[i]] += 1;
  std::vector<Prices> kept; std::vector<u32> keptCut; double low = 1e300;
  for (const bool flat : { false, true }) {
    Prices r;
    if (flat) std::fill(r.lit, r.lit + 256, 8 * BIT); else entropy(f.lit, 256, r.lit, 12);
    for (int k = 0; k < 36; ++k) r.ll[k] = (LLbits[k] + (k < 2 ? 3 : 5)) * BIT;
    for (int k = 0; k < 53; ++k) r.ml[k] = (MLbits[k] * 2 + (k < 8 ? 7 : 11)) * BIT / 2;
    for (int k = 0; k < 32; ++k) r.of[k] = (k * 2 + 9) * BIT / 2;
    w.pr.assign(1, r); w.cut.assign(1, n);
    for (int it = 0; it < P.starts; ++it) {
      const double bits = run(1, P.atom);
      if (bits < low) { low = bits; kept = w.pr; keptCut = w.cut; }
      if (flat && it < 2) { w.pr.resize(1); w.cut.assign(1, n); sharpen(w.all, w.pr); }
    }
  }
  w.pr = kept; w.cut = keptCut;
  for (int it = 0; it < P.passes; ++it) run(P.plan[it], it + 1 < P.passes ? P.atom : P.atom / 2);
  return best;
}
}  // namespace gzdeep
