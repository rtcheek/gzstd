/*
 * gzlv_parse.h: the shortest path of -13 to -22 on a GPU.  Part of gzlv.cu, in its namespace gzo,
 * where the passes, their prices and the starts are told of.
 *
 * SEVERAL POSITIONS A STEP.  No match is shorter than 3, so all that may arrive at p + 1 and p + 2
 * from a match is there before anything is searched from p; and what comes there by a literal is
 * the state before, and that literal's price.  So their states are settled together: three positions at
 * one state (one::k_parse) and at two, two at four, one at eight (multi::k_parse).
 *
 * AN ARRIVAL IS A WORD, or two, that compare as numbers: the cost first, below it what settles
 * a tie, and enough to say where it came from.  The repeat offsets it leads to are not written with
 * it, as most are beaten: they are worked out, from memory, for the one that is taken.
 *
 * MEASURED, one H100, 512 MiB of system files in frames of 16 MiB, ms a GiB for all of a frame's
 * encoding, with this and with the kernel it replaced (a warp a segment, a position a step): -13 962
 * and 1653, -16 1514 and 2409, -19 2438 and 3517, -22 4367 and 5871.  The archives are not the same:
 * -0.09%, -0.10%, -0.06%, -0.05%.
 * What a step costs is instructions, once an SM is full, and the registers decide how full it gets,
 * hence the launch bounds: at several states 94 a thread left room for 20 warps, 62 for 32 (fewer
 * still, and what is spilt costs more than the warps bring).
 *
 * A STATE THAT DOES NOT RANK at its own position still goes on with a literal more, if it ranks at the next:
 * the positions of a step are ranked side by side.  Without that, one after another: 2% slower, and
 * 0.04 to 0.08% larger on system files.  (What it lost on telemetry records, price_growth has won back.)
 *
 * Tried and dropped: a lane a segment (every load a cache line of its own, and all wait for the
 * longest match among 32); eight segments a warp at two states (the same); leaving out matches that
 * an earlier one beats at every length (few are); the ways still open as the states, for what
 * arrives (at two states more than 31 are open at one position in twelve);
 * thinner samples, or fewer starts (0.1% larger for a tenth of the time).
 */
#pragma once

// ---------------------------------------------------------------- what both have in common
// Costs wrap round, so what is compared must be less than half the range apart.  What waits ahead was
// written at most RING positions ago, or left empty then, at NEVER more than the cost there; and
// since then the cost has grown by no more than a literal a position, and the price of their number.
__device__ __forceinline__ bool dearer(u32 a, u32 b) { return (int)(a - b) > 0; }
constexpr u32 GROWS = (u32)(RING * LITERAL_MOST * 256) + 48 * 256;
constexpr u32 RUN_PLACES = 64 + 11;              // literals before a match: so many, or by the highest bit
__device__ __forceinline__ u32 run_place(u32 ll) { return ll < 64 ? ll : 58 + hb32(ll); }
// WHAT MAY STILL COME OFF a run's price: how much dearer it is than the cheapest it can grow to.  Ways to one
// position are compared without that.  Data whose matches all follow four literals has no price for one, two or
// three but a guess: by it a match a byte too early beat the right one two literals on, and was itself the
// dearer two later (floats written eight times each: 1.5% larger).  MEASURED on 512 MiB of system files:
// 0.09% smaller at -13, 0.04% at -16 and 0.01 to 0.03% from -19, in the same time.
__device__ __forceinline__ void price_growth(const u32 * runs, u32 * soon)
{
  u32 low = runs[RUN_PLACES - 1];
  for (u32 i = RUN_PLACES; i-- > 0; ) { low = min(low, runs[i]); soon[i] = runs[i] - low; }
}
// The bytes a and b have in common, `n` of them known to be: up to `lim`, and no further than `most` or just past.
__device__ __forceinline__ u32 same_bytes(const u64 * w, u32 a, u32 b, u32 n, u32 lim, u32 most)
{
  u64 x = 0;
  while (n < lim && n < most && !(x = ld64a(w, a + n) ^ ld64a(w, b + n))) n += 8;
  if (x) n += ((u32)__ffsll((long long)x) - 1) >> 3;
  return n < lim ? n : lim;
}
__device__ __forceinline__ u32 word_at(const u32 * w, u32 p) { return __funnelshift_rc(__ldg(w + p / 4), __ldg(w + p / 4 + 1), 8 * (p & 3)); }

// A segment: its frame, its number there and in the batch; the region of its prices.  A thread
// block has PACK of them, of one frame and one region.
template<u32 PACK> struct Segment {
  u32 f, sg, g, reg, h, n, c0; bool there, live, last;
  u32 stop, s0, E, upto, eager;
  u32 rep[3], before;
  __device__ Segment(const ParseArgs & a, u32 nth, bool first)
  {
    const u32 perFrame = (a.segPerFrame + a.stride - 1) / a.stride, packs = (perFrame + PACK - 1) / PACK;
    const u32 b = a.skip + blockIdx.x, at = a.first / a.stride / PACK + b % a.perSet, pack = at % packs;
    f = at / packs; sg = (pack * PACK + nth) * a.stride; g = f * a.segPerFrame + sg;
    reg = b / a.perSet * a.regPerSet + f * a.regPerFrame + pack * PACK * a.stride / a.segPerRegion;
    h = a.nh[f]; n = a.nf[f]; c0 = h + sg * a.S;
    there = sg < a.upto; live = there && c0 < n; last = a.seqs != nullptr;
    if (there && !live && first) {               // past a shorter frame's end: empty, a plain end where it starts
      if (last) { a.counts[g] = 0; a.start[g] = n; }
      else if (a.end) { a.end[g] = n; a.rep[3 * g] = 1; a.rep[3 * g + 1] = 4; a.rep[3 * g + 2] = 8; a.lits[g] = 0; }
    }
    // Matches start before `stop` and may end up to H past it; the pass before the last runs on to E (k_parse).
    stop = c0 + a.part < n ? c0 + a.part : n;
    s0 = !live ? 0 : last && sg ? a.end[g - 1] : c0;
    E = !live ? 0 : last ? a.end[g] : n - stop < a.H ? n : stop + a.H;
    // Positions before `upto` are searched; one before `eager` is not if a match reaches past it for
    // no more than it costs to be there.
    upto = E < 3 ? 0 : last ? min(E - 2, stop) : E - 2; eager = E < 8 ? 0 : E - 8;
    rep[0] = 1; rep[1] = 4; rep[2] = 8; before = 0;
    if (live && last && sg) { rep[0] = a.rep[3 * (g - 1)]; rep[1] = a.rep[3 * (g - 1) + 1]; rep[2] = a.rep[3 * (g - 1) + 2]; before = a.lits[g - 1]; }
  }
};

// The way back from the end, turned round in place; then forward, the offsets resolved.  A lane's
// work, for its segment.  Way: `start(q)`, whether that is where it began; `turn()`, all of it; and
// `next(kind, len)` of the way forward, until none is left.
template<bool Three, class Seg, class Way>
__device__ __forceinline__ void write_way(const ParseArgs & a, Seg & S, const u8 * src, const uint4 * found, u32 listStart, const Match * h3, Way & way, u32 * tallies)
{
  const auto tally = [&](u32 i, u32 v) { if (a.collect) atomicAdd(&tallies[i], v); };
  u32 ns = 0, pos = S.s0, lits = 0, from = S.s0;           // `lits` literals so far, from `from` on
  u32 * const rep = S.rep;
  if (S.s0 < S.E) {
    pos = way.turn(); lits = pos - S.s0;
    Seq * const out = S.last ? a.seqs + (size_t)S.g * a.maxPer : nullptr;
    u32 off = 0, what, len;
    while ((S.last || pos < S.stop) && way.next(what, len)) {
      if (what == LITERALS) { lits += len; pos += len; continue; }
      u32 nr[3];
      if (what < CAND) take_rep(nr, rep, what - REPEAT);
      else {
        nr[0] = Three && what == THREE ? h3[pos - S.h].off : offset_at(found, pos - listStart)[what - CAND];
        nr[1] = rep[0]; nr[2] = rep[1];
      }
      if (a.collect) {
        for (u32 u = 0; u < lits; ++u) tally(src[from + u], 1);
        tally(256 + LLcode(lits), 1); tally(292 + MLcode(len - 3), 1);
        tally(345 + hb32(what >= CAND ? nr[0] + 3 : what - REPEAT + (lits != 0)), 1);
      }
      if (out) {
        if (ns && !lits && nr[0] == off) out[ns - 1].ml += len;            // one long match, taken in pieces
        else { if (ns < a.maxPer) out[ns] = Seq{ lits, len, nr[0] }; ++ns; }
      }
      off = nr[0]; rep[0] = nr[0]; rep[1] = nr[1]; rep[2] = nr[2];
      lits = 0; pos += len; from = pos;
    }
    if (!S.last && pos > S.stop && lits) { pos = max(from, S.stop); lits = pos - from; }   // literals only to the end
    if (a.collect) for (u32 u = 0; u < lits; ++u) tally(src[from + u], 1);
  }
  tally(STATS - 1, pos - S.s0);
  if (S.last) { a.counts[S.g] = ns; a.start[S.g] = S.s0; }
  else if (a.end) { a.end[S.g] = pos; a.rep[3 * S.g] = rep[0]; a.rep[3 * S.g + 1] = rep[1]; a.rep[3 * S.g + 2] = rep[2]; a.lits[S.g] = lits; }
}

// ---------------------------------------------------------------- one state, four lanes a segment
namespace one {
constexpr u32 LANES = 4, PACK = 16;              // lanes a segment; segments a thread block
constexpr u32 SHIFT = 11, BELOW = (1u << SHIFT) - 1;        // the cost's place in the word: 127 less the length, and the kind, below it
constexpr u32 NEVER = 917504u << SHIFT;          // dearer than all that can come within the ring
static_assert(GROWS < NEVER >> SHIFT && (NEVER >> SHIFT) + 128 * 256 < 1u << (31 - SHIFT));
struct Pack {
  union {
    struct {
      u32 lit[256], runs[RUN_PLACES];                   // one region's prices, in their place in the word
      // A match by its length, with that; four together, by (position + length), for each place a
      // position may have in four.  And by its offset's code, with what it is.
      __align__(16) u32 add[4][132]; uint4 past; u32 far[32];
      int16_t of[32], mlc[53];                   // and as they are
      u32 soon[RUN_PLACES];                      // price_growth
    };
    u32 tally[STATS];                            // then what its segments took
  };
  struct Way {
    uint4 to[RING / 4];                          // arrivals ahead
    __align__(16) u32 sum[4];                    // of the three positions at hand: how many ways on, how long the longest; the first's best word of 3
    __align__(8) uint2 item[3][FMAX + 4];        // each way: the word but for the length's part; the lengths it has, from and to
  } seg[PACK];
};
// The way back: 16 bits a position, the kind and the length, or LONG, and the length in the one before.
constexpr u32 LONG = 4095;
__device__ __host__ __forceinline__ size_t trace_words(u32 most) { return RING * 4 + ((size_t)most + 8) / 8 * 4; }     // and the repeat offsets of a ring
struct Trace {
  uint16_t * t; u32 span, left;                  // positions s0 to E
  __device__ u32 turn()
  {
    u32 at = span, steps = 0;
    while (steps <= span) {
      const u32 v = t[at]; u32 len = v & 0xfff;
      if (v >> 12 == START) break;
      if (len == LONG && at) { len = t[at - 1]; t[span - steps++] = (uint16_t)len; }
      t[span - steps++] = (uint16_t)v;
      if (len > at) break;                       // (never)
      at -= len;
    }
    left = steps;
    return base + at;
  }
  __device__ bool next(u32 & what, u32 & len)
  {
    if (!left) return false;
    const u32 v = t[span - --left];
    what = v >> 12; len = v & 0xfff;
    if (len == LONG && left) len = t[span - --left];
    return true;
  }
  u32 base;
};
// (an index would put v in memory)
__device__ __forceinline__ u32 pick(u32 k, u32 a, u32 b, u32 c) { return k == 0 ? a : k == 1 ? b : c; }

template<bool Three>
__global__ void __launch_bounds__(PACK * LANES, 12) k_parse(ParseArgs a)
{
  constexpr u32 M = RING - 1, NICE = RING - 1;
  __shared__ Pack s;
  const u32 l = threadIdx.x % LANES;
  Segment<PACK> S(a, threadIdx.x / LANES, l == 0);
  auto & W = s.seg[threadIdx.x / LANES];
  const Price & G = a.prices[S.reg];
  const u32 plain = (u32)(int)G.ll[0] << SHIFT;
  for (u32 i = threadIdx.x; i < 256; i += PACK * LANES) {
    s.lit[i] = (u32)(int)G.lit[i] << SHIFT;
    if (i < RUN_PLACES) s.runs[i] = (u32)(int)G.ll[LLcode(i < 64 ? i : 1u << (i - 58))] << SHIFT;
    if (i < 32) { s.of[i] = G.of[i]; s.far[i] = plain + ((u32)(int)G.of[i] << SHIFT); }
    if (i < 53) s.mlc[i] = G.mlc[i];
  }
  for (u32 i = threadIdx.x; i < 528; i += PACK * LANES) {
    const u32 m = i % 132 - i / 132;
    s.add[i / 132][i % 132] = m - 3 < NICE - 2 ? ((u32)(int)G.ml[m] << SHIFT) + (NICE - m << 4) : 0;
  }
  const auto to = [&](u32 q) -> u32 & { return ((u32 *)W.to)[q & M]; };
  const auto clear = [&](u32 v) { for (u32 i = l; i < RING / 4; i += LANES) W.to[i] = make_uint4(v, v, v, v); };
  clear(NEVER);
  const u32 again0 = plain + ((u32)(int)G.of[0] << SHIFT) + REPEAT, again1 = plain + ((u32)(int)G.of[1] << SHIFT) + REPEAT + 1;
  __syncthreads();
  if (threadIdx.x == 0) price_growth(s.runs, s.soon);
  __syncthreads();
  const u64 * const w = a.src + a.at[S.f];
  const u32 * const w32 = (const u32 *)w;
  const u8 * const src = (const u8 *)w;
  const size_t row = a.row ? a.row[S.f] : 0;
  const u32 listStart = S.h + a.listBase;
  const uint4 * const found = a.rows + row * ROW;
  const Match * const h3 = Three ? a.h3 + row : nullptr;
  const u32 E = S.E, s0 = S.s0;
  bool on = s0 < E;
  uint4 * const back = (uint4 *)(a.trace + (blockIdx.x * PACK + threadIdx.x / LANES) * trace_words(a.part + a.H));
  uint16_t * const trace = (uint16_t *)(back + RING);
  const auto offset = [&](u32 q, u32 i) { return __ldg(offset_at(found, q - listStart) + i); };
  u32 p = s0, prev = 0;                          // the position, and the byte before it
  // The state: its step, what and how long; its cost, less that of the literals' number.
  u32 is = START << 16 | S.before, flat = 0u - s.runs[run_place(S.before)];
  if (on && l == 0) back[p & M] = make_uint4(S.rep[0], S.rep[1], S.rep[2], S.rep[0] - 1);
  __syncwarp();
  bool fresh = true;                             // it is p's: at the start, and after a match taken whole
  u32 off0 = 0, off1 = 0, off2 = 0, end0 = 0, end1 = 0, end2 = 0;      // the last repeats this lane followed past 8 bytes, and where each ends
  while (__any_sync(FULL, on)) {
    // THE STATES of three positions, by their costs; each lane keeps the one of its own.
    u32 c = 0, mine = 0, from = 0, kind = 0, here = 0, last3 = 0, third = 0;         // its cost, step, where it comes from and what by; the third's cost
    bool search = false;
    if (on) {
      const u64 eight = __ldg(w32 + p / 4) | (u64)__ldg(w32 + p / 4 + 1) << 32;
      const u32 four = (u32)(eight >> 8 * (p & 3));        // the bytes from p on
      here = (u32)(eight >> 8 * ((p & 3) + l));
      last3 = four >> 16 & 255;
      u32 next[4], f = p - !fresh, by = 0;
#pragma unroll
      for (u32 k = 0; k < 4; ++k) next[k] = to(p + k);
#pragma unroll
      for (u32 k = 0; k < 3; ++k) {              // what arrived there, or the state before it with one literal more
        const u32 x = next[k], what = is >> 16, ll = what == LITERALS || what == START ? is & 0xffff : 0;
        const bool same = k == 0 && fresh;
        const u32 more = flat + s.lit[k == 0 ? prev : four >> 8 * (k - 1) & 255], stay = more + s.runs[run_place(ll + 1)];
        const bool came = !same && !dearer(x - s.soon[0], stay - s.soon[run_place(ll + 1)] | BELOW);
        const u32 len = 127 - (x >> 4 & 127);
        if (!same) { is = came ? (x & 15) << 16 | len : ll ? is + 1 : LITERALS << 16 | 1; flat = came ? (x & ~BELOW) - s.runs[0] : more; }
        if (came) { f = p + k - len; by = x & 15; }
        third = same ? flat + s.runs[run_place(ll)] : came ? x & ~BELOW : stay;
        if (l == k) { c = third; mine = is; from = f; kind = by; }
      }
      search = p + l < S.upto && (l == 2 || p + l >= S.eager || dearer(l ? next[2] : next[1], c | BELOW));
    }
    // Its repeat offsets, from those of where it comes from.
    u32 q0 = 0, q1 = 0, q2 = 0;
    const bool runs = mine >> 16 == LITERALS || mine >> 16 == START;
    const u32 run = runs && (mine & 0xffff);
    if (on && l < 3) {
      const uint4 * const old = back + (from & M);
      const u32 * at = (const u32 *)old + (kind ? (kind - 1) & 3 : 0);     // the offset it repeats (the fourth: the first less 1)
      if (kind >= CAND) at = offset_at(found, from - listStart) + kind - CAND;
      if (Three && kind == THREE) at = &h3[from - S.h].off;
      const uint4 b = *old;
      q0 = *at; q1 = kind <= REPEAT ? b.y : b.x; q2 = kind >= REPEAT + 2 ? b.y : b.z;
    }
    __syncwarp();
    if (on && l < 3 && p + l <= E) {
      const u32 at = p + l, len = mine & 0xffff;
      trace[at - s0] = (uint16_t)(mine >> 16 << 12 | min(len, LONG - runs));       // (a longer run: more than one)
      if (len >= LONG && !runs) trace[at - s0 - 1] = (uint16_t)len;
      back[at & M] = make_uint4(q0, q1, q2, q0 - 1);
    }
    if (on && l < 3) to(p + l) = c + NEVER;
    __syncwarp();
    // Each of three lanes has a position now, and finds the ways on from it.
    const u32 at = p + l, lim = E - at;
    u32 reps[3] = { 0, 0, 0 };
    if (on) {
      u32 n = 0, top = 0, first = c + NEVER;
      if (l < 3 && search) {
        const u32 maxOff = min(at, a.window);
        uint4 cand = make_uint4(0, 0, 0, 0);     // (past `stop` there may be no row: a tile's end)
        if (at < S.stop) cand = __ldg(found + (size_t)(at - listStart) * ROW);
        u32 o[3], v[3];
        o[0] = run ? q0 : q1; o[1] = run ? q1 : q2; o[2] = run ? q2 : q0 - 1;
#pragma unroll
        for (u32 j = 0; j < 3; ++j) {
          if (o[j] - 1 >= maxOff) o[j] = 0;
          v[j] = word_at(w32, at - o[j]);
        }
#pragma unroll
        for (u32 j = 0; j < 3; ++j) if (o[j] && !((v[j] ^ here) & 0xffffff)) {       // it matches 3 bytes: how far
          u32 e = (o[j] == off0 ? end0 : o[j] == off1 ? end1 : o[j] == off2 ? end2 : 0) - at;
          if ((int)e <= 0) {
            e = same_bytes(w, at, at - o[j], 0, lim, 128);
            if (e >= 8 && e < 128) { off2 = off1; end2 = end1; off1 = off0; end1 = end0; off0 = o[j]; end0 = at + e; }
          }
          reps[j] = e = min(e, lim); top = max(top, e);
          const u32 word = c + (j == 0 ? again0 : again1) + (j == 2) + 1 - run;
          W.item[l][n++] = make_uint2(word, 3 | min(e, 255u) << 8);
          if (dearer(first, word)) first = word;
        }
        // every length from the nearest candidate that has it.  Is that a repeat offset?  Only one that
        // costs less needs to be asked: else that way has all its lengths, for less.
        const auto known = [&](u32 off) { return off == q1 || off == q2 || (run && off == q0); };
        u32 lo = 3;
        if (Three && at < S.stop) {              // a match of 3 or so nearer than any of them
          const Match t = h3[at - S.h];
          const u32 hi = min(t.len, lim);
          if (hi >= 3 && t.off <= maxOff && !((cand.x & 0xffff) && offset(at, 0) <= t.off)) {
            const u32 word = c + s.far[hb32(t.off + 3)] + THREE;
            if (!known(t.off)) {
              W.item[l][n++] = make_uint2(word, 3 | min(hi, 255u) << 8);
              if (dearer(first, word)) first = word;
            }
            top = max(top, hi); lo = hi + 1;
          }
        }
#pragma unroll 1
        for (u32 i = 0; i < FMAX; ++i) {
          const u32 hi = min(cand.x & 0xffff, lim);
          if (!hi) break;
          if (hi >= lo) {
            const u32 off = offset(at, i), price = s.far[hb32(off + 3)] + CAND + i;
            if (!known(off)) {
              W.item[l][n++] = make_uint2(c + price, lo | min(hi, 255u) << 8);
              if (lo == 3 && dearer(first, c + price)) first = c + price;
            }
            top = max(top, hi); lo = hi + 1;
          }
          cand.x = cand.x >> 16 | cand.y << 16; cand.y = cand.y >> 16 | cand.z << 16; cand.z = cand.z >> 16 | cand.w << 16; cand.w >>= 16;
        }
      }
      if (l < 3) W.sum[l] = n | top << 8;
      if (l == 0) W.sum[3] = first;
    }
    __syncwarp();
    u32 whole = 3, n0 = 0, n1 = 0, all = 0;      // whole: the first that has a match past the ring
    if (on) {
      const uint4 v = *(const uint4 *)W.sum;
      n0 = v.x & 255; n1 = v.y & 255; u32 n2 = v.z & 255;
      if (p + 2 < S.eager) {                     // is the third passed over?  It depends on the first's matches of 3
        const u32 there = to(p + 3), from = v.w + s.add[0][3];
        if (!dearer(dearer(there, from) ? from : there, third | BELOW)) n2 = 0;
      }
      if (n2 && v.z >> 8 > NICE) { whole = 2; n2 = 0; }
      if (v.y >> 8 > NICE) { whole = 1; n1 = n2 = 0; }
      if (v.x >> 8 > NICE) { whole = 0; n0 = n1 = n2 = 0; }
      all = n0 + n1 + n2;
    }
    __syncwarp();
    {                                            // every length of every way, 16 places at a time
      u32 from = 0, m = 0, hi = 0, base = 0;
      for (u32 i = ~0u; ; ) {
        if (m >= hi) {
          if (++i >= all) break;
          const u32 k = (i >= n0) + (i >= n0 + n1);
          const uint2 v = W.item[k][i - pick(k, 0, n0, n0 + n1)];
          from = p + k; base = v.x; m = v.y & 255; hi = (v.y >> 8) + 1;
        }
        const u32 q = ((from + m) & ~15u) + 4 * l, d = q - from - m, past = hi - m;    // this lane's four from q: lengths m + d and on
        uint4 & four = W.to[(q & M) / 4];
        uint4 v = four; const uint4 t = ((const uint4 *)s.add[from & 3])[min((q - (from & ~3u)) / 4, 32u)];
        const u32 a0 = base + t.x, a1 = base + t.y, a2 = base + t.z, a3 = base + t.w;
        if (d < past && dearer(v.x, a0)) v.x = a0;
        if (d + 1 < past && dearer(v.y, a1)) v.y = a1;
        if (d + 2 < past && dearer(v.z, a2)) v.z = a2;
        if (d + 3 < past && dearer(v.w, a3)) v.w = a3;
        four = v;
        m = ((from + m) | 15) + 1 - from;
      }
    }
    __syncwarp();
    if (__any_sync(FULL, whole < 3)) {           // a match past the ring: taken at once, all of it
      const bool go = whole < 3;
      if (go && l == whole) {
        const u32 maxOff = min(at, a.window), r[3] = { q0, q1, q2 };
        u32 most = 0, from = 0, far = 0, kind = 0, off = 0, nr[3];
        for (u32 j = 0; j < 3; ++j) if (reps[j] > NICE) {
          const u32 v = same_bytes(w, at, at - (j == 0 ? (run ? q0 : q1) : j == 1 ? (run ? q1 : q2) : (run ? q2 : q0 - 1)), 0, lim, ~0u);
          if (v > most) { most = v; from = j; }
        }
        if (at < S.stop) {
          for (u32 j = 0; j < FMAX; ++j) {
            const u32 v = min((u32)__ldg((const uint16_t *)(found + (size_t)(at - listStart) * ROW) + j), lim);
            if (v > far) { far = v; kind = CAND + j; off = offset(at, j); }
          }
          if (Three && !far) { const Match t = h3[at - S.h]; if (t.off <= maxOff) { far = min(t.len, lim); kind = THREE; off = t.off; } }
        }
        if (most >= far) {
          take_rep(nr, r, from + 1 - run);
          kind = REPEAT + from + 1 - run; c += (u32)(int)s.of[from != 0] << SHIFT;
        } else {
          nr[0] = off; nr[1] = q0; nr[2] = q1; most = far;
          c += (u32)(int)s.of[hb32(off + 3)] << SHIFT;
        }
        c += plain + ((u32)(int)s.mlc[MLcode(most - 3)] << SHIFT);
        W.item[0][0] = make_uint2(nr[0], nr[1]); W.item[0][1] = make_uint2(nr[2], most); W.item[0][2] = make_uint2(kind, c);
      }
      __syncwarp();
      if (go) {
        const uint2 u = W.item[0][0], v = W.item[0][1], x = W.item[0][2];
        p += whole + v.y; fresh = true;
        is = x.x << 16 | v.y; flat = x.y - s.runs[0];
        if (l == 0) back[p & M] = make_uint4(u.x, u.y, v.x, u.x - 1);
        clear(x.y + NEVER);
      }
    }
    if (on && whole == 3) { on = p + 2 < E; p += 3; fresh = false; prev = last3; }
    __syncwarp();
  }
  __syncthreads();
  if (a.collect) for (u32 i = threadIdx.x; i < STATS; i += PACK * LANES) s.tally[i] = 0;
  __syncthreads();
  if (S.live && l == 0) {
    Trace way{ trace, E - s0, 0, s0 };
    write_way<Three>(a, S, src, found, listStart, h3, way, s.tally);
  }
  if (!a.collect) return;
  __syncthreads();
  for (u32 i = threadIdx.x; i < STATS; i += PACK * LANES) if (const u32 v = s.tally[i]) atomicAdd(&a.collect[(size_t)S.reg * STATS + i], v);
}
}  // namespace one

// ---------------------------------------------------------------- several states, a warp a segment
// The states of a step's positions are settled; each state's repeat offsets have a lane each then,
// and each candidate; what they find is a way on; and each lane takes a place ahead, and goes
// through the ways that lead there.
// An arrival is two words: the first its cost, less its length, and its turn at its position; the
// second a hash of its repeat offsets, the state it comes from, and what it is.  A place keeps the
// K least with different hashes, whatever order they come in.
namespace multi {
constexpr u32 PACK = 2;                          // segments a thread block, which share their prices
constexpr u32 SHIFT = 12, BELOW = (1u << SHIFT) - 1;        // the cost's place in the first word
constexpr u32 NEVER = 486400u << SHIFT;          // dearer than all that can come within the ring
static_assert(GROWS < NEVER >> SHIFT && (NEVER >> SHIFT) + 128 * 256 < 1u << (31 - SHIFT));
constexpr u32 FAR_TURN = 24;                     // the candidates' turns: after all repeat offsets, three a state
// The way back: a word a state a position, the state it comes from, the kind and the length; a
// match may have up to three literals after it (bits 24 on), before the position is reached.
template<int K> __device__ __host__ __forceinline__ size_t trace_words(u32 most) { return RING * K * 4 + (((size_t)most + 1) * K + 3) / 4 * 4; }
template<int K> struct Trace {
  u32 * t; u32 span, left, base, owed;           // positions s0 to E; literals yet to be told of
  __device__ u32 turn()
  {
    u32 at = span, st = 0, steps = 0;
    while (steps <= span) {
      const u32 v = t[at * K + st], what = v >> 16 & 15, len = (v & 0xffff) + (what == LITERALS ? 0 : v >> 24);
      if (what == START || len > at) break;
      t[(span - steps) * K] = v; ++steps;
      st = v >> 20 & 7; at -= len;
    }
    left = steps;
    return base + at;
  }
  __device__ bool next(u32 & what, u32 & len)
  {
    if (owed) { what = LITERALS; len = owed; owed = 0; return true; }
    if (!left) return false;
    const u32 v = t[(span - --left) * K];
    what = v >> 16 & 15; len = v & 0xffff;
    if (what != LITERALS) owed = v >> 24;
    return true;
  }
};

template<int K, int P> struct Pack {
  union {
    struct {
      u32 lit[256], runs[RUN_PLACES], add[RING], far[32];  // one region's prices, in their place in the word
      int16_t of[32], mlc[53];                   // and as they are
      u32 soon[RUN_PLACES];                      // price_growth
    };
    u32 tally[STATS];                            // then what its segments took
  };
  struct Way {
    __align__(16) uint2 to[RING][K];             // arrivals ahead, the cheapest first
    uint4 st[P][K];                              // the states of a step's positions: cost, the trace's word, the arrival's second, and where from
    uint4 item[P * (3 * K + 9)];                 // the ways on: both words but for the length's part; the lengths, from and to, and the position
    uint4 now[P];                                // the first states' repeat offsets, and if a run comes before
    u64 known[8];                                // repeat offsets followed past 8 bytes, and above, where each ends: a word, as lanes may share a place
  } seg[PACK];
};
template<int K, bool Three>
__global__ void __launch_bounds__(PACK * 32, 16) k_parse(ParseArgs a)
{
  // P positions a step.  A position's lanes for repeat offsets: four a state, the last idle.
  constexpr u32 M = RING - 1, NICE = RING - 1, P = K == 2 ? 3 : K == 4 ? 2 : 1, BITS = K == 2 ? 3 : 4;
  static_assert(K == 2 || K == 4 || K == 8);
  // Those for what may be a position's states, BLOCK of which it has (g + 2) K: what arrived
  // there, at the one before (and a literal more), ... at p; and the states of the last step.
  constexpr u32 BLOCK = 1u << BITS;
  __shared__ Pack<K, P> s;
  const u32 lane = threadIdx.x % 32;
  Segment<PACK> S(a, threadIdx.x / 32, lane == 0);
  auto & W = s.seg[threadIdx.x / 32];
  const Price & G = a.prices[S.reg];
  const u32 plain = (u32)(int)G.ll[0] << SHIFT;
  for (u32 i = threadIdx.x; i < 256; i += PACK * 32) {
    s.lit[i] = (u32)(int)G.lit[i] << SHIFT;
    if (i < RUN_PLACES) s.runs[i] = (u32)(int)G.ll[LLcode(i < 64 ? i : 1u << (i - 58))] << SHIFT;
    if (i < RING) s.add[i] = ((u32)(int)G.ml[i] << SHIFT) + (NICE - i << 5);
    if (i < 32) { s.of[i] = G.of[i]; s.far[i] = plain + ((u32)(int)G.of[i] << SHIFT) + FAR_TURN; }
    if (i < 53) s.mlc[i] = G.mlc[i];
  }
  const auto clear = [&](u32 v) { for (u32 i = lane; i < RING * K; i += 32) W.to[i / K][i % K] = make_uint2(v, 0); };
  clear(NEVER);
  if (lane < 8) W.known[lane] = 0;
  __syncthreads();
  if (threadIdx.x == 0) price_growth(s.runs, s.soon);
  __syncthreads();
  const u64 * const w = a.src + a.at[S.f];
  const u32 * const w32 = (const u32 *)w;
  const u8 * const src = (const u8 *)w;
  const size_t row = a.row ? a.row[S.f] : 0;
  const u32 listStart = S.h + a.listBase;
  const uint4 * const found = a.rows + row * ROW;
  const Match * const h3 = Three ? a.h3 + row : nullptr;
  const u32 E = S.E, s0 = S.s0, stop = S.stop;
  uint4 * const back = (uint4 *)(a.trace + (blockIdx.x * PACK + threadIdx.x / 32) * trace_words<K>(a.part + a.H));
  u32 * const trace = (u32 *)(back + RING * K);
  // As one of those: position p + g, what arrived t before that, or the last step's; the j-th.
  const u32 g = lane >> BITS, t = lane % BLOCK / K, j = lane % K;
  const bool isnew = g < P && t <= g, isold = g < P && t == g + 1;
  const u32 so_many = s.runs[isnew ? t : 0] - s.runs[0];
  // After: a lane's position; its state there and which of the three offsets it tries; which candidate it has.
  const u32 k = K == 8 ? 0 : K == 2 && lane >= 24 ? lane - 24 < P ? lane - 24 : 0 : g, js = lane >> 2 & (K - 1), which = lane & 3, nth = lane & 7;
  const bool again = (K == 8 || g < P) && which < 3, cand = K == 2 ? lane < 24 : g < P && lane % 16 < 8, third = K == 2 ? lane - 24 < P : g < P && lane % 16 == 8;
  const u32 base = plain + ((u32)(int)G.of[which != 0] << SHIFT) + 3 * js + which;
  // Literals behind a state: those of its last step, and those a match's word has after it.
  const auto is_run = [](u32 y) { const u32 what = y >> 16 & 15; return what == LITERALS || what == START; };
  const auto behind = [&](u32 y) { return (y >> 24) + (is_run(y) ? y & 0xffff : 0); };
  u32 p = s0, prev = 0;                          // the position, and the byte before it
  bool fresh = true;                             // the last step's states are p's: at the start, and after a match taken whole
  if (lane < K) W.st[P - 1][lane] = make_uint4(lane ? NEVER : 0, START << 16 | S.before, rep_hash(S.rep[0], S.rep[1], S.rep[2]) << 16, 0);
  if (S.live && lane == 0) back[(p & M) * K] = make_uint4(S.rep[0], S.rep[1], S.rep[2], S.rep[0] - 1);
  __syncwarp();
  for (bool on = s0 < E; on; ) {
    const u64 here = __ldg(w32 + p / 4) | (u64)__ldg(w32 + p / 4 + 1) << 32;
    const u32 four = (u32)(here >> 8 * (p & 3));           // the bytes from p on
    // THE STATES of the positions.  The literals that lead to p, p + 1 and p + 2, summed:
    const u32 c0 = fresh ? 0 : s.lit[prev], c1 = P > 1 ? c0 + s.lit[four & 255] : 0, c2 = P > 2 ? c1 + s.lit[four >> 8 & 255] : 0;
    prev = four >> 8 * (P - 1) & 255;
    const auto upto = [&](u32 i) { return P == 1 || i == 0 ? c0 : P == 2 || i == 1 ? c1 : c2; };
    const u32 was = W.st[P - 1][0].x;
    uint4 v = make_uint4(0, 0, 0, 0);
    bool in = false;
    if (isnew) {
      const uint2 x = W.to[(p + g - t) & M][j];
      const u32 len = 127 - (x.x >> 5 & 127);
      in = x.y != 0;
      v = make_uint4((x.x & ~BELOW) + upto(g) - upto(g - t) + so_many | lane, t << 24 | (x.y >> 4 & 7) << 20 | (x.y & 15) << 16 | len, x.y, p + g - t - len);
    } else if (isold) {
      v = W.st[P - 1][j];
      in = !dearer(v.x, was + (SLACK << SHIFT));           // (too dear goes no further)
      const u32 ll = behind(v.y), e = g + !fresh;
      v.x += upto(g) + s.runs[run_place(ll + e)] - s.runs[run_place(ll)] | lane;
      if (e) v.y = is_run(v.y) ? v.y + e : v.y & 3u << 24 | j << 20 | LITERALS << 16 | e;
      v.z = v.z >> 16 << 16 | j << 4; v.w = p - !fresh;    // its offsets are those of the state it was
    }
    // Which of a position's are cheaper (as dear: by lane), but for what may still come off; and which have the same offsets.
    const u32 cost = v.x & ~BELOW;
    v.x -= s.soon[run_place(isnew ? t : behind(v.y))];
    u32 better = 0;
#pragma unroll
    for (u32 d = 1; d < BLOCK; ++d) if (dearer(v.x, __shfl_xor_sync(FULL, v.x, d))) better |= 1u << (lane ^ d);
    better &= __ballot_sync(FULL, in);
    const u32 hash = in ? v.z >> 16 | g << 16 : 1u << 31 | lane;
#if __CUDA_ARCH__ >= 700
    const u32 same = __match_any_sync(FULL, hash);
#else
    u32 same = 0;
#pragma unroll
    for (u32 d = 1; d < BLOCK; ++d) if (hash == __shfl_xor_sync(FULL, hash, d)) same |= 1u << (lane ^ d);
#endif
    in = in && !(better & same);
    const u32 good = __ballot_sync(FULL, in), rank = __popc(better & good);
    __syncwarp();
    if (in && rank < K) { v.x = cost; W.st[g][rank] = v; }
    if (lane < P * K && __popc(good >> (lane / K << BITS) & (1u << BLOCK) - 1) <= j) W.st[lane / K][j] = make_uint4(was + NEVER, 0, 0, p);
    __syncwarp();
    // THE WAYS ON.  Is its position searched?  (What the first finds may lead past the third for less: it is searched all the same.)
    const u32 at = p + k, least = W.st[k][0].x;
    const bool look = at < S.upto && (at >= S.eager || dearer(W.to[(at + 1) & M][0].x, least | BELOW));
    __syncwarp();
    if (lane < P * K) W.to[(p + lane / K) & M][j] = make_uint2(least + NEVER, 0);
    // the repeat offsets of every state, a lane each: do they match 3 bytes, and how far
    u32 q0 = 0, q1 = 0, q2 = 0, off = 0, len = 0, run = 0; uint4 own = make_uint4(0, 0, 0, 0);
    if (again) {
      own = W.st[k][js];
      if (at <= E && !dearer(own.x, least + (SLACK << SHIFT + 1))) {
        const u32 how = own.z & 15, x = (own.w & M) * K + (own.z >> 4 & 7);
        const u32 * from = (const u32 *)(back + x) + (how ? (how - 1) & 3 : 0);
        if (how >= CAND) from = offset_at(found, own.w - listStart) + how - CAND;
        if (Three && how == THREE) from = &h3[own.w - S.h].off;
        const uint4 b = back[x];
        q0 = *from; q1 = how <= REPEAT ? b.y : b.x; q2 = how >= REPEAT + 2 ? b.y : b.z;
        run = behind(own.y) != 0;
        if (lane % (4 * K) == 0) W.now[k] = make_uint4(q0, q1, q2, run);
        const u32 o = which == 0 ? (run ? q0 : q1) : which == 1 ? (run ? q1 : q2) : (run ? q2 : q0 - 1);
        if (look && o - 1 < min(at, a.window)) {
          if (!((word_at(w32, at - o) ^ (u32)(here >> 8 * ((p & 3) + k))) & 0xffffff)) {
            off = o;
            u64 & known = W.known[(o * 0x9E3779B1u) >> 29];
            const u64 e = known;
            const u32 ends = (u32)(e >> 32);
            u32 n = (u32)e == o && ends > at ? ends - at : 0;
            if (!n) { n = same_bytes(w, at, at - o, 0, E - at, 128); if (n >= 8 && n < 128) known = (u64)(at + n) << 32 | o; }
            len = min(n, E - at);
          }
        }
      }
    }
    __syncwarp();
    if (again && !which && at <= E) {            // written once the ring's old ones have been read
      trace[(at - s0) * K + js] = own.y;
      back[(at & M) * K + js] = make_uint4(q0, q1, q2, q0 - 1);
    }
    // The candidates of each position, a lane each, for the first state; and a match of 3 or so nearer than any of them.
    const uint4 z = W.now[k];
    u32 hi = 0, lo = 3, coff = 0;
    if (cand && look && at < stop) {
      const uint4 * const its = found + (size_t)(at - listStart) * ROW;
      coff = __ldg((const u32 *)(its + 1) + nth); hi = min((u32)__ldg((const uint16_t *)its + nth), E - at);
      if (Three && !hi) coff = 0;
    }
    const u32 shorter = __shfl_up_sync(FULL, hi, 1);
    if (nth) lo = max(3u, shorter + 1);
    if constexpr (Three) {
      const u32 near = __shfl_sync(FULL, coff, k << BITS); // the nearest candidate, or none
      if (third) {
        lo = 3;
        if (look && at < stop) {
          const Match m = h3[at - S.h];
          const u32 n = min(m.len, E - at);
          if (n >= 3 && m.off <= min(at, a.window) && !(near && m.off >= near)) { hi = n; coff = m.off; }
        }
      }
      const u32 less = __shfl_sync(FULL, hi, K == 2 ? 24 + k : k * 16 + 8);
      if (cand) lo = max(lo, less + 1);
    }
    const u32 what = Three && third ? THREE : CAND + nth;
    // one past the ring?  Else each in its place, for the lanes to go through
    const u32 big = __ballot_sync(FULL, len > NICE || hi > NICE);
    if (!big) {
      const bool rep = len >= 3, way = hi >= lo && coff != z.y && coff != z.z && !(z.w && coff == z.x);     // (else a repeat offset: done, for less)
      const u32 reps = __ballot_sync(FULL, rep), ways = __ballot_sync(FULL, way), before = (1u << lane) - 1;
      const u32 nreps = __popc(reps), count = nreps + __popc(ways);
      if (rep) {
        const u32 r = which + 1 - run;
        W.item[__popc(reps & before)] = make_uint4(own.x + base, rep_hash(off, r ? q0 : q1, r >= 2 ? q1 : q2) << 16 | js << 4 | (REPEAT + r), k, 3 + k | len - 3 << 16);
      }
      if (way)
        W.item[nreps + __popc(ways & before)] = make_uint4(least + s.far[hb32(coff + 3)] + (third ? 0 : nth), rep_hash(coff, z.x, z.y) << 16 | what, k, lo + k | hi - lo << 16);
      const bool beyond = __any_sync(FULL, k + len > 34 || k + hi > 34);
      __syncwarp();
      if (count) {                               // a place a lane, 32 at a time
        u32 d = 3 + (lane - (p + 3) & 31), end = 34;
        for (;; d += 32, end += 32) {
          uint2 slot[K];
#pragma unroll
          for (u32 i = 0; i < K; ++i) slot[i] = W.to[(p + d) & M][i];
          bool any = false;
          for (u32 i = 0; i < count; ++i) {
            const uint4 y = W.item[i];
            uint2 c = make_uint2(y.x + s.add[(d - y.z) & M], y.y);
            bool go = d - (y.w & 0xffff) <= y.w >> 16, put = false;
            const u32 its = y.y >> 16;
#pragma unroll
            for (u32 x = 0; x < K; ++x) {        // in its place among them; the one it moves, further on; until its own offsets come
              const uint2 old = slot[x];
              put = go && (put || dearer(old.x, c.x));
              if (put) { slot[x] = c; c = old; any = true; }
              if (old.y >> 16 == its) go = false;
            }
          }
          if (any)
#pragma unroll
            for (u32 i = 0; i < K; ++i) W.to[(p + d) & M][i] = slot[i];
          if (!beyond || !__any_sync(FULL, k + len > end || k + hi > end)) break;
        }
      }
      __syncwarp();
      on = p + P - 1 < E; p += P; fresh = false;
      continue;
    }
    // A match past the ring: taken at once, all of it, at the first position that has one.
    u32 bk = len > NICE || hi > NICE ? k : P;
#pragma unroll
    for (int d = 16; d; d >>= 1) bk = min(bk, __shfl_xor_sync(FULL, bk, d));
    const u32 most = len > NICE && k == bk ? same_bytes(w, at, at - off, 0, E - at, ~0u) : 0, far = k == bk ? hi : 0;
    u32 longest = max(most, far);
#pragma unroll
    for (int d = 16; d; d >>= 1) longest = max(longest, __shfl_xor_sync(FULL, longest, d));
    if (lane == __ffs(__ballot_sync(FULL, most == longest || far == longest)) - 1) {
      const u32 end = at + longest;
      u32 nr[3], c, step;
      if (most == longest) {
        const u32 had[3] = { q0, q1, q2 };
        take_rep(nr, had, which + 1 - run);
        step = js << 20 | (REPEAT + which + 1 - run) << 16 | longest; c = own.x + ((u32)(int)s.of[which != 0] << SHIFT);
      } else {
        nr[0] = coff; nr[1] = z.x; nr[2] = z.y;
        step = what << 16 | longest; c = least + ((u32)(int)s.of[hb32(coff + 3)] << SHIFT);
      }
      c += plain + ((u32)(int)s.mlc[MLcode(longest - 3)] << SHIFT);
      W.st[P - 1][0] = make_uint4(c, step, rep_hash(nr[0], nr[1], nr[2]) << 16, end);
      back[(end & M) * K] = make_uint4(nr[0], nr[1], nr[2], nr[0] - 1);
    }
    __syncwarp();
    const uint4 it = W.st[P - 1][0];
    p = it.w; fresh = true;
    if (lane && lane < K) W.st[P - 1][lane] = make_uint4(it.x + NEVER, 0, 0, 0);
    clear(it.x + NEVER);
    __syncwarp();
  }
  __syncthreads();
  if (a.collect) for (u32 i = threadIdx.x; i < STATS; i += PACK * 32) s.tally[i] = 0;
  __syncthreads();
  if (S.live && lane == 0) {
    Trace<K> way{ trace, E - s0, 0, s0, 0 };
    write_way<Three>(a, S, src, found, listStart, h3, way, s.tally);
  }
  if (!a.collect) return;
  __syncthreads();
  for (u32 i = threadIdx.x; i < STATS; i += PACK * 32) if (const u32 v = s.tally[i]) atomicAdd(&a.collect[(size_t)S.reg * STATS + i], v);
}
}  // namespace multi

// ---------------------------------------------------------------- a pass
// `sets` sets of prices for the same segments (parse_regions), of `nb` frames, `segs` segments each
// from a.first on; as many thread blocks at once as the way back has room for, `room` bytes.
static void parse_pass(int K, ParseArgs a, u32 sets, u32 nb, u32 segs, size_t room)
{
  CK(cudaGetLastError());
  const u32 pack = K == 1 ? one::PACK : multi::PACK, most = a.part + a.H;
  const size_t words = K == 1 ? one::trace_words(most) : K == 2 ? multi::trace_words<2>(most) : K == 4 ? multi::trace_words<4>(most) : multi::trace_words<8>(most);
  const u32 some = (segs + a.stride - 1) / a.stride, once = (u32)std::min<size_t>(room / (words * 4 * pack), 1u << 30);
  a.perSet = nb * ((some + pack - 1) / pack);
  const u32 blocks = sets * a.perSet;
  if (!once) CK(cudaErrorInvalidValue);          // (never: size_for)
  for (a.skip = 0; a.skip < blocks; a.skip += once) {
    const u32 now = std::min(once, blocks - a.skip);
    const auto go = [&](auto k) {
      constexpr int N = decltype(k)::value;
      if (a.h3) multi::k_parse<N, true><<<now, multi::PACK * 32>>>(a); else multi::k_parse<N, false><<<now, multi::PACK * 32>>>(a);
    };
    switch (K) {
      case 1:
        if (a.h3) one::k_parse<true><<<now, one::PACK * one::LANES>>>(a); else one::k_parse<false><<<now, one::PACK * one::LANES>>>(a);
        break;
      case 2: go(std::integral_constant<int, 2>{}); break;
      case 4: go(std::integral_constant<int, 4>{}); break;
      default: go(std::integral_constant<int, 8>{}); break;
    }
  }
}
