// gzlv_rows.h -- rows, found on the card (v0.19.19).  Included by gzlv.cu, after gzlv_encode.h.
//
// Counters, numeric columns, line numbers, records, a CSV: at the right distance back every
// row is the same copies and the same literals, and a block of them takes next to nothing.
// But that distance is far, its copies are no longer than a near one's, and the parse, a
// segment at a time, cannot see what a whole block of them saves.  This is --max's search
// (gzdeep.h, Regular), on the card, for every level from 4:
//   k_find   a cell of 16 KiB: the widths at which half its bytes or more repeat; the distances
//            at which its changing columns come round, one after another as far as the window;
//            and the copies those make, from one distance with literals where it is wrong, or
//            from two in turn, in pieces of one length as far as they go.  The cheapest, and its
//            price beside the parse's;
//   k_worth  a frame: is that enough to write it again?  (its status: GZLV_FRAME_MORE)
//   k_pairs  a cell's best two in turn, priced in full;
//   k_pick   128 KiB of cells: the cheapest way through them, each cell in a shape one of them
//            found, or in the parse;
//   k_lay    the copies of what was picked, as hits, beside the parse's own.
// Every frame is looked at one cell in four, quickly, for k_worth; then those worth it in full.
// The rest is gzlv_encode.h's, and the frame is replaced only where it comes out smaller.
//
// MEASURED, one H100, 512 MB of system files, against v0.19.18's search (one or two literal
// columns, copies in two rows at most) and zstd's pre-splitter: 1.5% smaller at -4 and -9, 0.6%
// at -13 and -19, in 6 to 30% less time.  8 to 16 MiB of counters, columns and records, 22%
// smaller together: a CSV of two counters a row 226 KB at -19 where it was 845 (zstd -19: 430),
// pairs of 32-bit counters 431 where they were 1551.
//
// PRICES ARE INTEGERS, so that every card finds the same and writes the same bytes.
namespace gzle {

// A part of k_find that stays a function in the machine code, too.  From Volta on, ptxas puts a YIELD
// into every loop inside a loop that updates shared memory, so that no lane can wait for ever for
// another; each lets a warp's lanes drift apart, and all of k_find is loops in such loops.  A call
// ends the nest.  MEASURED, one H100, -4 and -9: 98 and 82 ms a GiB so, 116 and 95 in one body.
#ifdef GZLV_ONE_BODY          // (scripts/check-warp-sync.py follows no calls)
#define GZLV_CALLED __forceinline__
#else
#define GZLV_CALLED __noinline__
#endif

constexpr u32 Cell = 16u << 10, Unit = Block, UnitCells = Unit / Cell, RowMax = 512;
constexpr u32 Widths = 4, Dists = 16, Tops = 3, Parts = 12;
constexpr u32 RowShare = 1024;                             // a frame is written again to save one byte in this many
static_assert(Unit % Cell == 0);

// d0: 0, the parse.  d1: 0, copies from d0 alone; else from the two in turn, in pieces of m.
struct Rows {
  u32 d0, d1; u16 width; u8 m, rare;
  __device__ bool operator==(const Rows & o) const { return d0 == o.d0 && d1 == o.d1 && m == o.m && rare == o.rare; }
};
// A cell: what it found, the parse's bits there, the shape's, and its flat price (row_turns).
// (pair: the one two in turn worth pricing in full, k_find's for k_pairs.)
struct Found { Rows rows, pair; u32 had, bits, flat, pick; };    // pick: the cell of its unit whose shape it takes, or None
constexpr u32 None = 255;
__host__ __device__ __forceinline__ u32 cells_of(u32 segMax, u32 S) { return ceilDiv(segMax * S, Cell); }     // of a frame, the most
__device__ __forceinline__ Found & found_at(const Args & a, u32 f, u32 cell) { return a.found[(size_t)f * cells_of(a.segMax, a.S) + cell]; }

// The bytes of a word that are not zero, a bit each.
__device__ __forceinline__ u32 byte_mask(u64 x)
{
  x = (((x & 0x7f7f7f7f7f7f7f7full) + 0x7f7f7f7f7f7f7f7full) | x) & 0x8080808080808080ull;
  return (u32)((x >> 7) * 0x0102040810204080ull >> 56);
}
// The bytes of a cell [a, a + n) that a copy from d back has wrong, a bit each; and those past it.
constexpr u32 CellWords = Cell / 64;
__device__ __forceinline__ u64 wrong_word(const u64 * w, u32 a, u32 n, u32 d, u32 i)
{
  u64 m = 0;
  for (u32 j = 0; j < 8; ++j) {
    const u32 p = i * 64 + j * 8;
    m |= u64(p < n ? byte_mask(gzo::ld64a(w, a + p) ^ gzo::ld64a(w, a + p - d)) : 255u) << (j * 8);
  }
  if (n < (i + 1) * 64 && n > i * 64) m |= ~0ull << (n - i * 64);
  return m;
}
__device__ __forceinline__ u32 low_bit(u64 v) { return (u32)__ffsll((long long)v) - 1; }
__device__ __forceinline__ u32 top_bit(u64 v) { return 63 - (u32)__clzll((long long)v); }

// The copies of a cell from one distance: wherever it is right for 3 bytes.  All threads.
struct Single { u64 right[CellWords + 2], copied[CellWords]; };       // a bit a byte; right: from [1]
__device__ GZLV_CALLED u32 price_one(const u64 * w, u32 a, u32 n, u32 d, Single & s, Counts & c, Totals & z)
{
  const u32 t = threadIdx.x;
  __syncthreads();
  for (u32 i = t; i < CellWords; i += Threads) s.right[i + 1] = ~wrong_word(w, a, n, d, i);
  if (!t) s.right[0] = s.right[CellWords + 1] = 0;
  clear(c);
  for (u32 i = t; i < CellWords; i += Threads) {           // the runs of 3 or more: from where 3 begin
    const u64 x = s.right[i], y = s.right[i + 1], v = s.right[i + 2];
    const u64 three = y & (y >> 1 | v << 63) & (y >> 2 | v << 62), last = x & (x >> 1 | y << 63) & (x >> 2 | y << 62);
    s.copied[i] = three | three << 1 | three << 2 | last >> 63 | last >> 62;
  }
  __syncthreads();
  const u8 * b = (const u8 *)w + a;
  for (u32 i = t; i < CellWords && i * 64 < n; i += Threads) {
    const u64 v = s.copied[i], in = n < (i + 1) * 64 ? ~(~0ull << (n - i * 64)) : ~0ull;
    for (u64 x = ~v & in; x; x &= x - 1) bump(&c.lit[b[i * 64 + low_bit(x)]]);
    for (u64 x = v & ~(v << 1 | (i ? s.copied[i - 1] >> 63 : 0)); x; x &= x - 1) {
      const u32 at = low_bit(x), p = i * 64 + at;
      u64 y = ~v & (~0ull << at);                          // its end, and the end of the one before
      u32 k = i;
      while (!y && ++k < CellWords) y = ~s.copied[k];
      const u32 to = y ? k * 64 + low_bit(y) : n;
      y = v & ~(~0ull << at);
      k = i;
      while (!y && k) y = s.copied[--k];
      const u32 end = y ? k * 64 + top_bit(y) + 1 : 0;
      count(c, p - end, to - p, end ? 1 : d + 3);
    }
  }
  return block_bits(c, z, n);
}

// [a, a + n) from two distances in turn, in pieces of m bytes wherever that can be.  With no
// literals between them the turns are free (a repeat offset's one code), and so is a length
// that nearly all have.  The cheapest cut, with a piece of another length, a literal, and a
// match behind one at a flat price each; rare: few are of another length, and their code is
// dear (gzdeep.h, turns).  One thread, m + 1 costs of its own in ring.  Returns the price, in
// quarter bits; trace, two words a position and two more: the way there, for walk_turns.
// Few instructions and no branches: its threads go different ways, and wait for each other.
struct alignas(16) Costs { int c[4]; };                    // a copy from d0, from d1; literals behind either
constexpr u32 LongTurn = 8000;                             // (a trace word has 13 bits for a length)
// The cheapest way into a copy from distance x, times 4, and which: behind a copy from the
// other, behind literals and the same, behind literals and the other.
__device__ __forceinline__ int way_in(const Costs & q, u32 x)
{
  constexpr int AFTER = 12, SWAP = 4;
  return min(min(q.c[1 - x] * 4, (q.c[2 + x] + AFTER) * 4 + 1), (q.c[3 - x] + AFTER + SWAP) * 4 + 2);
}
template<bool Trace>
__device__ GZLV_CALLED u32 row_turns(const u64 * w, u32 a, u32 n, u32 d0, u32 d1, u32 m, bool rare, Costs * ring, u16 * trace, u32 & last)
{
  constexpr int SAME = 1, FAR = 1 << 27;
  const int OTHER = rare ? 40 : 24, LIT = rare ? 8 : 24;
  const u32 L = m + 1;
  Costs o = { { 0, 0, FAR, FAR } };
  ring[0] = o;
  u64 diff0 = 0, diff1 = 0;
  int from[2] = { 0, 0 }, at[2] = { 0, 0 }, low[2] = { 4 * FAR, 4 * FAR };
  u32 i = 1, near = L > 3 ? L - 2 : 0;                     // p's place in the ring, and p - 3's
  for (int p = 1; p <= (int)n; ++p) {
    const u32 sh = 8 * ((p - 1) & 7);
    if (!sh) {
      const u64 v = gzo::ld64a(w, a + p - 1);
      diff0 = v ^ gzo::ld64a(w, a + p - 1 - d0); diff1 = v ^ gzo::ld64a(w, a + p - 1 - d1);
    }
    const u32 oldest = i + 1 == L ? 0 : i + 1;             // p - m's
    const Costs e = ring[near], g = ring[oldest];          // (not written yet for p < 3, m; and not used: run)
    Costs q;
    u32 way[2];
    for (u32 x = 0; x < 2; ++x) {
      const bool bad = ((u32)((x ? diff1 : diff0) >> sh) & 255) != 0 || p - from[x] > (int)LongTurn;
      from[x] = bad ? p : from[x];
      const int run = p - from[x], in = way_in(e, x);
      low[x] = bad ? 4 * FAR : low[x];
      const bool best = run >= 3 && in < low[x];
      low[x] = best ? in : low[x];
      at[x] = best ? p - 3 : at[x];
      const int any = low[x] + 4 * OTHER, one = run >= (int)m ? way_in(g, x) + 4 * SAME : 4 * FAR;
      const bool same = (one | 3) < any;
      const int v = same ? one : any;
      way[x] = (u32)(same ? (int)m : p - at[x]) << 2 | (v & 3);
      q.c[x] = min(v >> 2, FAR);
      const bool more = o.c[2 + x] <= o.c[x];              // one more literal, or the first
      way[x] |= more ? 0x8000u : 0u;
      q.c[2 + x] = min(min(o.c[2 + x], o.c[x]) + LIT, FAR);
    }
    if (Trace) ((u32 *)trace)[p] = (way[0] & 0xffffu) | way[1] << 16;
    ring[i] = o = q;
    i = oldest;
    near = near + 1 == L ? 0 : near + 1;
  }
  last = 0;
  for (u32 k = 1; k < 4; ++k) if (o.c[k] < o.c[last]) last = k;
  return (u32)o.c[last];
}
// The copies of the cheapest cut, the last first: f(from, length, which distance).
template<class F>
__device__ __forceinline__ void walk_turns(const u16 * trace, u32 n, u32 last, const F & f)
{
  u32 p = n, x = last & 1;
  const auto literals = [&] { bool more = true; while (more && p) { more = trace[2 * p + x] >> 15; --p; } };
  if (last >= 2) literals();
  while (p) {
    const u32 v = trace[2 * p + x], len = (v >> 2) & 8191, how = v & 3;
    f(p - len, len, x);
    p -= len;
    if (how != 1) x = 1 - x;
    if (how) literals();
  }
}
constexpr u32 Look = 4096;                                  // of a cell, for the first flat prices
// The way through a cell is found in Parts at once, a thread each, from Lap bytes before each: by
// its start it has fallen in step with the one before.
constexpr u32 Part = 4096, CellParts = Cell / Part, Lap = 512;
constexpr u32 RingRoom = 1100;                             // Costs: three pairs of widths to 128, every m (k_find)
// The most bytes that two distances may both have wrong, for their turns to be worth a look.
__device__ __forceinline__ u32 both_limit(u32 n, u32 width) { return n / width / 2; }

// ---------------------------------------------------------------- the parse, in a cell
struct Parsed { Span span[Cell / 4096 + 1]; u32 from, to; };
__device__ GZLV_CALLED u32 price_parse(const Args & a, u32 i, u32 f, u32 a0, u32 n, Parsed & s, Counts & c, Totals & z)
{
  const u32 t = threadIdx.x, h0 = a.nh[f], g0 = (a0 - h0) / a.S, segs = ceilDiv(n, a.S);
  __syncthreads();
  if (t <= segs) s.span[t] = a.span(i)[g0 + t];
  clear(c);
  const u8 * src = (const u8 *)a.frame(f);
  const u32 b0 = a0 + n;
  const auto chain_end = [&](u32 k) { while (k < segs && s.span[k].skip == s.span[k].count) ++k; return smaller(s.span[k].end, b0); };
  const Seq * hits = a.hit0(i) + (size_t)g0 * a.maxPer;
  if (!t) {
    s.from = a0;                                           // where the match that reaches the cell ends
    if (s.span[0].off) {
      const u32 to = chain_end(0);
      if (to >= a0 + 3) { s.from = to; count(c, 0, to - a0, 1); }
    }
  }
  __syncthreads();
  for (u32 k = 0; k < segs; ++k) {
    const Span & sp = s.span[k];
    const u32 base = a0 + k * a.S;
    const Seq * h = hits + (size_t)k * a.maxPer;
    for (u32 j = sp.skip + t; j < sp.count; j += Threads) {
      const Seq q = h[j];
      const u32 start = j == sp.skip ? sp.start : base + hit_pos(q);
      const u32 end = j + 1 == sp.count ? chain_end(k + 1) : smaller(base + hit_end(q), b0);
      const u32 prev = max(j == sp.skip ? sp.end : base + hit_end(h[j - 1]), s.from);
      const u32 ll = start > prev ? start - prev : 0;
      for (u32 p = start - ll; p < start; ++p) bump(&c.lit[src[p]]);
      if (end < start + 3) { for (u32 p = start; p < end; ++p) bump(&c.lit[src[p]]); continue; }
      // the last three distinct distances before it, as far back as the cell goes
      u32 rep[3] = { 0, 0, 0 }, got = 0;
      const Seq * g = h; u32 kk = k, jj = j;
      for (u32 steps = 0; got < 3 && steps < 12; ++steps) {
        while (jj == s.span[kk].skip && kk) { --kk; g -= a.maxPer; jj = max(s.span[kk].count, s.span[kk].skip); }
        if (jj == s.span[kk].skip) break;
        const u32 d = g[--jj].off;
        if (d != rep[0] && d != rep[1]) rep[got++] = d;
      }
      const u32 d = q.off;
      const u32 v = ll ? (d == rep[0] ? 1 : d == rep[1] ? 2 : d == rep[2] ? 3 : d + 3) : (d == rep[1] ? 1 : d == rep[2] ? 2 : d + 3);
      count(c, ll, end - start, v);
    }
  }
  // the literals behind the last match
  u32 done = s.from;
  for (u32 k = segs; k--;)
    if (s.span[k].skip < s.span[k].count) { done = max(done, chain_end(k + 1)); break; }
  for (u32 p = done + t; p < b0; p += Threads) bump(&c.lit[src[p]]);
  return block_bits(c, z, n);
}

// ---------------------------------------------------------------- a cell's shapes
struct Pair { u32 both; u8 x, y; };
struct Job { u16 ring; u8 pair, m; };
struct Finder {
  u32 same[RowMax + 1];
  u16 list[RowMax + 1];
  u32 most, nw, nd, jobs, got, stop;
  u32 width[Widths], d[Dists], seen[RowMax], fresh[RowMax / 32 + 1], both[Dists * (Dists - 1) / 2];
  Pair top[Tops];
  Job job[Tops * Parts];
  u32 flat[Tops * Parts], pairFlat;
  Found out;
  Single single;
  Counts counts; Totals totals;
  Parsed parsed;
  Costs ring[RingRoom];
};
static_assert(sizeof(Finder) <= 32768, "keep within Volta shared memory budget");
// The widths of the rows in a cell, likeliest first.  [a, a + n) begins at a whole word, and has
// nothing before it or more than a row.
__device__ __forceinline__ u32 wrong_bytes(u32 x) { return ((((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) >> 7) & 0x01010101u; }       // 1 in each that is not 0
__device__ void find_widths(const u64 * w, u32 a, u32 n, u32 reach, Finder & s)
{
  constexpr u32 Each = RowMax / 32;                        // widths a lane, next to each other
  const u32 t = threadIdx.x, look = smaller(n, 4096) & ~7u, words = look / 8;
  const u64 * const at = w + a / 8;
  if (!t) { s.nw = 0; s.jobs = 0; s.most = 0; }
  if (t <= RowMax / 32) s.fresh[t] = 0;
  for (u32 v = t; v <= RowMax; v += Threads) s.same[v] = 0;
  __syncthreads();
  if (reach < RowMax + Each) return;
  // A word in eight first, each warp's a quarter of them: is a third the same?
  {
    static_assert(Each == 16);
    const u32 first = 1 + t % 32 * Each;                   // it, and those after it
    u32 wrong[Each] = {};                                  // four counts in each: of bytes 0 and 4, 1 and 5, ...
    for (u32 g = t / 32; g < look / 64; g += Threads / 32) {
      const u32 p = g * 8 + (g * 5 & 7);
      const u64 * const q = at + p - (first + Each - 1) / 8;       // bytes from Each - 1 further back than `first`
      const u64 v = __ldg(at + p), x = __ldg(q), y = __ldg(q + 1), z = __ldg(q + 2);
      const u32 h[6] = { (u32)x, (u32)(x >> 32), (u32)y, (u32)(y >> 32), (u32)z, (u32)(z >> 32) };
      u32 from[Each + 4];
#pragma unroll
      for (u32 k = 0; k < Each + 4; ++k) from[k] = __funnelshift_r(h[k / 4], h[k / 4 + 1], 8 * (k % 4));
#pragma unroll
      for (u32 k = 0; k < Each; ++k) wrong[k] += wrong_bytes(from[Each - 1 - k] ^ (u32)v) + wrong_bytes(from[Each + 3 - k] ^ (u32)(v >> 32));
    }
    const u32 mine = (look / 64 + Threads / 32 - 1 - t / 32) / (Threads / 32) * 8;     // bytes it looked at
#pragma unroll
    for (u32 k = 0; k < Each; ++k) atomicAdd(&s.same[first + k], mine - (wrong[k] * 0x01010101u >> 24));
  }
  __syncthreads();
  for (u32 v = t; v <= RowMax; v += Threads)
    if (v >= 3 && s.same[v] * 24 >= look) { atomicAdd(&s.jobs, 1u); atomicMax(&s.most, s.same[v]); }
  __syncthreads();
  // Of many (in a cell of mostly zeros, all of them) only the narrowest of those near the best.
  constexpr u32 Few = 64;
  const u32 least = s.jobs > Few ? max(ceilDiv(look, 24), s.most - look / 64) : ceilDiv(look, 24);
  for (u32 v = t; v <= RowMax; v += Threads) if (v >= 3 && s.same[v] >= least) atomicOr(&s.fresh[v / 32], 1u << v % 32);
  __syncthreads();
  u32 likely = 0;
  for (u32 k = 0; k <= RowMax / 32; ++k) {
    const u32 bits = s.fresh[k];
    if (k == t / 32 && bits >> t % 32 & 1) s.list[likely + __popc(bits & (1u << t % 32) - 1)] = (u16)t;
    if (Threads < RowMax) for (u32 v = t + Threads; v <= RowMax; v += Threads)
      if (k == v / 32 && bits >> v % 32 & 1) s.list[likely + __popc(bits & (1u << v % 32) - 1)] = (u16)v;
    likely += __popc(bits);
  }
  likely = smaller(likely, Few);
  for (u32 v = t; v <= RowMax; v += Threads) s.same[v] = 0;
  __syncthreads();
  // All the words, for those: every thread some, of each width.
  constexpr u32 Mine = 4096 / 8 / Threads;
  u64 own[Mine];
  const auto word = [&](u32 k) { return smaller(t + k * Threads, words - 1); };        // (a short cell: no further than it goes)
#pragma unroll
  for (u32 k = 0; k < Mine; ++k) own[k] = __ldg(at + word(k));
  for (u32 r = 0; r < likely; ++r) {
    const u32 v = s.list[r], sh = 8 * (8 - v % 8 & 7);
    const u64 * const q = at - ceilDiv(v, 8);
    u32 same = 0;
    u64 x[Mine], y[Mine];
#pragma unroll
    for (u32 k = 0; k < Mine; ++k) { x[k] = __ldg(q + word(k)); y[k] = __ldg(q + word(k) + 1); }
#pragma unroll
    for (u32 k = 0; k < Mine; ++k)
      if (t + k * Threads < words) {
        const u64 z = own[k] ^ (sh ? x[k] >> sh | y[k] << (64 - sh) : x[k]);
        same += 8 - ((wrong_bytes((u32)z) + wrong_bytes((u32)(z >> 32))) * 0x01010101u >> 24);
      }
    if (same) atomicAdd(&s.same[v], same);
  }
  __syncthreads();
  // Of those at which the most repeats, to 1/32, the narrowest.  A row twice over has to be better for it.
  for (u32 got = 0; got < Widths; ++got) {
    const auto fits = [&](u32 v) {
      if (s.same[v] * 2u < look) return false;
      for (u32 i = 0; i < got; ++i) if (v % s.width[i] == 0 && s.same[v] <= s.same[s.width[i]] + look / 32) return false;
      return true;
    };
    if (!t) { s.most = 0; s.stop = ~0u; }
    __syncthreads();
    for (u32 v = t; v <= RowMax; v += Threads) if (v >= 3 && fits(v)) atomicMax(&s.most, (u32)s.same[v]);
    __syncthreads();
    const u32 most = s.most;
    if (!most) break;
    for (u32 v = t; v <= RowMax; v += Threads)
      if (v >= 3 && s.same[v] + look / 32 >= most && fits(v)) { atomicMin(&s.stop, v); break; }
    __syncthreads();
    if (!t) { s.width[got] = s.stop; s.nw = got + 1; }
    __syncthreads();
  }
}
// The line above, wider than any row here (a picture's, a table's): how far back the 16 bytes
// around the cell's first change last were, or 0.
constexpr u32 LineMax = 128u << 10;
__device__ GZLV_CALLED u32 find_line(const u64 * w, u32 a, u32 n, u32 v, u32 reach, u32 & first)
{
  const u32 t = threadIdx.x;
  __syncthreads();
  if (!t) first = ~0u;
  __syncthreads();
  for (u32 p = 8 + t * 8; p + 8 <= n; p += Threads * 8)
    if (const u64 x = gzo::ld64a(w, a + p) ^ gzo::ld64a(w, a + p - v)) { atomicMin(&first, p + low_bit(x) / 8); break; }
  __syncthreads();
  const u32 p = first;
  __syncthreads();
  if (p > n - 8) return 0;
  if (!t) first = ~0u;
  __syncthreads();
  const u64 x = gzo::ld64a(w, a + p - 8), y = gzo::ld64a(w, a + p);
  const u32 last = smaller(reach, LineMax);
  // Each looks at Each distances in a row at once, by the first four of the later eight bytes.
  constexpr u32 Each = 16;
  for (u32 d = 1 + t * Each; d <= last; d += Threads * Each) {
    if (*(volatile u32 *)&first < d) break;
    u32 like = (1u << Each) - 1;
    if (d + Each + 8 <= last) {
      const u32 q = a + p - d - (Each - 1), sh = 8 * (q % 4);
      const u32 * const h = (const u32 *)w + q / 4;
      u32 z[6], v = __ldg(h);
#pragma unroll
      for (u32 k = 0; k < 6; ++k) z[k] = __ldg(h + k + 1);
#pragma unroll
      for (u32 k = 0; k < 6; ++k) { const u32 u = z[k]; z[k] = __funnelshift_r(v, u, sh); v = u; }
      like = 0;
#pragma unroll
      for (u32 k = 0; k < Each; ++k) like |= u32(__funnelshift_r(z[(Each - 1 - k) / 4], z[(Each - 1 - k) / 4 + 1], 8 * ((Each - 1 - k) % 4)) == (u32)y) << k;
    }
    bool found = false;
    for (; like && !found; like &= like - 1) {
      const u32 e = d + __ffs(like) - 1;
      found = e <= last && gzo::ld64a(w, a + p - e) == y && gzo::ld64a(w, a + p - 8 - e) == x;
      if (found) atomicMin(&first, e);
    }
    if (found) break;
  }
  __syncthreads();
  const u32 d = first;
  __syncthreads();
  return d == ~0u ? 0 : d;
}
// The distances worth a try for rows of v bytes: v, and where its changing columns come round.
__device__ void find_distances(const u8 * p0, u32 n, u32 v, u32 line, u32 reach, u32 most, Finder & s)
{
  constexpr u32 Looks = 24;
  const u32 t = threadIdx.x, rows = n / v;
  __syncthreads();
  if (!t) { s.d[0] = v; s.d[1] = line; s.nd = line > v ? 2 : 1; }
  __syncthreads();
  if (rows < 4) return;
  const auto row = [&](u32 r, u32 c) { return p0 + (u32)((u64)r * rows / Looks) * v + c; };
  // The columns of a few distances at a time, a thread or more for each: what they find comes after
  // those, in their order.
  for (u32 i = 0;;) {
    __syncthreads();
    const u32 nd = s.nd;
    if (i >= nd || nd >= most) break;
    const u32 many = smaller(nd - i, max(1u, RowMax / v)), tasks = many * v, team = max(1u, Threads / tasks);
    for (u32 k = t; k < tasks; k += Threads) s.seen[k] = ~0u;
    if (t < 16) s.fresh[t] = 0;
    __syncthreads();
    for (u32 k = t; k < tasks * team; k += Threads) {
      const u32 task = k % tasks, member = k / tasks, c = task % v, d = s.d[i + task / v];
      // A column that never changes over a row needs nothing; of another, a row where it does
      // and two more are looked at first, eight distances at a time: loads that far apart are
      // slow, and none waits for another.  Then all the rows.
      u32 moves = 0;
      for (u32 r = 0; r < Looks && !moves; r += 8) {
        u32 x = 0;
#pragma unroll
        for (u32 j = 0; j < 8; ++j) { const u8 * q = row(r + j, c); x |= u32(*q != *(q - d)) << (r + j); }
        moves = x;
      }
      if (!moves) continue;
      const u32 r0 = __ffs(moves) - 1, r1 = (r0 + Looks / 3) % Looks, r2 = (r0 + 2 * Looks / 3) % Looks;
      const u8 * q0 = row(r0, c), * q1 = row(r1, c), * q2 = row(r2, c);
      const u32 v0 = *q0, v1 = *q1, v2 = *q2, last = smaller(256, reach / d);
      bool found = false;
      for (u32 b = 2 + 8 * member, tries = 0; b <= last && !found && tries < 8; b += 8 * team) {
        if (*(volatile u32 *)&s.seen[task] < b) break;     // (another of its team, nearer)
        u32 like = 0;
#pragma unroll
        for (u32 j = 0; j < 8; ++j) {
          const size_t back = (size_t)(b + j <= last ? b + j : 2) * d;
          like |= u32(b + j <= last && ((*(q0 - back) ^ v0) | (*(q1 - back) ^ v1) | (*(q2 - back) ^ v2)) == 0) << j;
        }
        for (; like && !found; like &= like - 1, ++tries) {
          const u32 e = b + __ffs(like) - 1;
          const size_t back = (size_t)e * d;
          u32 bad = 0;
          for (u32 r = 0; r < Looks && !bad; r += 8)
#pragma unroll
            for (u32 j = 0; j < 8; ++j) { const u8 * q = row(r + j, c); bad |= *q ^ *(q - back); }
          found = !bad;
          if (found) atomicMin(&s.seen[task], e);
        }
      }
    }
    __syncthreads();
    for (u32 k = t; k < tasks; k += Threads) {             // those that are new
      const u32 e = s.seen[k];
      if (e == ~0u) continue;
      const u32 x = e * s.d[i + k / v];
      bool old = false;
      for (u32 j = 0; j < nd; ++j) old |= s.d[j] == x;
      s.seen[k] = x;
      if (!old) atomicOr(&s.fresh[k / 32], 1u << k % 32);
    }
    __syncthreads();
    if (!t)
      for (u32 k = 0; k < ceilDiv(tasks, 32); ++k)
        for (u32 bits = s.fresh[k]; bits && s.nd < most; bits &= bits - 1) {
          const u32 x = s.seen[k * 32 + __ffs(bits) - 1];
          bool old = false;
          for (u32 j = nd; j < s.nd; ++j) old |= s.d[j] == x;
          if (!old) s.d[s.nd++] = x;
        }
    i += many;
  }
}
// screen: a cell in four, for whether the frame is worth it at all, and not every shape there;
// else all of them.
constexpr u32 Sample = 4;
__global__ void k_find(Args a, bool screen)
{
  __shared__ Finder s;
  const u32 i = blockIdx.y, t = threadIdx.x;
  if (a.first + i >= a.total) return;
  const u32 cell = screen ? blockIdx.x * Sample + Sample / 2 : blockIdx.x;
  const u32 f = a.at(i), at = a.nh[f] + cell * Cell;
  if ((screen && a.bad[f]) || at >= a.nf[f]) return;
  const u32 n = smaller(Cell, a.nf[f] - at), reach = smaller(at, a.window);
  const u32 look = smaller(n, screen ? Look / 2 : Look);
  const u64 * w = a.frame(f);
  Found & out = found_at(a, f, cell);
  if (n < 1024) { if (!t) out = Found{ {}, {}, 0, 0, 0, None }; return; }
  find_widths(w, at, n, reach, s);
  const u32 nw = s.nw;
  if (!nw) { if (!t) out = Found{ {}, {}, 0, 0, 0, None }; return; }
  const u32 had = price_parse(a, i, f, at, n, s.parsed, s.counts, s.totals);
  if (!t) { s.out = Found{ {}, {}, had, had, 0, None }; s.pairFlat = ~0u; }
  __syncthreads();
  if (had >= 260)                                          // one match all through costs 170
    for (u32 j = 0; j < (screen ? smaller(nw, Widths / 2) : nw); ++j) {
      const u32 v = s.width[j];
      find_distances((const u8 *)w + at, n, v, j ? 0 : find_line(w, at, n, v, reach, s.stop), reach, screen ? Dists / 2 : Dists, s);
      const u32 nd = s.nd;
      for (u32 k = 0; k < nd; ++k) {
        const u32 d = s.d[k], bits = price_one(w, at, n, d, s.single, s.counts, s.totals);
        __syncthreads();
        if (!t && bits < s.out.bits) { s.out.bits = bits; s.out.rows = Rows{ d, 0, (u16)v, 0, 0 }; }
      }
      if (v < 6 || v > 128 || nd < 2) continue;
      // Two in turn: the pairs that have the fewest bytes wrong at both, one of them near.
      __syncthreads();
      for (u32 k = t; k < Dists * (Dists - 1) / 2; k += Threads) s.both[k] = 0;
      __syncthreads();
      {
        u32 mine[Dists];
        for (u32 p = t * 8; p < (n & ~7u); p += Threads * 8) {
          const u64 x = gzo::ld64a(w, at + p);
          for (u32 k = 0; k < nd; ++k) mine[k] = byte_mask(x ^ gzo::ld64a(w, at + p - s.d[k]));
          for (u32 y = 1, z = 0; y < nd; ++y) for (u32 q = 0; q < y; ++q, ++z)
            if (const u32 c = mine[q] & mine[y]) atomicAdd(&s.both[z], (u32)__popc(c));
        }
      }
      __syncthreads();
      if (!t) {
        const u32 limit = both_limit(n, v);
        u32 got = 0;
        for (u32 y = 1, z = 0; y < nd; ++y) for (u32 q = 0; q < y; ++q, ++z) {
          const u32 both = s.both[z];
          if (smaller(s.d[q], s.d[y]) > 32 * v || both > limit) continue;
          u32 k = got;
          while (k && both < s.top[k - 1].both) --k;
          if (k == Tops) continue;
          got = smaller(got + 1, Tops);
          for (u32 r = got - 1; r > k; --r) s.top[r] = s.top[r - 1];
          s.top[k] = Pair{ both, (u8)q, (u8)y };
        }
        // Pieces: even divisions of a row, to twelve, on a few of the rows.
        u32 jobs = 0, room = 0;
        for (u32 r = 0; r < got; ++r)
          for (u32 parts = 2; parts <= Parts; parts += 2)
            for (u32 m = v / parts; m <= v / parts + (v % parts != 0); ++m)
              if (m >= 3) { s.job[jobs++] = Job{ (u16)room, (u8)r, (u8)m }; room += m + 1; }
        s.jobs = jobs;
      }
      __syncthreads();
      const u32 jobs = s.jobs;
      static_assert(3 * Tops * Parts <= Threads);
      if (t % 3 == 0 && t / 3 < jobs) {
        const Job q = s.job[t / 3];
        u32 last;
        s.flat[t / 3] = row_turns<false>(w, at, look, s.d[s.top[q.pair].x], s.d[s.top[q.pair].y], q.m, false, s.ring + q.ring, nullptr, last);
      }
      __syncthreads();
      if (!t)
        for (u32 k = 0; k < jobs; ++k)
          if (s.flat[k] < s.pairFlat) {
            s.pairFlat = s.flat[k];
            const Pair & q = s.top[s.job[k].pair];
            s.out.pair = Rows{ s.d[q.x], s.d[q.y], (u16)v, s.job[k].m, 0 };
          }
      __syncthreads();
    }
  __syncthreads();
  if (!t) {
    if (screen && s.pairFlat != ~0u) {                     // a pair by its flat price, on trust
      const u32 bits = 200 + (u32)((u64)s.pairFlat * n / look / 4);
      if (bits < s.out.bits) { s.out.bits = bits; s.out.rows = s.out.pair; }
    }
    out = s.out;
  }
}
// The best two in turn that a cell found, in full, at both sets of prices.
struct Pairs { Found out; Counts counts[2]; Totals totals; u32 flat[2]; Costs ring[2 * CellParts * 65]; };
constexpr size_t PairTrace = (size_t)(Part + Lap + 1) * 2 * sizeof(u16) * 2 * CellParts;       // a cell's
__global__ void k_pairs(Args a, u8 * scratch)
{
  __shared__ Pairs s;
  const u32 i = blockIdx.y, t = threadIdx.x;
  if (a.first + i >= a.total) return;
  const u32 f = a.at(i), at = a.nh[f] + blockIdx.x * Cell;
  if (at >= a.nf[f]) return;
  Found & out = found_at(a, f, blockIdx.x);
  if (!out.pair.d0) return;
  const u32 n = smaller(Cell, a.nf[f] - at);
  const u64 * w = a.frame(f);
  __syncthreads();
  if (!t) { s.out = out; s.flat[0] = s.flat[1] = 0; }
  clear(s.counts[0]); clear(s.counts[1]);
  const Rows q = s.out.pair;
  constexpr u32 Apart = Threads / (2 * CellParts);
  const u32 z = t / Apart, lo = z / 2 * Part;
  if (t % Apart == 0 && lo < n) {
    const u32 k = z % 2, hi = smaller(lo + Part, n), x0 = lo ? lo - Lap : 0;
    u16 * trace = (u16 *)(scratch + ((size_t)i * cells_of(a.segMax, a.S) + blockIdx.x) * PairTrace) + z * (Part + Lap + 1) * 2;
    u32 last;
    atomicAdd(&s.flat[k], row_turns<true>(w, at + x0, hi - x0, q.d0, q.d1, q.m, k != 0, s.ring + z * 65, trace, last));
    // Its copies that begin past the lap, and its literals there.
    Counts & c = s.counts[k];
    const u8 * src = (const u8 *)w + at;
    u32 next = hi, len = 0, x = 0;                         // the copy behind the one at hand: where it begins, its length
    const auto put = [&](u32 end, bool first, u32 y) {     // ...now that what is before it is known
      for (u32 p = max(end, lo); p < next; ++p) bump(&c.lit[src[p]]);
      if (!len || next < lo) return;
      const bool same = y == x && !first;
      count(c, next - end, len, first ? (next ? 2 : 200000) : next > end ? (same ? 1 : 2) : same ? 200000 : 1);
    };
    walk_turns(trace, hi - x0, last, [&](u32 from, u32 l, u32 y) { put(x0 + from + l, false, y); next = x0 + from; len = l; x = y; });
    put(x0, true, 0);
  }
  for (u32 k = 0; k < 2; ++k) {
    const u32 bits = block_bits(s.counts[k], s.totals, n);
    __syncthreads();
    if (!t && bits < s.out.bits) { s.out.bits = bits; s.out.rows = q; s.out.rows.rare = (u8)k; s.out.flat = s.flat[k]; }
  }
  __syncthreads();
  if (!t) out = s.out;
}

// Does what the cells found save enough of the frame to write it again?
__global__ void k_worth(Args a, u32 share)
{
  __shared__ u32 saved;
  const u32 f = blockIdx.x, t = threadIdx.x;
  if (!t) saved = 0;
  __syncthreads();
  if (!t) a.more[f] = 0;
  if (a.bad[f] || !a.nf[f]) return;
  const u32 cells = ceilDiv(a.fresh(f), Cell);
  for (u32 c = Sample / 2 + t * Sample; c < cells; c += Threads * Sample) {
    const Found & q = found_at(a, f, c);
    if (q.rows.d0) atomicAdd(&saved, (q.had - q.bits) / 8 * Sample);
  }
  __syncthreads();
  if (!t && saved && saved >= a.fresh(f) / share) a.more[f] = 1;
}

// ---------------------------------------------------------------- a block's way through its cells
struct Picker {
  Found cell[UnitCells];
  u32 cells, shapes, own[UnitCells];                       // shapes: distinct; own: the cell each is from
  u32 price[UnitCells][UnitCells];                         // of shape h in cell c
  u32 wrong[UnitCells][UnitCells];
  struct { u16 ring; u8 c, h; } job[UnitCells * UnitCells];
  u32 flat[UnitCells * UnitCells];
  u32 jobs, next, room;
  Single single;
  Counts counts; Totals totals;
  Costs ring[RingRoom];
};
static_assert(sizeof(Picker) <= 32768, "keep within Volta shared memory budget");
__global__ void k_pick(Args a)
{
  __shared__ Picker s;
  constexpr u32 Change = 200, Never = 1u << 30;            // what a block of its own costs, about
  const u32 f = a.at(blockIdx.y), u = blockIdx.x, t = threadIdx.x, at = a.nh[f] + u * Unit;
  if (at >= a.nf[f]) return;
  const u32 n = smaller(Unit, a.nf[f] - at), cells = ceilDiv(n, Cell);
  const u64 * w = a.frame(f);
  if (t < cells) s.cell[t] = found_at(a, f, u * UnitCells + t);
  __syncthreads();
  if (!t) {
    u32 shapes = 0;
    for (u32 c = 0; c < cells; ++c) {
      if (!s.cell[c].rows.d0) continue;
      u32 h = 0;
      while (h < shapes && !(s.cell[s.own[h]].rows == s.cell[c].rows)) ++h;
      if (h == shapes) s.own[shapes++] = c;
    }
    s.shapes = shapes; s.cells = cells;
    for (u32 c = 0; c < cells; ++c) for (u32 h = 0; h < shapes; ++h) { s.price[c][h] = Never; s.wrong[c][h] = 0; }
  }
  __syncthreads();
  const u32 shapes = s.shapes;
  if (!shapes) {
    for (u32 c = t; c < cells; c += Threads) found_at(a, f, u * UnitCells + c).pick = None;
    return;
  }
  for (u32 h = 0; h < shapes; ++h) {
    const Rows q = s.cell[s.own[h]].rows;
    for (u32 c = 0; c < cells; ++c) {
      const u32 b = at + c * Cell, bytes = smaller(Cell, at + n - b);
      if (s.cell[c].rows == q || max(q.d0, q.d1) > smaller(b, a.window)) continue;
      if (!q.d1) {
        const u32 bits = price_one(w, b, bytes, q.d0, s.single, s.counts, s.totals);
        if (!t) s.price[c][h] = bits;
      } else {
        u32 wrong = 0;
        for (u32 p = t * 8; p < (bytes & ~7u); p += Threads * 8) {
          const u64 x = gzo::ld64a(w, b + p);
          if (const u32 m = byte_mask(x ^ gzo::ld64a(w, b + p - q.d0)) & byte_mask(x ^ gzo::ld64a(w, b + p - q.d1))) wrong += __popc(m);
        }
        if (wrong) atomicAdd(&s.wrong[c][h], wrong);
      }
    }
  }
  __syncthreads();
  if (!t) {                                                // the turns to be priced: a thread each, as many as the rings hold
    u32 jobs = 0;
    for (u32 h = 0; h < shapes; ++h) {
      const Rows q = s.cell[s.own[h]].rows;
      for (u32 c = 0; c < cells; ++c) {
        const u32 b = at + c * Cell, bytes = smaller(Cell, at + n - b);
        if (s.cell[c].rows == q) { s.price[c][h] = s.cell[c].bits; continue; }
        if (!q.d1 || max(q.d0, q.d1) > smaller(b, a.window) || s.wrong[c][h] > both_limit(bytes, q.width)) continue;
        s.flat[jobs] = 0; s.job[jobs].c = (u8)c; s.job[jobs++].h = (u8)h;
      }
    }
    s.jobs = jobs; s.next = 0;
  }
  __syncthreads();
  for (;;) {
    const u32 first = s.next, jobs = s.jobs;
    __syncthreads();
    if (first >= jobs) break;
    if (!t) {
      u32 k = first, room = 0;
      for (; k < jobs && k - first < Threads / CellParts; ++k) {
        const u32 L = (s.cell[s.own[s.job[k].h]].rows.m + 1u) * CellParts;
        if (room + L > RingRoom) break;
        s.job[k].ring = (u16)room; room += L;
      }
      s.next = k;
    }
    __syncthreads();
    const u32 k = first + t / CellParts, part = t % CellParts;
    if (k < s.next) {
      const auto j = s.job[k];
      const Rows q = s.cell[s.own[j.h]].rows;
      const u32 b = at + j.c * Cell, bytes = smaller(Cell, at + n - b), lo = part * Part, x0 = lo ? lo - Lap : 0;
      u32 last;
      if (lo < bytes)
        atomicAdd(&s.flat[k], row_turns<false>(w, b + x0, smaller(lo + Part, bytes) - x0, q.d0, q.d1, q.m, q.rare,
                                               s.ring + j.ring + part * (q.m + 1), nullptr, last));
    }
    __syncthreads();
  }
  __syncthreads();
  for (u32 k = t; k < s.jobs; k += Threads) {              // its flat price is as far off as where it was found
    const auto j = s.job[k];
    const Found & q = s.cell[s.own[j.h]];
    s.price[j.c][j.h] = (u32)max((int)q.bits + ((int)s.flat[k] - (int)q.flat) / 4, 24);
  }
  __syncthreads();
  if (t) return;
  // The cheapest way through: a change costs what a block does, and what stays in one shape
  // shares its block's codes.  Choice 0 is the parse.
  u32 cost[UnitCells + 1] = {}, to[UnitCells + 1];
  u8 from[UnitCells][UnitCells + 1];
  const auto lowest = [&] { u32 k = 0; for (u32 h = 1; h <= shapes; ++h) if (cost[h] < cost[k]) k = h; return k; };
  for (u32 c = 0; c < cells; ++c) {
    const u32 low = lowest();
    for (u32 h = 0; h <= shapes; ++h) {
      const bool stay = cost[h] <= cost[low] + Change;
      const u32 p = h ? s.price[c][h - 1] : s.cell[c].had;     // (0: no rows there)
      from[c][h] = (u8)(stay ? h : low);
      to[h] = (stay ? cost[h] : cost[low] + Change) + (h && p < Never ? (p > Change ? p - Change : 0) : p);
      if (to[h] > Never) to[h] = Never;
    }
    for (u32 h = 0; h <= shapes; ++h) cost[h] = to[h];
  }
  u32 h = lowest();
  for (u32 c = cells; c--;) {
    found_at(a, f, u * UnitCells + c).pick = h ? s.own[h - 1] : None;
    h = from[c][h];
  }
}

// ---------------------------------------------------------------- the copies, as hits
// Two in turn are laid in stretches of 8 KiB at once, each with Lap bytes of those around it.  A
// stretch's copies go on from the last one's where the two agree on where one begins; or else both
// end between them.
constexpr u32 Stretch = 8u << 10, Stretches = Unit / Stretch;
static_assert(Cell % Stretch == 0);
struct Region { u32 a, b; Rows rows; };                    // [a, b): the cells of one shape, from the unit's start
struct Layer {
  Region region[UnitCells];
  u8 of[UnitCells];
  u32 last[Stretches], from[Stretches + 1];                // from: where each stretch's own copies begin
  u32 begins[Stretches + 1][2][Lap / 32];                  // those that begin in its first Lap bytes: its own, and those of the one before
  u32 got[Unit / 4096];                                    // each segment's copies
  Costs ring[Stretches * 65];
};
static_assert(sizeof(Layer) <= 32768, "keep within Volta shared memory budget");
__device__ __forceinline__ Rows picked(const Args & a, u32 f, u32 cell)
{
  const Found & q = found_at(a, f, cell);
  return q.pick == None ? Rows{} : found_at(a, f, cell / UnitCells * UnitCells + q.pick).rows;
}
__global__ void k_lay(Args a, const Seq * parsed, const Span * spans, u32 perSeg)
{
  __shared__ Layer s;
  const u32 i = blockIdx.y, f = a.at(i), u = blockIdx.x, t = threadIdx.x, h0 = a.nh[f], at = h0 + u * Unit;
  if (!u && !t) a.bad[f] = 0;
  if (at >= a.nf[f]) return;
  const u32 n = smaller(Unit, a.nf[f] - at), cells = ceilDiv(n, Cell), segs = ceilDiv(n, a.S), g0 = u * (Unit / a.S);
  const u64 * w = a.frame(f);
  Seq * hits = a.hit0(i) + (size_t)g0 * a.maxPer;
  if (!t) {
    u32 r = 0;
    for (u32 c = 0; c < cells; ++c) {
      const Rows q = picked(a, f, u * UnitCells + c);
      if (!c || !(s.region[r - 1].rows == q)) s.region[r++] = Region{ c * Cell, 0, q };
      s.region[r - 1].b = smaller((c + 1) * Cell, n);
      s.of[c] = (u8)(r - 1);
    }
  }
  for (u32 k = t; k < (Stretches + 1) * 2 * (Lap / 32); k += Threads) (&s.begins[0][0][0])[k] = 0;
  if (t < segs) s.got[t] = 0;
  __syncthreads();
  const u32 z = t % (Threads / Stretches) ? ~0u : t / (Threads / Stretches);      // a thread's stretch: few to a warp
  const u32 lo = z * Stretch, hi = smaller(lo + Stretch, n), stretches = ceilDiv(n, Stretch);
  u16 * trace = (u16 *)(a.seqs + i * a.room.seqStride) + (size_t)(u * Stretches + z) * (Stretch + 2 * Lap + 1) * 2;
  const Region r = z < stretches ? s.region[s.of[lo / Cell]] : Region{};
  const u32 x0 = lo == r.a ? lo : lo - Lap, x1 = hi == r.b ? hi : smaller(hi + Lap, r.b);
  if (z < stretches) {
    s.from[z] = lo;
    if (r.rows.d1) {
      row_turns<true>(w, at + x0, x1 - x0, r.rows.d0, r.rows.d1, r.rows.m, r.rows.rare, s.ring + z * 65, trace, s.last[z]);
      walk_turns(trace, x1 - x0, s.last[z], [&](u32 from, u32, u32) {
        const u32 p = x0 + from;
        if (p >= hi) s.begins[z + 1][1][(p - hi) / 32] |= 1u << ((p - hi) % 32);
        else if (p >= lo && p < lo + Lap) s.begins[z][0][(p - lo) / 32] |= 1u << ((p - lo) % 32);
      });
    }
  }
  __syncthreads();
  if (z < stretches && lo > r.a && r.rows.d1)
    for (u32 k = 0; k < Lap / 32; ++k)
      if (const u32 both = s.begins[z][0][k] & s.begins[z][1][k]) { s.from[z] = lo + k * 32 + __ffs(both) - 1; break; }
  if (!t) s.from[stretches] = n;
  __syncthreads();
  // The last copy first, from the end of its segment's room.  Those that begin past the stretch go
  // before the next one's own; and two stretches may share a segment.  So the odd ones' own, the
  // even ones' past them, the even ones' own, the odd ones' past them.
  for (u32 turn = 0; turn < 4; ++turn) {
    __syncthreads();
    if (z >= stretches || !r.rows.d1 || (z & 1) != (turn == 0 || turn == 3)) continue;
    const u32 p0 = s.from[z], p1 = hi == r.b ? hi : s.from[z + 1];
    walk_turns(trace, x1 - x0, s.last[z], [&](u32 from, u32 len, u32 x) {
      const u32 p = max(x0 + from, p0), q = smaller(x0 + from + len, p1);
      if (q < p + 3 || (p >= hi) != (turn & 1)) return;
      const u32 k = p / a.S, got = ++s.got[k];
      hits[(size_t)(k + 1) * a.maxPer - got] = Seq{ p % a.S | (q - p) << 16, 0, x ? r.rows.d1 : r.rows.d0 };
    });
  }
  __syncthreads();
  if (t < segs) {
    const u32 lo = at + t * a.S, hi = smaller(lo + a.S, at + n);
    const Region & r = s.region[s.of[(lo - at) / Cell]];
    Seq * h = hits + (size_t)t * a.maxPer;
    u32 matched = 0, count = 0;
    if (r.rows.d1) {
      // Where two stretches meet, the one's last copy and the other's first may be from the same
      // distance: one copy.  Left as two, with no literal between, the second repeats no offset the
      // format can name, a decoder has that distance twice, and the last three are not distinct,
      // as the writer takes them to be: a later repeat copied from elsewhere.  (Found by Codex.)
      Seq last{};
      for (u32 j = a.maxPer - s.got[t]; j < a.maxPer; ++j) {
        const Seq q = h[j];
        const u32 len = q.ll >> 16;
        if (q.off == last.off && hit_pos(q) == hit_end(last)) last.ll += len << 16;
        else {
          if (last.off) h[count++] = last;
          last = Seq{ q.ll, hit_pos(q) - matched, q.off };
        }
        matched += len;
      }
      if (last.off) h[count++] = last;
      a.span(i)[g0 + t].count = count;
    } else if (r.rows.d0) {
      // Where the copy goes on into the next segment, that one's own first hit goes on with it.
      const u32 d = r.rows.d0;
      for (u32 p = lo; p < hi;) {
        const u32 len = gzo::dcount(w, p, p - d, smaller(at + r.b - p, 60000));      // (a hit's length has 16 bits)
        if (len >= 3) { h[count++] = hit(p - lo, len, p - lo - matched, d); matched += len; }
        p += len + 1;
      }
      a.span(i)[g0 + t].count = count;
    }
  }
  // the parse's, where nothing was picked: a segment after another, all threads
  for (u32 k = 0; k < segs; ++k) {
    if (s.region[s.of[k * a.S / Cell]].rows.d0) continue;
    const u32 count = spans[(size_t)f * (a.segMax + 1) + g0 + k].count;
    const Seq * in = parsed + ((size_t)f * a.segMax + g0 + k) * perSeg;
    Seq * h = hits + (size_t)k * a.maxPer;
    for (u32 j = t; j < count; j += Threads) h[j] = in[j];
    if (!t) a.span(i)[g0 + k].count = count;
  }
}

// ---------------------------------------------------------------- the steps
// Every frame of the batch, once its hits are joined: is it worth writing again?
static void find_rows(Args a)
{
  k_find<<<dim3(ceilDiv(cells_of(a.segMax, a.S), Sample), a.nframes), Threads>>>(a, true);
  k_worth<<<a.nframes, Threads>>>(a, RowShare);
}
// A wave of the frames to write again: their hits, and their blocks.
static void lay_rows(const Args & a, u32 count, const Seq * parsed, const Span * spans, u32 perSeg)
{
  const dim3 cells(cells_of(a.segMax, a.S), count), units(ceilDiv(a.segMax * a.S, Unit), count);
  const u32 nseg = count * a.segMax;
  Args p = a;                                              // the parse, to be priced beside them
  p.again = 0; p.hits = (Seq *)parsed; p.spans = (Span *)spans; p.maxPer = perSeg;
  k_find<<<cells, Threads>>>(p, false);
  k_pairs<<<cells, Threads>>>(p, a.bytes);                 // (two for each source byte)
  k_pick<<<units, Threads>>>(a);
  k_lay<<<units, Threads>>>(a, parsed, spans, perSeg);
  k_join<<<(nseg + 127) / 128, 128>>>(a, nseg);
  k_stitch<<<count, Threads>>>(a);
  cut_blocks(a, count);
}
// What a frame takes: its bytes and sequences as gzlv_encode.h's, and hits and spans of its own.
struct AgainRoom {
  Room room;
  u32 perSeg = 0;
  size_t hits = 0, spans = 0, stride = 0;
  void size(size_t F, u32 S, u32 segMax)
  {
    room.steps = (u32)((F + Step - 1) / Step);
    room.blocks = 8 * room.steps;                      // of 1 KiB, at worst
    room.stride = room.bytes();
    room.seqCap = (u32)(F / 3 + 4 * (size_t)room.steps + 4);
    room.seqStride = ((size_t)room.seqCap * 14 + 255) & ~(size_t)255;
    perSeg = S / 3 + 8;                                // copies of 3 bytes, or the parse's
    hits = ((size_t)segMax * perSeg * sizeof(Seq) + 255) & ~(size_t)255;
    spans = ((size_t)(segMax + 1) * sizeof(Span) + 255) & ~(size_t)255;
    stride = room.stride + room.seqStride + hits + spans;
  }
};
static void lay_rows(const Args & a, u32 count, const Seq * parsed, const Span * spans, u32 perSeg);
// a: as encode's, with `total` frames in `list`; bytes: room for r's wave of them.
static void encode_again(Args a, const AgainRoom & r, u8 * bytes, const u32 * list, u32 total)
{
  const Args parsed = a;
  a.again = 1; a.list = list; a.total = total;
  a.room = r.room; a.minKeep = 3; a.maxPer = r.perSeg; a.worth = 0;
  a.bytes = bytes;
  a.seqs = a.bytes + (size_t)r.room.waveFrames * r.room.stride;
  a.hits = (Seq *)(a.seqs + (size_t)r.room.waveFrames * r.room.seqStride);
  a.spans = (Span *)((u8 *)a.hits + (size_t)r.room.waveFrames * r.hits);
  for (a.first = 0; a.first < total; a.first += r.room.waveFrames) {
    const u32 count = std::min(r.room.waveFrames, total - a.first);
    lay_rows(a, count, parsed.hits, parsed.spans, parsed.maxPer);
    write_blocks(a, count);
    CK(cudaGetLastError());
  }
}
}  // namespace gzle
