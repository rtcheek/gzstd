// gzlv_regular.h -- regular data's frames, encoded again on the card (v0.19.12).  Included
// by gzlv.cu, after gzlv_encode.h.
//
// Counters, numeric columns, rows of fields: the parse finds matches a segment at a time and
// prices each on its own, and cannot see that one shape repeated through a whole block costs
// almost nothing.  k_record_runs proposes such shapes, a segment at a time (RecordRun).  Up
// to v0.19.11 the host wrote every frame most of whose bytes they cover, with libzstd,
// several ways, and kept the smallest: ~14 core-seconds a GiB.  Now the card writes the frame
// as any other, its status says what else to try (enum More), and gzlv_encode_more tries it:
//   singles   records copied whole but for one literal byte: one literal, one match, the
//             offset repeated;
//   pairs     rows of two or four matches at two distances in turn, no literals;
//   cuts      the ordinary parse, with a block begun at each long run of one sequence.
// Each is encoded in full, and replaces the frame only where it is smaller.  Ordinary data
// pays nothing: no kernel here runs without a frame that asks for it.
//
// singles and pairs become hits, as the parse's own (k_run_hits), so that gzlv_encode.h's
// kernels do the rest; the segments without a run keep the parse's.  Every copy is compared
// before it is a hit: a run is only a proposal.  Blocks end where a record does
// (k_run_cuts): a record cut in two leaves pieces that spoil the block's one literal or one
// match length.
namespace gzle {

// A run's shape: copies at fixed places in a period, laid from `phase` in the frame.
struct Shape {
  u32 period = 0, phase = 0, copies = 0;      // period 0: the segment has no run
  u32 at[4], len[4], off[4];
  __device__ bool operator==(const Shape & o) const
  {
    if (period != o.period || phase != o.phase || copies != o.copies) return false;
    for (u32 c = 0; c < copies; ++c) if (at[c] != o.at[c] || len[c] != o.len[c] || off[c] != o.off[c]) return false;
    return true;
  }
};
__device__ __forceinline__ Shape shape_of(const Args & a, u32 f, u32 k, u32 which)
{
  Shape s;
  if (k >= a.segMax) return s;
  const RecordRun h = ((const RecordRun *)a.runs)[(size_t)f * a.segMax + k];
  if (which == MORE_SINGLES) {
    if (!h.off) return s;
    s.period = h.width; s.phase = (a.base(f, k) + h.phase) % h.width; s.copies = 1;
    s.at[0] = 1; s.len[0] = h.width - 1; s.off[0] = h.off;
  } else {
    const PairRun r = h.pair;
    if (!r.off) return s;
    // Two rows: copies of m, m, m and what is left.  Any row may be the first of two.
    const u32 w = r.width, m = w / 2, near = (1 + r.extra) * w;
    s.period = 2 * w; s.phase = r.phase; s.copies = 4;
    for (u32 c = 0; c < 4; ++c) {
      s.at[c] = c * m; s.len[c] = c < 3 ? m : 2 * w - 3 * m;
      s.off[c] = (c & 1) != (r.reverse ? 1u : 0u) ? r.off : near;
    }
  }
  return s;
}
// The last start of a period at or before p.  (Runs begin after the first segment.)
__device__ __forceinline__ u32 period_at(const Shape & s, u32 p) { return p - (p + s.period - s.phase) % s.period; }

// Per segment, one warp: the hits of its run -- the copies that begin in it, through its end
// where the next segment goes on with the same run -- or the parse's.
__global__ void k_run_hits(Args a, const Seq * parsed, const Span * spans, u32 perSeg, u32 which)
{
  const u32 i = blockIdx.x / a.segMax, k = blockIdx.x % a.segMax, lane = threadIdx.x;
  const u32 f = a.at(i), n = a.nf[f], lo = a.base(f, k);
  if (!lane && !k) a.bad[f] = 0;
  if (lo >= n) return;
  Span & sp = a.span(i)[k];
  Seq * out = a.hit0(i) + (size_t)k * a.maxPer;
  const Shape s = shape_of(a, f, k, which);
  if (!s.period) {
    const u32 count = spans[(size_t)f * (a.segMax + 1) + k].count;
    const Seq * in = parsed + ((size_t)f * a.segMax + k) * perSeg;
    for (u32 j = lane; j < count; j += 32) out[j] = in[j];
    if (!lane) sp.count = count;
    return;
  }
  const u64 * w = a.frame(f);
  const bool before = k && shape_of(a, f, k - 1, which) == s, after = shape_of(a, f, k + 1, which) == s;
  const u32 hi = min(n, lo + a.S), limit = after ? n : hi;
  u32 count = 0, matched = 0;
  for (u32 first = period_at(s, lo); first < hi; first += 32 * s.period) {
    const u32 p = first + lane * s.period;
    u32 from[4], len[4], got = 0, bytes = 0;
    for (u32 c = 0; c < s.copies; ++c) {
      u32 x = p + s.at[c];
      const u32 y = min(x + s.len[c], limit);
      if (x < lo) { if (before) continue; x = lo; }
      if (x >= hi || y < x + 3 || s.off[c] > x || gzo::dcount(w, x, x - s.off[c], y - x) != y - x) { from[c] = ~0u; continue; }
      from[c] = x; len[c] = y - x;
      ++got; bytes += y - x;
    }
    u32 at = got, ahead = bytes;
    for (u32 step = 1; step < 32; step *= 2) {
      const u32 x = __shfl_up_sync(~0u, at, step), y = __shfl_up_sync(~0u, ahead, step);
      if (lane >= step) { at += x; ahead += y; }
    }
    const u32 all = __shfl_sync(~0u, at, 31), sum = __shfl_sync(~0u, ahead, 31);
    at += count - got; ahead += matched - bytes;
    for (u32 c = 0; c < s.copies; ++c) {
      if (p + s.at[c] < lo && before) continue;
      if (from[c] == ~0u) continue;
      out[at++] = hit(from[c] - lo, len[c], from[c] - lo - ahead, s.off[c]);
      ahead += len[c];
    }
    count += all; matched += sum;
  }
  if (!lane) sp.count = count;
}

// Where the block that begins at b ends: at most Block on, and not inside a record or a
// match, unless one reaches from there back to b.
__device__ u32 run_cut(const Args & a, u32 i, u32 f, u32 b, u32 which)
{
  const u32 to = b + Block, g = (to - a.nh[f]) / a.S, base = a.base(f, g);
  const Shape s = shape_of(a, f, g, which);
  if (s.period) {
    const u32 p = period_at(s, to);
    return p < base && !(shape_of(a, f, g - 1, which) == s) ? base : p;
  }
  const Span * span = a.span(i);
  const Seq * hits = a.hit0(i);
  const u32 nseg = ceilDiv(a.fresh(f), a.S);
  auto left = [&](u32 k) { return span[k].skip != span[k].count; };
  auto chain_end = [&](u32 k) { while (k < nseg && !left(k)) ++k; return span[k].end; };
  auto start = [&](u32 k, u32 j) { return j == span[k].skip ? span[k].start : a.base(f, k) + hit_pos(hits[(size_t)k * a.maxPer + j]); };
  u32 from = to;
  if (span[g].off && chain_end(g) > to) {
    u32 k = g;
    while (k && !left(k - 1)) --k;
    if (k) from = start(k - 1, span[k - 1].count - 1);
  } else if (left(g)) {
    u32 x = span[g].skip, y = span[g].count;           // the hits that begin before `to`
    while (x < y) { const u32 mid = (x + y) / 2; if (start(g, mid) < to) x = mid + 1; else y = mid; }
    if (x > span[g].skip) {
      const u32 end = x == span[g].count ? chain_end(g + 1) : base + hit_end(hits[(size_t)g * a.maxPer + x - 1]);
      if (end > to) from = start(g, x - 1);
    }
  }
  return from > b ? from : to;
}
__global__ void k_run_cuts(Args a, u32 which)
{
  const u32 i = blockIdx.x, f = a.at(i), n = a.nf[f];
  a.nblk[f] = 0;
  if (a.bad[f]) return;
  Coded * blk = a.blocks(i);
  u32 nb = 0, slot = 0;
  const u32 h = a.nh[f];
  for (u32 b = h; b < n; ++nb) {
    // A hit is 3 bytes or more, and a block may split one.
    const u32 end = n - b <= Block ? n : run_cut(a, i, f, b, which), seqAt = (b - h) / 3 + 2 * nb;
    if (nb == a.room.steps || seqAt + (end - b) / 3 + 2 > a.room.seqCap) { a.bad[f] = 1; return; }
    Coded & c = blk[nb];
    c.begin = b; c.litAt = b - h; c.size = end - b; c.slot = slot; c.seqAt = seqAt;
    slot += slots_for(end - b);
    b = end;
  }
  a.nblk[f] = nb;
}

// ---------------------------------------------------------------- cuts at runs of one sequence
// k_gather's blocks, each to be cut in `cuts` + 1; and where it is cut: the sequence, and
// the block's source bytes and literals before it.  They go where the block's bits and FSE
// steps will.
struct Whole { u32 begin, size, litAt, seqAt, nseq, nlit, kind, cuts, slots, index, slot; };
struct Cut { u32 seq, pos, lit; };
constexpr u32 MaxSeq = Block / 3 + 1, Groups = MaxSeq / MinRun + 1;
__device__ __forceinline__ Whole * wholes(const Args & a, u32 i) { return (Whole *)a.bits(i); }
__device__ __forceinline__ Cut * cut_list(const Args & a, u32 i, u32 seqAt) { return (Cut *)a.step(i, 0) + ceilDiv(seqAt, MinRun); }
static_assert(sizeof(Cut) * 2 <= MinRun * 6 && sizeof(Whole) <= Step);
// A run begins at sequence j: none before it is its equal, and MinRun - 1 after it are.
__device__ __forceinline__ bool run_begins(const u64 * v, u32 j, u32 n)
{
  if (!j || j + MinRun > n || v[j] == v[j - 1]) return false;
  for (u32 k = 1; k < MinRun; ++k) if (v[j + k] != v[j]) return false;
  return true;
}
__global__ void k_find_runs(Args a)
{
  __shared__ u32 cut[Groups], pos[Groups], lit[Groups];      // a group of MinRun has one at most
  const u32 i = blockIdx.y, f = a.at(i), b = blockIdx.x, t = threadIdx.x;
  if (a.bad[f] || b >= a.nblk[f]) return;
  const Coded & c = a.blocks(i)[b];
  Whole w{ c.begin, c.size, c.litAt, c.seqAt, c.nseq, c.nlit, c.kind, 0, 0, 0, 0 };
  if (w.kind != Compressed) w.nseq = 0;
  const u64 * v = a.seq(i) + w.seqAt;
  const u32 groups = ceilDiv(w.nseq, MinRun);
  // Each group's cut, the bytes and literals in the group before it (in `at`, `ahead`), and
  // those of the whole group.
  struct Part { u32 pos, lit; };
  __shared__ Part ahead[Groups];
  for (u32 g = t; g < groups; g += Threads) {
    u32 at = ~0u, p = 0, l = 0;
    Part q{};
    for (u32 j = g * MinRun; j < smaller(w.nseq, (g + 1) * MinRun); ++j) {
      if (at == ~0u && run_begins(v, j, w.nseq)) { at = j; q = { p, l }; }
      p += seq_ll(v[j]) + seq_ml3(v[j]) + 3; l += seq_ll(v[j]);
    }
    cut[g] = at; pos[g] = p; lit[g] = l; ahead[g] = q;
  }
  __syncthreads();
  if (t) return;
  Cut * list = cut_list(a, i, w.seqAt);
  u32 p = 0, l = 0, last = 0;
  for (u32 g = 0; g < groups; ++g) {
    if (cut[g] != ~0u) {
      const u32 at = p + ahead[g].pos;
      list[w.cuts++] = { cut[g], at, l + ahead[g].lit };
      w.slots += slots_for(at - last);
      last = at;
    }
    p += pos[g]; l += lit[g];
  }
  w.slots += slots_for(w.size - last);
  wholes(a, i)[b] = w;
}
// The new blocks' places.  Without a cut, or with too many, the frame stays as it is.
__global__ void k_place_runs(Args a)
{
  const u32 i = blockIdx.x, f = a.at(i);
  if (a.bad[f]) return;
  Whole * w = wholes(a, i);
  const u32 nb = a.nblk[f];
  u32 index = 0, slot = 0;
  for (u32 b = 0; b < nb; ++b) {
    w[b].index = index; w[b].slot = slot;
    index += w[b].cuts + 1; slot += w[b].slots;
  }
  if (index == nb || index > a.room.blocks) a.bad[f] = 1;
}
__global__ void k_cut_runs(Args a)
{
  __shared__ u32 own[Threads][3];
  const u32 i = blockIdx.y, f = a.at(i), b = blockIdx.x, t = threadIdx.x;
  if (a.bad[f] || b >= a.nblk[f]) return;
  const Whole w = wholes(a, i)[b];
  const Cut * list = cut_list(a, i, w.seqAt);
  const u64 * v = a.seq(i) + w.seqAt;
  u32 slot = w.slot;
  Cut from = { 0, 0, 0 };
  for (u32 k = 0; k <= w.cuts; ++k) {
    const Cut to = k < w.cuts ? list[k] : Cut{ w.nseq, w.size, w.nlit };
    const u32 count = to.seq - from.seq, each = ceilDiv(count, Threads);
    const u32 lo = from.seq + smaller(count, t * each), hi = smaller(to.seq, lo + each);
    u32 mine[3];
    last_three(v, lo, hi, mine);
    for (u32 j = 0; j < 3; ++j) own[t][j] = mine[j];
    __syncthreads();
    if (!t) {
      u32 reps[3] = { 0, 0, 0 };
      for (u32 j = 0; j < Threads; ++j) advance(own[j], reps);
      Coded & c = a.blocks(i)[w.index + k];
      c.begin = w.begin + from.pos; c.size = to.pos - from.pos;
      c.litAt = w.litAt + from.lit; c.nlit = to.lit - from.lit;
      c.seqAt = w.seqAt + from.seq; c.nseq = count;
      c.slot = slot; c.kind = w.kind; c.same = 0; c.bytes = 4;   // (4: an RLE block's)
      for (u32 j = 0; j < 3; ++j) c.own[j] = reps[j];
    }
    slot += slots_for(to.pos - from.pos);
    from = to;
    __syncthreads();
  }
}
__global__ void k_count_runs(Args a)
{
  const u32 i = blockIdx.x, f = a.at(i);
  if (a.bad[f]) return;
  const Whole w = wholes(a, i)[a.nblk[f] - 1];
  a.nblk[f] = w.index + w.cuts + 1;
}
__global__ void k_ready(Args a) { a.bad[a.at(blockIdx.x)] = 0; }

// What one of the frames takes: its bytes and sequences as gzlv_encode.h's, and hits and
// spans of its own for singles and pairs.
struct RegularRoom {
  Room room;
  u32 perSeg = 0;
  size_t hits = 0, spans = 0, stride = 0;
  void size(size_t F, u32 S, u32 segMax)
  {
    room.steps = (u32)((F + Step - 1) / Step);
    room.blocks = 8 * room.steps;                      // at runs of one sequence: 1 KiB each, at worst
    room.stride = room.bytes();
    room.seqCap = (u32)(F / 3 + 4 * (size_t)room.steps + 4);
    room.seqStride = ((size_t)room.seqCap * 14 + 255) & ~(size_t)255;
    perSeg = S / 3 + 8;                                // copies of 3 bytes, or the parse's
    hits = ((size_t)segMax * perSeg * sizeof(Seq) + 255) & ~(size_t)255;
    spans = ((size_t)(segMax + 1) * sizeof(Span) + 255) & ~(size_t)255;
    stride = room.stride + room.seqStride + hits + spans;
  }
};
// a: as encode's.  lists: for singles, pairs and cuts in turn, counts[] frames.
static void encode_more(Args a, const RegularRoom & r, u8 * bytes, const u32 * list, const u32 (&counts)[3])
{
  a.again = 1;
  a.room = r.room;
  a.bytes = bytes; a.seqs = bytes + (size_t)r.room.waveFrames * r.room.stride;
  for (u32 v = 0; v < 3; list += counts[v++]) {
    Args b = a;
    b.list = list; b.total = counts[v];
    if (v < 2) {
      b.own = 1; b.minKeep = 3; b.maxPer = r.perSeg;
      b.hits = (Seq *)(a.seqs + (size_t)r.room.waveFrames * r.room.seqStride);
      b.spans = (Span *)((u8 *)b.hits + (size_t)r.room.waveFrames * r.hits);
    }
    for (b.first = 0; b.first < b.total; b.first += r.room.waveFrames) {
      const u32 count = std::min(r.room.waveFrames, b.total - b.first);
      dim3 grid(r.room.steps, count);
      if (v < 2) {
        const u32 which = v ? MORE_PAIRS : MORE_SINGLES, nseg = count * a.segMax;
        k_run_hits<<<nseg, 32>>>(b, a.hits, a.spans, a.maxPer, which);
        k_join<<<(nseg + 127) / 128, 128>>>(b, nseg);
        k_stitch<<<count, Threads>>>(b);
        k_run_cuts<<<count, 1>>>(b, which);
        k_gather<<<grid, Threads>>>(b);
      } else {
        k_ready<<<count, 1>>>(b);
        cut_and_gather(b, grid, count);
        k_find_runs<<<grid, Threads>>>(b);
        k_place_runs<<<count, 1>>>(b);
        k_cut_runs<<<grid, Threads>>>(b);
        k_count_runs<<<count, 1>>>(b);
        grid.x = r.room.blocks;
      }
      write_blocks(b, grid, count);
      CK(cudaGetLastError());
    }
  }
}
}  // namespace gzle
