// gzlv_encode.h -- levels 4 to 22 written on the card (v0.19.11).  Included by gzlv.cu,
// after its parses: from a batch's sequences to finished zstd frames in the caller's
// buffers, where before libzstd wrote every frame on the host (~4-5 core-seconds a GB, and
// under --gds-only the input copied back for it).
//
// The steps, per wave of frames, each a kernel:
//   k_tidy     a segment's sequences become hits: absolute, and matches that continue one
//              another joined (one thread a segment);
//   k_join     the same across segments: what the chain before a segment takes of it, and
//              where that chain ends;
//   k_stitch   again for a segment whose neighbour was taken whole, in order;
//   k_whole, k_gather
//              the sequences (17-bit lengths, 28-bit distance) and literals of every 128 KiB;
//   k_find_cuts, k_place, k_cut, k_count
//              the blocks: each 128 KiB cut where the pieces cost less, by their own counts;
//   k_states   the repeat offsets each block starts from;
//   k_encode   a block's sections, with the -3 encoder's coder (gzent.h);
//   k_assemble the frame.
//
// REPEAT OFFSETS ARE THE LAST THREE DISTINCT DISTANCES.  The format's update rules move a
// used offset to the front of the three, so the state before any sequence is the three most
// recent distinct distances before it (then the frame's 1, 4, 8) -- which composes: a block
// needs only the last three distinct of every block before it, and a thread only those of
// the sequences before its own.  One sequence breaks the rule, a match with no literals
// before it at the distance just used: the format has no code for it, it is sent in full,
// and the three then hold it twice.  None is ever written.  Within a block such a match
// continues the one before and is joined to it (k_tidy, k_join; k_lay for rows).  A block's
// first match follows a literal (k_gather gives up the match's first byte for one, cheaper than
// a full offset), but in a frame written again: there it may open the block where its distance
// is not the last one's, and k_states drops the rewrite if the decoder's last is the same yet.
//
// A BLOCK STORED RAW OR RLE LEAVES THE DECODER'S OFFSETS ALONE.  Which are raw is known only
// once they are encoded, so k_states runs again after k_encode, without them, and the few
// blocks whose starting offsets that changed are encoded again.  The first pass calls a
// block raw unless it saves RAW_MARGIN bytes, which new starting offsets rarely cost, so
// the second rarely turns another raw.  Where it does, k_states finds the blocks whose
// starting offsets no longer hold, and the frame goes to the host.
//
// THE HOST STILL WRITES (status GZLV_FRAME_HOST, gzlv_write_frame as before): a frame under
// 64 KiB, and one whose sequences are out of bounds.  A frame with rows in it is written here,
// and then again from those, for the smaller (GZLV_FRAME_MORE, gzlv_rows.h).
//
// NO DEVICE MEMORY OF ITS OWN but a few KB a frame: the parse's sort buffers and match lists
// are dead by now, and hold everything here (Room).
namespace gzle {
using namespace gzenc;
using gzo::Seq;

constexpr u32 Step = 8u << 10;                 // what a frame's room is counted in
constexpr u32 MaxSegs = Block / 4096 + 1;      // a block may start and end inside one
// A block's room for its streams and bits, in slots: one a 256 source bytes, and one more
// for the partial words and closing bits.  Each literal stream gets a quarter of the literal
// space, or all of it in one-stream mode.  The sequence bits get more than the block is worth.
constexpr u32 Slot = 256, StreamSlot = Slot / 4 * HufLog / 32, BitSlot = Slot / 4;
static_assert(StreamSlot * 32 == Slot / 4 * HufLog && StreamSlot >= 8);
__host__ __device__ __forceinline__ u32 slots_for(u32 bytes) { return ceilDiv(bytes, Slot) + 1; }
constexpr u32 RAW_MARGIN = 32;
enum Kind : u32 { Raw = 0, Rle = 1, Compressed = 2 };

// A hit is kept in the parse's own Seq slots: ll = position in the segment | length << 16,
// ml = the segment's literals before it, off = its distance.
__device__ __forceinline__ Seq hit(u32 pos, u32 len, u32 before, u32 off) { return { pos | (len << 16), before, off }; }
__device__ __forceinline__ u32 hit_pos(const Seq & h) { return h.ll & 0xffffu; }
__device__ __forceinline__ u32 hit_end(const Seq & h) { return (h.ll & 0xffffu) + (h.ll >> 16); }

// A segment after k_join and k_stitch: its hits past the first `skip`, the first of them from frame
// position `start`; and the chain that reaches it, a match at distance `off` through frame
// position `end` (at or before the segment's start: none does).
struct Span { u32 count, skip, start, off, end; };

// A sequence: literals (17 bits), match length - 3 (17), distance (28), and the repeat code
// it is sent as (2; 0: the distance in full).
__device__ __forceinline__ u64 pack_seq(u32 ll, u32 ml, u32 off) { return u64(ll) | (u64(ml - 3) << 17) | (u64(off) << 34); }
__device__ __forceinline__ u32 seq_ll(u64 v) { return u32(v) & 0x1ffffu; }
__device__ __forceinline__ u32 seq_ml3(u64 v) { return u32(v >> 17) & 0x1ffffu; }
__device__ __forceinline__ u32 seq_off(u64 v) { return u32(v >> 34) & 0xfffffffu; }
__device__ __forceinline__ u32 seq_value(u64 v) { const u32 r = u32(v >> 62); return r ? r : seq_off(v) + 3; }

// A block: what k_gather found, its states, and its sections' headers (gzent.h's names).
struct Coded {
  u32 begin, size;                // its source bytes, in the frame
  u32 litAt, slot;                // its literals, and the first of its slots
  u32 seqAt, nseq, nlit;
  u32 kind, again, bytes, at;     // bytes: with the block header; at: its place in the frame
  u32 own[3], reps[3];            // its last three distinct distances, and those before it
  u32 stuck;                      // its first sequence has no code (k_encode)
  u32 treeSize, fseSize[3], litSize, litHead, seqHead, seqSize, streams, streamSize[4];
  u8 tree[256], fseHeader[3][128], litHeader[5], seqHeader[4], jumps[6], pad;
};
static_assert(sizeof(Coded) % 4 == 0);

// Pass 0: every block's starting offsets, as if all but the RLE ones come out compressed.
// Pass 1: again, without those that came out raw; a block it changes is encoded again.
// Pass 2: again, to check that changed nothing more; then each block's place and the frame's
// size and status.

struct Room {
  // a frame's bytes: literals, literal streams, sequence bits, blocks.  The blocks before they
  // are cut, and the cuts, go in the bits' and the FSE steps' places, before those are written.
  u32 steps = 0, blocks = 0, waveFrames = 0, seqCap = 0;   // blocks: the most a frame may have
  size_t stride = 0, seqStride = 0;
  __host__ __device__ size_t slots() const { return (size_t)steps * (Step / Slot) + 2 * (size_t)blocks; }
  size_t bytes() const
  {
    return ((size_t)steps * Step + slots() * 4 * (4 * StreamSlot + BitSlot) + blocks * sizeof(Coded) + 255) & ~(size_t)255;
  }
};

struct Args {
  // the batch, as parsed
  // (nf: each frame's length, with the nh bytes of history ahead of what is written.  Every
  // position is the frame's, from its history's start; a segment, step or block index is not.)
  const u64 * src; const size_t * word; const u32 * nf, * nh; u32 nframes;
  const u32 * counts, * offs, * starts;
  Seq * hits;
  u32 S, segMax, maxPer, window, minKeep;
  const uint16_t * cut; u32 cells;           // --max: each 4 KiB's block, its first and end (k_cell_cuts)
  u32 worth;                                 // what cutting a block has to save, in bits (k_find_cuts)
  Span * spans; u32 * bad, * nblk;
  u32 * more; struct Found * found;          // gzlv_rows.h's, one a frame and one a cell
  // this wave
  u32 first; Room room; u8 * bytes, * seqs;
  int oneFrame; u32 wlog;
  u8 * out; size_t outStride; size_t * sizes; int * status;
  // again: frames already written (gzlv_rows.h), `total` of them, named in `list`; one replaces the
  // frame only where it is smaller, and the hits and spans are the wave's, not the batch's.
  const u32 * list; u32 total, again;

  __device__ const u64 * frame(u32 f) const { return src + word[f]; }
  __device__ u32 base(u32 f, u32 k) const { return nh[f] + k * S; }      // where segment k begins
  __device__ u32 fresh(u32 f) const { return nf[f] - nh[f]; }            // the bytes to write
  // The frame header leaves the window out where it is the frame's own bytes.
  __device__ bool single(u32 f) const { return !nh[f] && nf[f] <= 1u << wlog; }
  // i: the frame's place in the wave
  __device__ u32 at(u32 i) const { return list ? list[first + i] : first + i; }
  __device__ Seq * hit0(u32 i) const { return hits + (size_t)(again ? i : at(i)) * segMax * maxPer; }
  __device__ Span * span(u32 i) const { return spans + (size_t)(again ? i : at(i)) * (segMax + 1); }
  __device__ u8 * lits(u32 i) const { return bytes + i * room.stride; }
  __device__ u32 * stream(u32 i) const { return (u32 *)(lits(i) + (size_t)room.steps * Step); }
  __device__ u32 * bits(u32 i) const { return stream(i) + room.slots() * 4 * StreamSlot; }
  __device__ Coded * blocks(u32 i) const { return (Coded *)(bits(i) + room.slots() * BitSlot); }
  __device__ u64 * seq(u32 i) const { return (u64 *)(seqs + i * room.seqStride); }
  __device__ u16 * step(u32 i, u32 which) const { return (u16 *)(seq(i) + room.seqCap) + (size_t)which * room.seqCap; }
};

// ---------------------------------------------------------------- the sequences, as hits
// A match of `len` bytes at distance `off` goes on where a chain at distance `chain` ends.
// Does the chain's distance copy it too?  Only its first max(off, chain) bytes need
// comparing: past those, byte p equals p - off, that equals p - off - chain (already shown),
// and so does p - chain, being the match's own.
__device__ __forceinline__ u32 joined_len(u32 len, u32 off, u32 chain) { return min(len, max(off, chain)); }
__global__ void k_tidy(Args a)
{
  const u32 g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= a.nframes * a.segMax) return;
  // (a.first is 0, and no list: every frame of the batch)
  const u32 f = g / a.segMax, k = g % a.segMax, base = a.base(f, k), n = a.nf[f], c = a.counts[g];
  Span & sp = a.span(f)[k];
  sp.count = 0;
  if (base >= n || !c) return;
  if (c > a.maxPer) { a.bad[f] = 1; return; }
  const u64 * w = a.frame(f);
  Seq * h = a.hits + (size_t)g * a.maxPer;
  // The hit being built, [from, end) at distance off with `before` literals ahead of it.
  // Hits are written over the sequences read: never ahead of them.
  u32 at = a.starts ? a.starts[g] : base, o = 0, lits = 0, from = 0, end = base, before = 0, off = 0;
  for (u32 i = 0; i < c; ++i) {
    const Seq q = h[i];
    if (at > n || q.ll > n - at || q.ml > n - at - q.ll) { a.bad[f] = 1; return; }
    const u32 s = at + q.ll, e = s + q.ml;
    at = e;
    if (q.ml < a.minKeep) continue;
    if (!q.off || q.off > s || q.off > a.window || s < base || s - base >= a.S || e - base > 0xffffu) {
      a.bad[f] = 1;
      return;
    }
    if (off && s == end) {
      const u32 len = joined_len(q.ml, q.off, off);
      if (q.off == off || gzo::dcount(w, s, s - off, len) == len) { end = e; continue; }
    }
    if (off) h[o++] = hit(from - base, end - from, before, off);
    lits += s - end;
    from = s; end = e; before = lits; off = q.off;
  }
  if (off) h[o++] = hit(from - base, end - from, before, off);
  sp.count = o;
}

// A chain: matches joined end to end, copied at distance off (0: none yet) through `end`.
struct Chain { u32 off, end; };
// Segment k's leading hits against the chain before it: those it covers, or leaves less than
// a match of, are dropped; those that go on where it ends, and that its distance copies too,
// join it.  True when done: `out` is its span and c the chain after it.  False (Ask only):
// one thread should not compare what comes next, and the block is to find how far the
// chain's distance copies (j.reach) and take the hits within that; then call again.
struct Join { u32 idx, reach; };           // hits taken; reach 0: not known
// strict: only a hit at the chain's own distance joins it (gzlv_rows.h).
template<bool Ask, class Load>
__device__ __forceinline__ bool join_segment(const Args & a, const u64 * w, u32 base, u32 count, const Load & load,
                                             Chain & c, Join & j, Span & out, bool strict)
{
  u32 start = 0;
  while (j.idx < count) {
    const Seq h = load(j.idx);
    const u32 to = base + hit_end(h);
    start = base + hit_pos(h);
    if (start < c.end) start = c.end;
    if (to < start + a.minKeep) { ++j.idx; continue; }
    if (!c.off || start != c.end) break;
    if (h.off != c.off) {
      if (strict) break;
      if (j.reach) {
        if (to > j.reach) break;
      } else {
        const u32 len = joined_len(to - start, h.off, c.off);
        if (Ask && (len > 64 || j.idx + 1 < count)) return false;
        if (gzo::dcount(w, start, start - c.off, len) != len) break;
      }
    }
    c.end = to;
    ++j.idx;
  }
  out = { count, j.idx, start, c.off, c.end };
  if (j.idx < count) { const Seq l = load(count - 1); c = { l.off, base + hit_end(l) }; }
  return true;
}
// Every segment, as if the chain before it were the last hit of the one before.  It is,
// unless that segment has none left of its own: then k_stitch goes over this one again.
__global__ void k_join(Args a, u32 nseg)
{
  const u32 g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= nseg) return;
  const u32 i = g / a.segMax, k = g % a.segMax;
  const u32 f = a.at(i);
  if (a.bad[f] || a.base(f, k) >= a.nf[f]) return;
  Span & sp = a.span(i)[k];
  const Seq * h = a.hit0(i) + (size_t)k * a.maxPer;
  Chain c{};
  if (k)
    if (const u32 before = a.span(i)[k - 1].count) {
      const Seq l = h[(int)before - 1 - (int)a.maxPer];
      c = { l.off, a.base(f, k - 1) + hit_end(l) };
    }
  Join j{};
  Span out;
  join_segment<false>(a, a.frame(f), a.base(f, k), sp.count, [&](u32 i) { return h[i]; }, c, j, out, a.again);
  // `count` is what the neighbour reads: this leaves it as it was.
  sp.skip = out.skip; sp.start = out.start; sp.off = out.off; sp.end = out.end;
}
// The segments whose neighbour before has nothing left, in order.
struct Edge { Seq first, last; };
__global__ void k_stitch(Args a)
{
  __shared__ Edge edge[Threads];
  __shared__ Span span[Threads + 1];      // [0]: the segment before this tile
  __shared__ Join join;
  __shared__ Chain chain;
  __shared__ u32 at, stop;
  __shared__ __align__(16) u32 todo[Threads / 32];   // read in one load, which must not reach `stop`
  const u32 i = blockIdx.x, t = threadIdx.x;
  if (a.first + i >= a.total) return;
  const u32 f = a.at(i), n = a.nf[f];
  if (!n || a.bad[f]) return;
  const u64 * w = a.frame(f);
  const u32 nseg = ceilDiv(a.fresh(f), a.S);
  const Seq * hits = a.hit0(i);
  Span * all = a.span(i);
  if (!t) span[0] = { 1, 0, 0, 0, 0 };   // no chain before the frame: segment 0 stands
  __syncthreads();
  for (u32 first = 0; first < nseg; first += Threads) {
    const u32 m = smaller(Threads, nseg - first), k = first + t;
    if (t < Threads / 32) todo[t] = 0;
    if (t < m) span[t + 1] = all[k];
    if (!t) { at = 0; join = {}; }
    __syncthreads();
    // Those to go over, as far as k_join's spans say: going over one can only take more of
    // it, and leave its own neighbour to do as well (thread 0 sees to that one).
    if (t < m && span[t].skip == span[t].count) {
      atomicOr(&todo[t / 32], 1u << (t % 32));
      if (const u32 c = span[t + 1].count) {
        const Seq * h = hits + (size_t)k * a.maxPer;
        edge[t] = { h[0], h[c - 1] };
      }
    }
    __syncthreads();
    if (todo[0] | todo[1] | todo[2] | todo[3]) {
      for (;;) {
        if (!t) {
          stop = ~0u;
          while (at < m) {
            // the next to go over, `at` itself where its comparison has just been made
            if (!join.reach) {
              if (span[at].skip != span[at].count) {
                const u32 rest = todo[at / 32] >> (at % 32);
                if (!rest) { at = (at / 32 + 1) * 32; continue; }
                at += __ffs(rest) - 1;
                if (span[at].skip != span[at].count) { ++at; continue; }
              }
              chain = { span[at].off, span[at].end };
              join.idx = 0;
            }
            const u32 count = span[at + 1].count, g = first + at;
            const bool seen = todo[at / 32] >> (at % 32) & 1;
            auto load = [&](u32 i) {
              return seen && !i ? edge[at].first : seen && i + 1 == count ? edge[at].last : hits[(size_t)g * a.maxPer + i];
            };
            Chain c = chain;
            Join take = join;
            Span out;
            const bool done = join_segment<true>(a, w, a.base(f, g), count, load, c, take, out, a.again);
            chain = c; join = take;
            if (!done) { stop = a.base(f, g) + hit_end(load(count - 1)); break; }
            span[at + 1] = out;
            join.reach = 0;
            ++at;
          }
        }
        __syncthreads();
        if (at >= m) break;
        // How far does the chain's distance copy, at most through the segment's last hit?
        const u32 from = chain.end, off = chain.off, to = stop, idx = join.idx, count = span[at + 1].count;
        __syncthreads();
        // (Four words a thread, so a segment's hits are one or two rounds.  The words past
        // `to` can only stop it further on: stop starts there.)
        for (u32 i = from + 32 * t; i < to; i += 32 * Threads) {
          u64 x[4];
          for (u32 j = 0; j < 4; ++j) x[j] = i + 8 * j < to ? gzo::ld64a(w, i + 8 * j) ^ gzo::ld64a(w, i + 8 * j - off) : 0;
          u32 j = 0;
          while (j < 4 && !x[j]) ++j;
          if (j < 4) { atomicMin(&stop, i + 8 * j + ((u32)__ffsll((long long)x[j]) - 1) / 8); break; }
          if (*(volatile u32 *)&stop < i) break;
        }
        __syncthreads();
        // Its hits, one after another, that end by there: take them up to the first that
        // does not follow on.
        const u32 reach = stop, base = a.base(f, first + at);
        const Seq * h = hits + (size_t)(first + at) * a.maxPer;
        __syncthreads();
        if (!t) stop = count;
        __syncthreads();
        for (u32 i = idx + t; i < count; i += Threads) {
          const u32 ahead = i == idx ? from : base + hit_end(h[i - 1]);
          const u32 start = base + hit_pos(h[i]);
          if ((i == idx ? max(start, from) : start) != ahead || base + hit_end(h[i]) > reach) { atomicMin(&stop, i); break; }
          if (*(volatile u32 *)&stop < i) break;
        }
        __syncthreads();
        if (!t) {
          if (stop > idx) chain.end = base + hit_end(h[stop - 1]);
          join.idx = stop; join.reach = max(reach, 1u);
        }
        __syncthreads();
      }
      if (t < m) all[k] = span[t + 1];
    }
    __syncthreads();
    if (!t) span[0] = span[m];
    __syncthreads();
  }
  if (t) return;
  // Past the last segment: the chain the frame ends with.
  Span end = { 0, 0, 0, span[0].off, span[0].end };
  if (span[0].skip < span[0].count) {
    const Seq l = hits[(size_t)(nseg - 1) * a.maxPer + span[0].count - 1];
    end.off = l.off; end.end = a.base(f, nseg - 1) + hit_end(l);
  }
  all[nseg] = end;
}

// ---------------------------------------------------------------- a frame's blocks, before they are cut
__global__ void k_whole(Args a, u32 count)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const u32 f = a.at(i);
  a.nblk[f] = 0;
  if (!a.nf[f] || a.bad[f]) return;
  const u32 n = a.fresh(f), seq0 = a.offs[(size_t)f * a.segMax];
  Coded * blk = a.blocks(i);
  u32 nb = 0, slot = 0;
  for (u32 pos = 0; pos < n; pos += Block, ++nb) {
    Coded & b = blk[nb];
    b.begin = a.nh[f] + pos; b.litAt = pos; b.size = smaller(Block, n - pos); b.slot = slot;
    // Room for its sequences: 3 bytes or more each, or as many as its segments parsed; and one
    // more, the piece of a match from before it.
    b.seqAt = (a.again ? pos / 3 : a.offs[(size_t)f * a.segMax + pos / a.S] - seq0) + 2 * nb;
    slot += slots_for(b.size);
  }
  if ((a.again ? n / 3 : a.offs[(size_t)(f + 1) * a.segMax] - seq0) + 2 * nb > a.room.seqCap) { a.bad[f] = 1; return; }
  a.nblk[f] = nb;
}

// ---------------------------------------------------------------- a block's sequences and literals
// A segment's part of a block: hits [first, first + num), the first from `start`, the last
// through `end`, `prev` the end of the match before them (all from the block's start); its
// first sequence's index; and what to add to a hit's `before` for the block's literals
// ahead of it.
struct Run { u32 first, num, start, end, prev, seq, lits; };
struct Gather {
  Span span[MaxSegs + 1];         // the block's, and the one after
  Seq head[MaxSegs], tail[MaxSegs];
  Run run[MaxSegs];
  u32 inFrom, inTo, inOff;      // the piece of a match from before the block (inOff 0: none)
  u32 nseq, nlit, done;         // done: the end of the last match
  u32 own[Threads][3];
};
// Thread 0's: which hits the block sends, and with what ends.  A block begins
// where one of its cuts is: anywhere.
__device__ void plan_block(const Args & a, const Seq * hits, u32 h0, u32 b0, u32 b1, u32 n, Gather & s)
{
  const u32 g0 = (b0 - h0) / a.S, segs = ceilDiv(b1 - h0, a.S) - g0;      // h0: where segment 0 begins
  u32 done = b0, matched = 0, nseq = 0;
  // A piece [from, to) of a match, inside the block, and with a literal before it where it
  // is the block's first (opens: it needs none).  False: too short, its bytes are literals.
  auto fits = [&](u32 & from, u32 & to, bool opens) {
    if (to > b1) to = b1;
    if (!nseq && from == b0 && !opens) ++from;
    return to >= from + 3;
  };
  // The end of the chain that reaches segment k (block-relative) from before it: through
  // every segment it takes whole.
  auto chain_end = [&](u32 k) {
    while (k < segs && s.span[k].skip == s.span[k].count) ++k;
    return s.span[k].end;
  };
  s.inOff = 0;
  auto inbound = [&](u32 to, u32 off) {
    u32 from = b0;
    if (!fits(from, to, false)) return;
    s.inFrom = from - b0; s.inTo = to - b0; s.inOff = off;
    nseq = 1; matched = to - from; done = to;
  };
  if (s.span[0].off) { const u32 to = chain_end(0); if (to > b0) inbound(to, s.span[0].off); }
  for (u32 k = 0; k < segs; ++k) {
    const Span & sp = s.span[k];
    Run & r = s.run[k];
    r.num = 0;
    if (sp.skip == sp.count) continue;
    const u32 base = h0 + (g0 + k) * a.S;
    const Seq * h = hits + (size_t)(g0 + k) * a.maxPer;
    auto load = [&](u32 i) { return i == 0 ? s.head[k] : i + 1 == sp.count ? s.tail[k] : h[i]; };
    auto start = [&](u32 i, const Seq & q) { return i == sp.skip ? sp.start : base + hit_pos(q); };
    auto stop = [&](u32 i, const Seq & q) { return i + 1 == sp.count ? chain_end(k + 1) : base + hit_end(q); };
    u32 i0 = sp.skip, i1 = sp.count, from = 0, to = 0;
    Seq q{};
    if (base < b0) {                                 // past the hits that end before the block
      for (u32 hi = i1; i0 < hi; ) {
        const u32 mid = (i0 + hi) / 2;
        if (stop(mid, load(mid)) > b0) hi = mid; else i0 = mid + 1;
      }
      if (i0 < i1) {
        q = load(i0);
        if (start(i0, q) < b0) { inbound(stop(i0, q), q.off); ++i0; }
      }
    }
    if (b1 < n && base + a.S > b1) {                 // and those that begin after it
      u32 lo = i0;
      for (u32 hi = i1; lo < hi; ) {
        const u32 mid = (lo + hi) / 2;
        if (start(mid, load(mid)) >= b1) hi = mid; else lo = mid + 1;
      }
      i1 = lo;
    }
    for (; i0 < i1; ++i0) {
      q = load(i0);
      from = start(i0, q);
      to = stop(i0, q);
      const bool opens = a.again && from == b0 && !nseq && q.off != (i0 > sp.skip ? load(i0 - 1).off : sp.off);
      if (fits(from, to, opens)) break;
    }
    if (i0 >= i1) continue;
    r.first = i0; r.start = from - b0; r.prev = done - b0; r.seq = nseq;
    r.lits = (from - b0) - matched - q.ml;
    u32 ahead = q.ml + r.lits;                       // the block's literals before the last hit
    if (i1 - i0 > 1) {
      const Seq l = load(i1 - 1);
      u32 lf = base + hit_pos(l), lt = stop(i1 - 1, l);
      if (lt > b1) lt = b1;
      if (lt >= lf + 3) { to = lt; ahead = l.ml + r.lits; }
      else if (--i1 - i0 > 1) {                      // the block's end left too little of it
        const Seq p = load(i1 - 1);
        to = base + hit_end(p); ahead = p.ml + r.lits;
      }
    }
    r.num = i1 - i0; r.end = to - b0;
    nseq += r.num; done = to; matched = (to - b0) - ahead;
  }
  s.nseq = nseq; s.nlit = (b1 - b0) - matched; s.done = done - b0;
}
// The last three distinct distances of sequences [lo, hi), the latest first; zeros past them.
__device__ __forceinline__ void last_three(const u64 * v, u32 lo, u32 hi, u32 (&own)[3])
{
  own[0] = own[1] = own[2] = 0;
  u32 got = 0;
  while (hi > lo && got < 3) {
    const u32 d = seq_off(v[--hi]);
    if (d != own[0] && d != own[1]) own[got++] = d;
  }
}
// The offsets after a stretch that used `own`, from `reps` before it.  A zero in reps is an
// offset not known (a segment of one frame): it matches nothing, and stays last.
__device__ __forceinline__ void advance(const u32 (&own)[3], u32 (&reps)[3])
{
  u32 r[3] = { own[0], own[1], own[2] }, got = (own[0] != 0) + (own[1] != 0) + (own[2] != 0);
  for (u32 j = 0; j < 3 && got < 3; ++j)
    if (reps[j] && reps[j] != r[0] && reps[j] != r[1]) r[got++] = reps[j];
  for (u32 j = 0; j < 3; ++j) reps[j] = r[j];
}
__global__ void k_gather(Args a)
{
  __shared__ Gather s;
  const u32 i = blockIdx.y, f = a.at(i), t = threadIdx.x, lane = t % 32;
  if (a.bad[f] || blockIdx.x >= a.nblk[f]) return;
  Coded & c = a.blocks(i)[blockIdx.x];
  const u32 b0 = c.begin, n = c.size, h0 = a.nh[f], g0 = (b0 - h0) / a.S, segs = ceilDiv(b0 - h0 + n, a.S) - g0;
  const u8 * src = (const u8 *)a.frame(f) + b0;
  const Seq * hits = a.hit0(i);
  if (constantBlock(src, n)) {
    if (!t) {
      c.kind = Rle; c.bytes = 4; c.nseq = c.nlit = 0;
      for (u32 j = 0; j < 3; ++j) c.own[j] = 0;
    }
    return;
  }
  const Span * span = a.span(i) + g0;
  if (t <= segs) s.span[t] = span[t];
  if (t < 2 * segs) {
    const u32 k = t / 2, count = span[k].count;
    if (count) (t & 1 ? s.tail : s.head)[k] = hits[(size_t)(g0 + k) * a.maxPer + (t & 1 ? count - 1 : 0)];
  }
  __syncthreads();
  if (!t) plan_block(a, hits, h0, b0, b0 + n, a.nf[f], s);
  __syncthreads();
  u64 * seq = a.seq(i) + c.seqAt;
  u8 * lit = a.lits(i) + c.litAt;
  if (!t && s.inOff) {
    seq[0] = pack_seq(s.inFrom, s.inTo - s.inFrom, s.inOff);
    if (s.inFrom) lit[0] = src[0];
  }
  for (u32 k = t / 32; k < segs; k += Threads / 32) {
    if (!s.run[k].num) continue;               // its other fields are not set
    const Run r = s.run[k];
    const Seq * h = hits + (size_t)(g0 + k) * a.maxPer + r.first;
    const u32 base = h0 + (g0 + k) * a.S - b0;      // a hit's place in the block, modulo 2^32
    for (u32 row = 0; row < r.num; row += 32) {
      const u32 j = row + lane;
      u32 ll = 0, from = 0, to = 0;
      if (j < r.num) {
        const Seq q = h[j];
        const u32 at = j ? base + hit_pos(q) : r.start;
        const u32 end = j + 1 == r.num ? r.end : base + hit_end(q);
        from = j ? base + hit_end(h[j - 1]) : r.prev;
        ll = at - from;
        to = q.ml + r.lits - ll;
        seq[r.seq + j] = pack_seq(ll, end - at, q.off);
        if (ll <= 32) for (u32 z = 0; z < ll; ++z) lit[to + z] = src[from + z];
      }
      // a long run of literals: the warp's lanes together
      for (u32 rest = __ballot_sync(~0u, ll > 32); rest; rest &= rest - 1) {
        const u32 p = __ffs(rest) - 1, L = __shfl_sync(~0u, ll, p), F = __shfl_sync(~0u, from, p), T = __shfl_sync(~0u, to, p);
        for (u32 z = lane; z < L; z += 32) lit[T + z] = src[F + z];
      }
    }
  }
  const u32 nseq = s.nseq, tail = n - s.done;
  copyBytes(lit + s.nlit - tail, src + s.done, tail);
  __syncthreads();
  const u32 each = ceilDiv(nseq, Threads), lo = smaller(nseq, t * each), hi = smaller(nseq, lo + each);
  u32 own[3];
  last_three(seq, lo, hi, own);
  for (u32 j = 0; j < 3; ++j) s.own[t][j] = own[j];
  __syncthreads();
  if (t) return;
  u32 reps[3] = { 0, 0, 0 };
  for (u32 k = 0; k < Threads; ++k) advance(s.own[k], reps);
  for (u32 j = 0; j < 3; ++j) c.own[j] = reps[j];
  c.nseq = nseq; c.nlit = s.nlit; c.kind = Compressed;
}

// ---------------------------------------------------------------- where a block is worth cutting
// k_gather's blocks of 128 KiB, each cut where its literals or codes change enough to be worth
// tables of their own: by what the pieces cost, from atoms of 4 KiB (1 KiB where the frame is
// written again), joined by twos as long as that is cheaper, then each with the one before it.
// (v0.19.19; until then where zstd 1.6.0's pre-splitter cuts, by 8 KiB, from byte counts alone.)
//
// PRICES ARE INTEGERS, so that every card cuts alike and writes the same bytes.
struct Counts { u32 lit[256], len[36 + 53 + 32]; };        // literals; and the codes of LL, ML and OF
constexpr u32 AtML = 36, AtOF = 36 + 53;

// log2 in 1/4096, to 0.01 bits.
__device__ __forceinline__ u32 lg(u32 v)
{
  const u32 h = high(v), f = h > 12 ? (v >> (h - 12)) & 4095 : (v << (12 - h)) & 4095;
  return (h << 12) + f + ((f * (4096 - f) >> 12) * 1419 >> 12);
}
struct Totals { u32 n[2], used[4], clg[4], extra; };
// What a block with these counts takes, in bits, its header with it: its literals raw, all one
// or Huffman coded; each kind of code all one, by a table of its own, or at worst by the
// format's.  All threads.
__device__ u32 block_bits(const Counts & c, Totals & z, u32 bytes)
{
  const u32 t = threadIdx.x;
  __syncthreads();
  if (!t) z = Totals{};
  __syncthreads();
  for (u32 j = t; j < 256 + AtOF + 32; j += Threads) {
    const u32 k = j < 256 ? c.lit[j] : c.len[j - 256];
    if (!k) continue;
    const u32 i = j - 256, which = j < 256 ? 0 : i < AtML ? 1 : i < AtOF ? 2 : 3;
    atomicAdd(&z.used[which], 1u);
    atomicAdd(&z.clg[which], (u32)(k * (u64)lg(k) >> 3));
    if (which < 2) atomicAdd(&z.n[which], k);
    const u32 x = !which ? 0 : which == 3 ? i - AtOF : which == 1 ? gzo::c_LLbits[i] : gzo::c_MLbits[i - AtML];
    if (x) atomicAdd(&z.extra, x * k);
  }
  __syncthreads();
  const u32 lits = z.n[0], ns = z.n[1], head = lits < 32 ? 8 : lits < 4096 ? 16 : 24;
  const auto entropy = [&](u32 n, u32 clg) { const u32 all = (u32)(n * (u64)lg(n) >> 3); return all > clg ? (all - clg) >> 9 : 0; };
  u32 bits = 24 + (ns < 128 ? 8 : ns < 0x7f00 ? 16 : 24);
  if (z.used[0] == 1) bits += head + 8;
  else if (lits) {
    const u32 h = entropy(lits, z.clg[0]);
    bits += smaller(lits * 8 + head, max(h + h / 170, lits) + z.used[0] * 3 + 64);
  }
  if (ns) {
    bits += 8 + z.extra;
    for (u32 k = 1; k < 4; ++k) bits += z.used[k] == 1 ? 8 : smaller(entropy(ns, z.clg[k]) + z.used[k] * 5 + 12, ns * 6);
  }
  return smaller(bytes * 8 + 24, bits);
}
__device__ __forceinline__ void clear(Counts & c)
{
  __syncthreads();
  for (u32 j = threadIdx.x; j < sizeof(Counts) / 4; j += Threads) ((u32 *)&c)[j] = 0;
  __syncthreads();
}
// One copy of len bytes behind ll literals; value: what its distance is sent as (1 to 3: a repeat).
__device__ __forceinline__ void count(Counts & c, u32 ll, u32 len, u32 value)
{
  bump(&c.len[lengthSymbol(ll, false) & 63]);
  bump(&c.len[AtML + (lengthSymbol(len - 3, true) & 63)]);
  bump(&c.len[AtOF + high(value)]);
}

constexpr u32 MinAtom = 1u << 10, Atoms = Block / MinAtom, Group = 64, Groups = (Block / 3 + 1) / Group + 1;
// A block as gathered, to be cut in `cuts` + 1; and a cut: the block's sequences, source bytes
// and literals before it, and of the literals of the sequence it falls in, those before it.
struct Whole { u32 begin, size, litAt, seqAt, nseq, nlit, kind, cuts, slots, index, slot; };
struct Cut { u32 seq, pos, lit, skip; };
// They go where the block's bits and FSE steps will.
__device__ __forceinline__ Whole * wholes(const Args & a, u32 i) { return (Whole *)a.bits(i); }
struct Cutter {
  Counts held[8], now; Totals totals;                      // held: the left half waiting at each size
  u32 pos[Groups], lit[Groups];                            // of each group of sequences; then those before it
  Cut atom[Atoms + 1];
  u32 cost[8], bits, pieces;                               // cost: of what is held, cut as it is best
  u8 whole[2 * Atoms], piece[Atoms + 1];                   // whole, a heap: that stretch stays in one
};
static_assert(sizeof(Cutter) <= 32768, "keep within Volta shared memory budget");
__device__ __forceinline__ Cut * cut_list(const Args & a, u32 i, const Whole & w) { return (Cut *)a.step(i, 0) + w.litAt / MinAtom; }
// What sequence j's distance would be sent as, from the few before it in its block.
__device__ __forceinline__ u32 likely_value(const u64 * v, u32 j)
{
  const u32 d = seq_off(v[j]), last = j < 8 ? 0 : j - 8, none = seq_ll(v[j]) ? 0 : 1;
  u32 a = 0, b = 0;
  for (u32 k = j; k-- > last;) {
    const u32 x = seq_off(v[k]);
    if (x == a || x == b) continue;
    if (x == d) return (!a ? 1 : !b ? 2 : 3) - none + (none && !a);
    if (!a) a = x; else if (!b) b = x; else break;
  }
  return d + 3;
}
__device__ void count_stretch(const u64 * v, const u8 * lit, const Cut & from, const Cut & to, Counts & c)
{
  clear(c);
  const u32 t = threadIdx.x;
  for (u32 j = from.seq + t; j < to.seq; j += Threads)
    count(c, seq_ll(v[j]) - (j == from.seq ? from.skip : 0), seq_ml3(v[j]) + 3, likely_value(v, j));
  for (u32 j = from.lit + t; j < to.lit; j += Threads) bump(&c.lit[lit[j]]);
}
__device__ __forceinline__ void add(Counts & to, const Counts & a, const Counts & b)
{
  __syncthreads();
  for (u32 j = threadIdx.x; j < sizeof(Counts) / 4; j += Threads) ((u32 *)&to)[j] = ((const u32 *)&a)[j] + ((const u32 *)&b)[j];
  __syncthreads();
}
template<u32 Atom>
__global__ void k_find_cuts(Args a)
{
  __shared__ Cutter s;
  // At the lazy levels a cut has to save 250 bits: a block takes its reader time too.  MEASURED
  // at -9, 512 MB of system files, against 0: 0.02% larger, decoded 2% faster.
  const u32 worth = a.worth;
  const u32 i = blockIdx.y, f = a.at(i), b = blockIdx.x, t = threadIdx.x;
  if (a.bad[f] || b >= a.nblk[f]) return;
  const Coded & c = a.blocks(i)[b];
  Whole w{ c.begin, c.size, c.litAt, c.seqAt, c.nseq, c.nlit, c.kind, 0, 0, 0, 0 };
  if (w.kind != Compressed) w.nseq = 0;
  const u64 * v = a.seq(i) + w.seqAt;
  const u8 * lit = a.lits(i) + w.litAt;
  Cut * list = cut_list(a, i, w);
  if (w.kind == Compressed && w.size > 2 * Atom) {
    const u32 groups = ceilDiv(w.nseq, Group);
    for (u32 g = t; g < groups; g += Threads) {
      u32 p = 0, l = 0;
      for (u32 j = g * Group; j < smaller(w.nseq, (g + 1) * Group); ++j) { p += seq_ll(v[j]) + seq_ml3(v[j]) + 3; l += seq_ll(v[j]); }
      s.pos[g] = p; s.lit[g] = l;
    }
    const Cut end = { w.nseq, w.size, w.nlit, 0 };
    for (u32 k = t; k <= Atoms; k += Threads) s.atom[k] = !k ? Cut{ 0, 0, 0, 0 } : k * Atom < w.size ? Cut{ ~0u, 0, 0, 0 } : end;
    __syncthreads();
    if (!t) {
      u32 p = 0, l = 0;
      for (u32 g = 0; g < groups; ++g) { const u32 x = s.pos[g], y = s.lit[g]; s.pos[g] = p; s.lit[g] = l; p += x; l += y; }
    }
    __syncthreads();
    // An atom begins inside a run of literals, or else with the next sequence: not between a
    // sequence's literals and its match.  A block that opens with a match, no literal before it,
    // has no code for it if the last block comes out raw and the decoder's last distance is that.  So
    // only where the frame is written already; else at the next sequence that has a literal.
    const u32 atoms = ceilDiv(w.size, Atom);
    for (u32 g = t; g < groups; g += Threads) {
      u32 p = s.pos[g], l = s.lit[g];
      for (u32 j = g * Group; j < smaller(w.nseq, (g + 1) * Group); ++j) {
        const u32 ll = seq_ll(v[j]), q = p + ll + seq_ml3(v[j]) + 3;
        for (u32 k = ceilDiv(p + 1, Atom); k * Atom <= q && k < atoms; ++k) {
          const u32 in = k * Atom - p;
          if (in < ll) { s.atom[k] = Cut{ j, p + in, l + in, in }; continue; }
          u32 e = j + 1, at = q;
          if (!a.again) for (; e < smaller(w.nseq, j + 32) && !seq_ll(v[e]); ++e) at += seq_ml3(v[e]) + 3;
          if (e < w.nseq ? a.again || seq_ll(v[e]) : w.size > at) s.atom[k] = Cut{ e, at, l + ll, 0 };
        }
        p = q; l += ll;
      }
    }
    __syncthreads();
    {                                                      // and in the literals behind the last
      u32 done = 0;
      if (w.nseq) { done = s.pos[groups - 1]; for (u32 j = (groups - 1) * Group; j < w.nseq; ++j) done += seq_ll(v[j]) + seq_ml3(v[j]) + 3; }
      for (u32 k = done / Atom + 1 + t; k < atoms; k += Threads)
        s.atom[k] = Cut{ w.nseq, k * Atom, w.nlit - (w.size - k * Atom), k * Atom - done };
    }
    __syncthreads();
    if (!t) for (u32 k = atoms; --k;) if (s.atom[k].seq == ~0u) s.atom[k] = s.atom[k + 1];
    __syncthreads();
    u32 top = 0;
    while ((1u << top) < atoms) ++top;
    // --max on the cards has cut it already, as its prices took it to be (gzlv.cu's parse_max).
    const uint16_t * given = a.cut && !a.again && Atom == gzo::CELL ? a.cut + (size_t)f * a.cells + (size_t)b * gzo::CELLS : nullptr;
    if (given && !t) {
      u32 n = 0;
      for (u32 k = 0; k < atoms; ++k)
        if ((given[k] & 255) == k && s.atom[k].pos < w.size && (!n || s.atom[k].pos > s.atom[s.piece[n - 1]].pos)) s.piece[n++] = (u8)k;
      s.piece[n] = (u8)atoms; s.pieces = n;
    }
    if (!given) for (u32 k = 0; k < 1u << top; ++k) {
      const Cut from = s.atom[smaller(k, atoms)], to = s.atom[smaller(k + 1, atoms)];
      const bool some = to.pos > from.pos;
      if (some) count_stretch(v, lit, from, to, s.now); else clear(s.now);
      u32 best = some ? block_bits(s.now, s.totals, to.pos - from.pos) : 0, L = 0;
      if (!t) s.whole[(1u << top) + k] = 1;
      for (; k >> L & 1; ++L) {
        const u32 left = s.cost[L];
        __syncthreads();
        add(s.now, s.held[L], s.now);
        u32 all = left + best;
        if (left && best) {
          const Cut x = s.atom[smaller(k >> (L + 1) << (L + 1), atoms)];
          all = block_bits(s.now, s.totals, to.pos - x.pos);
        }
        if (!t) s.whole[(1u << (top - L - 1)) + (k >> (L + 1))] = all <= left + best + worth;
        best = all <= left + best + worth ? all : left + best;
      }
      __syncthreads();
      if (L < top) {
        for (u32 j = t; j < sizeof(Counts) / 4; j += Threads) ((u32 *)&s.held[L])[j] = ((const u32 *)&s.now)[j];
        if (!t) s.cost[L] = best;
      }
      __syncthreads();
    }
    if (!t && !given) {                                    // the largest that stay whole, from the left
      u32 n = 0;
      for (u32 k = 0; k < atoms;) {
        u32 L = 0;
        for (u32 x = top; x && !L; --x) if (!(k & mask(x)) && s.whole[(1u << (top - x)) + (k >> x)]) L = x;
        if (s.atom[k].pos < w.size && (!n || s.atom[k].pos > s.atom[s.piece[n - 1]].pos)) s.piece[n++] = (u8)k;
        k += 1u << L;
      }
      s.piece[n] = (u8)atoms; s.pieces = n;
    }
    __syncthreads();
    // Then each with what is before it: what the twos kept apart.
    const u32 pieces = s.pieces;
    u32 bits = 0, start = 0;
    for (u32 k = 0; k < pieces; ++k) {
      const Cut from = s.atom[s.piece[k]], to = s.atom[s.piece[k + 1]];
      count_stretch(v, lit, from, to, s.now);
      const u32 own = block_bits(s.now, s.totals, to.pos - from.pos);
      bool join = false;
      if (k && !given) {
        add(s.held[1], s.held[0], s.now);
        const u32 both = block_bits(s.held[1], s.totals, to.pos - start);
        __syncthreads();
        join = both <= bits + own + worth;
        if (join) bits = both;
      }
      const Counts & keep = join ? s.held[1] : s.now;
      __syncthreads();
      for (u32 j = t; j < sizeof(Counts) / 4; j += Threads) ((u32 *)&s.held[0])[j] = ((const u32 *)&keep)[j];
      __syncthreads();
      if (!join) {
        if (k) { if (!t) list[w.cuts] = from; ++w.cuts; w.slots += slots_for(from.pos - start); }
        bits = own; start = from.pos;
      }
    }
    if (t) return;
    w.slots += slots_for(w.size - start);
  } else w.slots = slots_for(w.size);
  if (!t) wholes(a, i)[b] = w;
}
// The new blocks' places.  With more of them than there is room for, none is cut.
__global__ void k_place(Args a)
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
  if (index > a.room.blocks) {
    slot = 0;
    for (u32 b = 0; b < nb; ++b) { w[b].cuts = 0; w[b].index = b; w[b].slot = slot; slot += slots_for(w[b].size); }
  }
}
__global__ void k_cut(Args a)
{
  __shared__ u32 own[Threads][3];
  const u32 i = blockIdx.y, f = a.at(i), b = blockIdx.x, t = threadIdx.x;
  if (a.bad[f] || b >= a.nblk[f]) return;
  const Whole w = wholes(a, i)[b];
  const Cut * list = cut_list(a, i, w);
  u64 * v = a.seq(i) + w.seqAt;
  u32 slot = w.slot;
  Cut from = { 0, 0, 0, 0 };
  for (u32 k = 0; k <= w.cuts; ++k) {
    const Cut to = k < w.cuts ? list[k] : Cut{ w.nseq, w.size, w.nlit, 0 };
    const u32 count = to.seq - from.seq, each = ceilDiv(count, Threads);
    const u32 lo = from.seq + smaller(count, t * each), hi = smaller(to.seq, lo + each);
    u32 mine[3];
    last_three(v, lo, hi, mine);
    for (u32 j = 0; j < 3; ++j) own[t][j] = mine[j];
    __syncthreads();
    if (!t) {
      if (count) v[from.seq] -= from.skip;                 // (a sequence's literals: its low bits)
      u32 reps[3] = { 0, 0, 0 };
      for (u32 j = 0; j < Threads; ++j) advance(own[j], reps);
      Coded & c = a.blocks(i)[w.index + k];
      c.begin = w.begin + from.pos; c.size = to.pos - from.pos;
      c.litAt = w.litAt + from.lit; c.nlit = to.lit - from.lit;
      c.seqAt = w.seqAt + from.seq; c.nseq = count;
      c.slot = slot; c.kind = w.kind; c.bytes = 4;   // (4: an RLE block's)
      for (u32 j = 0; j < 3; ++j) c.own[j] = reps[j];
    }
    slot += slots_for(to.pos - from.pos);
    from = to;
    __syncthreads();
  }
}
__global__ void k_count(Args a)
{
  const u32 i = blockIdx.x, f = a.at(i);
  if (a.bad[f] || !a.nblk[f]) return;
  const Whole w = wholes(a, i)[a.nblk[f] - 1];
  a.nblk[f] = w.index + w.cuts + 1;
}

// ---------------------------------------------------------------- the states between blocks
struct State { u32 own[3], reps[3], kind, bytes, again, at, stuck; };
__global__ void k_states(Args a, int pass)
{
  __shared__ State st[32];
  __shared__ u32 reps[3], at, bad;
  const u32 i = blockIdx.x, f = a.at(i), t = threadIdx.x;
  const u32 nb = a.bad[f] ? 0 : a.nblk[f];
  Coded * blk = a.blocks(i);
  // The frame header (k_assemble): 9 bytes where the window is the frame, else 10.
  const u32 head = a.single(f) ? 9 : 10;
  if (!t) {
    for (u32 j = 0; j < 3; ++j) reps[j] = a.oneFrame ? 0 : j == 0 ? 1 : 4 * j;
    at = head; bad = nb == 0;
  }
  __syncwarp();
  for (u32 first = 0; first < nb; first += 32) {
    const u32 m = smaller(32, nb - first);
    Coded & c = blk[first + t];
    if (t < m) {
      State v{};
      v.kind = c.kind;
      for (u32 j = 0; j < 3; ++j) v.own[j] = c.own[j];
      if (pass && v.kind == Compressed)
        for (u32 j = 0; j < 3; ++j) v.reps[j] = c.reps[j];
      if (pass == 2) {
        v.bytes = c.bytes;
        v.stuck = v.kind == Compressed && c.stuck;
      }
      st[t] = v;
    }
    __syncwarp();
    if (!t)
      for (u32 k = 0; k < m; ++k) {
        State & v = st[k];
        if (v.kind == Compressed) {
          if (pass == 0) v.again = 1;
          else if (v.reps[0] != reps[0] || v.reps[1] != reps[1] || v.reps[2] != reps[2]) v.again = 1;
          for (u32 j = 0; j < 3; ++j) v.reps[j] = reps[j];
          advance(v.own, reps);
          if (pass == 2 && (v.again || v.stuck)) bad = 1;
        }
        v.at = at;
        at += v.bytes;
      }
    __syncwarp();
    if (t < m) {
      c.again = st[t].again;
      if (pass < 2) for (u32 j = 0; j < 3; ++j) c.reps[j] = st[t].reps[j];
      else c.at = st[t].at;
    }
    __syncwarp();
  }
  if (t) return;
  if (pass == 2 && at > a.outStride) bad = 1;
  if (a.again) {
    if (pass == 2 && !bad && at < a.sizes[f]) a.sizes[f] = at;
    else if (pass == 2) bad = 1;             // not smaller: the frame stays as it is
  } else if (pass == 2) {
    a.sizes[f] = bad ? 0 : at;
    a.status[f] = bad ? GZLV_FRAME_HOST : a.more[f] ? GZLV_FRAME_MORE : 0;
  }
  if (bad) a.bad[f] = 1;
}

// ---------------------------------------------------------------- a block's sections
struct Shared {
  alignas(16) u32 litHist[256];
  u32 hist[3][53], mode[3], nseq, nlit;
  Fse table[3];
  Huffman huf;
  u32 own[Threads / 32][3];
};
static_assert(sizeof(Shared) <= 32768, "keep within Volta shared memory budget");
struct Codes {
  const u64 * v; u32 which;
  __device__ u32 operator()(u32 i) const
  {
    const u64 q = v[i];
    return which == OF ? high(seq_value(q)) : (which == LL ? lengthSymbol(seq_ll(q), false) : lengthSymbol(seq_ml3(q), true)) & 63;
  }
};
struct SeqFields {
  const u64 * v; const u16 * step[3];
  __device__ Fields get(u32 i) const
  {
    const u64 q = v[i];
    const u32 l = lengthSymbol(seq_ll(q), false), m = lengthSymbol(seq_ml3(q), true), o = seq_value(q), w = high(o);
    Fields f;
    for (u32 c = 0; c < 3; ++c) f.step[c] = step[c][i];
    f.extra[LL] = l >> 11; f.width[LL] = (l >> 6) & 31;
    f.extra[ML] = m >> 11; f.width[ML] = (m >> 6) & 31;
    f.extra[OF] = o & mask(w); f.width[OF] = w;
    return f;
  }
  __device__ u32 width(u32 i) const                  // all its bits
  {
    const u64 q = v[i];
    return (step[0][i] & 15) + (step[1][i] & 15) + (step[2][i] & 15) + high(seq_value(q))
           + ((lengthSymbol(seq_ll(q), false) >> 6) & 31) + ((lengthSymbol(seq_ml3(q), true) >> 6) & 31);
  }
};
// What the stretches before a thread's own used last, and then `before`: each thread gives its
// own (last_three) and gets the three its stretch starts from.  own: shared, a place a warp.
__device__ __forceinline__ void offsets_before(u32 (&mine)[3], const u32 (&before)[3], u32 (*own)[3])
{
  const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (u32 d = 1; d < 32; d *= 2) {
    u32 x[3];
#pragma unroll
    for (u32 j = 0; j < 3; ++j) x[j] = __shfl_up_sync(~0u, mine[j], d);
    if (lane >= d) { advance(mine, x); for (u32 j = 0; j < 3; ++j) mine[j] = x[j]; }
  }
  if (lane == 31) for (u32 j = 0; j < 3; ++j) own[warp][j] = mine[j];
  __syncthreads();
  u32 at[3] = { before[0], before[1], before[2] };
  for (u32 w = 0; w < warp; ++w) { const u32 x[3] = { own[w][0], own[w][1], own[w][2] }; advance(x, at); }
#pragma unroll
  for (u32 j = 0; j < 3; ++j) { const u32 x = __shfl_up_sync(~0u, mine[j], 1); mine[j] = lane ? x : 0; }
  advance(mine, at);
  for (u32 j = 0; j < 3; ++j) mine[j] = at[j];
}
// Each thread codes its own stretch of the block's sequences against the repeat offsets
// before it (the last three distinct, see the top), counts the symbols, and leaves them in step.
__device__ void resolve(u64 * seq, u32 nseq, const u32 (&reps)[3], Shared & s, u16 * const * step)
{
  const u32 t = threadIdx.x, each = ceilDiv(nseq, Threads), lo = smaller(nseq, t * each), hi = smaller(nseq, lo + each);
  u32 r[3];
  last_three(seq, lo, hi, r);
  offsets_before(r, reps, s.own);
  for (u32 i = lo; i < hi; ++i) {
    const u64 q = seq[i] & ~(3ull << 62);
    const u32 d = seq_off(q);
    u32 code;
    if (seq_ll(q)) code = d == r[0] ? 1 : d == r[1] ? 2 : d == r[2] ? 3 : 0;
    else           code = d == r[1] ? 1 : d == r[2] ? 2 : d + 1 == r[0] ? 3 : 0;
    if (d != r[0]) {
      if (d != r[1]) r[2] = r[1];
      r[1] = r[0]; r[0] = d;
    }
    const u64 v = q | (u64(code) << 62);
    seq[i] = v;
    const u32 l = lengthSymbol(seq_ll(v), false) & 63, m = lengthSymbol(seq_ml3(v), true) & 63, o = high(seq_value(v));
    bump(&s.hist[LL][l]); bump(&s.hist[ML][m]); bump(&s.hist[OF][o]);
    step[LL][i] = u16(l); step[ML][i] = u16(m); step[OF][i] = u16(o);
  }
}
__global__ void k_encode(Args a, u32 margin)
{
  __shared__ Shared s;
  const u32 i = blockIdx.y, f = a.at(i), t = threadIdx.x, lane = t % 32;
  if (a.bad[f] || blockIdx.x >= a.nblk[f]) return;
  Coded & c = a.blocks(i)[blockIdx.x];
  if (!c.again) return;
  const u32 n = c.size, nseq = c.nseq, nlit = c.nlit, slots = slots_for(n);
  const u32 reps[3] = { c.reps[0], c.reps[1], c.reps[2] };
  u64 * seq = a.seq(i) + c.seqAt;
  const u8 * lit = a.lits(i) + c.litAt;
  for (u32 j = t; j < 256; j += Threads) s.litHist[j] = 0;
  for (u32 j = t; j < 3 * 53; j += Threads) s.hist[j / 53][j % 53] = 0;
  if (!t) {
    s.nseq = nseq; s.nlit = nlit;
    // A match with no literal before it at the distance just used: the format has no code
    // for it, and the offsets would then not be the last three distinct.  k_gather gives up
    // a byte to it; in a frame written again it can only follow a raw or RLE block, which leaves
    // the decoder an older distance.
    c.stuck = nseq && !seq_ll(seq[0]) && seq_off(seq[0]) == reps[0];
  }
  __syncthreads();
  u16 * const step[3] = { a.step(i, 0) + c.seqAt, a.step(i, 1) + c.seqAt, a.step(i, 2) + c.seqAt };
  if (nseq) resolve(seq, nseq, reps, s, step);
  for (u32 j = t; j < nlit; j += Threads) bump(&s.litHist[lit[j]]);
  __syncthreads();
  planBlock(c, s, true, [&](u32 which) { return Codes{ seq, which }; }, step);
  const u32 streams = c.streams;
  // The streams' words, zeroed: the writers merge into them.
  u32 * stream = a.stream(i) + (size_t)c.slot * 4 * StreamSlot;
  // One stream can hold all the literals of a small block.
  const u32 each = slots * StreamSlot * (streams == 1 ? 4 : 1);
  const u32 split = streams ? ceilDiv(nlit, streams) : 0;
  const u32 cap = smaller(each, split * HufLog / 32 + 4);
  for (u32 j = t; j < streams * cap; j += Threads) stream[j / cap * each + j % cap] = 0;
  u32 * bits = a.bits(i) + (size_t)c.slot * BitSlot;
  const u32 words = slots * BitSlot;
  if (nseq) for (u32 j = t; j < words; j += Threads) bits[j] = 0;
  __syncthreads();
  for (u32 k = t / 32; k < streams; k += Threads / 32) {
    const u32 size = packLiterals(stream + k * each, cap * 32, lit + k * split, smaller(split, nlit - split * k), s.huf.code);
    if (!lane) c.streamSize[k] = size;
  }
  {
    const SeqFields fields{ seq, { step[0], step[1], step[2] } };
    const u32 size = nseq ? packSequences(bits, words * 32, fields, nseq, s.table, s.huf.count) : 0;
    if (!t) c.seqSize = size;
  }
  __syncthreads();
  if (t) return;
  const u32 payload = literalHeader(c, s, lit) + sequenceHeader(c, s);
  const bool packed = payload + margin < n;
  c.kind = packed ? Compressed : Raw;
  c.bytes = 3 + (packed ? payload : n);
}

// ---------------------------------------------------------------- the frame
__global__ void k_assemble(Args a)
{
  const u32 i = blockIdx.y, f = a.at(i), k = blockIdx.x;
  if (a.bad[f] || k >= a.nblk[f]) return;
  const Coded & c = a.blocks(i)[k];
  const u32 n = a.fresh(f);
  const u8 * src = (const u8 *)a.frame(f) + c.begin;
  u8 * dst = a.out + f * a.outStride;
  if (!threadIdx.x && !k) {
    // As libzstd's: no window where it would cover the frame ("single segment"), the content
    // size in four bytes, no dictionary, no checksum (the caller stamps it).
    const bool single = a.single(f);
    le(dst, 0xfd2fb528u, 4);
    dst[4] = single ? 0xa0 : 0x80;
    if (!single) dst[5] = (u8)((a.wlog - 10) << 3);
    le(dst + (single ? 5 : 6), n, 4);
  }
  dst += c.at;
  if (!threadIdx.x) le(dst, ((c.kind == Rle ? c.size : c.bytes - 3) << 3) | (c.kind << 1) | u32(k + 1 == a.nblk[f]), 3);
  dst += 3;
  if (c.kind != Compressed) { copyBytes(dst, src, c.kind == Rle ? 1 : c.size); return; }
  auto put = [&](const void * p, u32 bytes) { copyBytes(dst, (const u8 *)p, bytes); dst += bytes; };
  put(c.litHeader, c.litHead);
  if (c.streams) {
    const u32 * stream = a.stream(i) + (size_t)c.slot * 4 * StreamSlot;
    put(c.tree, c.treeSize);
    if (c.streams == 4) put(c.jumps, 6);
    for (u32 j = 0; j < c.streams; ++j) put(stream + j * slots_for(c.size) * StreamSlot, c.streamSize[j]);
  } else put(a.lits(i) + c.litAt, c.litSize);
  put(c.seqHeader, c.seqHead);
  for (u32 j = 0; j < 3; ++j) put(c.fseHeader[j], c.fseSize[j]);
  put(a.bits(i) + (size_t)c.slot * BitSlot, c.seqSize);
}

// No frame is the card's (a context for chunks under 64 KiB): the host writes them all.
__global__ void k_none(u32 nframes, size_t * sizes, int * status)
{
  const u32 f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f < nframes) { sizes[f] = 0; status[f] = GZLV_FRAME_HOST; }
}

// A wave of `count` frames whose blocks are cut and gathered, to the frames themselves.
static void write_blocks(const Args & a, u32 count)
{
  const dim3 grid(a.room.blocks, count);
  k_states<<<count, 32>>>(a, 0);
  k_encode<<<grid, Threads>>>(a, RAW_MARGIN);
  k_states<<<count, 32>>>(a, 1);
  k_encode<<<grid, Threads>>>(a, 0);
  k_states<<<count, 32>>>(a, 2);
  k_assemble<<<grid, Threads>>>(a);
}
// A wave's blocks, gathered and cut.
static void cut_blocks(const Args & a, u32 count)
{
  const dim3 grid(ceilDiv(a.segMax * a.S, Block), count);
  k_whole<<<ceilDiv(count, 64), 64>>>(a, count);
  k_gather<<<grid, Threads>>>(a);
  if (a.again) k_find_cuts<MinAtom><<<grid, Threads>>>(a);
  else k_find_cuts<4 * MinAtom><<<grid, Threads>>>(a);
  k_place<<<count, 1>>>(a);
  k_cut<<<grid, Threads>>>(a);
  k_count<<<count, 1>>>(a);
}
static void find_rows(Args a);                  // gzlv_rows.h
// Everything above, on this thread's stream.  a.bytes and a.seqs hold one wave.
static void encode(Args a)
{
  const u32 nseg = a.nframes * a.segMax;
  a.first = 0; a.total = a.nframes;
  CK(cudaMemsetAsync(a.bad, 0, a.nframes * 4, cudaStreamPerThread));
  k_tidy<<<(nseg + 127) / 128, 128>>>(a);
  k_join<<<(nseg + 127) / 128, 128>>>(a, nseg);
  k_stitch<<<a.nframes, Threads>>>(a);
  find_rows(a);
  for (a.first = 0; a.first < a.nframes; a.first += a.room.waveFrames) {
    const u32 count = std::min(a.room.waveFrames, a.nframes - a.first);
    cut_blocks(a, count);
    write_blocks(a, count);
    CK(cudaGetLastError());
  }
}
}  // namespace gzle
