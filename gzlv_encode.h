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
//   k_prints, k_nexts, k_cuts
//              zstd's block pre-splitter.  Every cut falls on an 8 KiB step, so the block
//              that WOULD start at each step is found for all of them at once, and the
//              frame's cuts are the walk from one to the next: the cuts of gzps::split_block;
//   k_gather   a block's sequences (17-bit lengths, 28-bit distance) and its literals;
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
// and the three then hold it twice.  None is ever written: within a block such a match
// continues the one before and is joined to it, and a block's first match always follows a
// literal (k_gather gives up the match's first byte for one, cheaper than a full offset).
//
// A BLOCK STORED RAW OR RLE LEAVES THE DECODER'S OFFSETS ALONE.  Which are raw is known only
// once they are encoded, so k_states runs again after k_encode, without them, and the few
// blocks whose starting offsets that changed are encoded again.  The first pass calls a
// block raw unless it saves RAW_MARGIN bytes, which new starting offsets rarely cost, so
// the second rarely turns another raw.  Where it does, k_states finds the blocks whose
// starting offsets no longer hold, and the frame goes to the host.
//
// THE HOST STILL WRITES (status GZLV_FRAME_HOST, gzlv_write_frame as before): a frame under
// 64 KiB, and one whose sequences are out of bounds.  Regular data is written here, and then
// again in other ways, for the smallest (GZLV_FRAME_MORE, gzlv_regular.h; v0.19.12).
//
// NO DEVICE MEMORY OF ITS OWN but a few KB a frame: the parse's sort buffers and match lists
// are dead by now, and hold everything here (Room).
namespace gzle {
using namespace gzenc;
using gzo::Seq;

constexpr u32 Step = 8u << 10;                 // the pre-splitter's: a block starts on one
constexpr u32 BlockSteps = Block / Step, Bins = 1024;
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
  u32 seqAt, nseq, nlit, same;    // same: sequences equal to the one before
  u32 kind, again, bytes, at;     // bytes: with the block header; at: its place in the frame
  u32 own[3], reps[3];            // its last three distinct distances, and those before it
  u32 stuck;                      // its first sequence has no code (k_encode)
  u32 treeSize, fseSize[3], litSize, litHead, seqHead, seqSize, streams, streamSize[4];
  u8 tree[256], fseHeader[3][128], litHeader[5], seqHeader[4], jumps[6], pad;
};
static_assert(sizeof(Coded) % 4 == 0);

// What else to try on a frame (its status: GZLV_FRAME_MORE and these).
enum More : u32 { MORE_SINGLES = 1, MORE_PAIRS = 2, MORE_CUTS = 4 };
// The fewest equal sequences that begin a block of their own.  Its header and sequence count
// are 32 bits, a bit saved on each of 32; but it also carries its own tables, which libzstd's
// blocks can take from the one before.  MEASURED, 16 mosaics of regular pieces, against
// libzstd's writer cutting at 32: 32 -1.3 to +9.1%, 64 -1.2 to +3.2, 128 -0.5 to +4.7.
constexpr u32 MinRun = 64;
// Pass 0: every block's starting offsets, as if all but the RLE ones come out compressed.
// Pass 1: again, without those that came out raw; a block it changes is encoded again.
// Pass 2: again, to check that changed nothing more; then each block's place and the frame's
// size and status.

struct Room {
  // a frame's bytes: literals, literal streams, sequence bits, blocks.  The pre-splitter's
  // counts and next cuts go in the streams' and the bits' places, before those are written.
  u32 steps = 0, blocks = 0, waveFrames = 0, seqCap = 0;   // blocks: the most a frame may have
  size_t stride = 0, seqStride = 0;
  __host__ __device__ size_t slots() const { return (size_t)steps * (Step / Slot) + 2 * (size_t)blocks; }
  size_t bytes() const
  {
    return ((size_t)steps * Step + slots() * 4 * (4 * StreamSlot + BitSlot) + blocks * sizeof(Coded) + 255) & ~(size_t)255;
  }
};
static_assert(Step / Slot * 4 * StreamSlot * 4 >= Bins * 2);

struct Args {
  // the batch, as parsed
  // (nf: each frame's length, with the nh bytes of history ahead of what is written.  Every
  // position is the frame's, from its history's start; a segment, step or block index is not.)
  const u64 * src; const size_t * word; const u32 * nf, * nh; u32 nframes;
  const u32 * counts, * offs, * starts; const void * runs;
  Seq * hits;
  u32 S, segMax, maxPer, window, minKeep;
  Span * spans; u32 * bad, * nblk, * more;
  // this wave
  u32 first; Room room; u8 * bytes, * seqs;
  int splitLevel, oneFrame; u32 wlog;
  u8 * out; size_t outStride; size_t * sizes; int * status;
  // another encoding of frames already written (gzlv_regular.h): `list` names them, `total`
  // of them, and one replaces the frame only where it is smaller.  With `own` the hits and
  // spans are the wave's, not the batch's.
  const u32 * list; u32 total, again, own;

  __device__ const u64 * frame(u32 f) const { return src + word[f]; }
  __device__ u32 base(u32 f, u32 k) const { return nh[f] + k * S; }      // where segment k begins
  __device__ u32 fresh(u32 f) const { return nf[f] - nh[f]; }            // the bytes to write
  // The frame header leaves the window out where it is the frame's own bytes.
  __device__ bool single(u32 f) const { return !nh[f] && nf[f] <= 1u << wlog; }
  // i: the frame's place in the wave
  __device__ u32 at(u32 i) const { return list ? list[first + i] : first + i; }
  __device__ Seq * hit0(u32 i) const { return hits + (size_t)(own ? i : at(i)) * segMax * maxPer; }
  __device__ Span * span(u32 i) const { return spans + (size_t)(own ? i : at(i)) * (segMax + 1); }
  __device__ u8 * lits(u32 i) const { return bytes + i * room.stride; }
  __device__ u32 * stream(u32 i) const { return (u32 *)(lits(i) + (size_t)room.steps * Step); }
  __device__ u32 * bits(u32 i) const { return stream(i) + room.slots() * 4 * StreamSlot; }
  __device__ Coded * blocks(u32 i) const { return (Coded *)(bits(i) + room.slots() * BitSlot); }
  __device__ uint16_t * prints(u32 i) const { return (uint16_t *)stream(i); }
  __device__ u32 * nexts(u32 i) const { return bits(i); }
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
// strict: only a hit at the chain's own distance joins it (gzlv_regular.h).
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
  join_segment<false>(a, a.frame(f), a.base(f, k), sp.count, [&](u32 i) { return h[i]; }, c, j, out, a.own);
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
  __shared__ u32 singles, pairs, at, stop;
  __shared__ __align__(16) u32 todo[Threads / 32];   // read in one load, which must not reach `stop`
  const u32 i = blockIdx.x, t = threadIdx.x;
  if (a.first + i >= a.total) return;
  const u32 f = a.at(i), n = a.nf[f];
  if (!n || a.bad[f]) return;
  const u64 * w = a.frame(f);
  const u32 nseg = ceilDiv(a.fresh(f), a.S);
  const Seq * hits = a.hit0(i);
  const RecordRun * runs = a.again ? nullptr : (const RecordRun *)a.runs + (size_t)f * a.segMax;
  Span * all = a.span(i);
  if (!t) { singles = pairs = 0; span[0] = { 1, 0, 0, 0, 0 }; }   // no chain before the frame: segment 0 stands
  __syncthreads();
  for (u32 first = 0; first < nseg; first += Threads) {
    const u32 m = smaller(Threads, nseg - first), k = first + t;
    if (t < Threads / 32) todo[t] = 0;
    if (t < m) {
      span[t + 1] = all[k];
      if (runs) {
        const u32 bytes = smaller(a.S, n - a.base(f, k));
        if (runs[k].off) atomicAdd(&singles, bytes);
        if (runs[k].pair.off) atomicAdd(&pairs, bytes);
      }
    }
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
            const bool done = join_segment<true>(a, w, a.base(f, g), count, load, c, take, out, a.own);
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
  // Regular records: the frame is written as any other, and then again from its runs.
  if (!a.again) a.more[f] = (2 * (u64)singles >= a.fresh(f) ? MORE_SINGLES : 0) | (2 * (u64)pairs >= a.fresh(f) ? MORE_PAIRS : 0);
}

// ---------------------------------------------------------------- zstd's pre-splitter (gzps, by_chunks)
struct Split { u32 rate, log, events; };
__host__ __device__ __forceinline__ Split split_plan(int level)
{
  // rates[] and hashParams[] at level - 1; events as record() counts them, limit / rate.
  // (Level 0, from the borders, is the fast strategy's: no level from 4 up has it.)
  const u32 rate = level <= 1 ? 43 : level == 2 ? 11 : level == 3 ? 5 : 1;
  return { rate, level <= 1 ? 8u : level == 2 ? 9u : 10u, (Step - 1) / rate };
}
__global__ void k_prints(Args a)
{
  __shared__ u32 bin[Bins];
  const u32 i = blockIdx.y, f = a.at(i), c = blockIdx.x, n = a.fresh(f);
  if (a.bad[f] || n < Step || c * Step > n - Step) return;
  const Split p = split_plan(a.splitLevel);
  for (u32 j = threadIdx.x; j < Bins; j += blockDim.x) bin[j] = 0;
  __syncthreads();
  const u8 * s = (const u8 *)a.frame(f) + a.nh[f] + c * Step;
  for (u32 j = threadIdx.x * p.rate; j < Step - 1; j += blockDim.x * p.rate)
    atomicAdd(&bin[p.log == 8 ? s[j] : (s[j] | (u32)s[j + 1] << 8) * 0x9e3779b9u >> (32 - p.log)], 1u);
  __syncthreads();
  uint16_t * out = a.prints(i) + (size_t)c * Bins;
  for (u32 j = threadIdx.x; j < Bins; j += blockDim.x) out[j] = (uint16_t)bin[j];
}
// The end of the block that starts at step c, were one to: by_chunks, with the bins shared
// out among the threads.  The u32 sums hold for its reason (15 chunks against one).
__global__ void k_nexts(Args a)
{
  __shared__ u32 past[Bins], sum[BlockSteps];
  const u32 i = blockIdx.y, f = a.at(i), c = blockIdx.x, n = a.fresh(f), t = threadIdx.x;
  if (a.bad[f] || n < Block || c * Step > n - Block) return;
  const Split p = split_plan(a.splitLevel);
  const u32 bins = 1u << p.log;
  const uint16_t * print = a.prints(i) + (size_t)c * Bins;
  for (u32 j = t; j < bins; j += blockDim.x) past[j] = print[j];
  if (t < BlockSteps) sum[t] = 0;
  __syncthreads();
  u32 end = BlockSteps;
  for (u32 k = 1; k < BlockSteps; ++k) {
    print += Bins;
    const u32 pastEvents = k * p.events;
    u32 mine = 0;
    for (u32 j = t; j < bins; j += blockDim.x) {
      const u32 fresh = print[j];
      const int d = (int)(past[j] * p.events) - (int)(fresh * pastEvents);
      mine += d < 0 ? -d : d;
      past[j] += fresh;
    }
    atomicAdd(&sum[k], mine);
    __syncthreads();
    const u32 penalty = k <= 3 ? 4 - k : 0;
    if (sum[k] >= (u64)pastEvents * p.events * (14 + penalty) / 16) { end = k; break; }
  }
  if (!t) a.nexts(i)[c] = c + end;
}
__global__ void k_cuts(Args a)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (a.first + i >= a.total || i >= a.room.waveFrames) return;
  const u32 f = a.at(i);
  a.nblk[f] = 0;
  if (!a.nf[f] || a.bad[f]) return;
  const u32 n = a.fresh(f);
  const u32 * next = a.nexts(i);
  Coded * blk = a.blocks(i);
  const u32 seq0 = a.offs[(size_t)f * a.segMax];
  u32 nb = 0, slot = 0;
  for (u32 pos = 0; pos < n; ++nb) {
    const u32 left = n - pos;
    const u32 size = left < Block ? left : pos ? (next[pos / Step] * Step - pos) : Block;
    blk[nb].begin = a.nh[f] + pos;
    blk[nb].litAt = pos;
    blk[nb].size = size;
    blk[nb].slot = slot;
    slot += slots_for(size);
    // A block adds at most one sequence to those its segments parsed: the piece of a match
    // from before it.
    blk[nb].seqAt = a.offs[(size_t)f * a.segMax + pos / a.S] - seq0 + nb;
    pos += size;
  }
  if (a.offs[(size_t)(f + 1) * a.segMax] - seq0 + nb > a.room.seqCap) { a.bad[f] = 1; return; }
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
  u32 own[Threads][3], same;
};
// Thread 0's: which hits the block sends, and with what ends.  The pre-splitter's blocks
// begin where a segment does; those of gzlv_regular.h begin anywhere.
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
      const bool opens = a.own && from == b0 && !nseq && q.off != (i0 > sp.skip ? load(i0 - 1).off : sp.off);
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
      c.kind = Rle; c.bytes = 4; c.nseq = c.nlit = c.same = 0;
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
  if (!t) s.same = 0;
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
  u32 same = 0;
  for (u32 j = lo ? lo : 1; j < hi; ++j) same += seq[j] == seq[j - 1];
  if (same) atomicAdd(&s.same, same);
  u32 own[3];
  last_three(seq, lo, hi, own);
  for (u32 j = 0; j < 3; ++j) s.own[t][j] = own[j];
  __syncthreads();
  if (t) return;
  u32 reps[3] = { 0, 0, 0 };
  for (u32 k = 0; k < Threads; ++k) advance(s.own[k], reps);
  for (u32 j = 0; j < 3; ++j) c.own[j] = reps[j];
  c.nseq = nseq; c.nlit = s.nlit; c.same = s.same; c.kind = Compressed;
}

// ---------------------------------------------------------------- the states between blocks
struct State { u32 own[3], reps[3], kind, bytes, nseq, same, again, at, stuck; };
__global__ void k_states(Args a, int pass)
{
  __shared__ State st[32];
  __shared__ u32 reps[3], at, nseq, same, bad;
  const u32 i = blockIdx.x, f = a.at(i), t = threadIdx.x;
  const u32 nb = a.bad[f] ? 0 : a.nblk[f];
  Coded * blk = a.blocks(i);
  // The frame header (k_assemble): 9 bytes where the window is the frame, else 10.
  const u32 head = a.single(f) ? 9 : 10;
  if (!t) {
    for (u32 j = 0; j < 3; ++j) reps[j] = a.oneFrame ? 0 : j == 0 ? 1 : 4 * j;
    at = head; nseq = same = 0; bad = nb == 0;
  }
  __syncwarp();
  for (u32 first = 0; first < nb; first += 32) {
    const u32 m = smaller(32, nb - first);
    Coded & c = blk[first + t];
    if (t < m) {
      State v{};
      v.kind = c.kind; v.nseq = c.nseq; v.same = c.same;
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
        nseq += v.nseq; same += v.same;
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
  } else {
    // Runs of one repeated sequence: again, with blocks cut where they begin.
    if (pass == 0 && nseq > MinRun && 2 * same >= nseq) a.more[f] |= MORE_CUTS;
    if (pass == 2) {
      a.sizes[f] = bad ? 0 : at;
      a.status[f] = bad ? GZLV_FRAME_HOST : a.more[f] ? GZLV_FRAME_MORE | (int)a.more[f] : 0;
    }
  }
  if (bad) a.bad[f] = 1;
}

// ---------------------------------------------------------------- a block's sections
struct Shared {
  u32 litHist[256], hist[3][53], mode[3], nseq, nlit;
  Fse table[3];
  FseTile tile[3];
  Huffman huf;
  u32 own[Threads][3];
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
};
// Each thread codes its own stretch of the block's sequences against the repeat offsets
// before it (the last three distinct, see the top), and counts the symbols.
__device__ void resolve(u64 * seq, u32 nseq, const u32 (&reps)[3], Shared & s)
{
  const u32 t = threadIdx.x, each = ceilDiv(nseq, Threads), lo = smaller(nseq, t * each), hi = smaller(nseq, lo + each);
  u32 r[3];
  last_three(seq, lo, hi, r);
  for (u32 j = 0; j < 3; ++j) s.own[t][j] = r[j];
  __syncthreads();
  if (!t) {
    u32 cur[3] = { reps[0], reps[1], reps[2] };
    for (u32 k = 0; k < Threads; ++k) {
      u32 own[3];
      for (u32 j = 0; j < 3; ++j) { own[j] = s.own[k][j]; s.own[k][j] = cur[j]; }
      advance(own, cur);
    }
  }
  __syncthreads();
  for (u32 j = 0; j < 3; ++j) r[j] = s.own[t][j];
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
    bump(&s.hist[LL][lengthSymbol(seq_ll(v), false) & 63]);
    bump(&s.hist[ML][lengthSymbol(seq_ml3(v), true) & 63]);
    bump(&s.hist[OF][high(seq_value(v))]);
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
    // a byte to it, but for the blocks of gzlv_regular.h, where this only follows a raw one.
    c.stuck = nseq && !seq_ll(seq[0]) && seq_off(seq[0]) == reps[0];
  }
  __syncthreads();
  if (nseq) resolve(seq, nseq, reps, s);
  for (u32 j = t; j < nlit; j += Threads) bump(&s.litHist[lit[j]]);
  __syncthreads();
  if (!t) planLiterals(c, s);
  __syncthreads();
  const u32 streams = c.streams, own = t / 32;       // own: the table this warp codes
  if (!lane && own < 3) {
    c.fseSize[own] = 0;
    if (nseq) s.mode[own] = s.table[own].setupSeq(own, s.hist[own], nseq, c.fseHeader[own], c.fseSize[own]);
  }
  // THE WARP MUST BE WHOLE BEFORE chain().  Without this barrier the compiler joined the two
  // tests of nseq, and lane 0 met the others only after the chain: Volta and later wait at its
  // __syncwarp, but on Pascal that is no instruction, and 31 lanes copied out states lane 0
  // had not computed.  v0.19.11 and .12 wrote corrupt frames there, at -4 to -22, exit 0
  // (scripts/check-warp-sync.py looks for this shape in every kernel).
  __syncthreads();
  if (nseq && own < 3) chain(s.table[own], Codes{ seq, own }, a.step(i, own) + c.seqAt, nseq, s.tile[own]);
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
  if (t < 32) {
    const SeqFields fields{ seq, { a.step(i, 0) + c.seqAt, a.step(i, 1) + c.seqAt, a.step(i, 2) + c.seqAt } };
    const u32 size = nseq ? packSequences(bits, words * 32, fields, nseq, s.table) : 0;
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
static void write_blocks(const Args & a, const dim3 & grid, u32 count)
{
  k_states<<<count, 32>>>(a, 0);
  k_encode<<<grid, Threads>>>(a, RAW_MARGIN);
  k_states<<<count, 32>>>(a, 1);
  k_encode<<<grid, Threads>>>(a, 0);
  k_states<<<count, 32>>>(a, 2);
  k_assemble<<<grid, Threads>>>(a);
}
static void cut_and_gather(const Args & a, const dim3 & grid, u32 count)
{
  k_prints<<<grid, 128>>>(a);
  k_nexts<<<grid, 64>>>(a);
  k_cuts<<<1, count>>>(a);
  k_gather<<<grid, Threads>>>(a);
}
// Everything above, on this thread's stream.  a.bytes and a.seqs hold one wave.
static void encode(Args a)
{
  const u32 nseg = a.nframes * a.segMax;
  a.first = 0; a.total = a.nframes;
  CK(cudaMemsetAsync(a.bad, 0, a.nframes * 4, cudaStreamPerThread));
  k_tidy<<<(nseg + 127) / 128, 128>>>(a);
  k_join<<<(nseg + 127) / 128, 128>>>(a, nseg);
  k_stitch<<<a.nframes, Threads>>>(a);
  for (a.first = 0; a.first < a.nframes; a.first += a.room.waveFrames) {
    const u32 count = std::min(a.room.waveFrames, a.nframes - a.first);
    const dim3 grid(a.room.steps, count);
    cut_and_gather(a, grid, count);
    write_blocks(a, grid, count);
    CK(cudaGetLastError());
  }
}
}  // namespace gzle
