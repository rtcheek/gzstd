// gzlv.cu -- gzstd's GPU encoder for zstd levels 4 to 22 (gzenc.cu runs the -3 class).
//
// THE CARD PARSES AND WRITES.  Per batch of frames, all on the card: a radix sort of
// every position's first bytes puts each position's earlier matches next to it, a walk over
// those neighbours keeps the candidates, and a parse picks the sequences -- one segment of
// the frame at a time, every segment in parallel.  Two parses, by strategy (ZSTD_getCParams
// for the level):
//   greedy, lazy, lazy2, btlazy2 (levels 4-15): the lazy family -- one candidate a position,
//     the longest of D exact-prefix neighbours in the frame, and zstd's lazy/lazy2 rules
//     over 4 KiB segments that may end a match up to 1 KiB into the next (E3/E4 in the
//     encoder prototypes).  The window is the frame: a ratio at or above the CPU's.
//   btopt, btultra, btultra2 (16-22): the optimal-parse family -- Pareto frontiers of
//     candidates from 8-, 4- and 3-byte keys, and zstd_opt.c's price-driven dynamic
//     program run twice over 8 KiB segments, the first pass's statistics seeding the
//     second's prices (E5-E9).
// Both families also check for records with one literal column or a pair of
// alternating repeat offsets.
//
// Then the card writes the frames (v0.19.11, gzlv_encode.h): it joins the segments'
// sequences, cuts blocks where zstd 1.6.0's pre-splitter would (ported below, BSD notice),
// resolves the repeat offsets, and codes literals and sequences as gzenc.cu does
// (gzent.h) -- so the host touches no byte of a frame.  Until then the host wrote every
// one from the card's sequences, with ZSTD_compressSequences: 40 ms of a core a 16 MiB
// frame.  Regular data the card encodes again, from its records and runs, and keeps the
// smallest (v0.19.12, gzlv_regular.h; libzstd did).  THE HOST STILL WRITES the frames the
// parse cannot serve (GZLV_FRAME_HOST) -- under 64 KiB, or a segment past its bounds --
// from the input, at the same level.  Every frame is a plain zstd frame that any decoder
// from 1.4.4 on takes.
//
// SHAPE: frames are one batch, up to `batch` of them, each up to `max_chunk` bytes (16 MiB
// at levels 4-19, 128 MiB at 20-22) and each its own length.  Segments are laid
// out at a fixed stride per frame; a segment past its frame's end returns empty.  Every
// kernel and copy runs on the calling thread's default stream (this file is compiled with
// --default-stream per-thread, as the prototypes were), bridged to the caller's stream by
// two events, so the parse orders after the caller's upload and the caller's stream after
// the parse.
#define ZSTD_STATIC_LINKING_ONLY
// ZSTD_generateSequences: a segment of one frame from a frame the cards do not parse
// (cpu_frame), every byte of it checked against the source by the segment guard.
#define ZSTD_DISABLE_DEPRECATE_WARNINGS
#include <zstd.h>
#include "gzlv.h"
#include "gzent.h"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <new>
#include <memory>
#include <vector>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <utility>
#include <string.h>

#if defined(ZSTD_VERSION_NUMBER) && ZSTD_VERSION_NUMBER >= 10500
#define GZLV_HAVE_SEQUENCES 1     // ZSTD_compressSequences, explicit block delimiters (1.5.0)
#else
#define GZLV_HAVE_SEQUENCES 0
#endif

typedef uint32_t u32;
typedef uint64_t u64;
typedef uint8_t u8;

namespace {
struct GzlvError { cudaError_t e; explicit GzlvError(cudaError_t x) : e(x) {} };
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw GzlvError(e_); } while (0)

// ============================================================ the optimal-parse family (E7)
namespace gzo {
#define PAD 64
#define FMAX 8               // frontier entries per position
#define MAX_PRICE (1 << 30)

struct Match { u32 off, len; };
struct Seq { u32 ll, ml, off; };
struct St {
  u32 lit[256], ll[36], ml[53], of[32];
  u32 litSum, llSum, mlSum, ofSum;
  u32 litBase, llBase, mlBase, ofBase;
  int opt;
};
// 20 bytes, so pass 2 at LA=512 fits 16 warps an SM (24 held it to 13): when offsets and repcodes are < 2^24
// (see launch_dp) and lengths < 2^16, a length's two bytes ride in
// the top bytes of the four offset words.  w[0] = off | litlen lo, w[1] = rep0 | litlen hi, w[2] = rep1 | mlen lo,
// w[3] = rep2 | mlen hi.
struct Opt {
  int price; u32 w[4];
  __host__ __device__ __forceinline__ u32 off() const { return w[0] & 0xffffffu; }
  __host__ __device__ __forceinline__ u32 litlen() const { return (w[0] >> 24) | (w[1] >> 24 << 8); }
  __host__ __device__ __forceinline__ u32 mlen() const { return (w[2] >> 24) | (w[3] >> 24 << 8); }
  __host__ __device__ __forceinline__ u32 rep(int i) const { return w[1 + i] & 0xffffffu; }
  __host__ __device__ __forceinline__ void setOff(u32 v) { w[0] = (w[0] & 0xff000000u) | v; }
  __host__ __device__ __forceinline__ void setLitlen(u32 v) { w[0] = (w[0] & 0xffffffu) | (v << 24); w[1] = (w[1] & 0xffffffu) | (v >> 8 << 24); }
  __host__ __device__ __forceinline__ void setMlen(u32 v) { w[2] = (w[2] & 0xffffffu) | (v << 24); w[3] = (w[3] & 0xffffffu) | (v >> 8 << 24); }
  __host__ __device__ __forceinline__ void setRep3(u32 a, u32 b, u32 c) { w[1] = (w[1] & 0xff000000u) | a; w[2] = (w[2] & 0xff000000u) | b; w[3] = (w[3] & 0xff000000u) | c; }
  // a match ending here: its length and offset, no literals before it (the repcodes are set when the parse reaches it)
  __host__ __device__ __forceinline__ void setMatch(u32 ml, u32 o) { w[0] = o; w[1] &= 0xffffffu; setMlen(ml); }
};

// A full distance fits in the same space. For an explicit offset, new_rep always
// makes rep[0] = offBase - 3. Store that distance there even before relaxation
// reaches the node (also covers a sufficient match that goes straight to backtracking).
// For repcodes keep the original 1..3 instead: the eventual distance depends on
// the preceding literals. Appending literals leaves both the tag and reps intact.
struct WideOpt {
  static constexpr u32 ML_MASK = (1u << 14) - 1;
  int price;
  u32 r[3], lengths;  // low to high: match length (14), repcode or 0 (2), literals (16)
  __host__ __device__ __forceinline__ u32 off() const {
    const u32 code = (lengths >> 14) & 3;
    return code ? code : r[0] + 3;
  }
  __host__ __device__ __forceinline__ u32 litlen() const { return lengths >> 16; }
  __host__ __device__ __forceinline__ u32 mlen() const { return lengths & ML_MASK; }
  __host__ __device__ __forceinline__ u32 rep(int i) const { return r[i]; }
  __host__ __device__ __forceinline__ void setLitlen(u32 v) { lengths = (lengths & 0xffffu) | (v << 16); }
  __host__ __device__ __forceinline__ void setMlen(u32 v) { lengths = (lengths & ~ML_MASK) | v; }
  __host__ __device__ __forceinline__ void setRep3(u32 a, u32 b, u32 c) { r[0] = a; r[1] = b; r[2] = c; }
  __host__ __device__ __forceinline__ void setMatch(u32 ml, u32 o) {
    r[0] = o > 3 ? o - 3 : 0;
    lengths = ml | ((o > 3 ? 0 : o) << 14);
  }
};
static_assert(sizeof(Opt) == 20 && sizeof(WideOpt) == sizeof(Opt));

// ---------------------------------------------------------------- device helpers
__host__ __device__ __forceinline__ u32 hb32(u32 v)
{
#ifdef __CUDA_ARCH__
  return 31u - (u32)__clz(v);
#else
  return 31u - (u32)__builtin_clz(v);
#endif
}
__device__ __forceinline__ u64 ld64a(const u64 * __restrict__ w, u32 p)
{
  const u32 i = p >> 3, sh = (p & 7) * 8;
  const u64 a = __ldg(w + i);
  return sh ? (a >> sh) | (__ldg(w + i + 1) << (64 - sh)) : a;
}
__device__ __forceinline__ u32 dcount(const u64 * __restrict__ w, u32 a, u32 b, u32 lim)
{
  u32 n = 0;
  while (n + 8 <= lim) {
    const u64 x = ld64a(w, a + n) ^ ld64a(w, b + n);
    if (x) return n + ((u32)__ffsll((long long)x) - 1) / 8;
    n += 8;
  }
  const u8 * s = (const u8 *)w;
  while (n < lim && s[a + n] == s[b + n]) ++n;
  return n;
}
#ifdef WALK_STATS   // diagnostic: [k] iterations, exact-prefix candidates, tail checks, tail passes, compares, words compared,
                    // and of the exact-prefix candidates those sharing 9+, 12+, 16+ bytes with the position
__device__ unsigned long long g_ws[9][24];
__device__ unsigned long long g_bm[5];   // stretch entries in masks, masked out, masked at best < 15, tail tests, passes
#define WS(k, i, v) atomicAdd(&g_ws[k][i], (unsigned long long)(v))
#else
#define WS(k, i, v) do {} while (0)
#endif
// dcount reading each aligned word once: one new load per side per 8 bytes, the unaligned view by shifts.
// Reads one word past the last compared (inside the frame's PAD).
__device__ __forceinline__ u32 dcount_s(const u64 * __restrict__ w, u32 a, u32 b, u32 lim)
{
  const u32 ia = a >> 3, sa = (a & 7) * 8, ib = b >> 3, sb = (b & 7) * 8;
  u64 a0 = __ldg(w + ia), b0 = __ldg(w + ib);
  u32 n = 0, k = 1;
  while (n + 8 <= lim) {
    const u64 a1 = __ldg(w + ia + k), b1 = __ldg(w + ib + k);
    const u64 va = sa ? (a0 >> sa) | (a1 << (64 - sa)) : a0, vb = sb ? (b0 >> sb) | (b1 << (64 - sb)) : b0;
    const u64 x = va ^ vb;
    if (x) return n + ((u32)__ffsll((long long)x) - 1) / 8;
    n += 8; ++k; a0 = a1; b0 = b1;
  }
  const u8 * s = (const u8 *)w;
  while (n < lim && s[a + n] == s[b + n]) ++n;
  return n;
}
__device__ __forceinline__ u64 kmask(int k) { return k >= 8 ? ~0ull : ((1ull << (8 * k)) - 1); }

// ---------------------------------------------------------------- candidates
// v is the masked prefix. Two prefixes share the last real key so that
// 0xffffffff is reserved for the final seven positions.
__device__ __forceinline__ u32 prefix_key(u64 v, int k)
{
  const u32 key = k <= 4 ? (u32)v : (u32)((v * 0x9E3779B185EBCA87ull) >> 32);
  return key == 0xffffffffu ? 0xfffffffeu : key;
}
__global__ void k_keys(const u64 * __restrict__ src, u32 n, int k, u32 * __restrict__ key, u32 * __restrict__ pos)
{
  const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n) return;
  u32 kk = 0xffffffffu;
  if (p + 8 <= n) {
    const u64 v = ld64a(src, p) & kmask(k);
    kk = prefix_key(v, k);
  }
  key[p] = kk; pos[p] = p;
}
// Keep a whole-frame sort in just two words per position. Rank zero also
// denotes a run head: no earlier entry shares this key, even via collision.
__global__ void k_ranks(u32 n, const u32 * __restrict__ key, const u32 * __restrict__ pos,
                        u32 * __restrict__ rank)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) rank[pos[i]] = i && key[i - 1] == key[i] ? i : 0;
}
// A tiled walk recovers prefixes directly from the source. Its valid queries
// only visit earlier sorted entries, so they never reach the trailing sentinels.
template<bool Direct> struct WalkPrefixes {
  const u64 *src;
  const u32 *pos;
  const u64 *gathered;
  __device__ __forceinline__ u64 operator[](u32 i) const {
    return Direct ? ld64a(src, pos[i]) : gathered[i];
  }
};
// bm=11: one nibble per byte, in source order. No bit from a later byte can affect an earlier nibble.
__device__ __forceinline__ u32 fold4(u32 x)
{
  x = (x ^ (x >> 4)) & 0x0f0f0f0fu;
  x = (x | (x >> 4)) & 0x00ff00ffu;
  return (x | (x >> 8)) & 0xffffu;
}
__global__ void k_gather(const u64 * __restrict__ src, u32 n, const u32 * __restrict__ pos, u64 * __restrict__ pfx,
                         u64 * __restrict__ pfx2 = nullptr, u32 * __restrict__ fp8 = nullptr, bool partial = false)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 p = pos[i];
  pfx[i] = p + 8 <= n ? ld64a(src, p) : 0;
  if (pfx2) pfx2[i] = p + 16 <= n ? ld64a(src, p + 8) : p + 8 < n ? ld64a(src, p + 8) & kmask(n - p - 8) : 0;
  if (fp8) {   // k_gatherfp's first fingerprint, from the same source words (bm=3)
    u32 h = 0;
    if (partial && p + 8 < n) {
      // A short final suffix still needs its valid nibbles. PAD covers the load, the walk masks the rest.
      const u64 v = ld64a(src, p + 8);
      h = fold4((u32)v) | (fold4((u32)(v >> 32)) << 16);
    } else if (p + 16 <= n) { const u64 v = ld64a(src, p + 8); h = ((u32)v ^ (u32)(v >> 32) * 0x9E3779B1u) | 1u; }
    fp8[i] = h;
  }
}
// fingerprints for the k=8 walk: per sorted entry, a nonzero 32-bit hash of the 8 bytes at offset 8 << k, for
// k < NFP (0 where they run past the frame), stored k-major so the walk reads them coalesced
#define NFP 7
__global__ void k_gatherfp(const u64 * __restrict__ src, u32 n, const u32 * __restrict__ pos, u32 * __restrict__ fp, int nfp = NFP)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 q = pos[i];
#pragma unroll
  for (int k = 0; k < NFP; ++k) {
    if (k >= nfp) break;
    const u32 o = 8u << k;
    u32 h = 0;
    if ((u64)q + o + 8 <= n) { const u64 v = ld64a(src, q + o); h = ((u32)v ^ (u32)(v >> 32) * 0x9E3779B1u) | 1u; }
    fp[(size_t)k * n + i] = h;
  }
}
// one thread per sorted index: the D nearest exact k-byte matches within maxOff, reduced to the Pareto
// frontier as they come (nearest first), the longest FF kept.  Lengths are capped at lencap.
// A k=8 walk that runs out of its hash-collision budget sets this bit in its count (Codex turn 5).
static constexpr u32 WALK_HASH_CUTOFF = 0x80;
#ifndef WALK_MINB   // -DWALK_MINB=N: ask for N blocks of 256 an SM (a register cap) in the walks; 0 = none
#define WALK_MINB 0
#endif
#if WALK_MINB > 0
#define WALK_LB __launch_bounds__(256, WALK_MINB)
#else
#define WALK_LB __launch_bounds__(256)
#endif
// Each sorted index owns a distinct p. The k=8 walk left na long records at
// the front of this row. Make room for the retained shorts, moving high to
// low before writing any shorts. The row can be full already (ns == 0).
__device__ __forceinline__ u32 prepend_space(Match *row, u32 na, u32 nr)
{
  const u32 ns = min(nr, FMAX - na);
  if (ns) for (u32 k = na; k; --k) row[ns + k - 1] = row[k - 1];
  return ns;
}
// k4x=2: in an exact four-byte run there can only be four short records. Keep their
// distances in scalars. Positions are increasing, so checking the window only on
// improvements is sufficient. Once outside, no subsequent record can be in range.
template<bool Direct>
__device__ __forceinline__ void walk_short4(u32 i, u32 p, u32 D, u32 window, u32 stop,
    const u32 *pos, WalkPrefixes<Direct> pfx, u64 my, u32 na, Match *row, u8 *cnt)
{
  const u32 lo = i - min(i, D);
  u32 d4 = 0, d5 = 0, d6 = 0, d7 = 0, nr = 0, need = 0;
  u32 j = i;
  if (na < FMAX) {
    while (j > lo) {
      const u64 diff = my ^ pfx[--j];
      if ((u32)diff || !diff) break;   // different key, or an 8-byte match owned by the long walk
      const u32 hi = (u32)(diff >> 32);
      if (hi & need) continue;
      const u32 d = p - pos[j];
      if (d > window) break;
      const u32 len = 4 + ((u32)__ffs(hi) - 1) / 8;
      if (len == 4) d4 = d;
      if (len == 5) d5 = d;
      if (len == 6) d6 = d;
      if (len == 7) d7 = d;
      ++nr;
      if (len == 7 || len > stop) break;
      need = 0xffffffffu >> (8 * (7 - len));   // the next record must agree through byte len
    }
  }
  WS(4, 0, i - j);
  const u32 ns = prepend_space(row, na, nr);
  u32 t = ns;
  if (d7 && t) row[--t] = Match{d7, 7};
  if (d6 && t) row[--t] = Match{d6, 6};
  if (d5 && t) row[--t] = Match{d5, 5};
  if (d4 && t) row[--t] = Match{d4, 4};
  *cnt = (u8)(ns + na);
}
// Frames searched together (pieces of one frame, one after another from `from`, each `piece`
// long but the last): where p's own ends.  A match is cut there, as if it were searched alone:
// how many are searched at once must not show in what is written.
__device__ __forceinline__ u32 piece_end(u32 p, u32 from, u32 piece, u32 n)
{
  if (piece >= n - from) return n;
  return min(n, from + ((p - from) / piece + 1) * piece);
}
template<int FF, bool TB = false, bool DS = false, bool Short4 = false, bool Tiled = false>
__global__ void WALK_LB k_walk(const u64 * __restrict__ src, u32 n, int k, u32 D, u32 window, u32 distCap, u32 lencap,
                       const u32 * __restrict__ key, const u32 * __restrict__ pos, const u64 * __restrict__ gathered,
                       Match * __restrict__ out, u8 * __restrict__ cnt, u32 stop = 0xffffffffu,
                       const u64 * __restrict__ pfx2 = nullptr,
                       const u32 * __restrict__ fp = nullptr,
                       const u32 * __restrict__ rank = nullptr, u32 first = 0, u32 count = 0, u32 from = 0, u32 piece = 0xffffffffu)
{
  // from: rows are wanted for positions from here on (what comes before is history: found, not searched)
  // fp (k_gatherfp's): a candidate that differs from this position in the 8 bytes at the largest offset 8 << k
  // with 8 << k <= best - 7 (bytes wholly inside 0..best) cannot reach best + 1: passed over without a source read
  // Short4: out and cnt are the only handles to the k=8 frontier, now merged in place.
  static_assert(!Short4 || FF == FMAX);
  // pfx2 (bytes 8..15 of each sorted entry, gathered like pfx): lengths up to 16 without the source, and a
  // candidate that differs in them and cannot beat the best so far is passed over without a source read
  // Short4 (beside a k=8 walk at least as deep): short8, only matches of k..7 bytes,
  // read from the gathered prefixes alone.  The walk ends at the nearest 8-byte match — that one is the k=8
  // walk's, and every shorter match past it is farther and shorter, so dominated — and at a 7-byte match,
  // which nothing short can beat.  A position whose k=8 walk ran out of its collision budget walks in full.
  // Tiled: launch in source order. Only the output row is tile-relative.
  const u32 t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (Tiled ? count : n)) return;
  const u32 p = Tiled ? first + t : pos[t], i = Tiled ? rank[p] : t;
  if (!Tiled && p < from) return;
  const u32 row = Tiled ? t : p - from;
  const WalkPrefixes<Tiled> pfx{src, pos, gathered};
  // FF == 1 (the HC3 probe) is read without its count: an empty slot must say so, or it keeps the last batch's
  const u32 end = Tiled ? n : piece_end(p, from, piece, n);
  if (p + 8 > end) { if (cnt) cnt[row] = 0; if (FF == 1) out[row] = Match{ 0, 0 }; return; }   // cnt null: no count (HC3)
  const u32 longCount = Short4 ? cnt[row] : 0, na = longCount & ~WALK_HASH_CUTOFF;
  if (Tiled && !i) { cnt[row] = (u8)na; return; }
#ifdef MUT_NOFALLBACK   // mutation test: the k=4 walk ignores the k=8 walk's cutoff
  const bool short8 = Short4;
#else
  const bool short8 = Short4 && !(longCount & WALK_HASH_CUTOFF);
#endif
  const u64 m = kmask(k), my = Tiled ? ld64a(src, p) : pfx[i], pk = my & m, my2 = pfx2 ? pfx2[i] : 0;
  const u32 myk = Tiled ? prefix_key(pk, k) : key[i];
  // k_keys maps two prefixes to 0xfffffffe. Retain the ordinary skip budget for that key,
  // and the full walk for a k=8 cutoff. Only the fused k=4 launch instantiates Short4.
  if (Short4 && short8 && myk != 0xfffffffeu) {
    walk_short4(i, p, D, window, stop, pos, pfx, my, na, out + (size_t)row * FMAX, cnt + row);
    return;
  }
  u32 maxOff = p < window ? p : window;
  if (maxOff > distCap) maxOff = distCap;
  const u32 lim = end - p < lencap ? end - p : lencap;
  Match ring[FF];
  int rn = 0;
  u32 best = 2, found = 0, skip = 0, status = 0;
#ifdef WALK_STATS
  u32 st0 = 0, st1 = 0, st2 = 0, st3 = 0, st4 = 0, st5 = 0, st6 = 0, st7 = 0, st8 = 0;
  // what a filter could reject, of the tail checks: sT checks, sF failing; rejectable by exact 8 bytes at offset 8,
  // at 8 or 16, at the largest power-of-2 offset <= best - 7 (fp=1's), at the largest multiple of 8 <= best - 7
  u32 sT = 0, sF = 0, sR8 = 0, sR816 = 0, sRpow = 0, sRm8 = 0;
  // the length chain: a candidate's length from the previous one's and the two neighbours' common prefix
  u32 sDet = 0, sViol = 0, sTie = 0, sTieW = 0, sFirst = 0, sStart = 0, sTieOver = 0;
  bool chainOK = false; u32 Lprev = 0, qprev = 0;
#endif
  u64 ptail = 0;
  int fk = -1; u32 myfp = 0;            // the fingerprint in use for the current best, and this position's
  for (u32 j = i; j-- > 0 && found < D;) {
#ifdef WALK_STATS
    ++st0;
#endif
    const u64 x = pfx[j];
    if ((x & m) != pk) {
      if ((Tiled ? prefix_key(x & m, k) : key[j]) != myk) break;
      if (++skip > 64) { if (k == 8) status = WALK_HASH_CUTOFF; break; }
#ifdef WALK_STATS
      chainOK = false;
#endif
      continue;
    }
    const u32 q = pos[j], d = p - q;
    if (d > maxOff) break;
    ++found;
    const u64 df = x ^ my;
    if (short8 && !df) break;
    u32 l;
    if (df) l = ((u32)__ffsll((long long)df) - 1) / 8;
    else {
#ifdef WALK_NOSRC   // diagnostic only: what the walk costs without its source reads
      l = 8;
#else
      if (pfx2) {
        const u64 d2 = pfx2[j] ^ my2;
        if (d2) l = 8 + ((u32)__ffsll((long long)d2) - 1) / 8;
        else {
          if (best >= 16 && ld64a(src, q + best - 7) != ptail) continue;   // cannot beat best
          l = 16 + dcount(src, p + 16, q + 16, lim > 16 ? lim - 16 : 0);
        }
      } else {
#ifdef WALK_STATS
        ++st1;
        if (p + 16 <= n && q + 16 <= n) {
          const u64 nx = ld64a(src, q + 8) ^ ld64a(src, p + 8);
          const u32 e = nx ? ((u32)__ffsll((long long)nx) - 1) / 8 : 8;
          st6 += e >= 1; st7 += e >= 4; st8 += e >= 8;
        }
        {
          const u32 Lx = 8 + dcount(src, p + 8, q + 8, lim - 8);   // exact, capped at lim
          if (best >= 8) {
            ++sT; sF += Lx <= best;
            if (best >= 15) {
              const bool d8 = ld64a(src, q + 8) != ld64a(src, p + 8);
              sR8 += d8;
              sR816 += d8 || (best >= 23 && ld64a(src, q + 16) != ld64a(src, p + 16));
              int kk = 31 - __clz((best - 7) >> 3); if (kk > 6) kk = 6;
              const u32 op = 8u << kk, om = ((best - 7) / 8) * 8;
              sRpow += ld64a(src, q + op) != ld64a(src, p + op);
              sRm8 += ld64a(src, q + om) != ld64a(src, p + om);
            }
          }
          if (chainOK) {   // the neighbour before this one in the run was the last candidate
            const u32 A = 8 + dcount(src, qprev + 8, q + 8, lim - 8);
            if (A != Lprev) { ++sDet; if ((A < Lprev ? A : Lprev) != Lx) ++sViol; }
            else { ++sTie; sTieW += (Lx - Lprev) / 8 + 1; sTieOver += Lx > best; }
          } else if (j + 1 == i) ++sFirst; else ++sStart;
          chainOK = true; Lprev = Lx; qprev = q;
        }
        if (best >= 8) { ++st2; if (ld64a(src, q + best - 7) != ptail) continue; ++st3; }
        l = 8 + dcount(src, p + 8, q + 8, lim - 8); ++st4; st5 += (l - 8) / 8 + 1;
#else
        if (fp && myfp && fp[(size_t)fk * n + j] != myfp) continue;          // differs inside 0..best
        if (TB) { if (best >= 8 && ((const u8 *)src)[q + best] != (u8)ptail) continue; }
        else if (best >= 8 && ld64a(src, q + best - 7) != ptail) continue;   // cannot beat best
        l = 8 + (DS ? dcount_s(src, p + 8, q + 8, lim - 8) : dcount(src, p + 8, q + 8, lim - 8));
#endif
      }
#endif
    }
    if (l > lim) l = lim;
    if (l > best) {
      if (rn == FF) { for (int t = 1; t < FF; ++t) ring[t - 1] = ring[t]; --rn; }
      ring[rn].off = d; ring[rn].len = l; ++rn;
      best = l;
      if (best >= lim || best > stop || (short8 && best >= 7)) break;   // stop: a length the parse takes at once (> sufficient_len)
      if (best >= 8) ptail = TB ? ((const u8 *)src)[p + best] : ld64a(src, p + best - 7);
      if (fp && best >= 15) {
        int k = 31 - __clz((best - 7) >> 3); if (k > NFP - 1) k = NFP - 1;
        if (k != fk) { fk = k; myfp = fp[(size_t)k * n + i]; }
      }
    }
  }
#ifdef WALK_STATS
  WS(k, 0, st0); WS(k, 1, st1); WS(k, 2, st2); WS(k, 3, st3); WS(k, 4, st4); WS(k, 5, st5); WS(k, 6, st6); WS(k, 7, st7); WS(k, 8, st8);
  WS(k, 9, sT); WS(k, 10, sF); WS(k, 11, sR8); WS(k, 12, sR816); WS(k, 13, sRpow); WS(k, 14, sRm8);
  WS(k, 15, sDet); WS(k, 16, sViol); WS(k, 17, sTie); WS(k, 18, sTieW); WS(k, 19, sFirst); WS(k, 20, sStart); WS(k, 21, sTieOver);
#endif
  if constexpr (Short4) {
    Match * A = out + (size_t)row * FMAX;
    if (short8) {
      // certified: this walk's entries (k..7 bytes, nearer than the nearest 8-byte match) precede every k=8
      // entry (8+ bytes, at that match or farther) in distance and in length, so the two lists end to end are
      // already the merged frontier: keep its last FMAX (lim >= 8 here, so no capped length ties across them)
      const u32 ns = prepend_space(A, na, (u32)rn);
      for (u32 t = 0; t < ns; ++t) A[t] = ring[rn - ns + t];
      cnt[row] = (u8)(ns + na);
      return;
    }
    Match r[FMAX + FF];
    u32 ia = 0, ib = 0, mn = 0, mb = 2;
    while (ia < na || ib < (u32)rn) {
      Match c;
      if (ib >= (u32)rn || (ia < na && (A[ia].off < ring[ib].off || (A[ia].off == ring[ib].off && A[ia].len >= ring[ib].len)))) c = A[ia++];
      else c = ring[ib++];
      if (c.len <= mb) continue;
      mb = c.len; r[mn++] = c;
    }
    // The collision fallback has consumed the entire old row into r.
    const u32 keep = min(mn, (u32)FMAX);
    for (u32 t = 0; t < keep; ++t) A[t] = r[mn - keep + t];
    cnt[row] = (u8)keep;
  } else {
    for (int t = 0; t < rn; ++t) out[(size_t)row * FF + t] = ring[t];
    if (FF == 1 && rn == 0) out[row] = Match{ 0, 0 };
    if (cnt) cnt[row] = (u8)(rn | status);
  }
}
// bm=1, the k=8 walk with bit-mask rejection (Codex turn 7).  k_segflag + a max-scan give each sorted entry the
// start of its stretch: the entries before it that share its key AND its 8 bytes, with nothing between (a run's
// start or a hash collision ends a stretch)
__global__ void k_segflag(u32 n, const u32 * __restrict__ key, const u64 * __restrict__ pfx, u32 * __restrict__ v)
{
  const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  v[j] = (j == 0 || key[j] != key[j - 1] || pfx[j] != pfx[j - 1]) ? j : 0;
}
struct MaxU32 { __device__ __forceinline__ u32 operator()(u32 a, u32 b) const { return a > b ? a : b; } };
// With one aligned load we can check the last 1..8 bytes through best. A mismatch
// still rules out every improvement. A shorter test can admit extra full compares.
template<bool Aligned>
__device__ __forceinline__ bool tail_diff(const u64 *src, u32 end, u64 ptail)
{
  if constexpr (!Aligned) return ld64a(src, end - 7) != ptail;
  const u32 shift = (7 - (end & 7)) * 8;
  return ((__ldg(src + (end >> 3)) ^ (ptail >> shift)) << shift) != 0;
}
// The plain k=8 walk's frontier, exactly, with its candidates taken up to 32 at a time inside the stretch.
// A mask drops those whose fingerprints differ within bytes 0..best. Only the rest are read, nearest
// first. Every stretch entry is an exact 8-byte match, so the stretch needs no prefix or key reads.
// The D-th candidate is entry i - D. Past the stretch the plain loop goes on.
template<int FF, bool Partial = false, bool Warm = false, bool Aligned = false>
__global__ void WALK_LB k_walk8bm(const u64 * __restrict__ src, u32 n, u32 D, u32 window, u32 lencap,
                          const u32 * __restrict__ key, const u32 * __restrict__ pos, const u64 * __restrict__ pfx,
                          Match * __restrict__ out, u8 * __restrict__ cnt, u32 stop,
                          const u32 * __restrict__ fp, const u32 * __restrict__ seg, int mode, u32 from, u32 piece)
{
  // mode (bm=N): & 2 filters by bytes 8..15 only (no 16..23); & 4 takes the nearest candidate alone first
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 p = pos[i];
  if (p < from) return;          // history
  const u32 row = p - from, end = piece_end(p, from, piece, n);
  if (p + 8 > end) { cnt[row] = 0; return; }
  const u64 my = pfx[i];
  const u32 myk = key[i];
  const u32 maxOff = p < window ? p : window;
  const u32 lim = end - p < lencap ? end - p : lencap;
  Match ring[FF];
  int rn = 0;
  u32 best = 2, found = 0, skip = 0, status = 0;
  u64 ptail = 0;
  bool done = false;
  const u32 myf8 = fp[i], myf16 = (Partial || (mode & 2)) ? 0 : fp[(size_t)n + i];
#ifdef WALK_STATS
  u32 visits = 0, rejected = 0, early = 0, tails = 0, passed = 0;
#endif
  const u32 ss = seg[i], lo = i - ss >= D ? i - D : ss;
  u32 j0 = i;
  if (!Partial && (mode & 4) && lo < i) {   // the nearest candidate alone first: it always sets best (>= 8), so the first mask can use it
    const u32 q = pos[i - 1], d = p - q;
    if (d > maxOff) done = true;
    else {
      u32 l = 8 + dcount(src, p + 8, q + 8, lim - 8);
      if (l > lim) l = lim;
      ring[0].off = d; ring[0].len = l; rn = 1; best = l;
      if (best >= lim || best > stop) done = true;
      else ptail = ld64a(src, p + best - 7);
    }
    j0 = i - 1;
  }
  for (; !done && j0 > lo;) {
    // The first mask is blind. Use the same loop for a four-entry prologue
    // so that the partial fingerprint can reject entries 5..32 even at best=8.
    const u32 nb = min(j0 - lo, Warm && j0 == i ? 4u : 32u);
    u32 mask = nb == 32 ? 0xffffffffu : (1u << nb) - 1;
    if (Partial && best >= 8) {
      // Only bytes 8..min(best,15) are necessary to improve. best can only grow inside the block.
      const u32 bits = 4 * min(best - 7, 8u);
      const u32 need = 0xffffffffu >> (32 - bits);
#pragma unroll 8
      for (u32 u = 0; u < nb; ++u)
        if ((fp[j0 - 1 - u] ^ myf8) & need) mask &= ~(1u << u);
    } else if (!Partial && best >= 15) {
      const bool f16 = best >= 23 && !(mode & 2);
#pragma unroll 8
      for (u32 u = 0; u < nb; ++u) {
        const u32 j = j0 - 1 - u;
        if (fp[j] != myf8 || (f16 && fp[(size_t)n + j] != myf16)) mask &= ~(1u << u);
      }
    }
#ifdef WALK_STATS
    visits += nb;
    rejected += nb - __popc(mask);
    if (best < 15) early += nb - __popc(mask);
#endif
    while (mask) {
      const u32 u = __ffs(mask) - 1;
      mask &= mask - 1;
      const u32 q = pos[j0 - 1 - u], d = p - q;
      if (d > maxOff) { done = true; break; }
#ifdef WALK_STATS
      tails += best >= 8;
#endif
      if (best >= 8 && tail_diff<Aligned>(src, q + best, ptail)) continue;
#ifdef WALK_STATS
      passed += best >= 8;
#endif
      u32 l = 8 + dcount(src, p + 8, q + 8, lim - 8);
      if (l > lim) l = lim;
      if (l > best) {
        if (rn == FF) { for (int t = 1; t < FF; ++t) ring[t - 1] = ring[t]; --rn; }
        ring[rn].off = d; ring[rn].len = l; ++rn;
        best = l;
        if (best >= lim || best > stop) { done = true; break; }
        if (best >= 8) ptail = ld64a(src, p + best - 7);
      }
    }
    j0 -= nb;
  }
#ifdef WALK_STATS
  atomicAdd(g_bm, (unsigned long long)visits);
  atomicAdd(g_bm + 1, (unsigned long long)rejected);
  atomicAdd(g_bm + 2, (unsigned long long)early);
  atomicAdd(g_bm + 3, (unsigned long long)tails);
  atomicAdd(g_bm + 4, (unsigned long long)passed);
#endif
  if (!done && i - ss < D) {   // past the stretch: the plain loop, as k_walk runs it for k=8
    found = i - ss;
    for (u32 j = ss; j-- > 0 && found < D;) {
      const u64 x = pfx[j];
      if (x != my) {
        if (key[j] != myk) break;
        if (++skip > 64) {
          // A mask can hide the first out-of-window entry. The plain walk stops there,
          // so only report a cutoff if the whole stretch was in range.
          if (ss == i || p - pos[ss] <= maxOff) status = WALK_HASH_CUTOFF;
          break;
        }
        continue;
      }
      const u32 q = pos[j], d = p - q;
      if (d > maxOff) break;
      ++found;
      if (best >= 8 && ld64a(src, q + best - 7) != ptail) continue;
      u32 l = 8 + dcount(src, p + 8, q + 8, lim - 8);
      if (l > lim) l = lim;
      if (l > best) {
        if (rn == FF) { for (int t = 1; t < FF; ++t) ring[t - 1] = ring[t]; --rn; }
        ring[rn].off = d; ring[rn].len = l; ++rn;
        best = l;
        if (best >= lim || best > stop) break;
        if (best >= 8) ptail = ld64a(src, p + best - 7);
      }
    }
  }
  for (int t = 0; t < rn; ++t) out[(size_t)row * FF + t] = ring[t];
  cnt[row] = (u8)(rn | status);
}
// h3=3: exact three-byte keys in stable order. Only the preceding entry can be the HC3 hit,
// and the gathered prefixes give its length to 7 bytes without a source read.  If all eight
// agree, the k=8 walk usually measured this very pair: given its frontier (a), its first
// entry, when its offset is this one, gives the length (a full ring may have evicted the
// pair, or a hash collision stopped the walk, so the offset is checked).  gzstd passes no
// frontier.  MEASURED v0.19.4, one H100, 100 MB of a tar, match finding per 100 MB at -19:
// 105.1 ms as here; 106.0 with the frontier (its reads cost more than the lengths they
// save); 109.8 reading both ends from the source in place of the gather.
__global__ void k_hc3(const u64 * __restrict__ src, u32 n, u32 window, u32 cap,
                      const u32 * __restrict__ pos, const u64 * __restrict__ pfx,
                      const Match * __restrict__ a, const u8 * __restrict__ ca, Match * __restrict__ out, u32 from = 0)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 p = pos[i];
  if (p < from) return;          // history
  Match m{};
  if (i && p + 8 <= n) {
    const u64 diff = pfx[i] ^ pfx[i - 1];
    const u32 d = p - pos[i - 1];
    if (!(diff & 0xffffffull) && d <= min(window, (1u << 18) - 1)) {
      m.off = d;
      if (diff) m.len = ((u32)__ffsll((long long)diff) - 1) / 8;
      else {
        if (a && (ca[p] & ~WALK_HASH_CUTOFF)) {
          const Match first = a[(size_t)p * FMAX];
          if (first.off == d) m.len = first.len;
        }
        WS(3, m.len ? 22 : 23, 1);
        if (!m.len) m.len = 8 + dcount(src, p + 8, p - d + 8, min(n - p, cap) - 8);
      }
    }
  }
  out[p - from] = m;    // no count, including at the final seven positions
}
__global__ void k_merge(u32 n, int Fk, const Match * __restrict__ a, const u8 * __restrict__ ca,
                        const Match * __restrict__ b, const u8 * __restrict__ cb, Match * __restrict__ out, u8 * __restrict__ co)
{
  const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n) return;
  const Match * A = a + (size_t)p * FMAX, * B = b + (size_t)p * FMAX;
  const u32 na = ca[p] & ~WALK_HASH_CUTOFF, nb = cb[p];
  Match r[2 * FMAX];
  u32 ia = 0, ib = 0, rn = 0, best = 2;
  while (ia < na || ib < nb) {
    Match c;
    if (ib >= nb || (ia < na && (A[ia].off < B[ib].off || (A[ia].off == B[ib].off && A[ia].len >= B[ib].len)))) c = A[ia++];
    else c = B[ib++];
    if (c.len <= best) continue;
    best = c.len; r[rn++] = c;
  }
  const u32 keep = rn < (u32)Fk ? rn : (u32)Fk;
  for (u32 t = 0; t < keep; ++t) out[(size_t)p * FMAX + t] = r[rn - keep + t];
  co[p] = (u8)keep;
}
// E9: add up to NN single candidates (the nearest match of at least k bytes, one per key length) to the
// merged frontier: each enters the Pareto set (distance up, length up) unless an entry dominates it
__global__ void k_hist(const u8 * __restrict__ src, u32 n, u32 * __restrict__ hist)
{
  __shared__ u32 h[256];
  for (u32 t = threadIdx.x; t < 256; t += blockDim.x) h[t] = 0;
  __syncthreads();
  for (u32 p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) atomicAdd(&h[src[p]], 1u);
  __syncthreads();
  for (u32 t = threadIdx.x; t < 256; t += blockDim.x) if (h[t]) atomicAdd(&hist[t], h[t]);
}

// ---------------------------------------------------------------- prices (zstd_opt.c, as E6)
__constant__ u8 c_LLbits[36] = { 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 1,1,1,1,2,2,3,3, 4,6,7,8,9,10,11,12, 13,14,15,16 };
__constant__ u8 c_MLbits[53] = { 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
                                 1,1,1,1,2,2,3,3, 4,4,5,7,8,9,10,11, 12,13,14,15,16 };
__constant__ u8 c_LLcode[64] = { 0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15, 16,16,17,17,18,18,19,19, 20,20,20,20,21,21,21,21,
                                 22,22,22,22,22,22,22,22, 23,23,23,23,23,23,23,23, 24,24,24,24,24,24,24,24, 24,24,24,24,24,24,24,24 };
__constant__ u8 c_MLcode[128] = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
  32,32,33,33,34,34,35,35,36,36,36,36,37,37,37,37, 38,38,38,38,38,38,38,38,39,39,39,39,39,39,39,39,
  40,40,40,40,40,40,40,40,40,40,40,40,40,40,40,40, 41,41,41,41,41,41,41,41,41,41,41,41,41,41,41,41,
  42,42,42,42,42,42,42,42,42,42,42,42,42,42,42,42, 42,42,42,42,42,42,42,42,42,42,42,42,42,42,42,42 };
__device__ __forceinline__ u32 LLcode(u32 ll) { return ll > 63 ? hb32(ll) + 19 : c_LLcode[ll]; }
__device__ __forceinline__ u32 MLcode(u32 mlb) { return mlb > 127 ? hb32(mlb) + 36 : c_MLcode[mlb]; }
__host__ __device__ __forceinline__ u32 Wt(const St & s, u32 raw)
{
  const u32 st = raw + 1, h = hb32(st);
  return s.opt ? h * 256 + ((st << 8) >> h) : h * 256;
}
__host__ __device__ __forceinline__ void set_base(St & s)
{
  s.litBase = Wt(s, s.litSum); s.llBase = Wt(s, s.llSum); s.mlBase = Wt(s, s.mlSum); s.ofBase = Wt(s, s.ofSum);
}
__device__ __forceinline__ int lit_price(const St & s, u8 b)
{
  const u32 mx = s.litBase - 256;
  u32 w = Wt(s, s.lit[b]);
  if (w > mx) w = mx;
  return (int)(s.litBase - w);
}
__device__ __forceinline__ int ll_price(const St & s, u32 ll)
{
  u32 extra = 0;
  if (ll >= (1u << 17)) { ll = (1u << 17) - 1; extra = 256; }
  const u32 c = LLcode(ll);
  return (int)(extra + c_LLbits[c] * 256 + s.llBase - Wt(s, s.ll[c]));
}
// Different lengths in the same warp index different constant-memory bytes.
// Derive both fields directly. The first 32 codes are identity with no extra bits.
template<bool Arithmetic = false>
__device__ __forceinline__ int match_price(const St & s, u32 offBase, u32 ml)
{
  const u32 oc = hb32(offBase);
  u32 p = oc * 256 + s.ofBase - Wt(s, s.of[oc]);
  if (s.opt < 2 && oc >= 20) p += (oc - 19) * 2 * 256;
  const u32 x = ml - 3;
  u32 mc, bits;
  if constexpr (Arithmetic) {
    if (x < 32)       { mc = x; bits = 0; }
    else if (x < 40)  { mc = 32 + ((x - 32) >> 1); bits = 1; }
    else if (x < 48)  { mc = 36 + ((x - 40) >> 2); bits = 2; }
    else if (x < 64)  { mc = 38 + ((x - 48) >> 3); bits = 3; }
    else if (x < 96)  { mc = 40 + ((x - 64) >> 4); bits = 4; }
    else if (x < 128) { mc = 42; bits = 5; }
    else              { bits = hb32(x); mc = bits + 36; }
  } else {
    mc = MLcode(x); bits = c_MLbits[mc];
  }
  p += bits * 256 + s.mlBase - Wt(s, s.ml[mc]);
  return (int)(p + 256 / 5);
}
__host__ __device__ u32 downscale(u32 * t, u32 last, u32 shift, int base1)
{
  u32 sum = 0;
  for (u32 i = 0; i <= last; ++i) { const u32 b = base1 ? 1 : (t[i] > 0); t[i] = b + (t[i] >> shift); sum += t[i]; }
  return sum;
}
__host__ __device__ u32 scale(u32 * t, u32 last, u32 logTarget)
{
  u32 sum = 0;
  for (u32 i = 0; i <= last; ++i) sum += t[i];
  const u32 f = sum >> logTarget;
  return f <= 1 ? sum : downscale(t, last, hb32(f), 1);
}
__host__ __device__ void rescale(St & s)
{
  s.litSum = scale(s.lit, 255, 12); s.llSum = scale(s.ll, 35, 11);
  s.mlSum = scale(s.ml, 52, 11); s.ofSum = scale(s.of, 31, 11);
  set_base(s);
}
__device__ __forceinline__ void update_stats(St & s, u32 llen, const u8 * lits, u32 offBase, u32 mlen)
{
  for (u32 u = 0; u < llen; ++u) s.lit[lits[u]] += 2;
  s.litSum += llen * 2;
  { const u32 c = LLcode(llen); s.ll[c > 35 ? 35 : c]++; s.llSum++; }   // zstd's blocks keep llen < 2^17
  s.of[hb32(offBase)]++; s.ofSum++;
  s.ml[MLcode(mlen - 3)]++; s.mlSum++;
}
// rc is in 0..3. A variable array subscript can force the three reps into local memory.
__device__ __forceinline__ u32 scalar_distance(const u32 rep[3], u32 rc)
{
  return rc == 0 ? rep[0] : rc == 1 ? rep[1] : rc == 2 ? rep[2] : rep[0] - 1;
}
template<bool Scalar = false>
__device__ __forceinline__ void new_rep(u32 out[3], const u32 rep[3], u32 offBase, u32 ll0)
{
  out[0] = rep[0]; out[1] = rep[1]; out[2] = rep[2];
  if (offBase > 3) { out[2] = out[1]; out[1] = out[0]; out[0] = offBase - 3; return; }
  const u32 rc = offBase - 1 + ll0;
  if (rc > 0) {
    const u32 cur = Scalar ? scalar_distance(rep, rc) : (rc == 3 ? rep[0] - 1 : rep[rc]);
    out[2] = rc >= 2 ? rep[1] : rep[2]; out[1] = rep[0]; out[0] = cur;
  }
}
template<bool Scalar, class Entry>
__device__ __forceinline__ void new_rep_from_opt(u32 out[3], const Entry & o, u32 offBase, u32 ll0)
{
  const u32 r[3] = { o.rep(0), o.rep(1), o.rep(2) }; new_rep<Scalar>(out, r, offBase, ll0);
}
template<bool Scalar = false>
__device__ __forceinline__ u32 offbase_to_dist(const u32 rep[3], u32 offBase, u32 ll0)
{
  if (offBase > 3) return offBase - 3;
  const u32 rc = offBase - 1 + ll0;
  return Scalar ? scalar_distance(rep, rc) : (rc == 3 ? rep[0] - 1 : rep[rc]);
}

// ---------------------------------------------------------------- the DP (E6's dp_segment)
struct DpArgs {
  const u64 * src; const size_t * at;      // each frame's first word (frames searched together share one)
  const Match * list; const u8 * cnt;      // whole frames or one tile of candidate rows
  const Match * h3;                        // per frame fpos positions (len 0 = none)
  const size_t * row;                      // each frame's first row in the lists (null: the only frame's)
  const u32 * nh;                          // each frame's history: its segments, and the lists' rows, begin there
  u32 firstSeg = 0, listBase = 0, listEnd = 0xffffffffu;
  const u32 * nf;                          // each frame's length (null: every frame is n long)
  const St * seeds;                        // per frame
  u32 * collect;                           // per frame 377 counters (pass 1) or null
  Seq * seqs; u32 * counts;                // per segment maxPer (last pass) or null
  u32 n, S, H, nsegPerFrame, nseg, maxPer;
  u32 window, minMatch, sufficient, adapt;
  unsigned long long * edges;
  u32 segPerRegion, nregPerFrame;          // seeds and statistics per region of segPerRegion segments
  const u32 * start; const u32 * initrep;  // handoff (pass 2): where each segment starts, its first repcodes
  u32 * endOut; u32 * repOut;              // every pass: where each segment's parse ended, its last repcodes
  u32 p1stride = 1;                        // pass 1 (warp kernel): parse every p1stride-th segment of a region only
  long long * segt = nullptr;              // E7_SEGT: per segment, the warp's cycles (warp kernel)
  const u32 * segmap = nullptr;            // p1s: block -> segment (the kept segments only; grid = their count)
};
static int g_occ = 0;                      // E7_SEGT: the last warp-kernel launch's resident blocks per SM
static u32 g_p1occ = 0, g_p2occ = 0;        // E7_P1OCC / E7_P2OCC: cap resident warps with shared-memory padding
static int g_carve = -1;                   // E7_CARVE=N: preferred shared-memory carve-out, percent

// ---------------------------------------------------------------- the DP, one WARP per segment
// The same algorithm as k_dp (and E6), reorganized for a warp: the lookahead (opt), the price statistics
// and the match list live in shared memory; a position's edge relaxation -- the heavy step, one edge
// per match length -- is spread over the lanes (distinct lengths never write the same position); the
// repcode checks run one per lane; the serial steps run on lane 0 and are broadcast.
#define FULL 0xffffffffu
__device__ __forceinline__ u32 bcast(u32 v) { return __shfl_sync(FULL, v, 0); }

// the candidates of WIN consecutive positions, staged in shared memory (one coalesced load per WIN positions)
#ifndef WIN
#define WIN 16
#endif
struct Win { Match list[WIN * FMAX]; Match h3[WIN]; u8 cnt[WIN]; };

// All lanes call. The result count is uniform and the list is in mt[] (shared).
template<bool Fast, int Tune>
__device__ u32 wget_matches(const DpArgs & a, const u8 * src, const Match * list, const u8 * cnt, const Match * h3,
                            Match * mt, u32 p, u32 iend, const u32 rep[3], u32 ll0, u32 lengthToBeat, u32 lane,
                            Win * win, u32 & wb)
{
  const u64 * w = (const u64 *)src;
  const u32 mm = a.minMatch;
  const u32 maxOff = p < a.window ? p : a.window;
  // Probe the first word with one lane per repcode. Only an exact word hit
  // recruits the rest of its eight-lane group to extend by 64 bytes at a time.
  const u32 grp = lane >> 3, sub = lane & 7;
  u32 ro = 0;
  bool act = false;
  if (grp < 3) {
    const u32 rc = ll0 + grp;
    ro = (Tune & 1) ? scalar_distance(rep, rc) : (rc == 3 ? rep[0] - 1 : rep[rc]);
    act = ro - 1 < maxOff;
#ifdef ABL_NOREP
    act = false;
#endif
  }
  const u32 lim = iend - p;
  u32 len = 0;
  if (act && sub == 0) {
    // Both DP callers stop lookahead at iend - 8 or earlier.
    const u64 x = ld64a(w, p) ^ ld64a(w, p - ro);
    len = x ? ((u32)__ffsll((long long)x) - 1) / 8 : 8;
  }
  const u32 extend = __ballot_sync(FULL, len == 8 && lim > 8);
  if (extend) {
    act = (extend >> (grp * 8)) & 1u;
    for (u32 n0 = 8; ; n0 += 64) {
      bool mis = false; u32 here = 0;
      if (act) {
        const u32 o = n0 + sub * 8;
        if (o < lim) {
          u64 x = ld64a(w, p + o) ^ ld64a(w, p - ro + o);
          const u32 rem = lim - o;
          if (rem < 8) x |= ~0ull << (8 * rem);
          if (x) { mis = true; here = o + ((u32)__ffsll((long long)x) - 1) / 8; }
        } else { mis = true; here = lim; }
      }
      const u32 bm = __ballot_sync(FULL, mis);
      const u32 gm = (bm >> (grp * 8)) & 0xffu;
      const u32 got = __shfl_sync(FULL, here, (grp * 8 + (gm ? __ffs(gm) - 1 : 0)) & 31);
      if (act && gm) { len = got; act = false; }
      if (!__any_sync(FULL, act)) break;
    }
  }
  const u32 rl = len >= mm ? len : 0;
  const u32 r0 = __shfl_sync(FULL, rl, 0), r1 = __shfl_sync(FULL, rl, 8), r2 = __shfl_sync(FULL, rl, 16);
  u32 mnum = 0, best = lengthToBeat - 1;
  const u32 rls[3] = { r0, r1, r2 };
  for (u32 r = 0; r < 3; ++r) {
    const u32 len = rls[r];
    if (len > best) {
      best = len;
      if (lane == 0) { mt[mnum].off = r + 1; mt[mnum].len = len; }
      ++mnum;
      if (len > a.sufficient || p + len == iend) { __syncwarp(); return mnum; }
    }
  }
  // A sufficient repcode returns above without touching the frontier. On a
  // window miss, fetch only the pairs of entries the counts say can be read.
  if (p - wb >= WIN) {
    wb = p;
    const u32 q = p + lane;
    if (lane < WIN) {
      // Match starts stop before mstop, even with a halo. Only prefetch
      // lanes can reach the next tile. HC3 stays frame-wide.
      const u32 row = q - a.listBase;
      const u32 c = q < iend && q < a.listEnd ? cnt[row] : 0;
      win->cnt[lane] = c;
      if (c) {
        const uint4 * sl = (const uint4 *)(list + (size_t)row * FMAX);
        uint4 * dl = (uint4 *)(win->list + lane * FMAX);
#pragma unroll
        for (int j = 0; j < FMAX / 2; ++j) if (2 * j < c) dl[j] = __ldg(sl + j);
      }
      if (mm == 3 && q < iend) win->h3[lane] = h3[q];
    }
    __syncwarp();
  }
  const u32 wi = p - wb;
  if (mm == 3 && best < 3) {
    const Match e = win->h3[wi];
    if (e.len) {
      u32 l = e.len;
      if (l > iend - p) l = iend - p;
      if (l >= 3) {
        best = l;
        if (lane == 0) { mt[0].off = e.off + 3; mt[0].len = l; }
        mnum = 1;
        if (l > a.sufficient || p + l == iend) { __syncwarp(); return 1; }
      }
    }
  }
  const u32 c = win->cnt[wi];
  Match mine; mine.off = 0; mine.len = 0;
  if (lane < c) mine = win->list[wi * FMAX + lane];
  const u32 lim2 = iend - p;
  const u32 flen = mine.len < lim2 ? mine.len : lim2;
  bool kept;
  if constexpr (Fast) {
    // Merged offsets and lengths are nondecreasing. Out-of-window entries form a
    // suffix. Clipping preserves length order, so only the first tie at iend can win.
    const u32 prev = __shfl_up_sync(FULL, flen, 1);
    kept = lane < c && mine.off <= maxOff && flen >= mm && flen > best && (!lane || flen > prev);
  } else {
    // General prefix maximum, stopping at the first offset past the window and the first hit at iend.
    const u32 far = __ballot_sync(FULL, lane < c && mine.off > maxOff);
    const u32 alive = lane < c && (!far || lane < (u32)__ffs(far) - 1);
    const u32 e = alive && flen >= mm;
    u32 v = e ? flen : 0;
#pragma unroll
    for (int d = 1; d < FMAX; d <<= 1) { const u32 t = __shfl_up_sync(FULL, v, d); if (lane >= (u32)d && t > v) v = t; }
    u32 before = __shfl_up_sync(FULL, v, 1);
    if (lane == 0) before = 0;
    if (best > before) before = best;
    kept = e && flen > before;
    const u32 stop = __ballot_sync(FULL, kept && flen == lim2);
    if (stop) kept = kept && lane <= (u32)__ffs(stop) - 1;
  }
  const u32 km = __ballot_sync(FULL, kept);
  if (kept) { const u32 r = mnum + __popc(km & ((1u << lane) - 1)); mt[r].off = mine.off + 3; mt[r].len = flen; }
  mnum += __popc(km);
  __syncwarp();
  return mnum;
}

#ifdef DPW_PROF
__device__ unsigned long long g_prof[8];
#define PT(i) do { if (lane == 0) { const long long t_ = clock64(); prof[i] += t_ - tlast; tlast = t_; } } while (0)
#else
#define PT(i) do {} while (0)
#endif
template<int LA, bool Fast, int Tune, class Entry>
// 24 warps an SM asked for: 80 registers, no spills (e7-ptxas.txt); with the 20-byte Opt pass 1 then fits
// 21 (shared memory), pass 2 stays at 16, and both run faster (e7-minb.txt).  -DDPW_MINB=0: no cap (119).
// Not 1: a stated minimum of 1 lets ptxas use 152-154 registers (12 warps).
#ifndef DPW_MINB
#define DPW_MINB 24
#endif
// Turing and the 8.6/8.7 parts hold at most 16 blocks an SM: ptxas drops a larger minimum, and its
// register cap with it (the programming guide's own __CUDA_ARCH__ pattern for launch bounds).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870) && DPW_MINB > 16
#define DPW_MINB_ARCH 16
#else
#define DPW_MINB_ARCH DPW_MINB
#endif
#if DPW_MINB > 0
__global__ void __launch_bounds__(32, DPW_MINB_ARCH) k_dpw(DpArgs a)
#else
__global__ void __launch_bounds__(32) k_dpw(DpArgs a)
#endif
{
  constexpr bool Scalar = (Tune & 1) != 0, Arithmetic = (Tune & 2) != 0;
#ifdef DPW_PROF
  long long prof[8] = { 0 }, tlast = clock64();
#endif
  extern __shared__ __align__(16) u8 smem[];
  Entry * opt = (Entry *)smem;
  St * stp = (St *)(opt + LA + 16);
  Match * mt = (Match *)(stp + 1);
  Win * win = (Win *)(((uintptr_t)(mt + 32) + 15) & ~(uintptr_t)15);
  St * colp = (St *)(win + 1);              // pass 1 only: the launch gives pass 2 no room for it
  u32 wb = 0xffffffffu - WIN;               // no window yet (p - wb >= WIN for every p)
  const u32 lane = threadIdx.x;
  const u32 g = a.segmap ? a.segmap[blockIdx.x] : a.firstSeg + blockIdx.x;
  if (g >= a.nseg) return;
  const u32 f = g / a.nsegPerFrame, sg = g % a.nsegPerFrame;
  const u8 * src = (const u8 *)(a.src + a.at[f]);
  const u32 h = a.nh[f];                    // rows are asked for by frame position, never below h
  const ptrdiff_t row = (ptrdiff_t)(a.row ? a.row[f] : 0) - (ptrdiff_t)h;
  const Match * list = a.list + row * FMAX;
  const u8 * cnt = a.cnt + row;
  const Match * h3 = a.h3 ? a.h3 + row : nullptr;
  const u32 n = a.nf ? a.nf[f] : a.n, c0 = h + sg * a.S;
  if (c0 >= n) {   // gzstd: past a shorter frame's end, an empty segment, a plain end where it starts
    if (lane == 0) {
      if (a.counts) a.counts[g] = 0;
      if (a.endOut) { a.endOut[g] = n; a.repOut[3 * g] = 1; a.repOut[3 * g + 1] = 4; a.repOut[3 * g + 2] = 8; }
    }
    return;
  }
  const u32 mstop = c0 + a.S < n ? c0 + a.S : n, iend = n - mstop < a.H ? n : mstop + a.H;
  const u32 s0 = a.start ? a.start[g] : c0;
  const u32 reg = f * a.nregPerFrame + sg / a.segPerRegion;
  const bool collect = a.collect != nullptr;
  if (collect && a.p1stride > 1 && (sg % a.segPerRegion) % a.p1stride != 0) {
    // p1s: a segment pass 1 skips adds nothing to its region's statistics, and hands its SUCCESSOR a plain start
    // (default repcodes, no halo end); its own pass-2 start still comes from the sampled segment before it
    if (lane == 0 && a.endOut) { a.endOut[g] = c0; a.repOut[3 * g] = 1; a.repOut[3 * g + 1] = 4; a.repOut[3 * g + 2] = 8; }
    return;
  }
  // the packed Opt's setters read the words they keep (Codex turn 8): every node starts defined
  for (u32 t = lane; t < LA + 16; t += 32) opt[t] = Entry{};
  __syncwarp();
  // Holding the optional timer across the parse costs a spill with scalar reps.
  // Lane zero can use the existing alignment gap immediately before Win instead.
  static_assert(((LA + 16) * sizeof(Entry) + sizeof(St) + 32 * sizeof(Match)) % 16 == 8);
  volatile long long *timer = (volatile long long *)(mt + 32);
  const long long tseg0 = Scalar ? 0 : clock64();
  if constexpr (Scalar) {
    if (lane == 0 && a.segt) *timer = clock64();
  }
  {
    const u32 * sw = (const u32 *)&a.seeds[reg];
    u32 * dw = (u32 *)stp, * cw = (u32 *)colp;
    for (u32 i = lane; i < sizeof(St) / 4; i += 32) { dw[i] = sw[i]; if (collect) cw[i] = 0; }
  }
  __syncwarp();
  St & st = *stp;
  Seq * out = a.seqs ? a.seqs + (size_t)g * a.maxPer : nullptr;
  u32 rep[3] = { 1, 4, 8 };
  if (a.initrep && sg > 0) { rep[0] = a.initrep[3 * g]; rep[1] = a.initrep[3 * g + 1]; rep[2] = a.initrep[3 * g + 2]; }
  u32 ip = s0 + (s0 == 0), anchor = s0, ns = 0;
  unsigned long long edges = 0;
  const u32 ilimit0 = iend >= 8 ? iend - 8 : 0;
  const u32 ilimit = ilimit0 < mstop ? ilimit0 : (mstop ? mstop - 1 : 0);
  u32 nextRescale = (s0 / (128u << 10) + 1) * (128u << 10);
  const u32 sufficient = a.sufficient, mm = a.minMatch;
  while (ip < ilimit) {
    if (a.adapt && ip >= nextRescale) { if (lane == 0) rescale(st); __syncwarp(); nextRescale += 128u << 10; }
    u32 cur, last_pos = 0;
    Entry lastStretch{};
    {
      const u32 litlen = ip - anchor, ll0 = !litlen;
      PT(5);
      const u32 nb = wget_matches<Fast, Tune>(a, src, list, cnt, h3, mt, ip, iend, rep, ll0, mm, lane, win, wb);
      PT(0);
#ifdef DPW_PROF
      if (lane == 0) prof[7]++;
#endif
      if (!nb) { ++ip; continue; }
      const int p0 = ll_price(st, litlen);
      if (lane == 0) {
        opt[0].setMlen(0); opt[0].setLitlen(litlen); opt[0].price = p0;
        opt[0].setRep3(rep[0], rep[1], rep[2]);
      }
      const u32 maxML = mt[nb - 1].len;
      if (maxML > sufficient) {
        lastStretch.setMatch(maxML, mt[nb - 1].off);
        cur = 0; last_pos = maxML;
        __syncwarp();
        goto shortest;
      }
      const int ll0p = ll_price(st, 0);
      for (u32 pos = 1 + lane; pos <= maxML; pos += 32) {
        if (pos < mm) { opt[pos].price = MAX_PRICE; opt[pos].setMlen(0); opt[pos].setLitlen(litlen + pos); continue; }
        u32 k = 0; for (u32 j = 0; j + 1 < nb; ++j) k += mt[j].len < pos;
        opt[pos].setMatch(pos, mt[k].off);
        opt[pos].price = p0 + match_price<Arithmetic>(st, mt[k].off, pos) + ll0p;
        ++edges;
      }
      last_pos = maxML;
      if (lane == 0) opt[maxML + 1].price = MAX_PRICE;
      __syncwarp();
      PT(3);
    }
    for (cur = 1; cur <= last_pos; ++cur) {
      const u32 inr = ip + cur;
#ifdef DPW_PROF
      if (lane == 0) prof[6]++;
#endif
      if (lane == 0) {
        const u32 litlen = opt[cur - 1].litlen() + 1;
        const int price = opt[cur - 1].price + lit_price(st, src[ip + cur - 1]) + ll_price(st, litlen) - ll_price(st, litlen - 1);
        if (price <= opt[cur].price) {
          const Entry prevMatch = opt[cur];
          opt[cur] = opt[cur - 1]; opt[cur].setLitlen(litlen); opt[cur].price = price;
          if (st.opt >= 1 && prevMatch.litlen() == 0 && (ll_price(st, 1) - ll_price(st, 0)) < 0 && ip + cur < iend) {
            const int with1 = prevMatch.price + lit_price(st, src[ip + cur]) + ll_price(st, 1) - ll_price(st, 0);
            const int withMore = price + lit_price(st, src[ip + cur]) + ll_price(st, litlen + 1) - ll_price(st, litlen);
            if (with1 < withMore && with1 < opt[cur + 1].price) {
              const u32 prev = cur - prevMatch.mlen();
              u32 nr[3]; new_rep_from_opt<Scalar>(nr, opt[prev], prevMatch.off(), opt[prev].litlen() == 0);
              opt[cur + 1] = prevMatch; opt[cur + 1].setRep3(nr[0], nr[1], nr[2]);
              opt[cur + 1].setLitlen(1); opt[cur + 1].price = with1;
              if (last_pos < cur + 1) last_pos = cur + 1;
            }
          }
        }
        if (opt[cur].litlen() == 0) {
          const u32 prev = cur - opt[cur].mlen();
          u32 nr[3]; new_rep_from_opt<Scalar>(nr, opt[prev], opt[cur].off(), opt[prev].litlen() == 0);
          opt[cur].setRep3(nr[0], nr[1], nr[2]);
        }
      }
      last_pos = bcast(last_pos);
      __syncwarp();
      PT(1);
      if (inr > ilimit) continue;
      if (cur == last_pos) break;
      if (st.opt == 0 && opt[cur + 1].price <= opt[cur].price + 128) continue;
      {
        const u32 ll0 = opt[cur].litlen() == 0;
        const int basePrice = opt[cur].price + ll_price(st, 0);
        const u32 crep[3] = { opt[cur].rep(0), opt[cur].rep(1), opt[cur].rep(2) };
        const u32 nb = wget_matches<Fast, Tune>(a, src, list, cnt, h3, mt, inr, iend, crep, ll0, mm, lane, win, wb);
        PT(2);
        if (!nb) continue;
        const u32 longest = mt[nb - 1].len;
        if (longest > sufficient || cur + longest >= LA || inr + longest >= iend) {
          lastStretch.setMatch(longest, mt[nb - 1].off);
          last_pos = cur + longest;
          goto shortest;
        }
        const u32 newLast = cur + longest > last_pos ? cur + longest : last_pos;
        for (u32 pos = last_pos + 1 + lane; pos <= newLast; pos += 32) { opt[pos].price = MAX_PRICE; opt[pos].setLitlen(1); }
        __syncwarp();
        if (st.opt >= 1) {
          for (u32 ml = mm + lane; ml <= longest; ml += 32) {
            u32 k = 0; for (u32 j = 0; j + 1 < nb; ++j) k += mt[j].len < ml;
            const u32 pos = cur + ml;
            const int price = basePrice + match_price<Arithmetic>(st, mt[k].off, ml);
            ++edges;
            if (price < opt[pos].price) { opt[pos].setMatch(ml, mt[k].off); opt[pos].price = price; }
          }
        } else {
          // optLevel 0: within one match's lengths (descending), zstd stops at the first that does not improve.
          // Chunks of 32 from the top: lane i holds ml = top - i; a length is priced only if every longer length of
          // its match improved, and applied if it improves too.  (brk, brkk): match brkk already stopped above.
          bool brk = false; u32 brkk = 0xffffffffu;
          for (int top = (int)longest; top >= (int)mm; top -= 32) {
            const int mli = top - (int)lane;
            const bool live = mli >= (int)mm;
            const u32 ml = live ? (u32)mli : mm;
            u32 k = 0; for (u32 j = 0; j + 1 < nb; ++j) k += mt[j].len < ml;
            const u32 pos = cur + ml;
            const int price = live ? basePrice + match_price<Arithmetic>(st, mt[k].off, ml) : 0;
            const bool imp = live && price < opt[pos].price;
            const u32 failm = __ballot_sync(FULL, live && !imp);
            u32 samek = 0;                                          // lanes holding a length of my match
#if __CUDA_ARCH__ >= 700   // gzstd: __match_any_sync is Volta's; Pascal (6.1) takes the shuffles
            if constexpr (Fast) samek = __match_any_sync(FULL, k);
            else
#endif
            for (int d = 0; d < 32; ++d) { const u32 kd = __shfl_sync(FULL, k, d); samek |= (u32)(kd == k) << d; }
            const u32 above = samek & ((1u << lane) - 1);           // its longer lengths in this chunk
            const bool priced = live && !(failm & above) && !(brk && k == brkk);
            if (priced) ++edges;
            if (priced && imp) { opt[pos].setMatch(ml, mt[k].off); opt[pos].price = price; }
            // the match at the chunk's bottom may continue below: has it stopped (here, or above)?
            const int lastLane = top - (int)mm < 31 ? top - (int)mm : 31;
            const u32 botk = __shfl_sync(FULL, k, lastLane);
            const u32 botMask = __shfl_sync(FULL, samek & (lastLane == 31 ? 0xffffffffu : ((2u << lastLane) - 1)), lastLane);
            brk = ((failm & botMask) != 0) || (brk && brkk == botk);
            brkk = botk;
            __syncwarp();
          }
        }
        last_pos = newLast;
        __syncwarp();
      }
      if (lane == 0) opt[last_pos + 1].price = MAX_PRICE;
      __syncwarp();
      PT(3);
    }
    lastStretch = opt[last_pos];
    cur = last_pos - lastStretch.mlen();
  shortest:
    __syncwarp();
    if (lane == 0) {
      if (lastStretch.mlen() == 0) { ip += last_pos; }
      else {
        if (lastStretch.litlen() == 0) {
          u32 nr[3]; new_rep_from_opt<Scalar>(nr, opt[cur], lastStretch.off(), opt[cur].litlen() == 0);
          rep[0] = nr[0]; rep[1] = nr[1]; rep[2] = nr[2];
        } else {
          rep[0] = lastStretch.rep(0); rep[1] = lastStretch.rep(1); rep[2] = lastStretch.rep(2);
          cur -= lastStretch.litlen();
        }
        const u32 storeEnd = cur + 2;
        u32 storeStart = storeEnd, stretchPos = cur;
        opt[storeEnd] = lastStretch;
        for (;;) {
          const Entry next = opt[stretchPos];
          opt[storeStart].setLitlen(next.litlen());
          if (next.mlen() == 0) break;
          --storeStart;
          opt[storeStart] = next;
          stretchPos -= next.litlen() + next.mlen();
        }
        u32 hist[3] = { opt[0].rep(0), opt[0].rep(1), opt[0].rep(2) };
        for (u32 sp = storeStart; sp <= storeEnd; ++sp) {
          const u32 llen = opt[sp].litlen(), mlen = opt[sp].mlen(), offBase = opt[sp].off();
          if (mlen == 0) { ip = anchor + llen; continue; }
          const u32 dist = offbase_to_dist<Scalar>(hist, offBase, llen == 0);
          u32 nr[3]; new_rep<Scalar>(nr, hist, offBase, llen == 0); hist[0] = nr[0]; hist[1] = nr[1]; hist[2] = nr[2];
          if (a.adapt) update_stats(st, llen, src + anchor, offBase, mlen);
          if (collect) update_stats(*colp, llen, src + anchor, offBase, mlen);
          if (out && ns < a.maxPer) out[ns] = Seq{ llen, mlen, dist };
          ++ns;
          anchor += llen + mlen;
          ip = anchor;
        }
        if (a.adapt) set_base(st);
      }
    }
    ip = bcast(ip); anchor = bcast(anchor); ns = bcast(ns);
    rep[0] = bcast(rep[0]); rep[1] = bcast(rep[1]); rep[2] = bcast(rep[2]);
    __syncwarp();
    PT(4);
  }
#ifdef DPW_PROF
  if (lane == 0) for (int i = 0; i < 8; ++i) atomicAdd(&g_prof[i], (unsigned long long)prof[i]);
#endif
  if (lane == 0 && a.counts) a.counts[g] = ns;
  if (lane == 0 && a.segt) {
    if constexpr (Scalar) a.segt[g] = clock64() - *timer;
    else a.segt[g] = clock64() - tseg0;
  }
  if (lane == 0 && a.endOut) { a.endOut[g] = anchor; a.repOut[3 * g] = rep[0]; a.repOut[3 * g + 1] = rep[1]; a.repOut[3 * g + 2] = rep[2]; }
  if (collect) {
    u32 * c = a.collect + (size_t)reg * 377;
    for (u32 i = lane; i < 256; i += 32) if (colp->lit[i]) atomicAdd(&c[i], colp->lit[i]);
    for (u32 i = lane; i < 36; i += 32) if (colp->ll[i]) atomicAdd(&c[256 + i], colp->ll[i]);
    for (u32 i = lane; i < 53; i += 32) if (colp->ml[i]) atomicAdd(&c[292 + i], colp->ml[i]);
    for (u32 i = lane; i < 32; i += 32) if (colp->of[i]) atomicAdd(&c[345 + i], colp->of[i]);
  }
  if (a.edges) {
    for (int o = 16; o; o >>= 1) edges += __shfl_down_sync(FULL, edges, o);
    if (lane == 0) atomicAdd(a.edges, edges);
  }
}
template<int LA, class Entry> static size_t dpw_smem(bool collect) { return (LA + 16) * sizeof(Entry) + sizeof(St) + 32 * sizeof(Match) + 16 + sizeof(Win) + (collect ? sizeof(St) : 0); }

// handoff: one thread per frame scans its segments -- a segment starts where pass 1's parse of the segments
// before it ended (prefix max), with the repcodes the segment before it ended on
__global__ void k_handoff(u32 nframes, u32 segPerFrame, u32 S, const u32 * __restrict__ nh, const u32 * __restrict__ endv, const u32 * __restrict__ repv,
                          u32 * __restrict__ start, u32 * __restrict__ initrep, u32 firstSeg = 0)
{
  const u32 f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= nframes) return;
  // A tile is one frame's [firstSeg,segPerFrame) slice. Earlier segments
  // than the preceding one cannot reach its start (halo <= segment).
  u32 pm = firstSeg ? endv[firstSeg - 1] : 0;
  for (u32 sg = firstSeg; sg < segPerFrame; ++sg) {
    const u32 g = f * segPerFrame + sg, c0 = nh[f] + sg * S;
    start[g] = pm > c0 ? pm : c0;
    if (sg > 0) { initrep[3 * g] = repv[3 * (g - 1)]; initrep[3 * g + 1] = repv[3 * (g - 1) + 1]; initrep[3 * g + 2] = repv[3 * (g - 1) + 2]; }
    if (endv[g] > pm) pm = endv[g];
  }
}
__global__ void k_hist_reg(const u8 * __restrict__ src, u32 n, u32 R, u32 * __restrict__ hist)
{
  __shared__ u32 h[256];
  for (u32 t = threadIdx.x; t < 256; t += blockDim.x) h[t] = 0;
  __syncthreads();
  const u32 r = blockIdx.y, r0 = r * R, r1 = r0 + R < n ? r0 + R : n;
  for (u32 p = r0 + blockIdx.x * blockDim.x + threadIdx.x; p < r1; p += gridDim.x * blockDim.x) atomicAdd(&h[src[p]], 1u);
  __syncthreads();
  for (u32 t = threadIdx.x; t < 256; t += blockDim.x) if (h[t]) atomicAdd(&hist[r * 256 + t], h[t]);
}

// seed from a byte histogram (zstd's first-block init), or from pass-1 statistics (E6's 2p reduction)
// THE SEED IS BUILT IN SHARED MEMORY, NOT ON THE STACK (v0.19.4).  As a local St
// (1,544 bytes) it took a 2,568-byte stack frame, past the context's 1 KiB default, so
// its first launch grew every context's local memory to 2.5 KiB a resident thread --
// ~400-660 MiB on an H100, allocated at that launch and counted by no VRAM estimate.
// Where another process had taken that memory the launch failed out of memory, and
// launch_one's cudaFuncSetAttribute then cleared the error: the DP priced with seeds
// never written, and wrote frames 18-25% larger without a word (MEASURED: two --ultra
// -22 runs tiled on one 94 GB card with 74 GiB held, one of the two every time).  A
// thread's St in a 16-thread block's shared memory (24.7 KB, under the 48 KB a block
// takes without opting in) is the same arithmetic, the same seeds.
constexpr u32 KSEED_T = 16;
__constant__ u32 c_seedLL[36] = { 4,2,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1 };
__constant__ u32 c_seedOF[32] = { 6,2,1,1,2,3,4,4, 4,3,2,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1 };
__global__ void __launch_bounds__(KSEED_T) k_seed(u32 nframes, const u32 * __restrict__ hist,
                                                  const u32 * __restrict__ collect, St * seeds, int optLevel)
{
  __shared__ St sh[KSEED_T];
  const u32 f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= nframes) return;
  St & s = sh[threadIdx.x];
  memset(&s, 0, sizeof s); s.opt = optLevel;
  if (!collect) {
    const u32 * baseLL = c_seedLL;
    const u32 * baseOF = c_seedOF;
    for (int i = 0; i < 256; ++i) s.lit[i] = hist[f * 256 + i];
    s.litSum = downscale(s.lit, 255, 8, 0);
    s.llSum = 0; for (int i = 0; i < 36; ++i) { s.ll[i] = baseLL[i]; s.llSum += baseLL[i]; }
    for (int i = 0; i < 53; ++i) s.ml[i] = 1;
    s.mlSum = 53;
    s.ofSum = 0; for (int i = 0; i < 32; ++i) { s.of[i] = baseOF[i]; s.ofSum += baseOF[i]; }
    set_base(s);
  } else {
    const u32 * c = collect + (size_t)f * 377;
    const St & old = seeds[f];
    for (int i = 0; i < 256; ++i) s.lit[i] = (old.lit[i] > 0) + c[i];
    for (int i = 0; i < 36; ++i) s.ll[i] = 1 + c[256 + i];
    for (int i = 0; i < 53; ++i) s.ml[i] = 1 + c[292 + i];
    for (int i = 0; i < 32; ++i) s.of[i] = 1 + c[345 + i];
    s.litSum = s.llSum = s.mlSum = s.ofSum = 0;
    for (int i = 0; i < 256; ++i) s.litSum += s.lit[i];
    for (int i = 0; i < 36; ++i) s.llSum += s.ll[i];
    for (int i = 0; i < 53; ++i) s.mlSum += s.ml[i];
    for (int i = 0; i < 32; ++i) s.ofSum += s.of[i];
    rescale(s);
  }
  seeds[f] = s;
}

// ---------------------------------------------------------------- host
__global__ void k_plainends(u32 nseg, u32 segPerFrame, u32 S, const u32 * __restrict__ nh, u32 * __restrict__ endOut, u32 * __restrict__ repOut)
{
  const u32 g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= nseg) return;
  endOut[g] = nh[g / segPerFrame] + (g % segPerFrame) * S; repOut[3 * g] = 1; repOut[3 * g + 1] = 4; repOut[3 * g + 2] = 8;
}
// --max (gzdeep.h parses on the host): a tile's candidates, each position's after the last's,
// with the nearest 3-byte match before them where none of them is as near.
__device__ __forceinline__ u32 deep_h3(const Match * list, u32 c, const Match * h3)
{
  return h3 && h3->len >= 3 && h3->off && (!c || h3->off < list->off) ? 1u : 0u;
}
__global__ void k_deep_count(u32 count, const Match * __restrict__ list, const u8 * __restrict__ cnt,
                             const Match * __restrict__ h3, u32 * __restrict__ out)
{
  const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r > count) return;
  const u32 c = r < count ? cnt[r] & 15u : 0;
  out[r] = r < count ? c + deep_h3(list + (size_t)r * FMAX, c, h3 ? h3 + r : nullptr) : 0;
}
__global__ void k_deep_pack(u32 count, const Match * __restrict__ list, const u8 * __restrict__ cnt,
                            const Match * __restrict__ h3, const u32 * __restrict__ at, Match * __restrict__ out)
{
  const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= count) return;
  const Match * l = list + (size_t)r * FMAX;
  const u32 c = cnt[r] & 15u;
  Match * o = out + at[r];
  if (deep_h3(l, c, h3 ? h3 + r : nullptr)) *o++ = Match{ h3[r].off, 3 };
  for (u32 i = 0; i < c; ++i) o[i] = l[i];
}
template<int LA, bool Fast, int Tune, class Entry> static void launch_one(bool warp, const DpArgs & a, u32 DG, u32 nblocks)
{
  if (warp) {
    size_t sm = dpw_smem<LA, Entry>(a.collect != nullptr);
    const u32 occ = a.collect ? g_p1occ : g_p2occ;
    if (occ) sm = std::max(sm, (size_t)(233472 / occ - 1024) & ~(size_t)127);   // 228 KiB an SM, 1 KiB a block
    // A SUCCESSFUL cudaFuncSetAttribute RESETS THE THREAD'S LAST ERROR (MEASURED, CUDA
    // 12.8, driver 595): a launch that failed before it -- k_seed, the walks -- was erased
    // here, and the parse went on with buffers that launch never wrote.  Collect it first.
    CK(cudaGetLastError());
    CK(cudaFuncSetAttribute(k_dpw<LA, Fast, Tune, Entry>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)std::max(sm, dpw_smem<LA, Entry>(true))));   // per device
    if (g_carve >= 0) CK(cudaFuncSetAttribute(k_dpw<LA, Fast, Tune, Entry>, cudaFuncAttributePreferredSharedMemoryCarveout, g_carve));
    if (a.segt) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&g_occ, k_dpw<LA, Fast, Tune, Entry>, 32, sm));
    k_dpw<LA, Fast, Tune, Entry><<<nblocks ? nblocks : a.nseg, 32, sm>>>(a);
  }
}
// fastdp=4 (scalar repcodes and arithmetic match codes), the warp kernel, at the look-aheads the levels use
template<class Entry> static void launch_dp_as(int LA, const DpArgs & a, u32 nblocks)
{
  switch (LA) {
    case 256: launch_one<256, true, 3, Entry>(true, a, 0, nblocks); break;
    case 512: launch_one<512, true, 3, Entry>(true, a, 0, nblocks); break;
    default: launch_one<1024, true, 3, Entry>(true, a, 0, nblocks); break;
  }
}
static void launch_dp(int LA, const DpArgs & a, u32 nblocks = 0)
{
  // Both passes probe at most through n - 8. Even a 16 MiB frame with wlog 24
  // fits the original Opt, including the +3 on explicit offsets.
  const size_t maxDist = std::min<size_t>(a.window, a.n - 8);
  if (maxDist + 3 < (1u << 24)) launch_dp_as<Opt>(LA, a, nblocks);
  else launch_dp_as<WideOpt>(LA, a, nblocks);
}
struct Cfg { size_t fpos = 0; int L = 19, S = 8192, H = 1024, LA = 512, D4 = 64, D8 = 32, F = 8, h3 = 1, R = 262144, handoff = 1, cap = 0, LA1 = 0, split = 0, stop = 0, near = 0, k4x = 0, p2 = 0, p1o = -1, fuse = 0, tb = 0, pipe = 0, fp = 0, ds = 0, coal = 0, p1s = 1, p1map = 1, bm = 0, sa = 0, sab = 256, fastdp = 0; };
// Shared by the timing harness and the pipeline. Keep the control and each alternative in separate kernels.
static bool partial_bm(int mode) { return mode == 11 || mode == 19 || mode == 27 || mode == 35; }
static void launch_bm8(const Cfg & c, const u64 *w, u32 n, u32 window, u32 cap, u32 stop, const u32 *key,
                       const u32 *pos, const u64 *pfx, Match *a, u8 *ca, const u32 *fp, const u32 *seg, u32 from, u32 piece)
{
  const u32 G = (n + 255) / 256;   // bm=11: the partial bit-mask walk (the levels' only mode)
  k_walk8bm<FMAX, true><<<G, 256>>>(w, n, c.D8, window, cap, key, pos, pfx, a, ca, stop, fp, seg, c.bm, from, piece);
}
static void launch_fused4(const Cfg & c, const u64 *w, u32 n, u32 window, u32 cap, u32 stop, const u32 *key,
                          const u32 *pos, const u64 *pfx, Match *out, u8 *cnt, u32 from, u32 piece)
{
  const u32 G = (n + 255) / 256;   // k4x=2: the fused k=4 walk with its four short records in scalars
  k_walk<FMAX, false, false, true><<<G, 256>>>(w, n, 4, c.D4, window, 0xffffffffu, cap, key, pos, pfx,
                                                out, cnt, stop, nullptr, nullptr, nullptr, 0, 0, from, piece);
}
}  // namespace gzo

// ============================================================ the lazy family (E3/E4)
namespace gzl {
using gzo::Seq;
#define GZL_CAP 255u   // candidate lengths kept in 8 bits; the parse extends a capped one

__device__ __forceinline__ u64 ld64a(const u64 * __restrict__ w, u32 p)
{
  const u32 i = p >> 3, sh = (p & 7) * 8;
  const u64 a = __ldg(w + i);
  return sh ? (a >> sh) | (__ldg(w + i + 1) << (64 - sh)) : a;
}
__device__ __forceinline__ u32 dmlen64(const u64 * __restrict__ w, u32 a, u32 b, u32 lim)
{
  u32 n = 0;
  while (n < lim) {
    const u64 x = ld64a(w, a + n) ^ ld64a(w, b + n);
    if (x) { n += (u32)(__ffsll((long long)x) - 1) >> 3; return n < lim ? n : lim; }
    n += 8;
  }
  return lim;
}
__device__ __forceinline__ u32 hb32(u32 v) { return 31u - __clz(v); }

// one thread a position: a 32-bit hash of its first mml bytes (the sentinel for the last 7)
__global__ void k_keys(const u64 * __restrict__ src, u32 n, u32 mml, u32 * __restrict__ key, u32 * __restrict__ pos)
{
  const u32 p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n) return;
  u32 k = 0xffffffffu;
  if (p + 8 <= n) {
    const u64 m = mml >= 8 ? ~0ull : ((1ull << (8 * mml)) - 1);
    k = (u32)(((ld64a(src, p) & m) * 0x9E3779B185EBCA87ull) >> 32);
    if (k == 0xffffffffu) k = 0xfffffffeu;
  }
  key[p] = k; pos[p] = p;
}
__global__ void k_gather(const u64 * __restrict__ src, u32 n, const u32 * __restrict__ pos, u64 * __restrict__ pfx)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 p = pos[i];
  pfx[i] = p + 8 <= n ? ld64a(src, p) : 0;
}
// one thread a sorted index: the longest match among the D nearest earlier positions with the
// same first mml bytes, inside the window; len | offset << 8 (lengths capped at GZL_CAP)
__global__ void k_cand4(const u64 * __restrict__ src, u32 n, u32 mml, u32 D, u32 window,
                        const u32 * __restrict__ pos, const u64 * __restrict__ pfx, u32 * __restrict__ cand, u32 from, u32 piece)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 p = pos[i];
  if (p < from) return;          // history: found, not searched
  const u32 end = gzo::piece_end(p, from, piece, n);
  if (p + 8 > end) { cand[p - from] = 0; return; }
  const u64 m = mml >= 8 ? ~0ull : ((1ull << (8 * mml)) - 1);
  const u64 my = pfx[i], pk = my & m;
  const u32 lim = end - p < GZL_CAP ? end - p : GZL_CAP;
  u32 best = 0, boff = 0, found = 0;
  u64 ptail = 0;
  for (u32 j = i; j-- > 0 && found < D;) {
    const u64 x = pfx[j];
    if ((x & m) != pk) break;
    const u32 q = pos[j];
    if (p - q > window) break;
    ++found;
    const u64 d = x ^ my;
    u32 l;
    if (d) l = (u32)(__ffsll((long long)d) - 1) >> 3;
    else {
      if (best >= 8 && ld64a(src, q + best - 7) != ptail) continue;
      l = 8 + dmlen64(src, p + 8, q + 8, lim - 8);
    }
    if (l > lim) l = lim;
    if (l > best) { best = l; boff = p - q; if (best >= 8 && best < lim) ptail = ld64a(src, p + best - 7); }
    if (l == lim) break;
  }
  cand[p - from] = best >= mml ? (best | boff << 8) : 0;
}
__device__ __forceinline__ u32 dcand(const u64 * __restrict__ w, const u32 * __restrict__ cand, u32 ip, u32 send, u32 * off)
{
  const u32 v = cand[ip];
  u32 l = v & 255u;
  *off = l ? v >> 8 : 0;
  if (!l) return 0;
  if (l > send - ip) return send - ip;
  if (l == GZL_CAP && l < send - ip) l += dmlen64(w, ip + l, ip + l - *off, send - ip - l);
  return l;
}
__device__ __forceinline__ u32 drep(const u64 * __restrict__ w, u32 ip, u32 rep, u32 send)
{
  if (!rep || rep > ip || send - ip < 4) return 0;
  if ((u32)(ld64a(w, ip) ^ ld64a(w, ip - rep))) return 0;
  return 4 + dmlen64(w, ip + 4, ip + 4 - rep, send - ip - 4);
}
// one thread a segment; a segment owns the match starts in [s0, s1), and a match may end up to
// halo bytes past s1.  Frame f's segments are f * segsPerFrame ..; a segment past its frame's
// length (nf[f]) is empty.
__global__ void k_parse(const u64 * __restrict__ srcAll, const size_t * __restrict__ at, const u32 * __restrict__ candAll, const size_t * __restrict__ row,
                        const u32 * __restrict__ nf, const u32 * __restrict__ nh, u32 nframes, u32 segsPerFrame, u32 S, u32 halo, u32 lazy,
                        u32 window, u32 maxPerSeg, Seq * __restrict__ seqs, u32 * __restrict__ counts)
{
  const u32 g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= nframes * segsPerFrame) return;
  const u32 f = g / segsPerFrame, s = g % segsPerFrame;
  const u32 n = nf[f], h = nh[f];
  const u64 * w = srcAll + at[f];
  const u32 * cand = candAll + ((ptrdiff_t)row[f] - (ptrdiff_t)h);   // read at frame positions, never below h
  Seq * out = seqs + (size_t)g * maxPerSeg;
  const u32 s0 = h + s * S;
  if (s0 >= n) { counts[g] = 0; return; }
  const u32 s1 = n - s0 < S ? n : s0 + S;
  const u32 send = n - s1 < halo ? n : s1 + halo;
  u32 ns = 0;
  u32 ip = s0 + (s0 == 0), anchor = s0;
  const u32 max_rep = ip < window ? ip : window;
  u32 rep0 = max_rep >= 1 ? 1 : 0, rep1 = max_rep >= 4 ? 4 : 0;
  const u32 limit = send >= 8 ? send - 8 : 0;
  const u32 ilimit = limit < s1 ? limit : s1 - 1;
  const unsigned char * b = (const unsigned char *)w;
  while (ip < ilimit) {
    u32 ml = 0, off = 0, start = ip + 1;
    int isrep = 0;
    const u32 r = drep(w, ip + 1, rep0, send);
    if (r >= 4) { ml = r; isrep = 1; off = rep0; }
    if (!isrep || lazy) {
      u32 o2, l2 = dcand(w, cand, ip, send, &o2);
      if (l2 > ml) { ml = l2; off = o2; start = ip; isrep = 0; }
    }
    if (ml < 4) {
      const u32 step = ((ip - anchor) >> 8) + 1;
      ip += step < ilimit - ip ? step : ilimit - ip;
      continue;
    }
    if (lazy >= 1) {
      while (ip < ilimit) {
        ++ip;
        if (!isrep || start != ip) {
          const u32 mr = drep(w, ip, rep0, send);
          const int g2 = (int)mr * 3, g1 = (int)ml * 3 - (int)hb32(isrep ? 1 : off + 3) + 1;
          if (mr >= 4 && g2 > g1) { ml = mr; off = rep0; isrep = 1; start = ip; }
        }
        u32 o3, l3 = dcand(w, cand, ip, send, &o3);
        int g2 = (int)l3 * 4 - (int)hb32(o3 + 3), g1 = (int)ml * 4 - (int)hb32(isrep ? 1 : off + 3) + 4;
        if (l3 >= 4 && g2 > g1) { ml = l3; off = o3; isrep = 0; start = ip; continue; }
        if (lazy == 2 && ip < ilimit) {
          ++ip;
          const u32 mr = drep(w, ip, rep0, send);
          int h2 = (int)mr * 4, h1 = (int)ml * 4 - (int)hb32(isrep ? 1 : off + 3) + 1;
          if (mr >= 4 && h2 > h1) { ml = mr; off = rep0; isrep = 1; start = ip; }
          l3 = dcand(w, cand, ip, send, &o3);
          h2 = (int)l3 * 4 - (int)hb32(o3 + 3); h1 = (int)ml * 4 - (int)hb32(isrep ? 1 : off + 3) + 7;
          if (l3 >= 4 && h2 > h1) { ml = l3; off = o3; isrep = 0; start = ip; continue; }
        }
        break;
      }
    }
    if (!isrep)
      while (start > anchor && start > off && b[start - 1] == b[start - 1 - off]) { --start; ++ml; }
    if (ns < maxPerSeg) out[ns] = Seq{ start - anchor, ml, off };
    ++ns;
    if (!isrep) { rep1 = rep0; rep0 = off; }
    anchor = ip = start + ml;
    while (ip <= ilimit) {
      const u32 mr = drep(w, ip, rep1, send);
      if (mr < 4) break;
      const u32 t = rep0; rep0 = rep1; rep1 = t;
      if (ns < maxPerSeg) out[ns] = Seq{ 0, mr, rep0 };
      ++ns;
      anchor = ip = ip + mr;
    }
  }
  counts[g] = ns;   // above maxPerSeg: the host writes that frame on the CPU
}
}  // namespace gzl

// Rebuild a recurring pair of repeat offsets independently in every segment.
// For row width w=2m, two m-byte copies with LL=0 can use code 1 forever:
// it swaps the last two distances. For w=2m+1, take m,m,m,m+2 over TWO
// rows. Three identical ML symbols out of four instead of two equally
// frequent lengths. Either distance can own the long copy. A probe only
// proposes a parse: the writer checks every copy, including carries.
struct PairRun {
  u32 off;                      // far distance
  u8 width, phase, reverse;     // phase in frame coordinates, reverse = far first
  u8 extra;                     // near distance = (1 + extra) * width
};

// Two copies per row, each from the minimum match to one word.
// For an odd width the fourth copy absorbs both extra bytes.
__host__ __device__ static inline bool pair_width(u32 w)
{
  return w >= 6 && w <= 2 * sizeof(u64) && 2*w - 3*(w/2) <= sizeof(u64);
}

// A single cyclic band of changing columns in three adjacent rows.
// Try the cycle of its last column, which can keep ticking through a
// carry. As in record_cycle, bound the search by one byte alphabet.
__device__ __forceinline__ u32 pair_cycle(const u8 *s, u32 lo, u32 end, u32 w, u32 &last)
{
  if (end - lo < 8 * w) return 0;
  u32 diff = 0;
  for (u32 i = 0; i < w; ++i) {
    const u8 *p = s + lo + i;
    if (p[0] != p[w] || p[w] != p[2*w]) diff |= 1u << i;
  }
  if (!diff || __popc(diff) > w - w/2) return 0;
  const u32 edge = diff & ~((diff >> 1) | ((diff & 1) << (w - 1)));
  if (!edge || (edge & (edge - 1))) return 0;
  last = __ffs(edge) - 1;
  const u8 *p = s + lo + last;
  if (p[0] == p[w] || p[w] == p[2*w]) return 0;
  for (u32 k = 2; k <= 256 && lo + last + (k + 2) * w < end; ++k)
    if (p[0] == p[k*w] && p[w] == p[(k+1)*w] && p[2*w] == p[(k+2)*w]) return k;
  return 0;
}

__device__ __forceinline__ bool pair_probe(const u64 *s, u32 lo, u32 width, u32 phase,
                                           u32 first, u32 second)
{
  const u32 m = width / 2;
  const u64 shortMask = gzo::kmask(m), longMask = gzo::kmask(2 * width - 3 * m);
  // Test three complete repetitions, allowing a partial row at either end.
  for (u32 p = lo + phase; p + 2 * width < lo + 8 * width; p += 2 * width) {
    const u64 a = gzo::ld64a(s, p) ^ gzo::ld64a(s, p - first);
    const u64 b = gzo::ld64a(s, p + m) ^ gzo::ld64a(s, p + m - second);
    const u64 c = gzo::ld64a(s, p + 2*m) ^ gzo::ld64a(s, p + 2*m - first);
    const u64 d = gzo::ld64a(s, p + 3*m) ^ gzo::ld64a(s, p + 3*m - second);
    if (((a | b | c) & shortMask) | (d & longMask)) return false;
  }
  return true;
}

__device__ __forceinline__ PairRun pair_run(const u64 *s, u32 lo, u32 end, u32 window, u32 lane)
{
  // One lane per width, then one per (phase, order). Every copy fits
  // one word. Ballot order breaks ties identically across devices.
  const u32 w = 6 + lane;
  u32 last = 0;
  const u32 cycle = pair_width(w) ? pair_cycle((const u8 *)s, lo, end, w, last) : 0;
  u32 choices = __ballot_sync(FULL, cycle != 0);
  while (choices) {
    const u32 i = __ffs(choices) - 1, width = 6 + i;
    choices &= choices - 1;
    const u32 k = __shfl_sync(FULL, cycle, i), edge = __shfl_sync(FULL, last, i);
    const bool reverse = lane >= width;
    const bool active = lane < width * (1 + (width & 1));
    const u32 phase = (edge + 1 + lane + (reverse ? width/2 : 0)) % width;
    u32 d = width;
    while (d <= min(lo, window) / k) d *= k;
    for (; d > width; d /= k) {
      const bool ok = active && pair_probe(s, lo, width, phase, reverse ? d : width, reverse ? width : d);
      const u32 hits = __ballot_sync(FULL, ok);
      if (hits) {
        const u32 pick = __ffs(hits) - 1, shift = __shfl_sync(FULL, phase, pick);
        return {d, (u8)width, (u8)((lo + shift) % width), (u8)(pick >= width), 0};
      }
    }
  }
  return {};
}

// A second, compact parse for regular records. A run copies a segment at
// one distance, except for one literal column. After the first record this
// gives rep1, LL=1 and ML=width-1 throughout, often with a single literal
// value. A local length frontier cannot price that block-wide saving.
static_assert(sizeof(PairRun) == 8);  // stride uses the old padding byte
struct RecordRun { u32 off; uint16_t width, phase; PairRun pair; };
static_assert(alignof(RecordRun) == alignof(u32));
// A batch's sequence offsets, and its runs after them.
static size_t offset_bytes(size_t nseg) { return (nseg + 1) * sizeof(u32) + nseg * sizeof(RecordRun); }

// Index of the sole differing byte, or 8 for zero or multiple differences.
__device__ __forceinline__ u32 changed_column(u64 diff)
{
  if (!diff) return 8;
  const u32 b = ((u32)__ffsll((long long)diff) - 1) / 8;
  return (diff & ~(255ull << (8 * b))) ? 8 : b;
}

// Infer a cycle from adjacent records. Try the next pair too in case of
// a carry. Limit the search to one byte alphabet. This is only a proposal.
__device__ __forceinline__ u32 record_cycle(const u64 *w, u32 lo, u32 end, u32 width)
{
  const u8 *s = (const u8 *)w;
  const u64 mask = gzo::kmask(width);
  for (u32 p = lo; p <= lo + width; p += width) {
    const u32 b = changed_column((gzo::ld64a(w, p) ^ gzo::ld64a(w, p + width)) & mask);
    if (b == 8 || s[p + b + width] == s[p + b + 2 * width]) continue;
    for (u32 k = 2; k <= 256 && p + b + k * width < end; ++k)
      if (s[p + b] == s[p + b + k * width]) return k;
  }
  return 0;
}

// Every non-literal byte must match, including partial records at both
// ends. The source PAD covers the last load. The distance may span tiles.
__device__ __forceinline__ bool record_matches(const u64 *w, u32 lo, u32 end, u32 width,
                                               u32 phase, u32 d, u32 lane)
{
  const u64 copy = gzo::kmask(width) & ~(255ull << (8 * phase));
  for (u32 p = lo + lane * width; p < end; p += 32 * width) {
    const u64 diff = gzo::ld64a(w, p) ^ gzo::ld64a(w, p - d);
    if (diff & copy & gzo::kmask(end - p)) return false;
  }
  return true;
}

// Infer field spacing from the card's own parse. A field may be a single
// sequence or a pair. Its copy distance must be a multiple of the span.
// Vote over a warp of adjacent starts. Ties go to the shorter span.
static constexpr u32 FIELD_MAX = 2 * (3 + 31);  // two matches without ML extra bits
__device__ __forceinline__ u32 field_span(const gzo::Seq *q, u32 count, u32 lane)
{
  if (count < 2) return 0;
  const u32 n = min(count - 1, 32u);
  u32 a = 0, b = 0;
  if (lane < n) {
    const u32 i = (count - 1 - n) / 2 + lane;
    const gzo::Seq x = q[i], y = q[i+1];
    a = x.ll + x.ml;
    b = a + y.ll + y.ml;
    if (a < 6 || a > FIELD_MAX || x.off % a) a = 0;
    if (b < 6 || b > FIELD_MAX || x.off % b) b = 0;
  }
  // Reject sparse samples before comparing individual spans.
  if (4u * __popc(__ballot_sync(FULL, a || b)) < n) return 0;
  u32 best = 0, votes = 0;
  for (u32 pass = 0; pass < 2; ++pass) {
    const u32 candidate = pass ? b : a;
    u32 pending = __ballot_sync(FULL, candidate != 0);
    while (pending) {
      const u32 w = __shfl_sync(FULL, candidate, __ffs(pending) - 1);
      pending &= ~__ballot_sync(FULL, candidate == w);
      const u32 support = __popc(__ballot_sync(FULL, a == w || b == w));
      if (support > votes || (support == votes && w < best)) {
        best = w;
        votes = support;
      }
    }
  }
  // On average at least one aligned start per four-copy group.
  return 4 * votes >= n ? best : 0;
}

// A field can recur several fields back. Give each lane one possible
// stride. Require a contiguous short match and a cycling column at that
// stride before trying the more expensive two-distance probe.
__device__ __forceinline__ u32 field_cycle(const u8 *s, u32 lo, u32 end, u32 w, u32 step, u32 &edge)
{
  if (4 * step > end - lo) return 0;
  u32 run = 0;
  for (u32 i = 0; i < 2*w && run < w/2; ++i)
    run = s[lo+i] == s[lo+i+step] ? run + 1 : 0;
  if (run < w/2) return 0;
  for (u32 i = 0; i < w; ++i) {
    const u32 p = lo + i;
    if (s[p] == s[p+step] || s[p+step] == s[p+2*step]) continue;
    for (u32 k = 2; k <= 256 && p + (k+2)*step < end; ++k) {
      const u32 q = p + k*step;
      if (s[p] == s[q] && s[p+step] == s[q+step] && s[p+2*step] == s[q+2*step]) {
        edge = i;
        return k;
      }
    }
  }
  return 0;
}

__device__ __forceinline__ bool field_probe(const u64 *s, u32 lo, u32 w, u32 phase, u32 a, u32 b)
{
  const u32 m = w/2;
  for (u32 p = lo + phase; p + 2*w < lo + 8*w; p += 2*w) {
    for (u32 j = 0; j < 4; ++j) {
      const u32 x = p + j*m, len = j == 3 ? 2*w - 3*m : m;
      if (gzo::dcount(s, x, x - ((j & 1) ? b : a), len) != len) return false;
    }
  }
  return true;
}

__device__ __forceinline__ PairRun field_pair(const u64 *s, u32 lo, u32 end, u32 window, u32 lane,
                                              const gzo::Seq *q, u32 count)
{
  const u32 w = field_span(q, count, lane);
  if (!w || 8*w > end - lo) return {};
  const u32 limit = min(lo, window), step = (lane + 1) * w;
  u32 edge = 0;
  const u32 cycle = step <= limit ? field_cycle((const u8 *)s, lo, end, w, step, edge) : 0;
  u32 choices = __ballot_sync(FULL, cycle != 0);
  while (choices) {
    const u32 i = __ffs(choices) - 1, near = (i + 1)*w;
    choices &= choices - 1;
    const u32 k = __shfl_sync(FULL, cycle, i), col = __shfl_sync(FULL, edge, i);
    u32 d = near;
    while (d <= limit / k) d *= k;
    for (; d > near; d /= k) {
      const u32 phases = w * (1 + (w & 1));
      for (u32 base = 0; base < phases; base += 32) {
        const u32 j = base + lane;
        const bool reverse = j >= w;
        const u32 shift = (col + 1 + j + (reverse ? w/2 : 0)) % w;
        const bool ok = j < phases && field_probe(s, lo, w, shift, reverse ? d : near, reverse ? near : d);
        const u32 hits = __ballot_sync(FULL, ok);
        if (hits) {
          const u32 pick = __ffs(hits) - 1, phase = __shfl_sync(FULL, shift, pick);
          return {d, (u8)w, (u8)((lo + phase) % w), (u8)(base + pick >= w), (u8)i};
        }
      }
    }
  }
  return {};
}

// One warp per segment. Widths range from one literal plus the minimum
// match to one source word. Try successively higher columns of a counter,
// preferring the slowest-changing one that actually copies the segment.
__global__ void k_record_runs(const u64 *src, const size_t *at, const u32 *nf, const u32 *nh, u32 segMax,
                              u32 S, u32 window, RecordRun *runs, const gzo::Seq *seqs,
                              const u32 *counts, u32 maxPer)
{
  const u32 g = blockIdx.x, lane = threadIdx.x, f = g / segMax;
  const u32 lo = nh[f] + (g % segMax) * S, end = min(nf[f], lo + S);
  const u64 *w = src + at[f];
  if (!lo || end < lo + 4 * sizeof(u64)) {
    if (lane == 0) runs[g] = {};
    return;
  }
  const PairRun pair = pair_run(w, lo, end, window, lane);
  const u32 width = 4 + lane;
  const u32 cycle = width <= sizeof(u64) ? record_cycle(w, lo, end, width) : 0;
  u32 choices = __ballot_sync(FULL, cycle != 0);
  while (choices) {
    const u32 i = __ffs(choices) - 1, step = 4 + i;
    choices &= choices - 1;
    const u32 k = __shfl_sync(FULL, cycle, i), limit = min(lo, window);
    u32 d = step;
    while (d <= limit / k) d *= k;
    for (; d > step; d /= k) {
      const u32 b = changed_column((gzo::ld64a(w, lo) ^ gzo::ld64a(w, lo - d)) & gzo::kmask(step));
      if (b == 8) continue;
      if (__all_sync(FULL, record_matches(w, lo, end, step, b, d, lane))) {
        if (lane == 0) runs[g] = { d, (uint16_t)step, (uint16_t)b, pair };
        return;
      }
    }
  }
  PairRun chosen = pair;
  if (!pair.off && counts[g] <= maxPer)
    chosen = field_pair(w, lo, end, window, lane, seqs + (size_t)g * maxPer, counts[g]);
  if (lane == 0) runs[g] = {0, 0, 0, chosen};
}

// both families: each segment's sequences (fixed slots of maxPer) packed densely, so only
// those cross the bus; a segment whose count passed its slots is skipped (the host sees it)
__global__ void k_pack(u32 nseg, u32 maxPer, const gzo::Seq * __restrict__ seqs, const u32 * __restrict__ counts,
                       const u32 * __restrict__ offs, size_t cap, gzo::Seq * __restrict__ out)
{
  const u32 g = blockIdx.x;
  if (g >= nseg) return;
  const u32 c = counts[g], begin = offs[g];
  if (c > maxPer || begin > cap || c > cap - begin) return;
  const gzo::Seq * s = seqs + (size_t)g * maxPer;
  gzo::Seq * o = out + begin;
  for (u32 i = threadIdx.x; i < c; i += blockDim.x) o[i] = s[i];
}

// ============================================================ zstd's block pre-splitter
// A port of lib/compress/zstd_preSplit.c (and HIST_add) from zstd 1.6.0, which libzstd does
// not export.  Copyright (c) Meta Platforms, Inc. and affiliates.  All rights reserved.
// Licensed under the BSD-style license in zstd's LICENSE file (Redistribution and use in
// source and binary forms, with or without modification, are permitted provided that the
// conditions there are met; this notice and that disclaimer are retained); zstd is also
// available under GPLv2.  Changes: C++ scaffolding, one workspace struct instead of the
// aliased middle fingerprint (fromBorders reads none of the words the alias shares).
namespace gzps {
enum { HASHLENGTH = 2, HASHLOG_MAX = 10, HASHTABLESIZE = 1 << HASHLOG_MAX, CHUNKSIZE = 8 << 10, SEGMENT_SIZE = 512 };
static const unsigned long long THRESHOLD_PENALTY_RATE = 16, THRESHOLD_BASE = THRESHOLD_PENALTY_RATE - 2;
static const int THRESHOLD_PENALTY = 3;
struct Fingerprint { unsigned events[HASHTABLESIZE]; size_t nbEvents; };
struct Work { Fingerprint past, fresh, middle; };

static inline unsigned hash2(const void * p, unsigned hashLog)
{
  if (hashLog == 8) return (u32)((const u8 *)p)[0];
  uint16_t v; memcpy(&v, p, 2);
  return (u32)v * 0x9e3779b9u >> (32 - hashLog);
}
static void record(Fingerprint & fp, const void * src, size_t srcSize, size_t rate, unsigned hashLog)
{
  memset(fp.events, 0, sizeof(unsigned) * ((size_t)1 << hashLog));
  fp.nbEvents = 0;
  const char * p = (const char *)src;
  const size_t limit = srcSize - HASHLENGTH + 1;
  for (size_t n = 0; n < limit; n += rate) fp.events[hash2(p + n, hashLog)]++;
  fp.nbEvents += limit / rate;
}
static unsigned long long fp_distance(const Fingerprint & a, const Fingerprint & b, unsigned hashLog)
{
  unsigned long long d = 0;
  for (size_t n = 0; n < ((size_t)1 << hashLog); n++) {
    const long long x = (long long)a.events[n] * (long long)b.nbEvents - (long long)b.events[n] * (long long)a.nbEvents;
    d += (unsigned long long)(x < 0 ? -x : x);
  }
  return d;
}
static int differ(const Fingerprint & ref, const Fingerprint & nf, int penalty, unsigned hashLog)
{
  const unsigned long long p50 = (unsigned long long)ref.nbEvents * (unsigned long long)nf.nbEvents;
  const unsigned long long deviation = fp_distance(ref, nf, hashLog);
  const unsigned long long threshold = p50 * (THRESHOLD_BASE + (unsigned long long)penalty) / THRESHOLD_PENALTY_RATE;
  return deviation >= threshold;
}
static size_t by_chunks(const u8 * p, size_t blockSize, int level, Work & w)
{
  static const size_t rates[] = { 43, 11, 5, 1 };
  static const unsigned hashParams[] = { 8, 9, 10, 10 };
  const size_t bins = (size_t)1 << hashParams[level];
  int penalty = THRESHOLD_PENALTY;
  record(w.past, p, CHUNKSIZE, rates[level], hashParams[level]);
  for (size_t pos = CHUNKSIZE; pos <= blockSize - CHUNKSIZE; pos += CHUNKSIZE) {
    record(w.fresh, p + pos, CHUNKSIZE, rates[level], hashParams[level]);
    // A 128 KiB block has at most 15 past chunks of 8 KiB against one fresh
    // chunk. Each product and the sum of absolute differences fit in int32.
    const u32 pastEvents = (u32)w.past.nbEvents, freshEvents = (u32)w.fresh.nbEvents;
    u32 deviation = 0;
    for (size_t j = 0; j < bins; ++j) {
      const u32 past = w.past.events[j], fresh = w.fresh.events[j];
      const int delta = (int)(past * freshEvents) - (int)(fresh * pastEvents);
      deviation += delta < 0 ? -delta : delta;
      w.past.events[j] = past + fresh;
    }
    const u64 threshold = (u64)pastEvents * freshEvents * (THRESHOLD_BASE + penalty) / THRESHOLD_PENALTY_RATE;
    if (deviation >= threshold) return pos;
    w.past.nbEvents += w.fresh.nbEvents;
    if (penalty > 0) penalty--;
  }
  return blockSize;
}
static size_t from_borders(const u8 * p, size_t blockSize, Work & w)
{
  memset(&w, 0, sizeof w);
  for (size_t i = 0; i < SEGMENT_SIZE; ++i) w.past.events[p[i]]++;
  for (size_t i = 0; i < SEGMENT_SIZE; ++i) w.fresh.events[p[blockSize - SEGMENT_SIZE + i]]++;
  w.past.nbEvents = w.fresh.nbEvents = SEGMENT_SIZE;
  if (!differ(w.past, w.fresh, 0, 8)) return blockSize;
  for (size_t i = 0; i < SEGMENT_SIZE; ++i) w.middle.events[p[blockSize / 2 - SEGMENT_SIZE / 2 + i]]++;
  w.middle.nbEvents = SEGMENT_SIZE;
  const unsigned long long fromBegin = fp_distance(w.past, w.middle, 8), fromEnd = fp_distance(w.fresh, w.middle, 8);
  const unsigned long long minDistance = SEGMENT_SIZE * SEGMENT_SIZE / 3;
  const long long diff = (long long)fromBegin - (long long)fromEnd;
  if ((unsigned long long)(diff < 0 ? -diff : diff) < minDistance) return 64 << 10;
  return fromBegin > fromEnd ? 32 << 10 : 96 << 10;
}
// ZSTD_splitBlock: level 0 from the borders, 1-4 by chunks, finer each step
static size_t split_block(const u8 * p, size_t blockSize, int level, Work & w)
{
  return level == 0 ? from_borders(p, blockSize, w) : by_chunks(p, blockSize, level - 1, w);
}
}  // namespace gzps

#include "gzdeep.h"
#include "gzfar.h"
#include "gzlv_encode.h"
#include "gzlv_regular.h"

// ============================================================ the host side
namespace {

enum Family { FAM_NONE = 0, FAM_LAZY = 1, FAM_OPT = 2 };
static const u32 BLK = 128u << 10;
static constexpr size_t VIEW = 2 * sizeof(size_t) + 2 * sizeof(u32);   // a frame's dat, drow, dnf, dnh
static const size_t MIN_GPU_FRAME = 64u << 10;   // below: stock ZSTD_compress2 (the card's setup outweighs it)

// What each level runs.  The lazy family's depth D (neighbours walked) and rule follow the
// prototypes' sweeps against stock zstd at each level (E2, 16 MiB frames, text and binary);
// the optimal family's depths are E9's per-level table (k4 = k8 = 64 at -16, 256 above).
struct Plan {
  Family fam = FAM_NONE;
  // lazy
  // S: 4 KiB segments, one thread each.  16 KiB (the prototypes') left the card mostly idle
  // on a batch of 4 (4,096 threads): MEASURED, one H100, 1 GiB of a tar of system files,
  // -9 at batch 4, 0.71 s of parse at 16 KiB, 0.39 at 4, 0.34 at 2; the ratio moved
  // 0.01% at 4 and 0.06% at 2.
  u32 D = 0, lazy = 0, mml = 4, S = 4096, halo = 1024;
  // optimal
  int k = 0, LA = 512;
  bool deep = false;       // --max: the host parses, from everything a deep search finds
  ZSTD_compressionParameters cp{};
};
// --max.  How deep the cards look: MEASURED, 8 MiB of a tar, text, executables and JSON, the
// frames' size at 256, 2048 and 8192 candidates against 65536: +0.1-1.6%, +0.01-0.6% and at
// most +0.16%.  A tile is what one host thread parses, and one launch searches: a sixteenth
// of the frame, 512 KiB to DEEP_TILE.
static std::atomic<int> g_deep{0};
static constexpr int DEEP_K = 8192;
static constexpr size_t DEEP_TILE = (size_t)4 << 20;
static size_t deep_tile_for(size_t frame)
{
  constexpr size_t R = 256u << 10;                 // whole price regions (Sizes::R)
  return std::min(DEEP_TILE, std::max(2 * R, (frame / 16 + R - 1) / R * R));
}
static bool plan_for(int level, size_t maxChunk, Plan & p)
{
#if !GZLV_HAVE_SEQUENCES
  (void)level; (void)maxChunk; (void)p;
  return false;
#else
  if (level < 4 || level > 22 || maxChunk == 0 || maxChunk > ((level >= 20 ? 128u : 16u) << 20)) return false;
  p = Plan{};
  p.cp = ZSTD_getCParams(level, (unsigned long long)maxChunk, 0);
  if (level <= 15) {
    p.fam = FAM_LAZY;
    static const u32 depth[16] = { 0, 0, 0, 0, /*4*/ 2, 4, 6, 8, 12, 16, 24, 32, 64, 64, 96, 128 };
    static const u32 rule[16]  = { 0, 0, 0, 0, /*4*/ 1, 1, 1, 2, 2,  2,  2,  2,  2,  2,  2,  2 };
    p.D = depth[level]; p.lazy = rule[level];
    p.mml = p.cp.minMatch < 4 ? 4 : p.cp.minMatch > 6 ? 6 : p.cp.minMatch;
  } else {
    p.fam = FAM_OPT;
    p.k = level == 16 ? 64 : 256;
    p.LA = level >= 21 ? 1024 : 512;
    if (level == 22 && g_deep.load(std::memory_order_relaxed)) { p.deep = true; p.k = DEEP_K; }
  }
  return true;
#endif
}

static u32 ceil_log2(size_t v) { u32 l = 0; while (((size_t)1 << l) < v) ++l; return l; }

// Every allocation's size, from one place: gzlv_device_bytes and gzlv_create must agree.
struct Sizes {
  size_t B = 0, maxChunk = 0, fpos = 0, fstride = 0;   // fstride: bytes a frame takes in dsrc (8-aligned, + PAD)
  // With history the frames are pieces of one input, one after another in dsrc behind the
  // first one's.  Up to `group` of them are sorted and searched at once, so that one sort of
  // the history serves them all: MEASURED, one H100, 4 GiB of system files, 16 MiB behind
  // each 16 MiB piece, the time it adds at -9 / -16 / -19: 3% (within the
  // noise) / 10% / 15%; 128 MiB behind each 128 MiB frame at -22, where a group is one: 28%.
  size_t spos = 0;     // positions a sort takes: the history's, and a group's
  u32 group = 1;
  u32 S = 0, segMax = 0, nsegMax = 0, maxPer = 0;
  bool fixedBlocks = false;   // libzstd < 1.5.4 permits only 128 KiB blocks before the tail
  // optimal family
  u32 R = 262144, segPerRegion = 0, nreg = 0, keptPerFrame = 0;
  u32 tile = 0;  // zero: the ordinary batch parse. Otherwise one frame at a time.
  size_t listBytes = 0, countBytes = 0, h3Bytes = 0;
  size_t deepBytes = 0, deepScan = 0;   // --max: a tile's candidates packed, their offsets; the scan's room
  size_t sortBytes = 0, scanBytes = 0, scanTBytes = 0;
  size_t device = 0, pinned = 0;
  // the frames' writing on the card (gzlv_encode.h), in the parse's buffers
  gzle::Room room;
  gzle::RegularRoom regular;
  size_t spanBytes = 0;
};
static const int P1S = 4;   // pass 1 parses every 4th segment of a region (E9: +22% a card, -0.07%)
static constexpr u32 OPT_SEGMENT = 8192, OPT_HALO = 1024;
// Even a rep match extended past the walk's length cap stops at the halo end.
static_assert(OPT_SEGMENT + OPT_HALO <= gzo::WideOpt::ML_MASK);
static_assert(OPT_HALO <= OPT_SEGMENT);

static bool size_for(const Plan & p, size_t B, size_t maxChunk, Sizes & z, size_t tileBytes = 0, size_t hist = 0, size_t window = 0)
{
  if (!B || B > 4096 || hist > ((size_t)128 << 20) || hist % 8) return false;
  z = Sizes{};
  if (p.deep) {
    const size_t t = deep_tile_for(maxChunk);
    tileBytes = tileBytes ? std::min(tileBytes, t) : t;
  }
  z.B = B; z.maxChunk = maxChunk;
  z.fixedBlocks = ZSTD_versionNumber() < 10504;
  z.fpos = (maxChunk + 7) & ~(size_t)7;
  // Only where the history is a whole window: a later piece of a group sees more than it.
  if (hist && !tileBytes && hist >= window)
    z.group = (u32)std::max<size_t>(1, std::min(B, ((size_t)64 << 20) / z.fpos));
  z.spos = hist + z.group * z.fpos;
  z.fstride = z.fpos + PAD;
  z.S = p.fam == FAM_LAZY ? p.S : OPT_SEGMENT;
  z.segMax = (u32)((z.fpos + z.S - 1) / z.S);
  z.nsegMax = (u32)(B * z.segMax);
  const size_t F = z.fpos, A = z.spos;
  if (tileBytes) {
    if (p.fam != FAM_OPT || tileBytes < z.R) return false;
    // Each region owns all its price statistics in both passes.
    z.tile = (u32)std::min(F, tileBytes / z.R * z.R);
  }
  size_t d = hist + B * z.fstride + B * VIEW;     // dsrc, dat and the rest
  d += 4 * A * 4;                                 // sort pairs, or positions and ranks for two keys
  if (p.fam == FAM_LAZY) {
    z.maxPer = (z.S + p.halo) / 4 + 4;            // every sequence covers 4 bytes or more
    d += A * 8;                                    // prefixes
    d += B * F * 4;                                // candidates
  } else {
    z.maxPer = (z.S + 2) / 3 + 4;
    z.segPerRegion = z.R / z.S;
    z.nreg = (z.segMax + z.segPerRegion - 1) / z.segPerRegion;
    u32 kept = 0;
    for (u32 sg = 0; sg < z.segMax; ++sg) if ((sg % z.segPerRegion) % P1S == 0) ++kept;
    z.keptPerFrame = kept;
    z.countBytes = z.tile ? z.tile : B * F;
    z.listBytes = z.countBytes * FMAX * sizeof(gzo::Match);
    if (z.tile) {
      // Before the first tile the list slab holds two full-frame radix keys
      // or the HC3 gather. All three uses are disjoint in stream order.
      z.listBytes = std::max(z.listBytes, A * sizeof(u64));
    } else {
      d += A * 8 + A * 4;                          // prefixes, one bm=11 fingerprint
    }
    if (p.cp.minMatch == 3) z.h3Bytes = (z.tile ? 1 : B) * F * sizeof(gzo::Match);
    d += z.listBytes + z.countBytes + z.h3Bytes;
    d += (size_t)B * z.nreg * (256 * 4 + 377 * 4 + sizeof(gzo::St));   // histograms, statistics, seeds
    d += (size_t)z.nsegMax * (4 + 12 + 4 + 12);                // ends, repcodes, starts, first repcodes
    d += (size_t)B * kept * 4;                                 // pass 1's segment map
  }
  // CUB scans counts for the entire batch into u32 sequence offsets. At 128 MiB
  // even 96 frames can exceed that range, though the segment count fits in int.
  if (z.nsegMax > UINT32_MAX / z.maxPer) return false;
  if (p.deep) {   // no parse on the card, and no sequences of it
    z.maxPer = 0;
    z.deepBytes = (size_t)z.tile * (FMAX + 1) * sizeof(gzo::Match) + ((size_t)z.tile + 1) * 4;
    d += z.deepBytes;
  }
  d += 2 * (size_t)z.nsegMax * z.maxPer * sizeof(gzo::Seq);   // per-segment sequences, packed
  const size_t offsets = ((size_t)z.nsegMax + 1) * 4;
  d += offsets + offset_bytes(z.nsegMax);      // counts, offsets and runs
  // The writing's own: a span a segment and one more a frame, then six words a frame.  Its
  // bytes go in the sort buffers (16 F) and its sequences (8 + 6 bytes each) in the
  // candidates: 4 F a frame at the lazy levels, whose matches cover 4 bytes or more; 5 F at
  // the others, of 3 or more, from lists of 64 F a frame, or 8 F in all when tiled.
  static_assert(BLK == gzle::Block);
  z.spanBytes = B * ((size_t)(z.segMax + 1) * sizeof(gzle::Span) + 6 * 4);
  d += z.spanBytes;
  z.room.steps = z.room.blocks = (u32)((F + gzle::Step - 1) / gzle::Step);
  z.room.stride = z.room.bytes();
  z.room.seqStride = (p.fam == FAM_LAZY ? 4 : 5) * F;
  z.room.seqCap = (u32)(z.room.seqStride / 14);
  const size_t seqRoom = (p.fam == FAM_LAZY ? B * F * 4 : z.listBytes) / z.room.seqStride;
  z.room.waveFrames = maxChunk < MIN_GPU_FRAME ? 0 : (u32)std::min({ B, 16 * A / z.room.stride, seqRoom, (size_t)1024 });
  // A regular frame's further encodings: all in the sort buffers, 14 F a frame.
  z.regular.size(F, z.S, z.segMax);
  z.regular.room.waveFrames = (u32)std::min<size_t>(B, 16 * A / z.regular.stride);
  z.device = d;
  // host: the frames, the offsets, the starts (pinned); the sequences start at 1/16 of the worst
  z.pinned = B * maxChunk + offsets + (size_t)z.nsegMax * 4 + B * VIEW
           + (B * F / 16) * sizeof(gzo::Seq);
  return true;
}
// the CUB scratch sizes need the CUB queries; they are small next to the rest
static size_t sort_bytes(const Sizes & z, int bits)
{
  size_t bytes = 0;
  if (z.tile) {
    cub::DoubleBuffer<u32> keys(nullptr, nullptr), positions(nullptr, nullptr);
    CK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, positions, (int)z.spos, 0, bits));
  } else {
    CK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, (u32 *)nullptr, (u32 *)nullptr, (u32 *)nullptr, (u32 *)nullptr, (int)z.spos, 0, bits));
  }
  return bytes;
}
static void cub_sizes(const Plan & p, Sizes & z)
{
  z.sortBytes = sort_bytes(z, 32);
  if (p.fam == FAM_OPT && p.cp.minMatch == 3) z.sortBytes = std::max(z.sortBytes, sort_bytes(z, 24));
  CK(cub::DeviceScan::ExclusiveSum(nullptr, z.scanBytes, (u32 *)nullptr, (u32 *)nullptr, (int)(z.nsegMax + 1)));
  if (p.fam == FAM_OPT && !z.tile)
    CK(cub::DeviceScan::InclusiveScan(nullptr, z.scanTBytes, (u32 *)nullptr, (u32 *)nullptr, gzo::MaxU32(), (int)z.spos));
  if (p.deep)
    CK(cub::DeviceScan::ExclusiveSum(nullptr, z.deepScan, (u32 *)nullptr, (u32 *)nullptr, (int)(z.tile + 1)));
}

}  // namespace

struct gzlv_ctx {
  int dev = 0, level = 0;
  Plan p; Sizes z;
  gzo::Cfg c;                 // the optimal family's knobs (E9's final control)
  u32 window = 0, minMatch = 4, sufficient = 0, sufficient1 = 0, optLevel = 0, lencap = 0, wlog = 0;
  int splitLevel = 0;         // ZSTD_splitBlock's level for this strategy (zstd's splitLevels[])
  // device
  u64 * dsrc = nullptr;
  // each frame's: its first word in dsrc, its first row in the lists, its length with its
  // history, its history's length; and the host's copy of them
  size_t * dat = nullptr, * drow = nullptr; u32 * dnf = nullptr, * dnh = nullptr;
  size_t * hat = nullptr, * hrow = nullptr;
  std::vector<size_t> hpos;   // each piece's first byte in dsrc
  std::vector<u32> groups;    // where each group of frames searched together begins, and nb
  size_t hist = 0;            // the most history a frame gets (0: frames of their own)
  u32 * dkey = nullptr, * dpos = nullptr, * dkey2 = nullptr, * dpos2 = nullptr; u64 * dpfx = nullptr;
  u32 * dcand = nullptr;                                                   // lazy
  gzo::Match * dlist = nullptr, * dh3 = nullptr;   // optimal
  u8 * dcnt = nullptr;
  u32 * dhist = nullptr, * dcol = nullptr; gzo::St * dseeds = nullptr;
  u32 * dend = nullptr, * drep = nullptr, * dstart = nullptr, * dinitrep = nullptr, * dp1map = nullptr;
  u32 * dfp = nullptr;
  gzo::Seq * dseqs = nullptr, * dpack = nullptr; u32 * dcounts = nullptr, * doffs = nullptr;
  gzle::Span * dspans = nullptr;
  void * dtemp = nullptr, * dscan = nullptr, * dscant = nullptr;
  std::vector<void *> dallocs;
  std::vector<std::pair<void *, bool>> hallocs;   // host, and whether registered (else cudaHostAlloc)
  // host (pinned)
  u8 * hsrc = nullptr; u32 * hoffs = nullptr, * hstart = nullptr, * hnf = nullptr, * hnh = nullptr;   // hnf, hnh: the card's lengths
  const u8 * src = nullptr; size_t srcStride = 0;   // the fetched batch's frames: hsrc, or the caller's copy
  std::vector<u32> hlen;      // the frames' lengths
  gzo::Seq * hseqs = nullptr; size_t hseqsCap = 0;
  cudaEvent_t evIn = nullptr, evOut = nullptr;
  // the batch
  u32 nb = 0;
  size_t batch = 0;           // the most frames a parse takes (gzlv_create's)
  std::vector<u8> bad;        // per frame: write it on the CPU (a segment past its slots)
  bool fetched = false;
  // --max: each frame on the host, its history before it, and its tiles' candidates
  struct Tile {
    u32 first = 0, count = 0;
    std::unique_ptr<u32[]> at; std::unique_ptr<gzdeep::Cand[]> c;
    std::vector<gzdeep::Seq> seqs; std::vector<u32> cuts;   // the parse, and where in it its blocks end
    bool done = false;
  };
  // The frame at s, with `before` bytes it may copy from ahead of it: `view`, or the caller's
  // (gzlv_far), whose matches from further back than the card reached come with it.
  struct Far { const u8 * s = nullptr; size_t before = 0; u32 window = 0; int wlog = 0; std::vector<gzfar::Match> m; };
  struct Deep { std::unique_ptr<u8[]> view; std::vector<Tile> tiles; Far at; };
  std::vector<Far> far, looks;     // the next parse's (gzlv_far), and this one's
  std::vector<Deep> deep;
  gzo::Match * dpackc = nullptr; u32 * dcofs = nullptr; void * dcscan = nullptr;
};

namespace {
template<class T> static void dmalloc(gzlv_ctx & x, T *& p, size_t bytes)
{
  // Grow the ownership ledger before acquiring CUDA memory.
  x.dallocs.push_back(nullptr);
  CK(cudaMalloc(&x.dallocs.back(), bytes ? bytes : 1));
  void * v = x.dallocs.back();
  // Once at creation: the DP loads matches in pairs, including the unused half of an odd count.
  CK(cudaMemset(v, 0, bytes ? bytes : 1));
  p = (T *)v;
}
// PINNED BY REGISTRATION, ON HUGE PAGES: cudaHostAlloc holds a lock in the driver that every
// other card's context creation waits on (MEASURED, 8 H100s: a context took 1065 ms beside a
// thread pinning 256 MiB at a time, 138 ms alone; 241 ms beside this).  2 MiB-aligned memory,
// faulted in with ordinary writes, then registered: 23.6 ms for 256 MiB against 187.7.
// cudaHostAlloc where the registration is refused.
static void * pin_alloc(gzlv_ctx & x, size_t bytes)
{
  const size_t want = ((bytes ? bytes : 1) + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
  auto & alloc = x.hallocs.emplace_back(nullptr, false);
  void * v = nullptr;
  if (posix_memalign(&v, 2u << 20, want) == 0 && v) {
#ifdef MADV_HUGEPAGE
    (void)madvise(v, want, MADV_HUGEPAGE);
#endif
    for (size_t o = 0; o < want; o += 4096) static_cast<volatile char *>(v)[o] = 0;
    if (cudaHostRegister(v, want, cudaHostRegisterPortable) == cudaSuccess) {
      alloc = { v, true };
      return v;
    }
    (void)cudaGetLastError();
    free(v);
  }
  v = nullptr;
  const cudaError_t err = cudaHostAlloc(&v, bytes ? bytes : 1, cudaHostAllocPortable);
  if (err != cudaSuccess) {
    x.hallocs.pop_back();
    throw GzlvError(err);
  }
  alloc.first = v;
  return v;
}
static cudaError_t pin_release(const std::pair<void *, bool> & alloc)
{
  if (!alloc.second) return cudaFreeHost(alloc.first);
  const cudaError_t err = cudaHostUnregister(alloc.first);
  if (err == cudaSuccess) free(alloc.first);
  return err;
}
static void pin_free(gzlv_ctx & x, void * v)
{
  if (!v) return;
  for (size_t k = 0; k < x.hallocs.size(); ++k)
    if (x.hallocs[k].first == v) {
      CK(pin_release(x.hallocs[k]));
      x.hallocs[k] = x.hallocs.back(); x.hallocs.pop_back();
      return;
    }
}
template<class T> static void hmalloc(gzlv_ctx & x, T *& p, size_t bytes)
{
  p = (T *)pin_alloc(x, bytes);
}
static void release(gzlv_ctx * x)
{
  if (!x) return;
  for (void * v : x->dallocs) if (v) cudaFree(v);
  for (const auto & alloc : x->hallocs) (void)pin_release(alloc);
  if (x->evIn) cudaEventDestroy(x->evIn);
  if (x->evOut) cudaEventDestroy(x->evOut);
  delete x;
}
static int split_level_for(int strategy)
{
  static const int levels[] = { 0, 0, 1, 2, 2, 3, 3, 4, 4, 4 };   // zstd 1.6.0's splitLevels[], fast..btultra2
  return strategy >= 1 && strategy <= 9 ? levels[strategy] : 0;
}

// Run both passes on a batch, or on whole price regions of a single frame.
// Segment numbers, match distances, repcodes and the source stay frame-relative.
// In tiled mode only the final sequences, counts and starts survive to the next
// frame, so index those three outputs at the frame's original batch offset.
static void parse_regions(gzlv_ctx & x, u32 nb, u32 fi, u32 first, u32 end)
{
  using namespace gzo;
  const Cfg & c = x.c;
  const Sizes & z = x.z;
  const u32 seg0 = first / z.S, seg1 = (end + z.S - 1) / z.S;
  const u32 reg0 = first / z.R, nreg = nb * ((end + z.R - 1) / z.R - reg0);
  const size_t base = (size_t)fi * z.segMax;
  if (!first) {
    // The tile loop only visits nonempty segments. Initialize all plain
    // handoffs once so a later tile can read its predecessor's pass-1 state.
    const u32 total = nb * z.segMax;
    k_plainends<<<(total + 255) / 256, 256>>>(total, z.segMax, z.S, x.dnh + fi, x.dend, x.drep);
  }
  k_seed<<<(nreg + KSEED_T - 1) / KSEED_T, KSEED_T>>>(nreg, x.dhist + reg0 * 256, nullptr, x.dseeds + reg0, (int)x.optLevel);
  CK(cudaMemsetAsync(x.dcol + reg0 * 377, 0, (size_t)nreg * 377 * 4, cudaStreamPerThread));
  DpArgs a;
  a.src = x.dsrc; a.at = x.dat + fi;
  a.list = x.dlist; a.cnt = x.dcnt; a.h3 = x.dh3; a.seeds = x.dseeds;
  a.row = z.tile ? nullptr : x.drow + fi; a.nf = x.dnf + fi; a.nh = x.dnh + fi;
  a.firstSeg = seg0;
  if (z.tile) { a.listBase = first; a.listEnd = x.hnh[fi] + end; }
  a.n = (u32)z.spos; a.S = z.S; a.H = (u32)c.H; a.nsegPerFrame = z.segMax; a.nseg = nb * z.segMax; a.maxPer = z.maxPer;
  a.window = x.window; a.minMatch = x.minMatch; a.adapt = 1; a.edges = nullptr;
  a.segPerRegion = z.segPerRegion; a.nregPerFrame = z.nreg;
  a.start = nullptr; a.initrep = nullptr; a.endOut = x.dend; a.repOut = x.drep;
  a.collect = x.dcol; a.seqs = nullptr; a.counts = nullptr; a.sufficient = x.sufficient1; a.p1stride = (u32)c.p1s;
  // The pass-1 map starts afresh in each region, including the short tail.
  const u32 keptPerRegion = (z.segPerRegion + P1S - 1) / P1S;
  a.segmap = x.dp1map + reg0 * keptPerRegion;
  const u32 kept = z.tile ? (seg1 - seg0 + P1S - 1) / P1S : nb * z.keptPerFrame;
  launch_dp(c.LA1, a, kept);
  a.segmap = nullptr; a.p1stride = 1;
  k_seed<<<(nreg + KSEED_T - 1) / KSEED_T, KSEED_T>>>(nreg, nullptr, x.dcol + reg0 * 377, x.dseeds + reg0, (int)x.optLevel);
  k_handoff<<<(nb + 31) / 32, 32>>>(nb, seg1, z.S, x.dnh + fi, x.dend, x.drep, x.dstart + base, x.dinitrep, seg0);
  a.start = x.dstart + base; a.initrep = x.dinitrep;
  a.collect = nullptr; a.seqs = x.dseqs + base * z.maxPer; a.counts = x.dcounts + base;
  a.endOut = nullptr; a.sufficient = x.sufficient;
  launch_dp(c.LA, a, nb * (seg1 - seg0));
  CK(cudaGetLastError());
}

// The tile's list slab doubles as both radix-key buffers. CUB may finish
// in either buffer: the alternate position buffer then holds the inverse.
// Each sort runs once per frame, never once per tile.
struct Order { const u32 *pos, *rank; };
static Order tile_order(gzlv_ctx & x, const u64 *w, u32 n, u32 h, int k, u32 *a, u32 *b)
{
  using namespace gzo;
  const u32 G = (n + 255) / 256;
  u32 *keys = (u32 *)x.dlist;
  cub::DoubleBuffer<u32> key(keys, keys + x.z.spos), pos(a, b);
  k_keys<<<G, 256>>>(w, n, k, key.Current(), pos.Current());
  size_t bytes = x.z.sortBytes;
  // CUB's device query can read the last-error slot. Keep the launch status
  // before entering CUB, including any pending gather or rank launch.
  CK(cudaGetLastError());
  CK(cub::DeviceRadixSort::SortPairs(x.dtemp, bytes, key, pos, (int)n, 0, k == 3 ? 24 : 32));
  if (k == 3) {
    // The sorted keys are dead. Gather in the same space and finish HC3
    // before the k=8 sort reuses both position buffers.
    u64 *pfx = (u64 *)x.dlist;
    k_gather<<<G, 256>>>(w, n, pos.Current(), pfx);
    k_hc3<<<G, 256>>>(w, n, x.window, x.lencap, pos.Current(), pfx, nullptr, nullptr, x.dh3, h);
    return {};
  }
  k_ranks<<<G, 256>>>(n, key.Current(), pos.Current(), pos.Alternate());
  return { pos.Current(), pos.Alternate() };
}

// --max: the tile's candidates to the host, packed.  The host has no use for the card's parse.
static void deep_tile(gzlv_ctx & x, u32 fi, u32 first, u32 count)
{
  using namespace gzo;
  static_assert(sizeof(Match) == sizeof(gzdeep::Cand));
  const u32 G = (count + 256) / 256;
  const Match * h3 = x.dh3 ? x.dh3 + first : nullptr;
  k_deep_count<<<G, 256>>>(count, x.dlist, x.dcnt, h3, x.dcofs);
  CK(cudaGetLastError());
  size_t sb = x.z.deepScan;
  CK(cub::DeviceScan::ExclusiveSum(x.dcscan, sb, x.dcofs, x.dcofs, (int)(count + 1)));
  k_deep_pack<<<G, 256>>>(count, x.dlist, x.dcnt, h3, x.dcofs, x.dpackc);
  CK(cudaGetLastError());
  gzlv_ctx::Deep & D = x.deep[fi];
  D.tiles.emplace_back();
  gzlv_ctx::Tile & t = D.tiles.back();
  t.first = first; t.count = count;
  t.at.reset(new u32[(size_t)count + 1]);
  CK(cudaMemcpyAsync(t.at.get(), x.dcofs, ((size_t)count + 1) * 4, cudaMemcpyDeviceToHost, cudaStreamPerThread));
  CK(cudaStreamSynchronize(cudaStreamPerThread));
  const size_t total = t.at[count];
  if (total > (size_t)count * (FMAX + 1)) throw GzlvError(cudaErrorUnknown);
  t.c.reset(new gzdeep::Cand[total + 1]);
  if (total) CK(cudaMemcpyAsync(t.c.get(), x.dpackc, total * sizeof(Match), cudaMemcpyDeviceToHost, cudaStreamPerThread));
  CK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void parse_tiled(gzlv_ctx & x, u32 nb)
{
  using namespace gzo;
  const Sizes & z = x.z;
  if (x.p.deep) {
    x.deep.clear(); x.deep.resize(nb);
    for (u32 fi = 0; fi < nb; ++fi) {
      if (!x.hnf[fi]) continue;
      gzlv_ctx::Far & at = x.deep[fi].at;
      if (fi < x.looks.size() && x.looks[fi].s) { at = std::move(x.looks[fi]); continue; }
      x.deep[fi].view.reset(new u8[(size_t)x.hnf[fi] + 16]);
      CK(cudaMemcpyAsync(x.deep[fi].view.get(), x.dsrc + x.hat[fi], x.hnf[fi], cudaMemcpyDeviceToHost, cudaStreamPerThread));
      at.s = x.deep[fi].view.get() + x.hnh[fi]; at.before = x.hnh[fi];
      at.window = (u32)x.window; at.wlog = (int)x.wlog;
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
  }
  // Short frames and unused slots still participate in the batch-wide pack.
  CK(cudaMemsetAsync(x.dcounts, 0, ((size_t)nb * z.segMax + 1) * 4, cudaStreamPerThread));
  for (u32 fi = 0; fi < nb; ++fi) {
    const u32 n = x.hnf[fi], h = x.hnh[fi];
    if (!n) continue;
    const u64 *w = x.dsrc + x.hat[fi];
    if (x.minMatch == 3) tile_order(x, w, n, h, 3, x.dpos, x.dkey);
    const Order o8 = tile_order(x, w, n, h, 8, x.dpos, x.dkey);
    const Order o4 = tile_order(x, w, n, h, 4, x.dpos2, x.dkey2);
    CK(cudaMemsetAsync(x.dhist, 0, (size_t)z.nreg * 256 * 4, cudaStreamPerThread));
    k_hist_reg<<<dim3(8, z.nreg), 256>>>((const u8 *)w + h, n - h, z.R, x.dhist);
    const u32 step = x.p.deep ? (u32)std::min<size_t>(z.tile, deep_tile_for(n - h)) : z.tile;
    for (u32 first = 0; first < n - h; first += step) {
      const u32 count = std::min(step, n - h - first), G = (count + 255) / 256;
      // The plain k=8 walk examines the same neighbours as bm=11 without its
      // fingerprint rejection. Both walks keep the full frame's source limit.
      k_walk<FMAX, false, false, false, true><<<G, 256>>>(w, n, 8, x.c.D8, x.window, 0xffffffffu, x.lencap,
          nullptr, o8.pos, nullptr, x.dlist, x.dcnt, 0xffffffffu, nullptr, nullptr, o8.rank, h + first, count);
      k_walk<FMAX, false, false, true, true><<<G, 256>>>(w, n, 4, x.c.D4, x.window, 0xffffffffu, x.lencap,
          nullptr, o4.pos, nullptr, x.dlist, x.dcnt, 0xffffffffu, nullptr, nullptr, o4.rank, h + first, count);
      if (x.p.deep) deep_tile(x, fi, first, count);
      else parse_regions(x, 1, fi, first, first + count);
    }
  }
}

// A group of frames searched at once, in the first one's view: the sorts take all n
// positions, from its history's start, and the lists get the rows from h on.
struct Search { const u64 * w; u32 first, end, n, h, piece; };
static Search search_of(const gzlv_ctx & x, size_t gi)
{
  Search q{};
  q.first = x.groups[gi]; q.end = x.groups[gi + 1];
  q.w = x.dsrc + x.hat[q.first];
  q.h = x.hnh[q.first];
  q.piece = x.hlen[q.first];
  for (u32 f = q.first; f < q.end; ++f) q.n = std::max(q.n, x.hnf[f]);
  return q;
}

// The optimal family's batch, E9's slot_gpu with gzstd's shapes: frames of their own lengths.
static void parse_opt(gzlv_ctx & x, u32 nb)
{
  using namespace gzo;
  const Cfg & c = x.c;
  const Sizes & z = x.z;
  const u32 nreg = z.nreg;
  CK(cudaMemsetAsync(x.dhist, 0, (size_t)nb * nreg * 256 * 4, cudaStreamPerThread));
  for (size_t gi = 0; gi + 1 < x.groups.size(); ++gi) {
    const Search q = search_of(x, gi);
    const u32 fi = q.first, n = q.n, h = q.h, G = (n + 255) / 256;
    if (n == 0) continue;   // a frame the CPU writes: its segments return empty
    const u64 * w = q.w;
    Match *list = x.dlist + x.hrow[fi] * FMAX;
    u8 *cnt = x.dcnt + x.hrow[fi];
    k_keys<<<G, 256>>>(w, n, 8, x.dkey, x.dpos);
    CK(cudaGetLastError());
    CK(cub::DeviceRadixSort::SortPairs(x.dtemp, x.z.sortBytes, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n));
    // bm=11: the partial bit-mask k=8 walk
    k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx, nullptr, x.dfp, partial_bm(c.bm));   // bm & 2: its fingerprint here
    // The sorted keys/positions are in the second pair. The inputs are dead
    // until k=4 regenerates them, after the walk on this same stream.
    k_segflag<<<G, 256>>>(n, x.dkey2, x.dpfx, x.dkey);
    size_t st = z.scanTBytes;
    CK(cudaGetLastError());
    CK(cub::DeviceScan::InclusiveScan(x.dscant, st, x.dkey, x.dpos, MaxU32(), (int)n));
    launch_bm8(c, w, n, x.window, x.lencap, 0xffffffffu, x.dkey2, x.dpos2, x.dpfx, list, cnt, x.dfp, x.dpos, h, q.piece);
    k_keys<<<G, 256>>>(w, n, 4, x.dkey, x.dpos);
    size_t sb = z.sortBytes;
    CK(cudaGetLastError());
    CK(cub::DeviceRadixSort::SortPairs(x.dtemp, sb, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n));
    k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx);
    launch_fused4(c, w, n, x.window, x.lencap, 0xffffffffu, x.dkey2, x.dpos2, x.dpfx, list, cnt, h, q.piece);
    if (x.minMatch == 3) {   // h3=3: the 24-bit sort
      k_keys<<<G, 256>>>(w, n, 3, x.dkey, x.dpos);
      size_t tmp = z.sortBytes;
      CK(cudaGetLastError());
      CK(cub::DeviceRadixSort::SortPairs(x.dtemp, tmp, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n, 0, 24));
      k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx);
      k_hc3<<<G, 256>>>(w, n, x.window, x.lencap, x.dpos2, x.dpfx, nullptr, nullptr, x.dh3 + x.hrow[fi], h);
    }
    for (u32 f = fi; f < q.end; ++f)
      if (x.hnf[f])
        k_hist_reg<<<dim3(8, nreg), 256>>>((const u8 *)w + x.hnh[f], x.hnf[f] - x.hnh[f], z.R, x.dhist + (size_t)f * nreg * 256);
  }
  CK(cudaMemsetAsync(x.dcounts + (size_t)nb * z.segMax, 0, 4, cudaStreamPerThread));
  parse_regions(x, nb, 0, 0, (u32)z.fpos);
}

static void parse_lazy(gzlv_ctx & x, u32 nb)
{
  const Sizes & z = x.z;
  for (size_t gi = 0; gi + 1 < x.groups.size(); ++gi) {
    const Search q = search_of(x, gi);
    const u32 n = q.n, h = q.h, G = (n + 255) / 256;
    if (n == 0) continue;
    const u64 * w = q.w;
    gzl::k_keys<<<G, 256>>>(w, n, x.p.mml, x.dkey, x.dpos);
    size_t sb = z.sortBytes;
    CK(cudaGetLastError());
    CK(cub::DeviceRadixSort::SortPairs(x.dtemp, sb, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n));
    gzl::k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx);
    gzl::k_cand4<<<G, 256>>>(w, n, x.p.mml, x.p.D, x.window, x.dpos2, x.dpfx, x.dcand + x.hrow[q.first], h, q.piece);
  }
  const u32 nseg = nb * z.segMax;
  gzl::k_parse<<<(nseg + 127) / 128, 128>>>(x.dsrc, x.dat, x.dcand, x.drow, x.dnf, x.dnh, nb, z.segMax, z.S,
                                            x.p.halo, x.p.lazy, x.window, z.maxPer, x.dseqs, x.dcounts);
  CK(cudaMemsetAsync(x.dcounts + nseg, 0, 4, cudaStreamPerThread));
  CK(cudaGetLastError());
}

#if GZLV_HAVE_SEQUENCES
// The frame's sequences, cut at its block ends as they are emitted (explicit block
// delimiters): a match across an end is cut in two, a piece shorter than 3 becomes
// literals, and each block closes with a delimiter.  One pass -- stitching into one
// vector and cutting it into a second cost more than libzstd's own work on them
// (MEASURED, -6, a GiB: stitch 1.06 + cut 0.52 core-seconds against 1.05).
struct BlockCutter {
  ZSTD_Sequence * out; size_t n = 0;
  const u32 * ends; size_t nends, bi = 0;
  u32 cursor = 0;
  void delim() {
    out[n++] = ZSTD_Sequence{ 0, ends[bi] - cursor, 0, 0 };
    cursor = ends[bi++];
  }
  void match(u32 ms, u32 me, u32 off) {   // a match of [ms, me) at distance off, literals before it
    while (ms < me) {
      while (ms >= ends[bi]) delim();
      const u32 e = me < ends[bi] ? me : ends[bi];
      if (e - ms >= 3) { out[n++] = ZSTD_Sequence{ off, ms - cursor, e - ms, 0 }; cursor = e; }
      ms = e;
    }
  }
  void finish() { while (bi < nends) delim(); }
};
static inline u64 ld64u(const u8 * p) { u64 v; memcpy(&v, p, 8); return v; }

// ============================================================ segments of one frame (v0.19.9)
// gzstd --sliding-window on the GPUs joins frames into one: each frame's blocks follow
// the last frame's, under one header.  libzstd writes a frame from the repeat offsets
// {1, 4, 8} and codes an offset equal to one as a repcode -- in the joined frame those
// slots hold the previous segment's offsets instead, and the copy goes wrong.  So in a
// segment no sequence may be coded against a starting value:
//   filter  turns the opening sequences that could be coded against any repeat value
//           into literals until three are kept: each kept one is then coded in full,
//           and after three the offsets are the three kept -- if the blocks through
//           there came out as modelled (a raw or RLE block confirms none);
//   proof   compress_seqs reads the block types written back and checks them against
//           the model; where one differs, the filter runs again knowing (3 passes);
//   guard   a check of the model, not its proof: decodes the frame's opening behind a
//           primer block whose repeat offsets are 503, 701 and 997, against the source;
//   else    the frame again with repcode resolution off: every offset in full, a
//           segment by construction; and if that cannot be had, stored blocks.
// MUTATION-TESTED (gzstd-test.sh): without the filter and the guard, or the proof and
// the guard, multi-frame inputs decode wrong; without the guard alone, nothing does.
static std::atomic<int> g_one_frame{0};
static std::atomic<unsigned long long> g_one_frame_guarded{0};
namespace oneframe {
// What filter() found: the source bytes through the end of the block the third kept
// sequence comes in (`reach`; n when the frame has fewer than three), that block's index
// (`last`; the last block's when there is no third), the count of non-empty blocks, and
// the match bytes it made literals.  reach is (size_t)-1 when the array does not end in a
// block delimiter.
struct Filtered { size_t reach = (size_t)-1, last = 0, blocks = 0, dropped = 0; };
// `out` gets the sequences with the opening ones that could be coded against a starting
// value made literals (left empty when none is).  Until three are kept, a sequence whose
// offset equals any repeat value or the first one less one becomes literals, whether a
// starting value or not: one kept is then coded in full by any resolution, and pushes
// itself, so after three the repeat offsets are exactly the three kept.  That holds if
// the blocks through the third's come out as modelled: compressed, or, where `plain`
// says (block types a previous encode wrote), raw or RLE -- such a block confirms no
// offsets, so the filter goes back to the ones it had before it, as libzstd does.
// compress_seqs checks the blocks written against the model.
static Filtered filter(const ZSTD_Sequence * v, size_t count, std::vector<ZSTD_Sequence> & out, size_t n,
                       const std::vector<bool> * plain = nullptr)
{
  Filtered f;
  u32 r[3] = {1, 4, 8}, r0[3] = {1, 4, 8};
  int kept = 0, kept0 = 0;
  size_t pos = 0, j = 0, block = 0, bsize = 0;
  u32 carry = 0;
  bool changed = false, done = false;
  out.clear();
  for (; j < count; ++j) {
    if (done) {   // past the third's block: only counting blocks
      bsize += (size_t)v[j].litLength + v[j].matchLength;
      if (v[j].offset == 0 && v[j].matchLength == 0) { if (bsize) ++f.blocks; bsize = 0; }
      continue;
    }
    ZSTD_Sequence q = v[j];
    q.litLength += carry;
    carry = 0;
    if (q.offset == 0 && q.matchLength == 0) {   // a block's end: its literals close it
      if (changed) out.push_back(q);
      pos += q.litLength;
      bsize += q.litLength;
      if (!bsize) continue;   // an empty block: libzstd writes none
      bsize = 0;
      if (plain && block < plain->size() && (*plain)[block]) {
        memcpy(r, r0, sizeof r);
        kept = kept0;
      }
      if (kept >= 3) {
        f.reach = pos;
        f.last = block;
        done = true;
        if (changed) out.insert(out.end(), v + j + 1, v + count);
      }
      ++block;
      memcpy(r0, r, sizeof r);
      kept0 = kept;
      continue;
    }
    const u32 o = q.offset;
    bsize += (size_t)q.litLength + q.matchLength;
    if (kept < 3 && (o == r[0] || o == r[1] || o == r[2] || o + 1 == r[0])) {
      if (!changed) { out.assign(v, v + j); changed = true; }
      carry = q.litLength + q.matchLength;   // the next entry (a block's end at the latest) takes them
      bsize -= carry;
      f.dropped += q.matchLength;
      continue;
    }
    if (kept < 3) {
      r[2] = r[1]; r[1] = r[0]; r[0] = o;
      ++kept;
    }
    if (changed) out.push_back(q);
    pos += q.litLength + q.matchLength;
  }
  if (carry || bsize) { out.clear(); f.reach = (size_t)-1; return f; }
  f.blocks = done ? block + f.blocks : block;
  if (!done) { f.reach = n; f.last = block ? block - 1 : 0; }
  return f;
}
// The blocks of frame z that are raw or RLE, in order; empty when it cannot be read.
static std::vector<bool> plain_blocks(const void * z, size_t zl)
{
  std::vector<bool> out;
  const u8 * f = (const u8 *)z;
  const size_t hs = ZSTD_frameHeaderSize(f, zl);
  if (ZSTD_isError(hs)) return out;
  for (size_t pos = hs; pos + 3 <= zl;) {
    const u32 w = (u32)f[pos] | (u32)f[pos + 1] << 8 | (u32)f[pos + 2] << 16;
    const u32 kind = (w >> 1) & 3;
    out.push_back(kind != 2);
    if (w & 1) return out;
    pos += 3 + (kind == 1 ? 1 : (w >> 3));
  }
  out.clear();
  return out;
}
struct Primer { std::vector<u8> content, block; bool ok = false; };
static const Primer & primer()
{
  static Primer p;
  static std::once_flag once;
  std::call_once(once, [] {
    const u32 L = 4096;
    p.content.resize(L);
    u64 x = 0x9E3779B97F4A7C15ull;
    for (u32 i = 0; i < L; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; p.content[i] = (u8)(x >> 29); }
    for (u32 i = 3000; i < 3100; ++i) p.content[i] = p.content[i - 503];
    for (u32 i = 3100; i < 3200; ++i) p.content[i] = p.content[i - 701];
    for (u32 i = 3200; i < 3300; ++i) p.content[i] = p.content[i - 997];
    ZSTD_Sequence q[4] = {{503, 3000, 100, 0}, {701, 0, 100, 0}, {997, 0, 100, 0}, {0, L - 3300, 0, 0}};
    ZSTD_CCtx * cc = ZSTD_createCCtx();
    if (!cc) return;
    ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, 3);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_blockDelimiters, ZSTD_sf_explicitBlockDelimiters);
    std::vector<u8> f(ZSTD_compressBound(L) + 64);
    const size_t r = ZSTD_compressSequences(cc, f.data(), f.size(), q, 4, p.content.data(), L);
    ZSTD_freeCCtx(cc);
    if (ZSTD_isError(r)) return;
    const size_t hs = ZSTD_frameHeaderSize(f.data(), r);
    if (ZSTD_isError(hs) || hs + 3 > r) return;
    const u8 * b = f.data() + hs;
    const u32 w = (u32)b[0] | (u32)b[1] << 8 | (u32)b[2] << 16;
    if (((w >> 1) & 3) != 2 || !(w & 1) || hs + 3 + (w >> 3) != r) return;   // one compressed block
    p.block.assign(b, b + 3 + (w >> 3));
    p.block[0] &= (u8)~1u;
    p.ok = true;
  });
  return p;
}
// The whole frame behind the primer, in one call into one buffer: no window buffer of the
// decoder's own (a power of two over the frame -- 256 MiB at --ultra's 128 MiB frames).
static bool safe_whole(const u8 * f, size_t hs, size_t end, const u8 * src, size_t n)
{
  const Primer & p = primer();
  static thread_local std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dc(nullptr, ZSTD_freeDCtx);
  static thread_local std::vector<u8> in, out;
  if (!dc) dc.reset(ZSTD_createDCtx());
  if (!dc) return false;
  u32 wlog = 10;
  while (wlog < 31 && ((size_t)1 << wlog) < 4096 + n) ++wlog;
  const u8 head[6] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, (u8)((wlog - 10) << 3)};
  bool ok = false;
  try {
    in.assign(head, head + 6);
    in.insert(in.end(), p.block.begin(), p.block.end());
    in.insert(in.end(), f + hs, f + end);
    out.resize(4096 + n + 1);
    ZSTD_DCtx_reset(dc.get(), ZSTD_reset_session_and_parameters);
    ZSTD_DCtx_setParameter(dc.get(), ZSTD_d_windowLogMax, 31);
    const size_t r = ZSTD_decompressDCtx(dc.get(), out.data(), out.size(), in.data(), in.size());
    ok = !ZSTD_isError(r) && r == 4096 + n && memcmp(out.data(), p.content.data(), 4096) == 0
         && memcmp(out.data() + 4096, src, n) == 0;
  } catch (const std::bad_alloc &) {
    ok = false;
  }
  if (out.capacity() > (64u << 20)) std::vector<u8>().swap(out);
  if (in.capacity() > (64u << 20)) std::vector<u8>().swap(in);
  return ok;
}
// Frame z (its blocks, behind the primer) decodes to src through source byte `upto` at
// least; whole when upto is past 8 MiB.  A check of the filter's model, not the proof of
// it: compress_seqs checks the blocks written against it.
static bool safe(const void * z, size_t zl, const u8 * src, size_t n, size_t upto)
{
  const Primer & p = primer();
  if (!p.ok) return false;
  const u8 * f = (const u8 *)z;
  ZSTD_frameHeader fh{};
  if (ZSTD_getFrameHeader(&fh, f, zl) != 0 || fh.frameType != ZSTD_frame || fh.dictID) return false;
  const size_t hs = ZSTD_frameHeaderSize(f, zl);
  if (ZSTD_isError(hs) || zl < hs + (fh.checksumFlag ? 4 : 0)) return false;
  const size_t end = zl - (fh.checksumFlag ? 4 : 0);
  if (upto >= n || upto > (8u << 20)) return safe_whole(f, hs, end, src, n);
  // A window over the point and two blocks past it: the decoder may run one ahead.
  const size_t need = upto + 4096 + (512u << 10);
  u32 wlog = 10;
  while (((size_t)1 << wlog) < need) ++wlog;
  const u8 head[6] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, (u8)((wlog - 10) << 3)};
  static thread_local std::vector<u8> pre, out;
  static thread_local std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dc(nullptr, ZSTD_freeDCtx);
  if (!dc) dc.reset(ZSTD_createDCtx());
  if (!dc) return false;
  pre.assign(head, head + 6);
  pre.insert(pre.end(), p.block.begin(), p.block.end());
  if (out.size() < (128u << 10)) out.resize(128u << 10);
  ZSTD_DCtx_reset(dc.get(), ZSTD_reset_session_and_parameters);
  ZSTD_DCtx_setParameter(dc.get(), ZSTD_d_windowLogMax, 31);
  const size_t want = 4096 + upto;
  size_t got = 0;
  bool ended = false;
  ZSTD_inBuffer in[2] = {{pre.data(), pre.size(), 0}, {f + hs, end - hs, 0}};
  for (int k = 0; k < 2 && got < want && !ended; ++k) {
    for (;;) {
      ZSTD_outBuffer o{out.data(), out.size(), 0};
      const size_t r = ZSTD_decompressStream(dc.get(), &o, &in[k]);
      if (ZSTD_isError(r)) return false;
      for (size_t a = 0; a < o.pos;) {   // primer bytes, then the source
        const size_t at = got + a;
        if (at < 4096) {
          const size_t m = std::min(o.pos - a, (size_t)4096 - at);
          if (memcmp(out.data() + a, p.content.data() + at, m)) return false;
          a += m;
        } else {
          const size_t m = o.pos - a;
          if (at - 4096 + m > n || memcmp(out.data() + a, src + (at - 4096), m)) return false;
          a += m;
        }
      }
      got += o.pos;
      if (r == 0) { ended = true; break; }
      if (got >= want) break;
      if (in[k].pos == in[k].size && o.pos < o.size) break;
    }
  }
  if (ended) return got == 4096 + n;
  return got >= want;
}
// A frame of stored blocks: a segment whatever came before it.
static size_t stored(const u8 * src, size_t n, void * dst, size_t cap)
{
  if (n > 0xFFFFFFFFu) return 0;
  const size_t blocks = n ? (n + (128u << 10) - 1) / (128u << 10) : 1;
  const size_t total = 9 + n + 3 * blocks;
  if (cap < total) return 0;
  u8 * o = (u8 *)dst;
  const u8 h[5] = {0x28, 0xB5, 0x2F, 0xFD, 0xA0};   // single segment, a 4-byte content size
  memcpy(o, h, 5);
  for (int i = 0; i < 4; ++i) o[5 + i] = (u8)(n >> (8 * i));
  size_t at = 9;
  for (size_t pos = 0, b = 0; b < blocks; ++b) {
    const size_t m = std::min(n - pos, (size_t)128u << 10);
    const u32 w = (b + 1 == blocks ? 1u : 0u) | (u32)m << 3;
    o[at] = (u8)w; o[at + 1] = (u8)(w >> 8); o[at + 2] = (u8)(w >> 16);
    memcpy(o + at + 3, src + pos, m);
    at += 3 + m;
    pos += m;
  }
  return at;
}
// Frame z decodes to view[h..h+n) with view[0..h) before it, as one frame, behind the primer.
static bool safe_behind(const void * z, size_t zl, const u8 * view, size_t h, size_t n)
{
  const Primer & p = primer();
  const u8 * f = (const u8 *)z;
  const size_t hs = ZSTD_frameHeaderSize(f, zl);
  if (!p.ok || ZSTD_isError(hs) || zl < hs) return false;
  static thread_local std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dc(nullptr, ZSTD_freeDCtx);
  if (!dc) dc.reset(ZSTD_createDCtx());
  if (!dc) return false;
  // The history, up to 2 GiB of it, stays where it is: after the primer's blocks the decoder
  // takes it as the output so far (ZSTD_insertBlock), and decodes the frame's behind it.
  static thread_local std::unique_ptr<u8[]> out;
  static thread_local size_t room = 0;
  if (room < n + 1) {
    room = 0;
    out.reset(new (std::nothrow) u8[n + 1]);
    if (!out) return false;
    room = n + 1;
  }
  u8 first[4096 + 1];
  u8 * to = first;
  size_t left = sizeof first;
  auto blocks = [&](const u8 * q, size_t len) {
    for (size_t m; len; q += m, len -= m) {
      m = ZSTD_nextSrcSizeToDecompress(dc.get());
      if (!m || m > len) return false;
      const size_t r = ZSTD_decompressContinue(dc.get(), to, left, q, m);
      if (ZSTD_isError(r)) return false;
      to += r; left -= r;
    }
    return true;
  };
  ZSTD_DCtx_reset(dc.get(), ZSTD_reset_session_and_parameters);
  if (ZSTD_isError(ZSTD_DCtx_setParameter(dc.get(), ZSTD_d_windowLogMax, 31))
      || ZSTD_isError(ZSTD_decompressBegin(dc.get()))) return false;
  const u8 head[6] = {0x28, 0xB5, 0x2F, 0xFD, 0x00, (u8)((31 - 10) << 3)};
  if (!blocks(head, 6) || !blocks(p.block.data(), p.block.size()) || left != 1) return false;
  if (h && ZSTD_isError(ZSTD_insertBlock(dc.get(), view, h))) return false;
  to = out.get(); left = n + 1;
  return blocks(f + hs, zl - hs) && ZSTD_nextSrcSizeToDecompress(dc.get()) == 0
         && left == 1 && memcmp(out.get(), view + h, n) == 0;
}
}  // namespace oneframe

// libzstd's sequence writer, or in a segment of one frame the filtered, guarded one.
// The frame again with repcode resolution off: every offset in full, a segment by
// construction (the guard checks it whole all the same).  0 when it cannot be had.
static size_t compress_seqs_unresolved(ZSTD_CCtx * cc, void * dst, size_t cap, const ZSTD_Sequence * v,
                                       size_t count, const u8 * src, u32 n)
{
#if defined(ZSTD_c_repcodeResolution) || defined(ZSTD_c_searchForExternalRepcodes)
#if defined(ZSTD_c_repcodeResolution)
  const ZSTD_cParameter resolution = ZSTD_c_repcodeResolution;
#else
  const ZSTD_cParameter resolution = ZSTD_c_searchForExternalRepcodes;
#endif
  // A session reset first: ZSTD_compressSequences leaves the context mid-stream, where
  // this parameter cannot change (stage_wrong).  Then back to what it was.
  int was = 0;
  ZSTD_CCtx_reset(cc, ZSTD_reset_session_only);
  if (ZSTD_isError(ZSTD_CCtx_getParameter(cc, resolution, &was))
      || ZSTD_isError(ZSTD_CCtx_setParameter(cc, resolution, ZSTD_ps_disable)))
    return 0;
  const size_t r = ZSTD_compressSequences(cc, dst, cap, v, count, src, n);
  ZSTD_CCtx_reset(cc, ZSTD_reset_session_only);
  ZSTD_CCtx_setParameter(cc, resolution, was);
  if (!ZSTD_isError(r) && r && oneframe::safe(dst, r, src, n, n)) return r;
#else
  (void)cc; (void)dst; (void)cap; (void)v; (void)count; (void)src; (void)n;
#endif
  return 0;
}

static size_t compress_seqs(ZSTD_CCtx * cc, void * dst, size_t cap, const ZSTD_Sequence * v, size_t count,
                            const u8 * src, u32 n, bool check_whole = false)
{
  if (!g_one_frame.load(std::memory_order_relaxed)) return ZSTD_compressSequences(cc, dst, cap, v, count, src, n);
  static thread_local std::vector<ZSTD_Sequence> fv;
  std::vector<bool> plain;   // the block types the last encode wrote: the next pass's model
  size_t r = 0;
  bool ok = false;
  size_t dropped = 0;
  for (int pass = 0; pass < 3 && !ok; ++pass) {
    const oneframe::Filtered f = oneframe::filter(v, count, fv, n, pass ? &plain : nullptr);
    if (f.reach == (size_t)-1) break;
    r = fv.empty() ? ZSTD_compressSequences(cc, dst, cap, v, count, src, n)
                   : ZSTD_compressSequences(cc, dst, cap, fv.data(), fv.size(), src, n);
    if (ZSTD_isError(r) || !r) {
      if (pass == 0) return r;   // the parse itself: the caller's to handle, as without the filter
      break;
    }
    // THE PROOF: libzstd confirms a block's offsets only when it writes it compressed, so
    // the filter's model holds exactly if the blocks through `last` came out as modelled.
    std::vector<bool> wrote = oneframe::plain_blocks(dst, r);
    if (wrote.size() != f.blocks) break;   // blocks not one-for-one: no model to check
    bool held = true;
    for (size_t b = 0; b <= f.last && b < wrote.size(); ++b)
      if (wrote[b] != (pass && b < plain.size() && plain[b])) { held = false; break; }
    plain.swap(wrote);
    if (!held) continue;
    dropped = f.dropped;
    // and a check of it: the opening decoded behind other repeat offsets
    ok = oneframe::safe(dst, r, src, n, check_whole || f.reach >= n ? n : f.reach + (128u << 10));
    if (!ok) break;
  }
  // Matches made literals cost their length: past 1/64 of the frame, resolution off may
  // cost less (it gives up every repcode, ~10% at -4 to -9).  The smaller one.
  if (ok && dropped * 64 <= r) return r;
  if (ok) {
    static thread_local std::vector<u8> keep;   // the filtered frame's bytes, not a frame's capacity
    try { keep.assign((const u8 *)dst, (const u8 *)dst + r); } catch (const std::bad_alloc &) { return r; }
    const size_t u = compress_seqs_unresolved(cc, dst, cap, v, count, src, n);
    if (u && u < r) return u;
    memcpy(dst, keep.data(), r);
    return r;
  }
  const size_t u = compress_seqs_unresolved(cc, dst, cap, v, count, src, n);
  g_one_frame_guarded.fetch_add(1, std::memory_order_relaxed);
  return u ? u : (size_t)-1;   // an error: the caller keeps what it had, or the CPU's frame (cpu_frame)
}

#endif

#if GZLV_HAVE_SEQUENCES
// The settings ZSTD_compressSequences writes --max's frames by.  Its own check of the offsets
// is off: it knows nothing of what comes before the frame.  False: this libzstd cannot be told to
// write every offset in full (it came with ZSTD_c_searchForExternalRepcodes).
static bool writer_params(ZSTD_CCtx * cc, int level, int wlog, bool everyOffset)
{
  ZSTD_CCtx_reset(cc, ZSTD_reset_session_and_parameters);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_minMatch, 3);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_windowLog, wlog);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_hashLog, ZSTD_HASHLOG_MIN);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_chainLog, ZSTD_CHAINLOG_MIN);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_blockDelimiters, ZSTD_sf_explicitBlockDelimiters);
#if defined(ZSTD_c_repcodeResolution)
  return !ZSTD_isError(ZSTD_CCtx_setParameter(cc, ZSTD_c_repcodeResolution, everyOffset ? ZSTD_ps_disable : ZSTD_ps_enable));
#elif defined(ZSTD_c_searchForExternalRepcodes)
  return !ZSTD_isError(ZSTD_CCtx_setParameter(cc, ZSTD_c_searchForExternalRepcodes, everyOffset ? ZSTD_ps_disable : ZSTD_ps_enable));
#else
  return !everyOffset;
#endif
}
static void deep_sequences(std::vector<ZSTD_Sequence> & z, const std::vector<gzdeep::Seq> & q, const std::vector<u32> & cuts)
{
  size_t i = 0;
  for (u32 e : cuts) {
    u32 left = 0;
    for (; i < e; ++i) {
      left += q[i].ll;
      if (q[i].ml) { z.push_back(ZSTD_Sequence{ q[i].off, left, q[i].ml, 0 }); left = 0; }
    }
    z.push_back(ZSTD_Sequence{ 0, left, 0, 0 });
  }
}
#endif

// ZSTD_sequenceBound, which 1.5.0 and 1.5.1 lack: a match of 3 at every place, a delimiter a KiB.
static size_t sequence_bound(size_t n) { return n / 3 + 1 + n / 1024 + 1; }
static size_t cpu_frame(ZSTD_CCtx * cc, int level, const u8 * src, size_t n, void * dst, size_t cap)
{
#if GZLV_HAVE_SEQUENCES   // (without, no level reaches the cards: gzlv_level_supported)
  if (g_one_frame.load(std::memory_order_relaxed)) {
    // A segment of one frame (see compress_seqs): libzstd's own sequences of it, written
    // by the segment writer -- libzstd's own frame codes against the repeat offsets it
    // starts with.  Stored blocks if that cannot be had.
    static thread_local std::vector<ZSTD_Sequence> seqs;
    size_t r = 0;
    if (n && n <= 0xFFFFFFFFu) {
      try { seqs.resize(sequence_bound(n)); } catch (const std::bad_alloc &) { seqs.clear(); }
      ZSTD_CCtx_reset(cc, ZSTD_reset_session_and_parameters);
      ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
      ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
      const size_t ns = seqs.empty() ? (size_t)-1 : ZSTD_generateSequences(cc, seqs.data(), seqs.size(), src, n);
      if (!ZSTD_isError(ns) && ns) {
        ZSTD_CCtx_reset(cc, ZSTD_reset_session_and_parameters);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_blockDelimiters, ZSTD_sf_explicitBlockDelimiters);
        ZSTD_CCtx_setParameter(cc, ZSTD_c_validateSequences, 1);
#if defined(ZSTD_c_repcodeResolution)
        ZSTD_CCtx_setParameter(cc, ZSTD_c_repcodeResolution, ZSTD_ps_enable);
#elif defined(ZSTD_c_searchForExternalRepcodes)
        ZSTD_CCtx_setParameter(cc, ZSTD_c_searchForExternalRepcodes, ZSTD_ps_enable);
#endif
        r = compress_seqs(cc, dst, cap, seqs.data(), ns, src, (u32)n, true);
        if (ZSTD_isError(r)) r = 0;
      }
    }
    if (r) return r;
    g_one_frame_guarded.fetch_add(1, std::memory_order_relaxed);
    return oneframe::stored(src, n, dst, cap);
  }
#endif
  ZSTD_CCtx_reset(cc, ZSTD_reset_session_and_parameters);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
  ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
  const size_t r = ZSTD_compress2(cc, dst, cap, src, n);
  return ZSTD_isError(r) ? 0 : r;
}

static bool verify_frame(const u8 * src, size_t n, const void * z, size_t zl)
{
  static thread_local ZSTD_DCtx * dc = nullptr;
  static thread_local std::vector<u8> buf;
  if (!dc && !(dc = ZSTD_createDCtx())) return false;
  if (buf.size() < n + 1) buf.resize(n + 1);
  const size_t r = ZSTD_decompressDCtx(dc, buf.data(), buf.size(), z, zl);
  return !ZSTD_isError(r) && r == n && memcmp(buf.data(), src, n) == 0;
}

#if GZLV_HAVE_SEQUENCES
// The matches from further back, among a tile's candidates: at every position one covers and
// is the longest at, the rest of it.
static void far_lists(gzlv_ctx::Tile & t, const std::vector<gzfar::Match> & m)
{
  const u32 end = t.first + t.count;
  size_t a = (size_t)(std::partition_point(m.begin(), m.end(), [&](const gzfar::Match & x) { return x.pos + x.len <= t.first; }) - m.begin());
  const size_t e = (size_t)(std::partition_point(m.begin(), m.end(), [&](const gzfar::Match & x) { return x.pos < end; }) - m.begin());
  if (a >= e) return;
  size_t more = 0;
  for (size_t k = a; k < e; ++k) more += std::min(end, m[k].pos + m[k].len) - std::max(t.first, m[k].pos);
  std::unique_ptr<u32[]> at(new u32[(size_t)t.count + 1]);
  std::unique_ptr<gzdeep::Cand[]> c(new gzdeep::Cand[t.at[t.count] + more + 1]);
  u32 to = 0;
  for (u32 p = 0; p < t.count; ++p) {
    at[p] = to;
    for (u32 k = t.at[p]; k < t.at[p + 1]; ++k) c[to++] = t.c[k];
    const u32 q = t.first + p;
    while (a < e && m[a].pos + m[a].len <= q) ++a;
    gzdeep::Cand best{0, to > at[p] ? std::max(3u, c[to - 1].len) : 3u};
    for (size_t k = a; k < e && m[k].pos <= q; ++k) {   // all of them reach past q: gzfar orders ends too
      const u32 l = m[k].pos + m[k].len - q;
      if (l > best.len) best = gzdeep::Cand{ m[k].off, l };
    }
    if (best.off) c[to++] = best;
  }
  at[t.count] = to;
  t.at = std::move(at); t.c = std::move(c);
}

// --max.  One tile of frame i: its candidates in, its parse out.  `cc` measures each pass as
// libzstd writes it.
static void deep_part(gzlv_ctx & x, size_t i, size_t part, ZSTD_CCtx * cc)
{
  gzlv_ctx::Deep & D = x.deep[i];
  gzlv_ctx::Tile & t = D.tiles[part];
  const size_t before = D.at.before + t.first;
  const u8 * s = D.at.s + t.first;
  // The parse follows a candidate's distance without asking: none may lead out of the data,
  // whatever a card made of it.  (A wrong one within it fails the frame's proof.)
  for (u32 p = 0; p < t.count; ++p) {
    if (t.at[p] > t.at[p + 1] || t.at[p + 1] > t.at[t.count]) return;
    for (u32 k = t.at[p]; k < t.at[p + 1]; ++k)
      if (!t.c[k].off || t.c[k].off > D.at.window || t.c[k].off > before + p) return;
  }
  far_lists(t, D.at.m);
  static thread_local std::vector<ZSTD_Sequence> z;
  static thread_local std::vector<u8> out;
  out.resize(ZSTD_compressBound(t.count));
  auto size = [&](const std::vector<gzdeep::Seq> & q, const std::vector<u32> & cuts) -> size_t {
    z.clear();
    deep_sequences(z, q, cuts);
    if (!writer_params(cc, x.level, D.at.wlog, false)) return ~(size_t)0;
    const size_t r = ZSTD_compressSequences(cc, out.data(), out.size(), z.data(), z.size(), s, t.count);
    return ZSTD_isError(r) ? ~(size_t)0 : r;
  };
  gzdeep::Params P;
  gzdeep::Work w;
  if (gzdeep::parse(s, t.count, before, D.at.window, gzdeep::Lists{ t.at.get(), t.c.get() }, P, w, size) != ~(size_t)0) {
    t.seqs = std::move(w.best); t.cuts = std::move(w.bestCutSeq);
    t.done = true;
  }
  t.at.reset(); t.c.reset();
}

// The frame at s, n bytes with h before them that it may copy from, from sequences with block
// ends.  Checked by decoding it whole behind what comes before it: no other check knows its
// history.  0: not to be had.
static size_t write_view(ZSTD_CCtx * cc, int level, int wlog, const std::vector<ZSTD_Sequence> & v,
                         const u8 * s, size_t h, u32 n, void * dst, size_t cap)
{
  const bool one = g_one_frame.load(std::memory_order_relaxed) != 0;
  // libzstd checks no offset here (writer_params), and the proof below decodes with a window of
  // 2 GiB behind a primer: what the frame's own decoder can reach is checked first.
  size_t at = 0;
  for (const ZSTD_Sequence & q : v) {
    at += q.litLength;
    if (at > n || q.matchLength > n - at || (q.matchLength && (!q.offset || q.offset > (size_t)1 << wlog || q.offset > h + at))) return 0;
    at += q.matchLength;
  }
  if (at != n) return 0;
  size_t r = 0;
  std::vector<bool> plain;
  std::vector<ZSTD_Sequence> fv;
  for (int pass = 0; pass < 4; ++pass) {          // as compress_seqs: until the blocks are as modelled
    const bool resolve = pass < 3;                // the last time every offset in full
    const ZSTD_Sequence * q = v.data(); size_t count = v.size();
    oneframe::Filtered f;
    if (one && resolve) {
      f = oneframe::filter(v.data(), v.size(), fv, n, pass ? &plain : nullptr);
      if (f.reach == (size_t)-1) { pass = 2; continue; }
      if (!fv.empty()) { q = fv.data(); count = fv.size(); }
    }
    if (!writer_params(cc, level, wlog, !resolve)) return 0;
    r = ZSTD_compressSequences(cc, dst, cap, q, count, s, n);
    if (ZSTD_isError(r)) return 0;
    if (one && resolve) {
      std::vector<bool> wrote = oneframe::plain_blocks(dst, r);
      if (wrote.size() != f.blocks) { pass = 2; continue; }
      bool held = true;
      for (size_t b = 0; b <= f.last && b < wrote.size(); ++b)
        if (wrote[b] != (pass && b < plain.size() && plain[b])) { held = false; break; }
      plain.swap(wrote);
      if (!held) continue;
    }
    const bool good = one || h ? oneframe::safe_behind(dst, r, s - h, h, n) : verify_frame(s, n, dst, r);
    // Data of one distance or two never has the three the filter waits for, and its matches
    // became literals: every offset in full may be far smaller.
    if (good && f.dropped > 256) {
      std::unique_ptr<u8[]> full(new (std::nothrow) u8[r]);
      if (!full) return r;
      if (!writer_params(cc, level, wlog, true)) return r;
      const size_t t = ZSTD_compressSequences(cc, full.get(), r, v.data(), v.size(), s, n);
      if (ZSTD_isError(t) || t >= r || !oneframe::safe_behind(full.get(), t, s - h, h, n)) return r;
      memcpy(dst, full.get(), t);
      return t;
    }
    if (good) return r;
    if (!one) return 0;
    if (resolve) pass = 2;
  }
  return 0;
}

// Frame i from its tiles' parses.  0: not to be had, the caller's to write otherwise.
static size_t deep_frame(gzlv_ctx & x, size_t i, void * dst, size_t cap, ZSTD_CCtx * cc)
{
  if (i >= x.deep.size() || !x.deep[i].at.s) return 0;
  gzlv_ctx::Deep & D = x.deep[i];
  const size_t h = D.at.before;
  const u32 n = x.hlen[i];
  const u8 * s = D.at.s;
  std::vector<ZSTD_Sequence> v;
  u32 at = 0;
  for (const gzlv_ctx::Tile & t : D.tiles) {
    if (!t.done || t.first != at) return 0;
    deep_sequences(v, t.seqs, t.cuts);
    at += t.count;
  }
  if (at != n) return 0;
  return write_view(cc, x.level, D.at.wlog, v, s, h, n, dst, cap);
}

// The fetched parse of frame i, match by match: emit(start, end, distance).  `before`: the bytes
// ahead of src that it may copy from.  False: past its bounds.
template<class F> static bool card_matches(const gzlv_ctx & x, size_t i, const u8 * src, size_t before, F emit)
{
  const Sizes & z = x.z;
  const u32 n = x.hlen[i], nsegs = (n + z.S - 1) / z.S;
  const bool opt = x.p.fam == FAM_OPT;
  const u32 minKeep = opt ? 3 : 4;
  // the pending match [pms, pme) at distance poff, emitted when the next does not continue it
  u32 pms = 0, pme = 0, poff = 0;
  bool pend = false;
  u32 covered = 0;
  for (u32 sg = 0; sg < nsegs; ++sg) {
    const u32 g = (u32)i * z.segMax + sg, cnt = x.hoffs[g + 1] - x.hoffs[g];
    u32 parsed = opt ? x.hstart[g] - x.hnh[i] : sg * z.S;   // the card's count from the frame's history on (k_handoff)
    const gzo::Seq * q = x.hseqs + x.hoffs[g];
    for (u32 k = 0; k < cnt; ++k, ++q) {
      const u32 start = parsed + q->ll;
      parsed = start + q->ml;
      const u32 trim = start < covered ? covered : start;
      if (parsed <= trim || parsed - trim < minKeep) continue;
      if (parsed > n || q->off == 0 || q->off > trim + before) return false;
      const u32 len = parsed - trim;
      // a match that starts where the last ended and that the last one's distance also copies continues
      // it: one sequence (a run of zeros parses into back-to-back matches at many distances, and a block
      // of fewer than 4 sequences is the one libzstd checks for a single repeated byte).  Eight bytes
      // first: most such pairs differ there.
      if (pend && trim == pme &&
          (q->off == poff ||
           (poff <= trim + before && (len < 8 || ld64u(src + trim) == ld64u(src + trim - poff))
            && memcmp(src + trim, src + trim - poff, len) == 0))) {
        pme = parsed;
      } else {
        if (pend) emit(pms, pme, poff);
        pms = trim; pme = parsed; poff = q->off; pend = true;
      }
      covered = parsed;
    }
  }
  if (pend) emit(pms, pme, poff);
  return true;
}

// --long.  Frame i again from the card's parse, with its matches from further back (gzlv_far)
// where one costs less than what the card has there.
static size_t long_frame(gzlv_ctx & x, size_t i, void * dst, size_t cap, ZSTD_CCtx * cc)
{
  struct M { u32 a, e, off; };
  static thread_local std::vector<M> card, keep, all;
  static thread_local std::vector<ZSTD_Sequence> v;
  static thread_local std::vector<u32> ends;
  static thread_local gzps::Work wk;
  const gzlv_ctx::Far & f = x.looks[i];
  const u32 n = x.hlen[i];
  card.clear(); keep.clear(); all.clear();
  if (!card_matches(x, i, f.s, f.before, [&](u32 a, u32 e, u32 off) { card.push_back(M{ a, e, off }); })) return 0;
  // In bits: a sequence's three codes about 12, with its distance's own; a literal 5.5.
  auto bits = [](u32 off) { return 12.0 + gzdeep::hb(off); };
  size_t j = 0;
  u32 last = 0;
  for (const gzfar::Match & m : f.m) {
    const u32 a = std::max(m.pos, last), e = m.pos + m.len;
    if (e > n || e < a + gzfar::History::UNIT) continue;
    while (j < card.size() && card[j].e <= a) ++j;
    double was = 0;
    u32 bare = e - a;
    for (size_t k = j; k < card.size() && card[k].a < e; ++k) {
      if (card[k].a >= a && card[k].e <= e) was += bits(card[k].off);
      bare -= std::min(e, card[k].e) - std::max(a, card[k].a);
    }
    if (was + 5.5 * bare <= bits(m.off) + 8) continue;
    keep.push_back(M{ a, e, m.off });
    last = e;
  }
  if (keep.empty()) return 0;
  j = 0;
  u32 from = 0;
  auto rest = [&](const M & c, u32 to) {
    const u32 a = std::max(c.a, from), e = std::min(c.e, to);
    if (e >= a + 4 || (a == c.a && e == c.e)) all.push_back(M{ a, e, c.off });
  };
  for (const M & k : keep) {
    for (; j < card.size() && card[j].a < k.a; ++j) {
      rest(card[j], k.a);
      if (card[j].e > k.a) break;
    }
    all.push_back(k);
    from = k.e;
    while (j < card.size() && card[j].e <= from) ++j;
  }
  for (; j < card.size(); ++j) rest(card[j], n);
  ends.clear();
  for (u32 pos = 0; pos < n;) {                  // as gzlv_write_frame
    u32 bs = std::min(n - pos, (u32)BLK);
    if (n - pos >= BLK && pos > 0 && !x.z.fixedBlocks) bs = (u32)gzps::split_block(f.s + pos, BLK, x.splitLevel, wk);
    pos += bs; ends.push_back(pos);
  }
  v.resize(all.size() + 2 * ends.size() + 1);
  BlockCutter bc{ v.data(), 0, ends.data(), ends.size() };
  for (const M & m : all) bc.match(m.a, m.e, m.off);
  bc.finish();
  v.resize(bc.n);
  return write_view(cc, x.level, f.wlog, v, f.s, f.before, n, dst, cap);
}
#endif

}  // namespace

// ============================================================ the C API
extern "C" int gzlv_level_supported(int level)
{
  Plan p;
  return plan_for(level, (size_t)16 << 20, p) ? 1 : 0;
}

extern "C" size_t gzlv_frame_max(int level)
{
  Plan p;
  size_t best = 0;
  for (size_t f = (size_t)16 << 20; f <= ((size_t)128 << 20); f <<= 1)
    if (plan_for(level, f, p)) best = f;
  return best;
}

extern "C" size_t gzlv_frame_bound(size_t bytes) { return ZSTD_compressBound(bytes); }

extern "C" size_t gzlv_device_bytes(int level, size_t batch, size_t max_chunk)
{
  return gzlv_device_bytes_tiled(level, batch, max_chunk, 0, 0, 0);
}

extern "C" size_t gzlv_device_bytes_tiled(int level, size_t batch, size_t max_chunk, size_t tile_bytes,
                                          size_t history, size_t window)
{
  Plan p; Sizes z;
  if (!plan_for(level, max_chunk, p) || !size_for(p, batch, max_chunk, z, tile_bytes, history, window)) return 0;
  try { cub_sizes(p, z); } catch (const GzlvError &) { (void)cudaGetLastError(); return 0; }
  return z.device + z.sortBytes + z.scanBytes + z.scanTBytes + z.deepScan + 4096;
}

extern "C" size_t gzlv_host_bytes(int level, size_t batch, size_t max_chunk)
{
  Plan p; Sizes z;
  if (!plan_for(level, max_chunk, p) || !size_for(p, batch, max_chunk, z)) return 0;
  return z.pinned;
}

extern "C" gzlv_ctx * gzlv_create(int level, size_t batch, size_t max_chunk, int * err)
{
  return gzlv_create_tiled(level, batch, max_chunk, 0, 0, 0, err);
}

extern "C" gzlv_ctx * gzlv_create_tiled(int level, size_t batch, size_t max_chunk, size_t tile_bytes,
                                         size_t history, size_t window, int * err)
{
  if (err) *err = 0;
  Plan p; Sizes z;
  if (!plan_for(level, max_chunk, p) || !size_for(p, batch, max_chunk, z, tile_bytes, history, window)
      || (history && (window < 1024 || window > ((size_t)128 << 20) || (window & (window - 1))))) {
    if (err) *err = (int)cudaErrorInvalidValue;
    return nullptr;
  }
  gzlv_ctx * x = new (std::nothrow) gzlv_ctx;
  if (!x) { if (err) *err = (int)cudaErrorMemoryAllocation; return nullptr; }
  try {
    CK(cudaGetDevice(&x->dev));
    x->level = level; x->p = p; x->batch = batch; x->hist = history;
    cub_sizes(p, z);
    x->z = z;
    const size_t F = z.fpos, A = z.spos, B = batch;
    x->splitLevel = split_level_for((int)p.cp.strategy);
    if (p.fam == FAM_LAZY) {
      // the window is the frame (a ratio at or above the CPU's level window; frames decode whole)
      x->window = (u32)F;
      x->wlog = std::max<u32>(10, ceil_log2(F));
    } else {
      gzo::Cfg & c = x->c;   // E9's final control: S=8192,H=1024,R=262144,cap=1024,LA1=256,split=1,
      c.fpos = F;            // k4x=2,fuse=1,coal=1,p1s=4,bm=11,fastdp=4,h3=3, depth by level
      c.L = level; c.S = z.S; c.H = OPT_HALO; c.R = 262144; c.cap = 1024; c.LA1 = 256; c.LA = p.LA;
      c.D4 = c.D8 = p.k; c.k4x = 2; c.fuse = 1; c.coal = 1; c.p1s = P1S; c.bm = 11; c.fastdp = 4; c.h3 = 3; c.F = 8;
      x->wlog = p.cp.windowLog;
      x->window = 1u << p.cp.windowLog;
      x->minMatch = p.cp.minMatch == 3 ? 3 : 4;
      x->sufficient = std::min<u32>(p.cp.targetLength, (u32)c.LA - 1);
      x->sufficient1 = std::min<u32>(p.cp.targetLength, (u32)c.LA1 - 1);
      x->optLevel = p.cp.strategy >= ZSTD_btultra ? 2 : 0;
      x->lencap = (u32)c.cap < z.S + (u32)c.H ? (u32)c.cap : z.S + (u32)c.H;
    }
    if (history) {
      // The one frame's window: every frame's header says it, and no offset passes it.  Just
      // short of 16 MiB where that is the window: an offset, and it plus 3, then fit the 24
      // bits a lazy candidate and the optimal parser's small node (launch_dp) have for them.
      constexpr size_t Small = ((size_t)1 << 24) - 4;
      x->wlog = ceil_log2(window);
      x->window = (u32)(p.fam == FAM_LAZY || window <= Small + 4 ? std::min(window, Small) : window);
    }
    dmalloc(*x, x->dsrc, history + B * z.fstride);
    dmalloc(*x, x->dat, B * VIEW);
    x->drow = x->dat + B; x->dnf = (u32 *)(x->drow + B); x->dnh = x->dnf + B;
    dmalloc(*x, x->dkey, 4 * A * 4);   // one block of four: gzlv_encode_async's bytes go there
    x->dpos = x->dkey + A; x->dkey2 = x->dpos + A; x->dpos2 = x->dkey2 + A;
    if (!z.tile) dmalloc(*x, x->dpfx, A * 8);
    dmalloc(*x, x->dtemp, z.sortBytes);
    if (p.fam == FAM_LAZY) {
      dmalloc(*x, x->dcand, B * F * 4);
    } else {
      dmalloc(*x, x->dlist, z.listBytes); dmalloc(*x, x->dcnt, z.countBytes);
      if (p.deep) {
        dmalloc(*x, x->dpackc, z.deepBytes);
        x->dcofs = (u32 *)(x->dpackc + (size_t)z.tile * (FMAX + 1));
        dmalloc(*x, x->dcscan, z.deepScan);
      }
      if (z.h3Bytes) dmalloc(*x, x->dh3, z.h3Bytes);
      dmalloc(*x, x->dhist, B * z.nreg * 256 * 4); dmalloc(*x, x->dcol, B * z.nreg * 377 * 4);
      dmalloc(*x, x->dseeds, B * z.nreg * sizeof(gzo::St));
      dmalloc(*x, x->dend, (size_t)z.nsegMax * 4); dmalloc(*x, x->drep, (size_t)z.nsegMax * 12);
      dmalloc(*x, x->dstart, (size_t)z.nsegMax * 4); dmalloc(*x, x->dinitrep, (size_t)z.nsegMax * 12);
      std::vector<u32> map;   // a shorter batch uses a prefix: the list runs frame by frame
      for (u32 f = 0; f < B; ++f)
        for (u32 sg = 0; sg < z.segMax; ++sg) if ((sg % z.segPerRegion) % P1S == 0) map.push_back(f * z.segMax + sg);
      dmalloc(*x, x->dp1map, map.size() * 4);
      CK(cudaMemcpy(x->dp1map, map.data(), map.size() * 4, cudaMemcpyHostToDevice));
      if (!z.tile) {
        dmalloc(*x, x->dfp, A * 4);   // launch_bm8 instantiates Partial=true
        dmalloc(*x, x->dscant, z.scanTBytes);
      }
    }
    dmalloc(*x, x->dseqs, (size_t)z.nsegMax * z.maxPer * sizeof(gzo::Seq));
    dmalloc(*x, x->dpack, (size_t)z.nsegMax * z.maxPer * sizeof(gzo::Seq));
    dmalloc(*x, x->dcounts, ((size_t)z.nsegMax + 1) * 4);
    dmalloc(*x, x->doffs, offset_bytes(z.nsegMax));
    dmalloc(*x, x->dspans, z.spanBytes);
    dmalloc(*x, x->dscan, z.scanBytes);
    // hsrc and hseqs: at the first fetch that needs them (most batches need no fetch)
    hmalloc(*x, x->hoffs, ((size_t)z.nsegMax + 1) * 4);
    hmalloc(*x, x->hstart, (size_t)z.nsegMax * 4);
    hmalloc(*x, x->hat, B * VIEW);
    x->hrow = x->hat + B; x->hnf = (u32 *)(x->hrow + B); x->hnh = x->hnf + B;
    CK(cudaEventCreateWithFlags(&x->evIn, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&x->evOut, cudaEventDisableTiming));
    x->bad.assign(B, 0);
    x->hlen.assign(B, 0);
    x->hpos.assign(B, 0);
    x->groups.reserve(B + 1);
    return x;
  } catch (const GzlvError & e) {
    if (err) *err = (int)e.e;
    cudaGetLastError();   // a failed allocation leaves no sticky error; clear the last one anyway
    release(x);
    return nullptr;
  } catch (const std::bad_alloc &) {
    if (err) *err = (int)cudaErrorMemoryAllocation;
    release(x);
    return nullptr;
  }
}

extern "C" void gzlv_destroy(gzlv_ctx * ctx) { release(ctx); }

extern "C" int gzlv_parse_async(gzlv_ctx * x, const void * d_in_base, size_t in_stride,
                                const size_t * h_sizes, size_t nb, cudaStream_t stream)
{
  return gzlv_parse_after_async(x, d_in_base, in_stride, h_sizes, nb, nullptr, 0, stream);
}
extern "C" int gzlv_parse_after_async(gzlv_ctx * x, const void * d_in_base, size_t in_stride,
                                      const size_t * h_sizes, size_t nb,
                                      const void * d_before, size_t before, cudaStream_t stream)
{
  if (before && (!d_before || before % 8)) return (int)cudaErrorInvalidValue;
  if (!x || !d_in_base || !h_sizes || nb == 0 || nb > x->z.B) return (int)cudaErrorInvalidValue;
  bool on_parse_stream = false;
  // EVERY ERROR READ FROM HERE IS THIS PARSE'S.  The thread's last error still holds
  // whatever failed before it -- a handled cudaMalloc out of memory stays there until
  // read (MEASURED) -- and a runtime call returned that failure to its own caller.
  // The launches below report only through that slot, and CUB's CubDebug reads it.
  (void)cudaGetLastError();
  x->looks.swap(x->far);
  x->far.clear();
  try {
    CK(cudaSetDevice(x->dev));
    const Sizes & z = x->z;
    if (before > x->hist) return (int)cudaErrorInvalidValue;
    x->groups.clear();
    size_t pos = before;           // the next piece's first byte in dsrc, with history
    for (size_t i = 0; i < nb; ++i) {
      if (h_sizes[i] > z.maxChunk) return (int)cudaErrorInvalidValue;
      x->hlen[i] = (u32)h_sizes[i];
      const bool cpu = h_sizes[i] < MIN_GPU_FRAME;           // the card skips what the CPU writes
      if (!x->hist) {
        x->groups.push_back((u32)i);
        x->hpos[i] = i * z.fstride;
        x->hat[i] = x->hpos[i] / 8; x->hrow[i] = i * z.fpos;
        x->hnh[i] = 0; x->hnf[i] = cpu ? 0 : (u32)h_sizes[i];
        continue;
      }
      // A piece joins the group before it where that has room, and all before it are as long
      // as the group's first (Search::piece).
      const u32 g = x->groups.empty() ? 0 : x->groups.back();
      const bool joins = i && !cpu && i - g < z.group && x->hnf[i - 1] && x->hlen[i - 1] == x->hlen[g];
      if (!joins) x->groups.push_back((u32)i);
      x->hpos[i] = pos;
      const size_t start = joins ? x->hat[g] * 8 : (pos - std::min(x->hist, pos) + 7) & ~(size_t)7;
      x->hat[i] = start / 8;
      x->hrow[i] = joins ? x->hrow[g] + (pos - x->hpos[g]) : i * z.fpos;
      x->hnh[i] = cpu ? 0 : (u32)(pos - start);
      x->hnf[i] = cpu ? 0 : (u32)(pos - start + h_sizes[i]);
      pos += h_sizes[i];
    }
    x->groups.push_back((u32)nb);
    x->nb = (u32)nb; x->fetched = false;
    std::fill(x->bad.begin(), x->bad.end(), (u8)0);
    // after the caller's upload; on this thread's stream from here
    CK(cudaEventRecord(x->evIn, stream));
    CK(cudaStreamWaitEvent(cudaStreamPerThread, x->evIn, 0));
    on_parse_stream = true;
    CK(cudaMemcpyAsync(x->dat, x->hat, x->batch * VIEW, cudaMemcpyHostToDevice, cudaStreamPerThread));
    u8 * const d = (u8 *)x->dsrc;
    if (before) CK(cudaMemcpyAsync(d, d_before, before, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    for (size_t i = 0; i < nb; ++i) {
      const size_t end = x->hpos[i] + h_sizes[i];
      if (h_sizes[i])
        CK(cudaMemcpyAsync(d + x->hpos[i], (const u8 *)d_in_base + i * in_stride, h_sizes[i], cudaMemcpyDeviceToDevice, cudaStreamPerThread));
      // zero the tail and PAD: the walks read a word past what they compare
      if (!x->hist) CK(cudaMemsetAsync(d + end, 0, (i + 1) * z.fstride - end, cudaStreamPerThread));
      else if (i + 1 == nb) CK(cudaMemsetAsync(d + end, 0, PAD, cudaStreamPerThread));
    }
    if (z.tile) parse_tiled(*x, (u32)nb);
    else if (x->p.fam == FAM_OPT) parse_opt(*x, (u32)nb);
    else parse_lazy(*x, (u32)nb);
    if (x->p.deep) { x->fetched = true; return 0; }   // all of it is on the host already
    const u32 nseg = (u32)nb * z.segMax;
    size_t sb = z.scanBytes;
    CK(cub::DeviceScan::ExclusiveSum(x->dscan, sb, x->dcounts, x->doffs, (int)(nseg + 1)));
    k_pack<<<nseg, 64>>>(nseg, z.maxPer, x->dseqs, x->dcounts, x->doffs, (size_t)z.nsegMax * z.maxPer, x->dpack);
    k_record_runs<<<nseg, 32>>>(x->dsrc, x->dat, x->dnf, x->dnh, z.segMax, z.S, x->window,
                                (RecordRun *)(x->doffs + nseg + 1), x->dseqs, x->dcounts, z.maxPer);
    CK(cudaGetLastError());
    CK(cudaEventRecord(x->evOut, cudaStreamPerThread));
    CK(cudaStreamWaitEvent(stream, x->evOut, 0));
    return 0;
  } catch (const GzlvError & e) {
    // An enqueue error can bypass the evOut handoff. Join the partial work
    // here, on the thread that owns the parse stream, before retry or teardown.
    if (on_parse_stream) (void)cudaStreamSynchronize(cudaStreamPerThread);
    // AND CLEAR THE THREAD'S LAST ERROR, as gzenc does: the caller retries after
    // releasing VRAM, and CUB's CubDebug returns a stale last error even from a call
    // that succeeded -- its CurrentDevice() then reads the device as -1, and every
    // retry failed "invalid device ordinal" (MEASURED: two --ultra -22 runs sharing a
    // card with 74 GiB held, the loser's k_seed out of memory growing the context's
    // stack, see k_seed; 2 of 3 rounds it rebuilt 384 MiB on the CPUs, 63-70 s where
    // the cards take 5).
    (void)cudaGetLastError();
    return (int)e.e;
  } catch (const std::bad_alloc &) {   // --max's candidates
    if (on_parse_stream) (void)cudaStreamSynchronize(cudaStreamPerThread);
    (void)cudaGetLastError();
    return (int)cudaErrorMemoryAllocation;
  }
}

// The batch as parsed, for its writing.  The spans' block ends with the frames' words: their
// bad, block count and what more to try, then three lists of frames (gzlv_encode_more).
static gzle::Args writer_args(const gzlv_ctx & x)
{
  const Sizes & z = x.z;
  const bool opt = x.p.fam == FAM_OPT;
  gzle::Args a{};
  a.src = x.dsrc; a.word = x.dat; a.nf = x.dnf; a.nh = x.dnh; a.nframes = x.nb;
  a.counts = x.dcounts; a.offs = x.doffs; a.starts = opt ? x.dstart : nullptr;
  a.runs = x.doffs + (size_t)x.nb * z.segMax + 1;
  a.hits = x.dseqs;
  a.S = z.S; a.segMax = z.segMax; a.maxPer = z.maxPer; a.window = x.window; a.minKeep = opt ? 3 : 4;
  a.spans = x.dspans;
  a.bad = (u32 *)(x.dspans + x.batch * (z.segMax + 1)); a.nblk = a.bad + x.batch; a.more = a.nblk + x.batch;
  a.room = z.room;
  a.splitLevel = x.splitLevel; a.wlog = x.wlog;
#if GZLV_HAVE_SEQUENCES   // (without, no level reaches the cards: gzlv_level_supported)
  a.oneFrame = g_one_frame.load(std::memory_order_relaxed);
#endif
  return a;
}

extern "C" int gzlv_encode_async(gzlv_ctx * x, void * d_out_base, size_t out_stride, size_t * d_sizes,
                                 int * d_status, cudaStream_t stream)
{
  if (!x || !x->nb || !d_out_base || !d_sizes || !d_status) return (int)cudaErrorInvalidValue;
  bool on_parse_stream = false;
  (void)cudaGetLastError();   // as gzlv_parse_async: only this call's errors from here
  try {
    CK(cudaSetDevice(x->dev));
    const Sizes & z = x->z;
    CK(cudaEventRecord(x->evIn, stream));
    CK(cudaStreamWaitEvent(cudaStreamPerThread, x->evIn, 0));
    on_parse_stream = true;
    if (!z.room.waveFrames || x->p.deep) {
      gzle::k_none<<<(x->nb + 255) / 256, 256>>>(x->nb, d_sizes, d_status);
    } else {
      gzle::Args a = writer_args(*x);
      a.bytes = (u8 *)x->dkey; a.seqs = x->p.fam == FAM_OPT ? (u8 *)x->dlist : (u8 *)x->dcand;
      a.out = (u8 *)d_out_base; a.outStride = out_stride; a.sizes = d_sizes; a.status = d_status;
      gzle::encode(a);
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(x->evOut, cudaStreamPerThread));
    CK(cudaStreamWaitEvent(stream, x->evOut, 0));
    return 0;
  } catch (const GzlvError & e) {
    if (on_parse_stream) (void)cudaStreamSynchronize(cudaStreamPerThread);
    (void)cudaGetLastError();   // see gzlv_parse_async
    return (int)e.e;
  }
}

extern "C" int gzlv_encode_more(gzlv_ctx * x, const unsigned * frames, const int * want, size_t count,
                                void * d_out_base, size_t out_stride, size_t * d_sizes, cudaStream_t stream)
{
  if (!x || !x->nb || !frames || !want || count > x->nb || !d_out_base || !d_sizes) return (int)cudaErrorInvalidValue;
  if (!count || !x->z.regular.room.waveFrames) return 0;
  bool on_parse_stream = false;
  std::vector<u32> list;   // keep the upload source alive through error cleanup
  (void)cudaGetLastError();   // as gzlv_parse_async: only this call's errors from here
  try {
    CK(cudaSetDevice(x->dev));
    u32 counts[3] = { 0, 0, 0 };
    list.reserve(3 * count);
    for (u32 v = 0; v < 3; ++v)
      for (size_t i = 0; i < count; ++i) {
        if (frames[i] >= x->nb) return (int)cudaErrorInvalidValue;
        if (want[i] & (1 << v)) { list.push_back(frames[i]); ++counts[v]; }
      }
    if (list.empty()) return 0;
    CK(cudaEventRecord(x->evIn, stream));
    CK(cudaStreamWaitEvent(cudaStreamPerThread, x->evIn, 0));
    on_parse_stream = true;
    gzle::Args a = writer_args(*x);
    u32 * dlist = a.more + x->batch;
    CK(cudaMemcpyAsync(dlist, list.data(), list.size() * 4, cudaMemcpyHostToDevice, cudaStreamPerThread));
    a.out = (u8 *)d_out_base; a.outStride = out_stride; a.sizes = d_sizes;
    gzle::encode_more(a, x->z.regular, (u8 *)x->dkey, dlist, counts);
    CK(cudaEventRecord(x->evOut, cudaStreamPerThread));
    CK(cudaStreamWaitEvent(stream, x->evOut, 0));
    // Finish the pageable upload before releasing its source.
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
  } catch (const GzlvError & e) {
    if (on_parse_stream) (void)cudaStreamSynchronize(cudaStreamPerThread);
    (void)cudaGetLastError();   // see gzlv_parse_async
    return (int)e.e;
  } catch (const std::bad_alloc &) {
    return (int)cudaErrorMemoryAllocation;
  }
}

static int fetch(gzlv_ctx * x, cudaStream_t stream, const void * h_src, size_t h_stride)
{
  if (!x || !x->nb || (h_src && h_stride < x->z.maxChunk)) return (int)cudaErrorInvalidValue;
  bool reading = false;
  try {
    CK(cudaSetDevice(x->dev));
    const Sizes & z = x->z;
    const u32 nseg = x->nb * z.segMax;
    if (!h_src && !x->hsrc) hmalloc(*x, x->hsrc, (size_t)x->batch * z.maxChunk);
    if (!x->p.deep) {                            // --max has no parse of the card's to bring
      CK(cudaMemcpyAsync(x->hoffs, x->doffs, ((size_t)nseg + 1) * 4, cudaMemcpyDeviceToHost, stream));
      reading = true;
      if (x->p.fam == FAM_OPT)
        CK(cudaMemcpyAsync(x->hstart, x->dstart, (size_t)nseg * 4, cudaMemcpyDeviceToHost, stream));
    }
    // the frames, for the writer, where the caller has no host copy of them: one strided copy
    if (h_src) {
      x->src = (const u8 *)h_src; x->srcStride = h_stride;
    } else {
      reading = true;
      if (!x->hist)
        CK(cudaMemcpy2DAsync(x->hsrc, z.maxChunk, x->dsrc, z.fstride, z.maxChunk, x->nb, cudaMemcpyDeviceToHost, stream));
      else for (u32 i = 0; i < x->nb; ++i)
        CK(cudaMemcpyAsync(x->hsrc + i * z.maxChunk, (const u8 *)x->dsrc + x->hpos[i], x->hlen[i],
                           cudaMemcpyDeviceToHost, stream));
      x->src = x->hsrc; x->srcStride = z.maxChunk;
    }
    CK(cudaStreamSynchronize(stream));
    if (x->p.deep) return 0;
    const size_t cap = (size_t)z.nsegMax * z.maxPer;
    const size_t total = x->hoffs[nseg];
    if (x->hoffs[0] != 0 || total > cap) {   // the packing gave up: every frame on the CPU
      std::fill(x->bad.begin(), x->bad.begin() + x->nb, (u8)1);
      x->fetched = true;
      return 0;
    }
    for (u32 g = 0; g < nseg; ++g)
      if (x->hoffs[g + 1] < x->hoffs[g] || x->hoffs[g + 1] - x->hoffs[g] > z.maxPer) x->bad[g / z.segMax] = 1;
    if (total > x->hseqsCap) {
      gzo::Seq * h = nullptr;
      const size_t want = total + total / 4;
      hmalloc(*x, h, want * sizeof(gzo::Seq));
      pin_free(*x, x->hseqs);
      x->hseqs = h; x->hseqsCap = want;
    }
    if (total) {
      CK(cudaMemcpyAsync(x->hseqs, x->dpack, total * sizeof(gzo::Seq), cudaMemcpyDeviceToHost, stream));
      CK(cudaStreamSynchronize(stream));
    }
    x->fetched = true;
    return 0;
  } catch (const GzlvError & e) {
    if (reading) (void)cudaStreamSynchronize(stream);
    (void)cudaGetLastError();   // see gzlv_parse_async: a stale error fails the next CUB call
    return (int)e.e;
  } catch (const std::bad_alloc &) {
    return (int)cudaErrorMemoryAllocation;
  }
}
extern "C" int gzlv_fetch(gzlv_ctx * x, cudaStream_t stream) { return fetch(x, stream, nullptr, 0); }
extern "C" int gzlv_fetch_host(gzlv_ctx * x, cudaStream_t stream, const void * h_src, size_t h_stride)
{
  return h_src ? fetch(x, stream, h_src, h_stride) : (int)cudaErrorInvalidValue;
}

extern "C" int gzlv_deep_supported(void)
{
#if GZLV_HAVE_SEQUENCES
  return ZSTD_versionNumber() >= 10504 ? 1 : 0;   // blocks of any size (Sizes::fixedBlocks)
#else
  return 0;
#endif
}
extern "C" void gzlv_set_deep(int on) { g_deep.store(on, std::memory_order_relaxed); }
extern "C" int gzlv_far(gzlv_ctx * x, size_t i, const void * at, size_t before, int wlog,
                        const unsigned (*m)[3], size_t count)
{
  if (!x || !at || wlog < 10 || wlog > 31 || before > ((size_t)1 << wlog)) return 0;
  static_assert(sizeof(gzfar::Match) == sizeof *m, "gzlv_far's matches are gzfar's");
  try {
    if (x->far.size() <= i) x->far.resize(i + 1);
    gzlv_ctx::Far & f = x->far[i];
    f.s = (const u8 *)at; f.before = before; f.wlog = wlog; f.window = (u32)1 << wlog;
    f.m.resize(count);
    if (count) memcpy(f.m.data(), m, count * sizeof *m);
  } catch (const std::bad_alloc &) { x->far.clear(); return 0; }
  return 1;
}
extern "C" size_t gzlv_write_long(gzlv_ctx * x, size_t i, void * dst, size_t cap, void * zstd_cctx)
{
#if GZLV_HAVE_SEQUENCES
  if (!x || !x->fetched || i >= x->nb || i >= x->looks.size() || !dst || !zstd_cctx || x->p.deep
      || !x->looks[i].s || x->looks[i].m.empty() || x->bad[i] || x->hlen[i] < MIN_GPU_FRAME) return 0;
  try { return long_frame(*x, i, dst, cap, (ZSTD_CCtx *)zstd_cctx); }
  catch (const std::bad_alloc &) { return 0; }
#else
  (void)x; (void)i; (void)dst; (void)cap; (void)zstd_cctx;
  return 0;
#endif
}
extern "C" size_t gzlv_deep_parts(gzlv_ctx * x, size_t i)
{
  return x && x->p.deep && i < x->deep.size() ? x->deep[i].tiles.size() : 0;
}
extern "C" void gzlv_deep_part(gzlv_ctx * x, size_t i, size_t part, void * zstd_cctx)
{
#if GZLV_HAVE_SEQUENCES
  if (!zstd_cctx || part >= gzlv_deep_parts(x, i)) return;
  try { deep_part(*x, i, part, (ZSTD_CCtx *)zstd_cctx); }
  catch (const std::bad_alloc &) {}   // not done: its frame is written without it (gzlv_write_frame)
#else
  (void)x; (void)i; (void)part; (void)zstd_cctx;
#endif
}
#if GZLV_HAVE_SEQUENCES
extern "C" void gzlv_set_one_frame(int on) { g_one_frame.store(on, std::memory_order_relaxed); }
extern "C" unsigned long long gzlv_one_frame_guarded(void) { return g_one_frame_guarded.load(std::memory_order_relaxed); }
#else
extern "C" void gzlv_set_one_frame(int) {}
extern "C" unsigned long long gzlv_one_frame_guarded(void) { return 0; }
#endif
extern "C" size_t gzlv_write_frame(gzlv_ctx * x, size_t i, void * dst, size_t cap,
                                   void * zstd_cctx, int verify, int * how)
{
  if (how) *how = 2;
  if (!x || !x->fetched || i >= x->nb || !dst || !zstd_cctx) return 0;
  ZSTD_CCtx * cc = (ZSTD_CCtx *)zstd_cctx;
  const Sizes & z = x->z;
  const u32 n = x->hlen[i];
  const u8 * src = x->src + i * x->srcStride;
  size_t r = 0;
  int path = 0;
#if GZLV_HAVE_SEQUENCES
  if (x->p.deep && n >= MIN_GPU_FRAME && (r = deep_frame(*x, i, dst, cap, cc))) {
    if (how) *how = 0;
    return r;
  }
#endif
  // (A frame parsed behind history: libzstd would need that history too.  --max's own parse is
  // the only one there is of its frames.)
  if (x->p.deep || n < MIN_GPU_FRAME || x->bad[i] || x->hnh[i]) {
    path = 1;
    r = cpu_frame(cc, x->level, src, n, dst, cap);
  } else {
#if GZLV_HAVE_SEQUENCES
    static thread_local std::vector<ZSTD_Sequence> tl_zb;
    static thread_local std::vector<u32> tl_ends;
    static thread_local gzps::Work wk;
    std::vector<ZSTD_Sequence> & zb = tl_zb;
    std::vector<u32> & ends = tl_ends;
    ZSTD_CCtx_reset(cc, ZSTD_reset_session_and_parameters);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, x->level);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_minMatch, 3);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_windowLog, (int)x->wlog);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_hashLog, ZSTD_HASHLOG_MIN);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_chainLog, ZSTD_CHAINLOG_MIN);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_blockDelimiters, ZSTD_sf_explicitBlockDelimiters);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_validateSequences, 1);
    // Repeated offsets become repcodes at every level.  libzstd's auto resolves them only from -10
    // (1.5.4 on; 1.5.0-1.5.1 always did): MEASURED, zstd's OWN sequences of a binary written this way
    // came out 10.8% larger than ZSTD_compress2 at -4, 10.4% at -9 and 0.2% at -12, and within 0.2% at
    // every one of them with this.  It costs the writer about a quarter more (zstd.h).
#if defined(ZSTD_c_repcodeResolution)
    ZSTD_CCtx_setParameter(cc, ZSTD_c_repcodeResolution, ZSTD_ps_enable);
#elif defined(ZSTD_c_searchForExternalRepcodes)
    ZSTD_CCtx_setParameter(cc, ZSTD_c_searchForExternalRepcodes, ZSTD_ps_enable);
#endif
    // blocks where zstd's own policy would cut them: the first 128 KiB whole, then the pre-splitter
    ends.clear();
    for (u32 pos = 0; pos < n;) {
      const u32 rem = n - pos;
      u32 bs = rem < BLK ? rem : BLK;
      if (rem >= BLK && pos > 0 && !z.fixedBlocks) bs = (u32)gzps::split_block(src + pos, BLK, x->splitLevel, wk);
      pos += bs; ends.push_back(pos);
    }
    // at most one sequence per 3 bytes kept (minKeep), one more per block end it crosses, and a delimiter each
    const u32 nsegs = (n + z.S - 1) / z.S;
    const size_t total = x->hoffs[(size_t)i * z.segMax + nsegs] - x->hoffs[(size_t)i * z.segMax];
    if (zb.size() < total + 2 * ends.size() + 1) zb.resize(total + 2 * ends.size() + 1);
    BlockCutter bc{ zb.data(), 0, ends.data(), ends.size() };
    if (!card_matches(*x, i, src, 0, [&](u32 a, u32 e, u32 off) { bc.match(a, e, off); })) goto bad_parse;
    bc.finish();
    ZSTD_CCtx_reset(cc, ZSTD_reset_session_only);
    r = compress_seqs(cc, dst, cap, zb.data(), bc.n, src, n);
    if (ZSTD_isError(r)) r = 0;
    if (r == 0) {
    bad_parse:
      path = 1;
      r = cpu_frame(cc, x->level, src, n, dst, cap);
    }
#else
    path = 1;
    r = cpu_frame(cc, x->level, src, n, dst, cap);
#endif
  }
  if (r && verify && !verify_frame(src, n, dst, r)) r = 0;
  if (how) *how = r ? path : 2;
  return r;
}
