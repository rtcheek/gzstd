// gzlv.cu -- gzstd's GPU encoder for zstd levels 4 to 22 (gzenc.cu runs the -3 class).
//
// THE CARD PARSES AND WRITES.  Per batch of frames, all on the card: a radix sort of
// every position's first bytes puts each position's earlier matches next to it, a walk over
// those neighbours keeps the candidates, and a parse picks the sequences -- one segment of
// the frame at a time, every segment in parallel.  Two parses, by level:
//   levels 4-12: the lazy family -- one candidate a position,
//     the longest of D exact-prefix neighbours in the frame, and zstd's lazy/lazy2 rules
//     over 4 KiB segments that may end a match up to 1 KiB into the next (E3/E4 in the
//     encoder prototypes).  The window is the frame: a ratio at or above the CPU's.
//   levels 13-22: the optimal-parse family -- up to 8 candidates a
//     position from 8-, 4- and 3-byte keys, each longer and further than the last, and
//     the cheapest way through each segment (4 KiB at one state, 8 KiB otherwise), keeping
//     up to 8 ways to reach a position (gzlv_parse.h; --max on the cards has k_parse_fine).
//
// Then the card writes the frames (v0.19.11, gzlv_encode.h): it joins the segments'
// sequences, cuts blocks where that makes them smaller, resolves the repeat offsets, and codes
// literals and sequences as gzenc.cu does (gzent.h) -- so the host touches no byte of a frame.
// Until then the host wrote every one from the card's sequences, with ZSTD_compressSequences:
// 40 ms of a core a 16 MiB frame.  A frame with rows in it the card writes again from those, and
// keeps the smaller (gzlv_rows.h, v0.19.19).  THE HOST STILL WRITES the frames the parse cannot
// serve (GZLV_FRAME_HOST) -- under 64 KiB, or a segment past its bounds -- from the input, at the
// same level.  Every frame is a plain zstd frame that any decoder from 1.4.4 on takes.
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
#include <type_traits>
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

// ============================================================ the optimal-parse family
namespace gzo {
#define PAD 64
#define FMAX 8               // frontier entries per position
#define MAX_PRICE (1 << 30)

struct Match { u32 off, len; };
// Every position's candidates, up to FMAX, offsets and lengths both ascending, in a row of ROW
// words of 16 bytes: the lengths, 16 bits each, then the offsets.  Past the last: zero lengths, and
// any offset.  The parses read the lengths of every position and the offsets of few.
constexpr u32 ROW = 3;
__device__ __forceinline__ const u32 * offset_at(const uint4 * rows, u32 row) { return (const u32 *)(rows + (size_t)row * ROW + 1); }
struct Seq { u32 ll, ml, off; };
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
__device__ __forceinline__ u32 row_count(uint4 l)
{
  const u64 lo = l.x | (u64)l.y << 32, hi = l.z | (u64)l.w << 32;       // (none after the first zero)
  return hi ? 8 - (u32)__clzll(hi) / 16 : lo ? 4 - (u32)__clzll(lo) / 16 : 0;
}
// Each sorted index owns a distinct p, and so its row.
__device__ __forceinline__ void put_row(uint4 * to, u32 row, const Match * m, u32 c)
{
  u32 o[FMAX], l[FMAX];
#pragma unroll
  for (u32 k = 0; k < FMAX; ++k) { o[k] = k < c ? m[k].off : 0; l[k] = k < c ? m[k].len : 0; }
  uint4 * const its = to + (size_t)row * ROW;
  if (c) its[1] = make_uint4(o[0], o[1], o[2], o[3]);
  if (c > 4) its[2] = make_uint4(o[4], o[5], o[6], o[7]);
  its[0] = make_uint4(l[0] | l[1] << 16, l[2] | l[3] << 16, l[4] | l[5] << 16, l[6] | l[7] << 16);
}
// The k=8 walk left na long records in this row, or, if none, all of it as it was.  Room before
// them for ns shorts: the longs move high to low; the lengths, in two halves, are to be added to.
struct Lengths { u64 lo, hi; };
__device__ __forceinline__ Lengths make_room(uint4 * to, u32 row, u32 na, u32 ns)
{
  if (!na) return { 0, 0 };
  u32 * const o = (u32 *)(to + (size_t)row * ROW + 1);
  if (ns) for (u32 k = na; k; --k) o[ns + k - 1] = o[k - 1];
  const uint4 v = to[(size_t)row * ROW];
  const u64 lo = v.x | (u64)v.y << 32, hi = v.z | (u64)v.w << 32;
  const u32 by = 16 * ns;
  if (by >= 64) return { 0, by > 127 ? 0 : lo << (by - 64) };
  return by ? Lengths{ lo << by, hi << by | lo >> (64 - by) } : Lengths{ lo, hi };
}
__device__ __forceinline__ void put_lengths(uint4 * to, u32 row, Lengths l) { to[(size_t)row * ROW] = make_uint4((u32)l.lo, (u32)(l.lo >> 32), (u32)l.hi, (u32)(l.hi >> 32)); }
// k4x=2: in an exact four-byte run there can only be four short records. Keep their
// distances in scalars. Positions are increasing, so checking the window only on
// improvements is sufficient. Once outside, no subsequent record can be in range.
template<bool Direct>
__device__ __forceinline__ void walk_short4(u32 i, u32 p, u32 D, u32 window, u32 stop,
    const u32 *pos, WalkPrefixes<Direct> pfx, u64 my, u32 na, uint4 * out, u32 row)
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
  const u32 ns = min(nr, FMAX - na);
  if (na && !ns) return;
  Lengths l = make_room(out, row, na, ns);
  u32 * const o = (u32 *)(out + (size_t)row * ROW + 1);
  u32 t = ns;                                    // (four at most: in the lower half)
  if (d7 && t) { o[--t] = d7; l.lo |= (u64)7 << 16 * t; }
  if (d6 && t) { o[--t] = d6; l.lo |= (u64)6 << 16 * t; }
  if (d5 && t) { o[--t] = d5; l.lo |= (u64)5 << 16 * t; }
  if (d4 && t) { o[--t] = d4; l.lo |= (u64)4 << 16 * t; }
  put_lengths(out, row, l);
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
                       uint4 * out, u8 * __restrict__ cnt, u32 stop = 0xffffffffu,
                       const u64 * __restrict__ pfx2 = nullptr,
                       const u32 * __restrict__ fp = nullptr,
                       const u32 * __restrict__ rank = nullptr, u32 first = 0, u32 count = 0, u32 from = 0, u32 piece = 0xffffffffu)
{
  // from: rows are wanted for positions from here on (what comes before is history: found, not searched)
  // fp (k_gatherfp's): a candidate that differs from this position in the 8 bytes at the largest offset 8 << k
  // with 8 << k <= best - 7 (bytes wholly inside 0..best) cannot reach best + 1: passed over without a source read
  // Short4: out and cnt are the only handles to the k=8 frontier, now merged in place.
  static_assert(FF == FMAX);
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
  // The k=8 walk writes a row that has something in it, and every count; this one, after it, the rest.
  const u32 end = Tiled ? n : piece_end(p, from, piece, n);
  if (p + 8 > end) { if (Short4) out[(size_t)row * ROW] = make_uint4(0, 0, 0, 0); else cnt[row] = 0; return; }
  const u32 longCount = Short4 ? cnt[row] : 0, na = longCount & ~WALK_HASH_CUTOFF;
  if (Tiled && !i) { if (!Short4) cnt[row] = 0; else if (!na) out[(size_t)row * ROW] = make_uint4(0, 0, 0, 0); return; }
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
    walk_short4(i, p, D, window, stop, pos, pfx, my, na, out, row);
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
    if (short8) {
      // certified: this walk's entries (k..7 bytes, nearer than the nearest 8-byte match) precede every k=8
      // entry (8+ bytes, at that match or farther) in distance and in length, so the two lists end to end are
      // already the merged frontier: keep its last FMAX (lim >= 8 here, so no capped length ties across them)
      const u32 ns = min((u32)rn, FMAX - na);
      if (na && !ns) return;
      Lengths l = make_room(out, row, na, ns);
      u32 * const o = (u32 *)(out + (size_t)row * ROW + 1);
      for (u32 t = 0; t < ns; ++t) {
        const Match m = ring[rn - ns + t];
        o[t] = m.off; (t < 4 ? l.lo : l.hi) |= (u64)m.len << 16 * (t & 3);
      }
      put_lengths(out, row, l);
      return;
    }
    Match A[FMAX], r[FMAX + FF];
    for (u32 t = 0; t < na; ++t) A[t] = Match{ offset_at(out, row)[t], ((const uint16_t *)(out + (size_t)row * ROW))[t] };
    u32 ia = 0, ib = 0, mn = 0, mb = 2;
    while (ia < na || ib < (u32)rn) {
      Match c;
      if (ib >= (u32)rn || (ia < na && (A[ia].off < ring[ib].off || (A[ia].off == ring[ib].off && A[ia].len >= ring[ib].len)))) c = A[ia++];
      else c = ring[ib++];
      if (c.len <= mb) continue;
      mb = c.len; r[mn++] = c;
    }
    const u32 keep = min(mn, (u32)FMAX);
    put_row(out, row, r + (mn - keep), keep);
  } else {
    if (rn) put_row(out, row, ring, (u32)rn);
    cnt[row] = (u8)(rn | status);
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
// For every position, the one before it with the same key: where its 8 bytes last were, or a
// collision, or (NO_LINK) nowhere.
static constexpr u32 NO_LINK = 0xffffffffu;
__global__ void k_links(u32 n, const u32 * __restrict__ key, const u32 * __restrict__ pos, u32 * __restrict__ link)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  link[pos[i]] = i && key[i] == key[i - 1] ? pos[i - 1] : NO_LINK;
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
// Links: from LINKS_FROM neighbours on, k_links' help (below).  MEASURED, one H100, ms a GiB with the
// links' own 42: -19 829 and 770, -22 1706 and 1490; at 128 neighbours and fewer they cost more
// than they save.
constexpr u32 HOPS = 4;
constexpr int LINKS_FROM = 256;
template<int FF, bool Links, bool Partial = false, bool Warm = false, bool Aligned = false>
__global__ void WALK_LB k_walk8bm(const u64 * __restrict__ src, u32 n, u32 D, u32 window, u32 lencap,
                          const u32 * __restrict__ key, const u32 * __restrict__ pos, const u64 * __restrict__ pfx,
                          uint4 * out, u8 * __restrict__ cnt, u32 stop,
                          const u32 * __restrict__ fp, const u32 * __restrict__ seg, int mode, u32 from, u32 piece, const u32 * __restrict__ link)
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
  // THE NEXT IMPROVEMENT, BY WHAT IT MUST SHARE.  A match longer than `best` has the 8 bytes that
  // end one past it, too; and where those were before is in the links.  So from the nearest
  // candidate on, only the places the links give are looked at, nearest first, and none past
  // the oldest the depth allows: most walks end at the first link.  A place dense with those
  // bytes as well goes back to the walk through the neighbours, after HOPS.
  if (Links && lo < i) {
    const u32 oldest = pos[lo];
    u32 q = pos[i - 1], hops = HOPS;
    if (p - q > maxOff) done = true;
    bool look = !done;                           // q has the first 8 bytes: how long is it
    while (!done) {
      if (look) {
        const u32 l = min(8 + dcount(src, p + 8, q + 8, lim - 8), lim);
        if (l > best) {
          if (rn == FF) { for (int t = 1; t < FF; ++t) ring[t - 1] = ring[t]; --rn; }
          ring[rn].off = p - q; ring[rn].len = l; ++rn;
          best = l;
          if (best >= lim || best > stop) { done = true; break; }
        }
        look = false;
      }
      const u32 t = best - 7;
      u32 r = link[p + t];
      while (r != NO_LINK && r >= q + t && hops) { r = link[r]; --hops; }        // (those looked at)
      if (r == NO_LINK || r < oldest + t) { j0 = lo; break; }
      if (!hops) break;
      --hops;
      q = r - t;
      if (p - q > maxOff) { done = true; break; }
      look = ld64a(src, q) == my;
    }
    if (best >= 8 && best < lim) ptail = ld64a(src, p + best - 7);
  }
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
  if (rn) put_row(out, row, ring, (u32)rn);
  cnt[row] = (u8)(rn | status);
}
// h3=3: exact three-byte keys in stable order. Only the preceding entry can be the HC3 hit,
// and the gathered prefixes give its length to 7 bytes without a source read.  If all eight
// agree, the k=8 walk usually measured this very pair, but to look it up there costs more than
// to measure it again (v0.19.4); so does reading both ends from the source in place of the gather.
__global__ void k_hc3(const u64 * __restrict__ src, u32 n, u32 window, u32 cap,
                      const u32 * __restrict__ pos, const u64 * __restrict__ pfx,
                      Match * __restrict__ out, u32 from = 0, u32 piece = 0xffffffffu)
{
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u32 p = pos[i];
  if (p < from) return;          // history
  const u32 end = piece_end(p, from, piece, n);
  Match m{};
  if (i && p + 8 <= end) {
    const u64 diff = pfx[i] ^ pfx[i - 1];
    const u32 d = p - pos[i - 1];
    if (!(diff & 0xffffffull) && d <= min(window, (1u << 18) - 1)) {
      m.off = d;
      if (diff) m.len = ((u32)__ffsll((long long)diff) - 1) / 8;
      else m.len = 8 + dcount(src, p + 8, p - d + 8, min(end - p, cap) - 8);
    }
  }
  out[p - from] = m;    // no count, including at the final seven positions
}

// ---------------------------------------------------------------- length codes and their extra bits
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

// ---------------------------------------------------------------- the parse, one warp a segment
// A SHORTEST PATH WITH SEVERAL STATES A POSITION (v0.19.16).  At each position the warp holds
// the K cheapest ways to have got there, no two with the same three repeat offsets, and takes
// each on by a literal, by its repeat offsets, and (the cheapest) by the candidates.  zstd's
// optimal parser keeps one: it drops a path half a bit dearer whose repeat offsets would have
// paid for it many times over in the next lines of a table, a log or a program.
//
// THE PASSES (parse_regions).  Prices are fixed for a pass and a region of 256 KiB; each pass's
// parse gives the next one's.  First a sample, 1 KiB in 16, up to fifteen times: then all of it, at the
// best prices found, for each region's statistics, where each segment ends and the repeat
// offsets it ends on; then the states the level asks for, each segment starting where the pass
// before ended the last one and ending where it ended this one.
//
// FOUR STARTS, AND THE BEST KEPT (starts).  Prices and parse settle on each other, and not
// always on the best pair: from the bytes' own frequencies, the high bytes of 32-bit counters
// cost next to nothing as literals, so no match is worth its price, so matches stay rare and
// dear.  zstd reprices after every sequence and falls out of it.  Here the sample is parsed
// three to five times from each start, the starts side by side (v0.19.27: k_start, k_choose), and each
// region goes on with the prices of the pass that parsed its sample in the fewest bits a byte, as
// estimated from its counts.  The first two:
// those frequencies, and literals at eight bits each, which asks for a match wherever there is
// one.  MEASURED at -19, 4 MiB of each, against one pass from the frequencies: 32-bit random
// walks 20% smaller, floats in runs 1.8%, telemetry records 4%, small integers 2%, text,
// programs and JSON 0.1 to 0.4%; for 12% more time.  The other two (v0.19.19), with cheap
// literals and cheap repeats: a server's log 2.1%, random walks 2.2%, small integers 0.7%, JSON
// 0.4%, the rest unchanged; from both, a match with a new distance is what is dear.
//
// MEASURED against zstd_opt.c's program in two passes, which this replaced: one H100, the
// pieces of a tar of system files that compress, 1.4 GiB, bytes and the whole run's wall:
//   -16  1 state   -2.4%  4.3 -> 5.0 s     -20  4 states  -1.8%  5.5 -> 7.5 s
//   -17  2         -3.4%  6.1 -> 7.9       -21  4         -1.7%  8.9 -> 10.7
//   -18  2         -1.2%  4.7 -> 5.6       -22  8         -2.2%  6.3 -> 8.9
//   -19  4         -1.7%  5.4 -> 6.9       (rows ran on cards of different speeds)
// Tried and dropped: the second state's candidates (larger, slower), 256 positions of
// arrivals (0.06% smaller, 1.4 times the parse), prices blended with the frame's (0.03% larger,
// and a tile would need the whole frame's).
#define FULL 0xffffffffu

// What each thing costs, in 1/256 bit, extra bits included: a literal; one literal more behind
// so many (dll); a match by its length, the short ones (ml); an offset by its code; and by
// their own codes, literal runs and the long matches.  Short of 128 bits, all of them.
struct Price { int16_t lit[256], dll[64], ml[128], of[32], ll[36], mlc[53], growth; };    // growth: k_parse_fine's, whether it compares by price_growth
static_assert(sizeof(Price) % 4 == 0);

constexpr int STATS = 256 + 36 + 53 + 32 + 1;   // a region's counters: literals, LL, ML and offset codes; the bytes parsed

struct ParseArgs {
  const u64 * src; const size_t * at;      // each frame's first word (frames searched together share one)
  const uint4 * rows;                      // whole frames' or one tile's candidates
  const Match * h3;                        // per frame fpos positions (len 0 = none), or null
  const size_t * row;                      // each frame's first row in the lists (null: the only frame's)
  const u32 * nh; const u32 * nf;          // each frame's history: its segments, and the lists' rows, begin there; its length
  u32 listBase;                            // the first position the lists hold, past the history
  u32 S, H, segPerFrame, nseg, maxPer, window;
  u32 upto;                                // the segments to parse of each frame end here: all, or a tile's
  u32 part;                                // how much of each segment to parse: S, or the sample's
  u32 segPerRegion, regPerFrame;
  const Price * prices;                    // per region; and as many again for each set, if several are tried at once
  u32 regPerSet, perSet, skip;             // regions and thread blocks a set; those launched before
  u32 first;                               // the launch's first segment, a multiple of stride
  u32 * trace;                             // the way back: each kernel's own layout
  u32 * collect;                           // STATS counters for each of the prices, or null
  u32 stride;                              // parse one segment in so many: 1, or the sample's
  u32 * end; u32 * rep; u32 * lits;        // where each segment ends, on which repeat offsets, behind how many
                                           // literals: the pass before the last writes them, the last reads them
  u32 * start; Seq * seqs; u32 * counts;   // the last pass's: the parse (null before)
  // --max on the cards: prices for every priceSpan bytes of a frame, statistics for every CELL.
  u32 priceSpan, pricesPerFrame, cellsPerFrame;
};
constexpr u32 CELL = 4096, CELLS = (128u << 10) / CELL;   // cells of a full block
constexpr u32 AREA = 2u << 20, AREA_GROUPS = AREA / (CELL * CELLS);   // whose average goes into its blocks' prices

constexpr u32 WIN = 16;                    // positions whose candidates are staged in shared memory at once
struct Win { Match list[WIN * FMAX]; Match h3[WIN]; u8 cnt[WIN]; };

// A step: how a state was reached.  Bits 0-15 the match's length, or the literals so far;
// 16-19 what; 20-22 which state it came from, at p - length.
enum : u32 { LITERALS = 0, REPEAT = 1, CAND = 5, THREE = CAND + FMAX, FAR = 14, START = 15 };
//           REPEAT + 0..2 a repeat offset, + 3 the first less 1; CAND + i: the list's i-th
constexpr u32 RING = 128;                  // positions ahead a match may reach.  256: 0.06% smaller, 1.4 times as long
constexpr float LITERAL_MOST = 14;         // bits.  No Huffman code of zstd has more than 11, and gzlv_parse.h compares costs that must stay in reach
constexpr int SLACK = 28 * 256;            // a state dearer than the best by this goes no further

template<int K> struct Smem {
  Price pr; int soon[36];                    // the prices at hand; and price_growth's (gzlv_parse.h), by the runs' codes, or none
  __align__(16) int cost[K]; u32 step[K], hash[K], ro[3 * K];                   // the states here, and the offsets each may repeat
  __align__(16) int acost[RING][K]; u32 astep[RING][K], arep[RING][K];          // arrivals ahead, cheapest first: hash (16 bits),
                                                                                // from (4), what (4), length (8); the first repeat offset
  u32 rep[RING * K * 3];                     // repeat offsets of the states still reachable from an arrival
  __align__(16) Win win;
  u32 far[16][4];                            // matches past the ring: the step, and the offsets after it

  __device__ __forceinline__ u32 * repeats(u32 p, u32 k) { return rep + ((p & (RING - 1)) * K + k) * 3; }
};
template<int K, class T> __device__ __forceinline__ void load_k(T (&o)[K], const T * a)
{
  if constexpr (K == 8) { const uint4 v = *(const uint4 *)a, w = *(const uint4 *)(a + 4); o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; o[4] = w.x; o[5] = w.y; o[6] = w.z; o[7] = w.w; }
  else if constexpr (K == 4) { const uint4 v = *(const uint4 *)a; o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; }
  else { static_assert(K == 2); const uint2 v = *(const uint2 *)a; o[0] = v.x; o[1] = v.y; }
}
// Two states whose hashes meet by chance cost one of them, and no more.
__device__ __forceinline__ u32 rep_hash(u32 a, u32 b, u32 c) { return ((a * 0x9E3779B1u) ^ (b * 0x85EBCA77u) ^ (c * 0xC2B2AE3Du)) >> 16; }
// the repeat offsets after taking r[which], or r[0] - 1 (3)
__device__ __forceinline__ void take_rep(u32 out[3], const u32 r[3], u32 which)
{
  const u32 a = r[0], b = r[1], c = r[2];
  out[0] = which == 0 ? a : which == 1 ? b : which == 2 ? c : a - 1;
  out[1] = which == 0 ? b : a;
  out[2] = which >= 2 ? b : c;
}
// No literals before the next sequence: zstd then counts its repeat offsets from the second.
__device__ __forceinline__ u32 no_literals(u32 step)
{
  const u32 what = (step >> 16) & 15;
  return what != LITERALS && !(what == START && (step & 0xffff));
}
// An arrival at q.  Lanes that arrive in the same round do so at different positions.
template<int K>
__device__ __forceinline__ void arrive(Smem<K> * sm, u32 q, int cost, u32 step, u32 rep0)
{
  q &= RING - 1;
  int * C = sm->acost[q]; u32 * X = sm->astep[q], * A = sm->arep[q];
  int c[K]; u32 x[K];
  load_k<K>(c, C);
  if (cost >= c[K - 1]) return;
  load_k<K>(x, X);
  int at = K - 1, gone = K - 1; bool dup = false;        // where it goes, and which it puts out
#pragma unroll
  for (int i = K - 2; i >= 0; --i) if (c[i] > cost) at = i;
#pragma unroll
  for (int i = K - 1; i >= 0; --i) if (c[i] < MAX_PRICE && (x[i] >> 16) == (step >> 16)) { gone = i; dup |= c[i] <= cost; }
  if (dup) return;
#pragma unroll
  for (int j = K - 1; j > 0; --j) if (j <= gone && j > at) { C[j] = c[j - 1]; X[j] = x[j - 1]; A[j] = A[j - 1]; }
  C[at] = cost; X[at] = step; A[at] = rep0;
}

// --max on the cards alone (parse_max): a warp a segment, one position at a time.  Prices change along
// the segment, no position is passed over unsearched, matches go on from every state, and one
// past the ring leaves the other ways open.  -13 to -22 have their own (gzlv_parse.h).
template<int K>
__global__ void __launch_bounds__(32) k_parse_fine(ParseArgs a)
{
  constexpr u32 M = RING - 1, NICE = RING - 1;   // a longer match is taken whole, whatever else there is
  extern __shared__ __align__(16) u8 smem[];
  Smem<K> * const sm = (Smem<K> *)smem;
  const Price & P = sm->pr;
  const u32 lane = threadIdx.x;
  const u32 perFrame = (a.segPerFrame + a.stride - 1) / a.stride, nth = a.first / a.stride + blockIdx.x;
  const u32 g = nth / perFrame * a.segPerFrame + nth % perFrame * a.stride;
  if (g >= a.nseg) return;
  const bool last = a.seqs != nullptr;
  const u32 f = g / a.segPerFrame, sg = g % a.segPerFrame;
  const u64 * w = a.src + a.at[f];
  const u8 * src = (const u8 *)w;
  const u32 h = a.nh[f];                         // rows are asked for by frame position, never below h
  const u32 n = a.nf[f], c0 = h + sg * a.S;
  if (c0 >= n) {                                 // past a shorter frame's end: empty, a plain end where it starts
    if (lane == 0) {
      if (last) { a.counts[g] = 0; a.start[g] = n; }
      else if (a.end) { a.end[g] = n; a.rep[3 * g] = 1; a.rep[3 * g + 1] = 4; a.rep[3 * g + 2] = 8; a.lits[g] = 0; }
    }
    return;
  }
  const size_t row = a.row ? a.row[f] : 0;
  const u32 listStart = h + a.listBase;
  const uint4 * rows = a.rows + row * ROW;
  const Match * h3 = a.h3 ? a.h3 + row : nullptr;
  // A segment's matches start before `stop` (the writing asks it: gzlv_encode.h's k_tidy), and
  // may end up to H past it.  The pass before the last runs on to E, on literals and repeat
  // offsets, to weigh those that do.
  const u32 stop = c0 + a.part < n ? c0 + a.part : n;
  const u32 s0 = last && sg ? a.end[g - 1] : c0;
  const u32 E = last ? a.end[g] : n - stop < a.H ? n : stop + a.H;
  u32 rep[3] = { 1, 4, 8 }, before = 0;
  if (last && sg) { rep[0] = a.rep[3 * (g - 1)]; rep[1] = a.rep[3 * (g - 1) + 1]; rep[2] = a.rep[3 * (g - 1) + 2]; before = a.lits[g - 1]; }
  u32 * const trace = a.trace + (size_t)blockIdx.x * (a.S + a.H + 1) * K;
  u32 repriced = 0xffffffffu;                    // where the next prices begin
  const auto reprice = [&](u32 at) {
    const u32 k = (at - h) / a.priceSpan;
    const u32 * from = (const u32 *)(a.prices + (size_t)f * a.pricesPerFrame + k);
    __syncwarp();
    for (u32 i = lane; i < sizeof(Price) / 4; i += 32) ((u32 *)&sm->pr)[i] = from[i];
    __syncwarp();
    if (lane == 0) { int least = P.ll[35]; for (int i = 36; i-- > 0; ) { least = min(least, (int)P.ll[i]); sm->soon[i] = P.growth ? P.ll[i] - least : 0; } }
    __syncwarp();
    repriced = h + (k + 1) * a.priceSpan;
  };
  if (s0 < n) reprice(s0);
  for (u32 i = lane; i < RING * K; i += 32) sm->acost[i / K][i % K] = MAX_PRICE;
  if (lane < 3 * K) sm->ro[lane] = 0;
  __syncwarp();
  // A state's repeat offsets, in the order the probes use them.
  const auto offer = [&](u32 k, u32 r0, u32 r1, u32 r2, u32 none) {
    u32 * o = sm->ro + 3 * k;
    o[0] = none ? r1 : r0; o[1] = none ? r2 : r1; o[2] = none ? r0 - 1 : r2;
  };
  if (lane == 0) {
    u32 * r = sm->repeats(s0, 0); r[0] = rep[0]; r[1] = rep[1]; r[2] = rep[2];
    sm->cost[0] = 0; sm->step[0] = START << 16 | before; sm->hash[0] = rep_hash(rep[0], rep[1], rep[2]);
    offer(0, rep[0], rep[1], rep[2], !before);
  }
  __syncwarp();
  u32 p = s0, have = 1;                          // the position, and its states
  u32 reach = s0;                                // the furthest arrival
  // The matches that end past the ring, a lane each of 16: where, for how much, and its hash
  // (0x10000 once in the ring).  Taken whole at once, they cost every other way of getting past.
  u32 fpos = 0, fhash = 0; int fcost = 0;
  constexpr u32 BIG = 4096;                      // and one longer than this is taken at once after all
  // each lane's own (l 0: none), one after another
  const auto hold = [&](u32 l, int cost, u32 step, const u32 nr[3]) {
    u32 todo = __ballot_sync(FULL, l != 0);
    const u32 hash = l ? rep_hash(nr[0], nr[1], nr[2]) : 0;
    while (todo) {
      const u32 i = __ffs(todo) - 1; todo &= todo - 1;
      const u32 at = p + __shfl_sync(FULL, l, i), hh = __shfl_sync(FULL, hash, i);
      const int c = __shfl_sync(FULL, cost, i);
      const u32 same = __ballot_sync(FULL, lane < 16 && fpos == at && fhash == hh);
      u32 to = same ? __ffs(same) - 1 : __ffs(__ballot_sync(FULL, lane < 16 && fpos <= p)) - 1;
      if (to > 31) {                             // none free: the dearest goes
        int m = lane < 16 ? fcost : -1;
#pragma unroll
        for (int d = 16; d; d >>= 1) { const int t = __shfl_xor_sync(FULL, m, d); if (t > m) m = t; }
        to = __ffs(__ballot_sync(FULL, lane < 16 && fcost == m)) - 1;
        if (__shfl_sync(FULL, fhash, to & 31) > 0xffff) to = 32;     // (its step is in the ring)
      }
      const bool take = __any_sync(FULL, lane == to && (fpos <= p || c < fcost));
      if (take) {
        if (lane == to) { fpos = at; fcost = c; fhash = hh; }
        if (lane == i) { u32 * o = sm->far[to]; o[0] = step; o[1] = nr[0]; o[2] = nr[1]; o[3] = nr[2]; }
      }
      __syncwarp();
    }
  };
  u32 wb = 0xffffffffu - WIN;                    // the staged window: none yet (p - wb >= WIN for every p)
  while (s0 < E) {
    if (lane < have) trace[(size_t)(p - s0) * K + lane] = sm->step[lane];
    if (p >= E) break;
    if (p >= repriced && p < stop) reprice(p);   // (past it are the next tile's, not there yet)
    const u32 lim = E - p, maxOff = p < a.window ? p : a.window;
    const u64 here = ld64a(w, p);
    if (lim >= 3 && (p < stop || !last)) {
      // the repeat offsets of every state, a lane each; then those that match eight bytes, all lanes together
      u32 ro = 0, len = 0;
      if (lane < 3 * have) {
        ro = sm->ro[lane];
        if (ro - 1 < maxOff) { const u64 x = here ^ ld64a(w, p - ro); len = x ? ((u32)__ffsll((long long)x) - 1) >> 3 : 8; if (len > lim) len = lim; }
      }
      __syncwarp();
      u32 more = lim > 8 ? __ballot_sync(FULL, len == 8) : 0;
      while (more) {
        const u32 o = __shfl_sync(FULL, ro, __ffs(more) - 1);
        u32 got = 0;
        for (u32 n0 = 8; ; n0 += 256) {
          const u32 b = n0 + lane * 8;
          bool differ = true; u32 at = lim;
          if (b < lim) {
            u64 x = ld64a(w, p + b) ^ ld64a(w, p - o + b);
            if (lim - b < 8) x |= ~0ull << (8 * (lim - b));
            differ = x != 0;
            if (differ) at = b + (((u32)__ffsll((long long)x) - 1) >> 3);
          }
          const u32 bm = __ballot_sync(FULL, differ);
          if (bm) { got = __shfl_sync(FULL, at, __ffs(bm) - 1); break; }
        }
        const bool same = len == 8 && ro == o;
        more &= ~__ballot_sync(FULL, same);
        if (same) len = got;
      }
      // the candidates of WIN consecutive positions, one coalesced load each
      if (p - wb >= WIN) {
        wb = p;
        if (lane < WIN) {
          const u32 q = p + lane;
          uint4 o[2] = {}, l = make_uint4(0, 0, 0, 0);
          if (q < stop) { const uint4 * its = rows + (size_t)(q - listStart) * ROW; l = __ldg(its); o[0] = __ldg(its + 1); o[1] = __ldg(its + 2); }
          uint4 * to = (uint4 *)(sm->win.list + lane * FMAX);
          to[0] = make_uint4(o[0].x, l.x & 0xffff, o[0].y, l.x >> 16); to[1] = make_uint4(o[0].z, l.y & 0xffff, o[0].w, l.y >> 16);
          to[2] = make_uint4(o[1].x, l.z & 0xffff, o[1].y, l.z >> 16); to[3] = make_uint4(o[1].z, l.w & 0xffff, o[1].w, l.w >> 16);
          sm->win.cnt[lane] = row_count(l);
          sm->win.h3[lane] = h3 && q < stop ? h3[q - h] : Match{ 0, 0 };
        }
        __syncwarp();
      }
      const u32 wi = p - wb;
      const Match * const mine = sm->win.list + wi * FMAX;    // offsets and lengths ascend
      u32 nb = sm->win.cnt[wi];
      if (nb && (mine[nb - 1].off > maxOff || mine[nb - 1].len > lim)) {   // near the window's end, or the segment's
        const bool kept = lane < nb && mine[lane].off <= maxOff && (!lane || mine[lane - 1].len < lim);
        nb = __popc(__ballot_sync(FULL, kept));
      }
      Match three = sm->win.h3[wi];                       // a match of 3 or so nearer than any of them
      if (three.len > lim) three.len = lim;
      if (three.len < 3 || three.off > maxOff || (nb && three.off >= mine[0].off)) three.len = 0;
      u32 longest = nb ? min(mine[nb - 1].len, lim) : three.len;
      const int plain = P.ll[0];
      const u32 k = lane / 3;                             // the state this lane's repeat offset is of
      if (__any_sync(FULL, len > BIG) || longest > BIG) {
        u32 l = len;
#pragma unroll
        for (int d = 16; d; d >>= 1) { const u32 t = __shfl_xor_sync(FULL, l, d); if (t > l) l = t; }
        l = __shfl_sync(FULL, l, 0);                      // the same on every lane, and now provably (scripts/check-warp-sync.py)
        const bool again = l >= longest;
        if (!again) l = longest;
        const u32 repeat = __ffs(__ballot_sync(FULL, len == l));
        const u32 who = again ? repeat : nb;
        if (lane == (who ? who - 1 : 0)) {
          int c; u32 step, nr[3];
          if (again) {
            const u32 which = lane - 3 * k + no_literals(sm->step[k]);
            take_rep(nr, sm->repeats(p, k), which);
            c = sm->cost[k] + P.of[hb32(lane - 3 * k + 1)]; step = k << 20 | (REPEAT + which) << 16;
          } else {
            const u32 * r = sm->repeats(p, 0);
            nr[0] = who ? mine[lane].off : three.off; nr[1] = r[0]; nr[2] = r[1];
            c = sm->cost[0] + P.of[hb32(nr[0] + 3)]; step = (who ? CAND + lane : THREE) << 16;
          }
          sm->cost[0] = c + plain + P.mlc[MLcode(l - 3)]; sm->step[0] = step | l; sm->hash[0] = rep_hash(nr[0], nr[1], nr[2]);
          u32 * o = sm->repeats(p + l, 0); o[0] = nr[0]; o[1] = nr[1]; o[2] = nr[2];
          offer(0, nr[0], nr[1], nr[2], 1);
        }
        for (u32 t = p + 1 + lane; t <= reach; t += 32)
#pragma unroll
          for (int i = 0; i < K; ++i) sm->acost[t & M][i] = MAX_PRICE;
        __syncwarp();
        have = 1; p += l; reach = p; fpos = 0;
        continue;
      }
      if (__any_sync(FULL, len > NICE) || longest > NICE) {
        // those past the ring: repeats of every state; candidates of every state, by turns
        u32 nr[3] = { 0, 0, 0 }, step = 0; int c = 0;
        const bool rl = len > NICE;
        if (rl) {
          const u32 which = lane - 3 * k + no_literals(sm->step[k]);
          take_rep(nr, sm->repeats(p, k), which);
          c = sm->cost[k] + plain + P.of[hb32(lane - 3 * k + 1)] + P.mlc[MLcode(len - 3)]; step = k << 20 | (REPEAT + which) << 16 | len;
        }
        hold(rl ? len : 0, c, step, nr);
        for (u32 j = 0; j < have && longest > NICE; ++j) {   // (state 0: each, and the 3-byte search's; the others: the longest)
          const u32 * q = sm->repeats(p, j);
          const bool mineToo = lane < nb && mine[lane & 7].len > NICE && (!lane || mine[(lane - 1) & 7].len < lim) && (j == 0 || lane == nb - 1);
          const bool third = j == 0 && lane == nb && three.len > NICE;
          const u32 l = mineToo ? min(mine[lane & 7].len, lim) : third ? three.len : 0, o = mineToo ? mine[lane & 7].off : third ? three.off : 0;
          const bool known = o == q[1] || o == q[2] || (!no_literals(sm->step[j]) && o == q[0]);
          nr[0] = o; nr[1] = q[0]; nr[2] = q[1];
          if (l && !known) { c = sm->cost[j] + plain + P.of[hb32(o + 3)] + P.mlc[MLcode(l - 3)]; step = j << 20 | (third ? (u32)THREE : CAND + lane) << 16 | l; }
          hold(l && !known ? l : 0, c, step, nr);
        }
        if (len > NICE) len = 0;
        // the rest as ever, within the ring
        if (three.len > NICE) three.len = NICE;
        const u32 shorter = __ballot_sync(FULL, lane < nb && mine[lane & 7].len <= NICE);
        nb = __popc(shorter);
        longest = nb ? min(mine[nb - 1].len, lim) : three.len;
      }
      u32 hits = __ballot_sync(FULL, len >= 3);
      if (hits) {
        u32 which = 0, hash = 0x10000;                    // 0x10000: no hash
        if (len >= 3) {
          which = lane - 3 * k + no_literals(sm->step[k]);
          u32 nr[3]; take_rep(nr, sm->repeats(p, k), which);
          hash = rep_hash(nr[0], nr[1], nr[2]);
        }
        while (hits) {
          const u32 i = __ffs(hits) - 1, from = i / 3, l = __shfl_sync(FULL, len, i), hh = __shfl_sync(FULL, hash, i);
          const u32 o = __shfl_sync(FULL, ro, i), step = hh << 16 | from << 12 | (REPEAT + __shfl_sync(FULL, which, i)) << 8;
          const int base = sm->cost[from] + plain + P.of[hb32(i - 3 * from + 1)];
          for (u32 m = 3 + lane; m <= l; m += 32) arrive<K>(sm, p + m, base + P.ml[m], step | m, o);
          __syncwarp();
          if (p + l > reach) reach = p + l;
          hits &= ~__ballot_sync(FULL, hash == hh);       // a dearer state with these offsets: no better anywhere
        }
      }
      if (longest >= 3) {
        const u32 * r = sm->repeats(p, 0);
        const u32 r0 = r[0], r1 = r[1], r2 = r[2];
        const int base = sm->cost[0] + plain;
        const bool lits = !no_literals(sm->step[0]);
        u32 off[FMAX], end[FMAX];
#pragma unroll
        for (int i = 0; i < FMAX; i += 2) { const uint4 v = *(const uint4 *)(mine + i); off[i] = v.x; end[i] = v.y; off[i + 1] = v.z; end[i + 1] = v.w; }
        for (u32 m = 3 + lane; m <= longest; m += 32) {   // every length, from the nearest candidate that has it
          u32 o = off[0], what = CAND;
#pragma unroll
          for (u32 i = 1; i < FMAX; ++i) if (i < nb && end[i - 1] < m) { o = off[i]; what = CAND + i; }
          if (m <= three.len) { o = three.off; what = THREE; }
          if (o == r1 || o == r2 || (lits && o == r0)) continue;           // a repeat offset: done, for less
          arrive<K>(sm, p + m, base + P.of[hb32(o + 3)] + P.ml[m], rep_hash(o, r0, r1) << 16 | what << 8 | m, o);
        }
        __syncwarp();
        // and from the other states, each at its whole length
        for (u32 j = 1; j < have; ++j) {
          const u32 * q = sm->repeats(p, j);
          const u32 q0 = q[0], q1 = q[1], q2 = q[2];
          const bool run = !no_literals(sm->step[j]);
          const u32 o = lane < nb ? off[lane & 7] : three.off, l = lane < nb ? end[lane & 7] : three.len;
          const u32 m = l < longest ? l : longest;
          if ((lane < nb || (lane == nb && three.len && (!nb || three.len < end[0]))) && m >= 3 && o != q1 && o != q2 && !(run && o == q0)
              && (!lane || lane == nb || end[(lane - 1) & 7] < longest))
            arrive<K>(sm, p + m, sm->cost[j] + plain + P.of[hb32(o + 3)] + P.ml[m], rep_hash(o, q0, q1) << 16 | j << 12 | (lane < nb ? CAND + lane : (u32)THREE) << 8 | m, o);
          __syncwarp();
        }
        if (p + longest > reach) reach = p + longest;
      }
    }
    {                                            // those that end within the ring now
      u32 ready = __ballot_sync(FULL, lane < 16 && fpos > p && fpos - p <= NICE && fhash <= 0xffff);
      while (ready) {
        const u32 i = __ffs(ready) - 1; ready &= ready - 1;
        if (lane == i) { arrive<K>(sm, fpos, fcost, fhash << 16 | i << 12 | FAR << 8, sm->far[i][1]); fhash |= 0x10000; }
        __syncwarp();
      }
      u32 far = lane < 16 ? fpos : 0;
#pragma unroll
      for (int d = 16; d; d >>= 1) { const u32 t = __shfl_xor_sync(FULL, far, d); if (t > far) far = t; }
      if (__shfl_sync(FULL, far, 0) > p) reach = max(reach, min(__shfl_sync(FULL, far, 0), p + NICE));
    }
    // to the next position: what arrived there, and the states here with one literal more
    const u32 q = p + 1;
    int cost = MAX_PRICE; u32 step = 0, hash = 0, r0 = 0, r1 = 0, r2 = 0;
    const auto arrived = [&](u32 i) {
      const u32 x = sm->astep[q & M][i], ml = x & 255, what = (x >> 8) & 15, from = (x >> 12) & 15;
      if (what == FAR) {
        const u32 * v = sm->far[from];
        hash = x >> 16; step = v[0]; r0 = v[1]; r1 = v[2]; r2 = v[3];
        return;
      }
      const u32 * s = sm->repeats(q - ml, from);
      hash = x >> 16; r0 = sm->arep[q & M][i];
      r1 = what != REPEAT ? s[0] : s[1];
      r2 = what >= REPEAT + 2 ? s[1] : s[2];
      step = from << 20 | what << 16 | ml;
    };
    const auto literal = [&](u32 j) {
      const u32 t = sm->step[j], what = (t >> 16) & 15;
      const bool run = what == LITERALS || what == START;
      const u32 ll = run ? t & 0xffff : 0;
      step = run ? t + (ll < 0xffff) : j << 20 | LITERALS << 16 | 1;
      return sm->cost[j] + P.lit[here & 255] + (ll < 64 ? P.dll[ll] : ll & (ll + 1) ? 0 : P.ll[LLcode(ll + 1)] - P.ll[LLcode(ll)]);
    };
    const auto stay = [&](u32 j) { hash = sm->hash[j]; const u32 * s = sm->repeats(p, j); r0 = s[0]; r1 = s[1]; r2 = s[2]; };
    const auto keep = [&](u32 k) {
      sm->cost[k] = cost; sm->step[k] = step; sm->hash[k] = hash;
      u32 * o = sm->repeats(q, k); o[0] = r0; o[1] = r1; o[2] = r2;
      offer(k, r0, r1, r2, no_literals(step));
    };
    if (lane < K) {
      cost = sm->acost[q & M][lane];
      if (cost < MAX_PRICE) { arrived(lane); sm->acost[q & M][lane] = MAX_PRICE; }
    } else if (lane < K + have) { cost = literal(lane - K); stay(lane - K); }
    __syncwarp();
    const int real = cost;                              // compared without what may still come off
    if (cost < MAX_PRICE) cost -= sm->soon[lane < K || no_literals(step) ? 0 : LLcode(step & 0xffff)];
    u32 better = 0; bool dup = false;                   // lanes with a cheaper way; one of them with these offsets
#pragma unroll
    for (u32 d = 1; d < 2 * K; ++d) {
      const int c = __shfl_xor_sync(FULL, cost, d); const u32 x = __shfl_xor_sync(FULL, hash, d);
      if (c < cost || (c == cost && (lane ^ d) < lane)) { better |= 1u << (lane ^ d); dup |= x == hash; }
    }
    bool ok = cost < MAX_PRICE && lane < 2 * K && !dup;
    const u32 rank = __popc(better & __ballot_sync(FULL, ok));
    const u32 first = __ballot_sync(FULL, ok && rank == 0);
    const int best = __shfl_sync(FULL, cost, (__ffs(first) - 1) & 31);
    ok = ok && rank < K && cost <= best + SLACK;
    have = __popc(__ballot_sync(FULL, ok));
    cost = real;
    if (ok) keep(rank);
    __syncwarp();
    p = q;
    if (reach < p) reach = p;
  }
  // The way back from the end's cheapest state, turned round in place; then forward, the
  // offsets resolved.  A step read is a position or more past where it is written.
  // What is past `stop` counts in the segment's last cell: the next one may be another tile's.
  const auto cell_of = [&](u32 at) { return a.collect + ((size_t)f * a.cellsPerFrame + (min(at, stop - 1) - h) / CELL) * STATS; };
  if (lane == 0) {
    u32 ns = 0, pos = s0, lits = 0, from = s0;            // `lits` literals so far, from `from` on
    if (s0 < E) {
      u32 t = E, k = 0, steps = 0;
      for (;;) {
        const u32 v = trace[(size_t)(t - s0) * K + k];
        if (((v >> 16) & 15) == START) break;
        trace[(size_t)(E - s0 - steps) * K] = v; ++steps;
        k = (v >> 20) & 15; t -= v & 0xffff;
      }
      pos = t; lits = t - s0;
      Seq * const out = last ? a.seqs + (size_t)g * a.maxPer : nullptr;
      u32 off = 0;
      for (u32 i = steps; i-- > 0 && (last || pos < stop);) {
        const u32 v = trace[(size_t)(E - s0 - i) * K], what = (v >> 16) & 15, l = v & 0xffff;
        if (what == LITERALS) { lits += l; pos += l; continue; }
        u32 nr[3];
        if (what < CAND) take_rep(nr, rep, what - REPEAT);
        else { nr[0] = what == THREE ? h3[pos - h].off : offset_at(rows, pos - listStart)[what - CAND]; nr[1] = rep[0]; nr[2] = rep[1]; }
        if (a.collect) {
          for (u32 u = 0; u < lits; ++u) atomicAdd(&cell_of(from + u)[src[from + u]], 1u);
          u32 * c = cell_of(pos);
          atomicAdd(&c[256 + LLcode(lits)], 1u); atomicAdd(&c[292 + MLcode(l - 3)], 1u);
          atomicAdd(&c[345 + hb32(what >= CAND ? nr[0] + 3 : what - REPEAT + (lits != 0))], 1u);
        }
        if (out) {
          if (ns && !lits && nr[0] == off) out[ns - 1].ml += l;            // one long match, taken in pieces
          else { if (ns < a.maxPer) out[ns] = Seq{ lits, l, nr[0] }; ++ns; }
        }
        off = nr[0]; rep[0] = nr[0]; rep[1] = nr[1]; rep[2] = nr[2];
        lits = 0; pos += l; from = pos;
      }
      if (!last && pos > stop && lits) { pos = max(from, stop); lits = pos - from; }   // literals only to the end
      if (a.collect) for (u32 u = 0; u < lits; ++u) atomicAdd(&cell_of(from + u)[src[from + u]], 1u);
    }
    if (last) { a.counts[g] = ns; a.start[g] = s0; }
    else if (a.end) { a.end[g] = pos; a.rep[3 * g] = rep[0]; a.rep[3 * g + 1] = rep[1]; a.rep[3 * g + 2] = rep[2]; a.lits[g] = lits; }
  }
}

// One table's prices, in 1/256 bit, extra bits included, from n counts, each raised to
// `power`.  Returns what the counts themselves come to in bits.  With few counts, or none,
// they are the prices of 32: a pass that takes no match says nothing of what one costs, and
// where its codes came out free the next pass took matches everywhere (10 to 40% larger).
template<class T, class E>
__device__ __forceinline__ float price_table(const u32 * c, int n, float most, float power, T * out, E extra)
{
  const auto weight = [&](int i) { return power == 1 || !c[i] ? (float)c[i] : powf((float)c[i], power); };
  float sum = 0, bits = 0;
  for (int i = 0; i < n; ++i) sum += weight(i);
  const float all = log2f(fmaxf(sum, 32)), own = log2f(sum + 1e-6f);
  for (int i = 0; i < n; ++i) {
    const float x = log2f(c[i] ? weight(i) : 0.5f), b = all - x;
    if (c[i]) bits += c[i] * (own - x + extra(i));
    out[i] = (T)((int)(fminf(fmaxf(b, 0.02f), most) * 256 + 0.5f) + extra(i) * 256);
  }
  return bits;
}
__device__ __forceinline__ void by_length(Price & o)
{
  for (u32 l = 0; l < 64; ++l) o.dll[l] = o.ll[LLcode(l + 1)] - o.ll[LLcode(l)];
  for (u32 m = 3; m < 128; ++m) o.ml[m] = o.mlc[MLcode(m - 3)];
  o.growth = 0;
}
// A region's prices before anything is known of its matches, in bits: a literal (0: by its own
// frequency), a repeat and a new distance (that is, their codes).  From there `passes` over the
// sample; after the first `sharp`, the common codes made cheaper than they came out.
struct Start { float lit, rep, dist; int passes, sharp; };
constexpr int STARTS = 4;
constexpr Start starts[STARTS] = { { 8, 4.5f, 4.5f, 5, 2 }, { 0, 4.5f, 4.5f, 4, 0 }, { 3.5f, 1.5f, 4.5f, 3, 0 }, { 2, 1, 7, 3, 0 } };    // the longest first
// Those a level tries, all at once: a set of prices each, `regs` regions apart, of which nreg are at hand.
struct Sets { Start s[STARTS]; float power[STARTS]; u32 n, regs, nreg; };
__global__ void k_start(Sets sets, const u32 * __restrict__ hist, Price * __restrict__ out)
{
  const u32 t = blockIdx.x * blockDim.x + threadIdx.x, set = t / sets.nreg, r = t % sets.nreg;
  if (set >= sets.n) return;
  Price & o = out[(size_t)set * sets.regs + r];
  const Start from = sets.s[set];
  if (from.lit) for (int k = 0; k < 256; ++k) o.lit[k] = (int16_t)(from.lit * 256);
  else price_table(hist + (size_t)r * 256, 256, 12, 1, o.lit, [](int) { return 0; });
  for (int k = 0; k < 36; ++k) o.ll[k] = (c_LLbits[k] + (k < 2 ? 3 : 5)) * 256;
  for (int k = 0; k < 53; ++k) o.mlc[k] = (c_MLbits[k] * 2 + (k < 8 ? 7 : 11)) * 128;
  for (int k = 0; k < 32; ++k) o.of[k] = (int16_t)(((k < 2 ? from.rep : from.dist) + k) * 256);
  by_length(o);
}
// A region's prices from what a pass counted there, for the next one.  The best so far are kept
// (best, low): those of the pass that wrote it in the fewest bits a byte.  power > 1 makes the
// common codes cheaper and the rare ones dearer than they came out, in `out` alone.
__global__ void k_prices(Sets sets, const u32 * __restrict__ col, Price * __restrict__ out, Price * __restrict__ best, float * __restrict__ low)
{
  const u32 t = blockIdx.x * blockDim.x + threadIdx.x, set = t / sets.nreg;
  if (set >= sets.n) return;
  const size_t r = (size_t)set * sets.regs + t % sets.nreg;
  const u32 * c = col + r * STATS;
  Price & o = out[r];
  const auto codes = [&](float pw) {
    const float bits = price_table(c + 256, 36, 32, pw, o.ll, [](int i) { return (int)c_LLbits[i]; })
                     + price_table(c + 292, 53, 32, pw, o.mlc, [](int i) { return (int)c_MLbits[i]; })
                     + price_table(c + 345, 32, 32, pw, o.of, [](int i) { return i; });
    by_length(o);
    return bits;
  };
  const float bits = price_table(c, 256, LITERAL_MOST, 1, o.lit, [](int) { return 0; }) + codes(1);
  if (!best) return;
  const float each = bits / fmaxf((float)c[STATS - 1], 1);
  if (each < low[r]) { low[r] = each; best[r] = o; }
  if (sets.power[set] != 1) codes(sets.power[set]);
}
// The best of the sets' best, into the first set's place.
__global__ void k_choose(Sets sets, Price * __restrict__ best, const float * __restrict__ low)
{
  const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= sets.nreg) return;
  const auto bits = [&](u32 t) { return low[(size_t)t * sets.regs + r]; };
  u32 it = sets.n == STARTS;                     // (as good: the start from the bytes' own frequencies)
  for (u32 t = 0; t < sets.n; ++t) if (bits(t) < bits(it)) it = t;
  if (it) best[r] = best[(size_t)it * sets.regs + r];
}
// ---------------------------------------------------------------- --max on the cards alone (v0.19.21)
// What --max's parse on the CPUs (gzdeep.h) gains most by, done here: after each pass every
// 128 KiB is cut into blocks where that is smallest, and the next pass has each block's own
// prices, with some of the average block's about it.  MEASURED, 8 MiB of system files, Python,
// JSON and programs, against -22 in one frame: 0.6%, 0.6%, 1.1% and 1.4% smaller; the CPUs'
// parse, 1.1, 0.9, 1.6 and 2.0%, for 200 times the CPU time.  Of it, the blocks' prices and
// cuts come to half; searching every position, and from every state, the most of the rest.
// Tried and dropped: 16 states (0.1% smaller at most, three times as long), literals priced at
// Huffman's whole bits (0.02%), twice the ring (as good as the side table, for twice the memory).
// The cells' counters, each with those before it in its 128 KiB.
__global__ void k_cell_sums(u32 * __restrict__ cells)
{
  if (threadIdx.x >= STATS) return;
  u32 * c = cells + (size_t)blockIdx.x * CELLS * STATS + threadIdx.x, sum = 0;
  for (u32 k = 0; k < CELLS; ++k) { sum += c[(size_t)k * STATS]; c[(size_t)k * STATS] = sum; }
}
// What cells [i, j) take as one block, in bits: gzdeep.h's block_bits.
__device__ float cells_bits(const u32 * c, u32 i, u32 j)
{
  const u32 * hi = c + (size_t)(j - 1) * STATS, * lo = i ? c + (size_t)(i - 1) * STATS : nullptr;
  float bits = 64, ns = 0;
  const auto part = [&](u32 at, u32 n, float & all, float & each, float & extra, auto ex) {
    u32 used = 0; all = each = extra = 0;
    for (u32 s = 0; s < n; ++s) {
      const u32 v = hi[at + s] - (lo ? lo[at + s] : 0);
      if (!v) continue;
      ++used; all += v; each += v * log2f((float)v); extra += (float)v * ex(s);
    }
    return used;
  };
  float all, each, extra;
  u32 used = part(0, 256, all, each, extra, [](u32) { return 0; });
  const float head = all < 32 ? 8 : all < 4096 ? 16 : 24;
  if (used == 1) bits += head + 8;
  else if (used) bits += fminf(all * 8 + head, fmaxf((all * log2f(all) - each) * 1.006f, all) + used * 3 + 64);
  else bits += head;
  const auto codes = [&](u32 at, u32 n, auto ex) {
    used = part(at, n, all, each, extra, ex);
    if (used) bits += (used == 1 ? 8 : fminf(all * log2f(all) - each + used * 5 + 12, all * 6)) + extra;
    return all;
  };
  ns = codes(256, 36, [](u32 s) { return (int)c_LLbits[s]; });
  codes(292, 53, [](u32 s) { return (int)c_MLbits[s]; });
  codes(345, 32, [](u32 s) { return (int)s; });
  bits += !ns ? 8 : ns < 128 ? 16 : ns < 0x7f00 ? 24 : 32;
  return fminf(bits, (float)(j - i) * CELL * 8 + 24);
}
// Each 128 KiB cut into blocks where that is smallest: cut[cell] is its block's first and end.
__global__ void k_cell_cuts(const u32 * __restrict__ cells, uint16_t * __restrict__ cut, u32 * __restrict__ blocks, float * __restrict__ bits)
{
  __shared__ float cost[CELLS][CELLS + 1];
  const u32 g = blockIdx.x;
  const u32 * c = cells + (size_t)g * CELLS * STATS;
  u32 k = 0;
  for (u32 i = 0; i < CELLS; ++i) for (u32 j = i + 1; j <= CELLS; ++j) if (k++ % blockDim.x == threadIdx.x) cost[i][j] = cells_bits(c, i, j);
  __syncthreads();
  if (threadIdx.x) return;
  float best[CELLS + 1]; u8 from[CELLS + 1];
  best[0] = 0;
  for (u32 j = 1; j <= CELLS; ++j) {
    best[j] = 1e30f; from[j] = 0;
    for (u32 i = 0; i < j; ++i) if (best[i] + cost[i][j] < best[j]) { best[j] = best[i] + cost[i][j]; from[j] = (u8)i; }
  }
  // Where nothing begins -- past a short frame's end, or inside one match -- there is no block to average.
  u32 n = 0, some = 0;
  for (u32 s = 0; s < STATS; ++s) some |= c[(size_t)(CELLS - 1) * STATS + s];
  for (u32 j = CELLS; j; j = from[j]) { n += some != 0; for (u32 i = from[j]; i < j; ++i) cut[(size_t)g * CELLS + i] = (uint16_t)(from[j] | j << 8); }
  blocks[g] = n; bits[g] = some ? best[CELLS] : 0;
}
// price_table's, from counts with a fraction.
template<class T, class C, class E>
__device__ __forceinline__ void price_list(C count, int n, float most, T * out, E extra)
{
  float sum = 0;
  for (int i = 0; i < n; ++i) sum += count(i);
  const float all = log2f(fmaxf(sum, 32));
  for (int i = 0; i < n; ++i) {
    const float c = count(i), b = all - log2f(c > 0 ? c : 0.5f);
    out[i] = (T)((int)(fminf(fmaxf(b, 0.02f), most) * 256 + 0.5f) + extra(i) * 256);
  }
}
// And each cell's prices: its block's counts, and `blend` of what a block about it has on average.
// Or those of its price region, which are what the levels have.
__global__ void k_cell_prices(bool region, float blend, bool growth, const u32 * __restrict__ cells, const uint16_t * __restrict__ cut,
                              const u32 * __restrict__ blocks, u32 groups, Price * __restrict__ out)
{
  __shared__ float sum[STATS];
  const u32 x = blockIdx.x, g = x / CELLS, t = threadIdx.x;
  const u32 g0 = g / AREA_GROUPS * AREA_GROUPS, g1 = g0 + AREA_GROUPS < groups ? g0 + AREA_GROUPS : groups;
  const u32 lo = cut[x] & 255, hi = cut[x] >> 8;
  u32 nb = 0;
  for (u32 q = g0; q < g1; ++q) nb += blocks[q];
  const float share = nb ? blend / nb : 0;
  const u32 * c = cells + (size_t)g * CELLS * STATS;
  for (u32 s = t; s < STATS; s += blockDim.x) {
    u32 all = 0;
    for (u32 q = g0; q < g1; ++q) all += cells[((size_t)q * CELLS + CELLS - 1) * STATS + s];
    sum[s] = (float)(c[(size_t)(hi - 1) * STATS + s] - (lo ? c[(size_t)(lo - 1) * STATS + s] : 0)) + share * all;
    if (region) {
      sum[s] = (float)cells[((size_t)(g & ~1u) * CELLS + CELLS - 1) * STATS + s];
      if ((g | 1u) < groups) sum[s] += (float)cells[((size_t)(g | 1u) * CELLS + CELLS - 1) * STATS + s];
    }
  }
  __syncthreads();
  Price & o = out[x];
  if (t == 0) price_list([&](int i) { return sum[i]; }, 256, 12, o.lit, [](int) { return 0; });
  if (t == 1) price_list([&](int i) { return sum[256 + i]; }, 36, 32, o.ll, [](int i) { return (int)c_LLbits[i]; });
  if (t == 2) price_list([&](int i) { return sum[292 + i]; }, 53, 32, o.mlc, [](int i) { return (int)c_MLbits[i]; });
  if (t == 3) price_list([&](int i) { return sum[345 + i]; }, 32, 32, o.of, [](int i) { return i; });
  __syncthreads();
  if (t == 0) { by_length(o); o.growth = growth; }
}
// The prices kept of each 128 KiB: those whose parse of it is the cheapest yet.
__global__ void k_keep(const float * __restrict__ bits, float * __restrict__ low, const Price * __restrict__ from, Price * __restrict__ to)
{
  const u32 g = blockIdx.x;
  const bool take = bits[g] < low[g];
  __syncthreads();
  if (!take) return;
  constexpr u32 WORDS = sizeof(Price) / 4 * CELLS;
  for (u32 i = threadIdx.x; i < WORDS; i += blockDim.x) ((u32 *)(to + (size_t)g * CELLS))[i] = ((const u32 *)(from + (size_t)g * CELLS))[i];
  if (threadIdx.x == 0) low[g] = bits[g];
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

// --max (gzdeep.h parses on the host): a tile's candidates, each position's after the last's,
// with the nearest 3-byte match before them where none of them is as near.
__device__ __forceinline__ u32 deep_h3(const Match * h3, u32 r, u32 c, u32 nearest) { return h3 && h3[r].len >= 3 && h3[r].off && (!c || h3[r].off < nearest); }
__global__ void k_deep_count(u32 count, const uint4 * __restrict__ list, const Match * __restrict__ h3, u32 * __restrict__ out)
{
  const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r > count) return;
  if (r == count) { out[r] = 0; return; }
  const u32 c = row_count(list[(size_t)r * ROW]);
  out[r] = c + deep_h3(h3, r, c, offset_at(list, r)[0]);
}
__global__ void k_deep_pack(u32 count, const uint4 * __restrict__ list, const Match * __restrict__ h3, const u32 * __restrict__ at, Match * __restrict__ out)
{
  const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= count) return;
  const u32 * const off = offset_at(list, r); const uint16_t * const len = (const uint16_t *)(list + (size_t)r * ROW);
  const u32 c = row_count(list[(size_t)r * ROW]);
  Match * o = out + at[r];
  if (deep_h3(h3, r, c, off[0])) *o++ = Match{ h3[r].off, 3 };
  for (u32 i = 0; i < c; ++i) o[i] = Match{ off[i], len[i] };
}

#include "gzlv_parse.h"
// --max's: `count` segments, as many at once as the way back has room for
template<int K> static void parse_fine(ParseArgs a, u32 count, u32 room)
{
  const u32 first = a.first;
  for (u32 done = 0; done < count; done += room) {
    a.first = first + done * a.stride;
    // A SUCCESSFUL cudaFuncSetAttribute RESETS THE THREAD'S LAST ERROR (MEASURED, CUDA
    // 12.8, driver 595): a launch that failed before it -- a walk -- was erased here, and
    // the parse went on with buffers that launch never wrote.  Collect it first.
    CK(cudaGetLastError());
    CK(cudaFuncSetAttribute(k_parse_fine<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Smem<K>)));   // per device
    k_parse_fine<K><<<std::min(room, count - done), 32, sizeof(Smem<K>)>>>(a);
  }
}
// The two searches: 8-byte keys, by the walk that reads its neighbours' fingerprints first;
// 4-byte keys, merged with what it found.  D neighbours each.
static void launch_walk8(u32 D, const u64 *w, u32 n, u32 window, u32 cap, const u32 *key, const u32 *pos, const u64 *pfx,
                         uint4 *a, u8 *ca, const u32 *fp, const u32 *seg, u32 from, u32 piece, const u32 *link)
{
  if (link) k_walk8bm<FMAX, true, true><<<(n + 255) / 256, 256>>>(w, n, D, window, cap, key, pos, pfx, a, ca, 0xffffffffu, fp, seg, 11, from, piece, link);
  else k_walk8bm<FMAX, false, true><<<(n + 255) / 256, 256>>>(w, n, D, window, cap, key, pos, pfx, a, ca, 0xffffffffu, fp, seg, 11, from, piece, link);
}
static void launch_walk4(u32 D, const u64 *w, u32 n, u32 window, u32 cap, const u32 *key, const u32 *pos, const u64 *pfx,
                         uint4 * out, u8 *cnt, u32 from, u32 piece)
{
  k_walk<FMAX, false, false, true><<<(n + 255) / 256, 256>>>(w, n, 4, D, window, 0xffffffffu, cap, key, pos, pfx,
                                                             out, cnt, 0xffffffffu, nullptr, nullptr, nullptr, 0, 0, from, piece);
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
// one thread a sorted index: the longest match among the D nearest earlier positions with the
// same first mml bytes, inside the window; len | offset << 8 (lengths capped at GZL_CAP).
// A block reads 16 bytes at each of its positions, and of the D before them, once for all that
// compare with them: only those the same through all 16 are read again, still the nearest first.
// (v0.19.27.  MEASURED at 16 neighbours, one H100: 90 ms a GiB; 124 with a pass that put 8 bytes a
// position in the card's memory first, and all else read as it was needed.)
constexpr u32 CAND_BLOCK = 256;
template<u32 D>
__global__ void k_cand(const u64 * __restrict__ src, u32 n, u32 mml, u32 window,
                       const u32 * __restrict__ pos, u32 * __restrict__ cand, u32 from, u32 piece)
{
  static_assert(D <= 64);
  __shared__ u32 at[CAND_BLOCK + D];
  __shared__ u64 head[CAND_BLOCK + D], tail[CAND_BLOCK + D];
  const u32 base = blockIdx.x * CAND_BLOCK, t = threadIdx.x, i = base + t;
  for (u32 k = t; k < CAND_BLOCK + D; k += CAND_BLOCK) {
    const u32 j = base + k - D;                  // (before the first of all: past n)
    if (j >= n) continue;
    const u32 q = pos[j];
    at[k] = q; head[k] = ld64a(src, q); tail[k] = ld64a(src, q + 8);       // (past the end: PAD, and no match is as long)
  }
  __syncthreads();
  if (i >= n) return;
  const u32 me = t + D, p = at[me];
  if (p < from) return;          // history: found, not searched
  const u32 end = gzo::piece_end(p, from, piece, n);
  if (p + 8 > end) { cand[p - from] = 0; return; }
  const u32 lim = min(end - p, GZL_CAP);
  const u64 first = head[me], second = tail[me], mask = gzo::kmask(mml);
  u32 best = 0, boff = 0;
  u64 same = 0;                                  // those that agree in all 16, by how near
  for (u32 d = 1; d <= min(i, D); ++d) {
    const u32 off = p - at[me - d];
    const u64 x = first ^ head[me - d], y = second ^ tail[me - d], diff = x ? x : y;
    if ((x & mask) || off > window) break;
    const u32 l = min(diff ? (x ? 0u : 8u) + (((u32)__ffsll((long long)diff) - 1) >> 3) : 16u, lim);
    if (l > best) { best = l; boff = off; }
    if (best == lim) break;
    if (!diff) same |= 1ull << (d - 1);
  }
  u64 check = 0;                                 // the 8 bytes a longer match than the best ends on
  for (; same && best < lim; same &= same - 1) {
    const u32 q = at[me - __ffsll((long long)same)];
    if (best > 16 && ld64a(src, q + best - 7) != check) continue;
    const u32 l = 16 + dmlen64(src, p + 16, q + 16, lim - 16);
    if (l > best) { best = l; boff = p - q; check = ld64a(src, p + best - 7); }
  }
  cand[p - from] = best ? best | boff << 8 : 0;
}
// The depths there are (plan_for)
template<u32... Ds, class F> static void at_depth(u32 D, F f) { ((D == Ds ? f(std::integral_constant<u32, Ds>{}) : void()), ...); }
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
#include "gzlv_rows.h"

// ============================================================ the host side
namespace {

enum Family { FAM_NONE = 0, FAM_LAZY = 1, FAM_OPT = 2 };
static const u32 BLK = 128u << 10;
static constexpr size_t VIEW = 2 * sizeof(size_t) + 2 * sizeof(u32);   // a frame's dat, drow, dnf, dnh
static const size_t MIN_GPU_FRAME = 64u << 10;   // below: stock ZSTD_compress2 (the card's setup outweighs it)

// The optimal family's segments: their bytes, and how far past one its last match may end.
static constexpr u32 OPT_SEGMENT = 8192, OPT_HALO = 256;
// The sample its prices settle on: so many bytes in every so many.  It is parsed up to fifteen times,
// at two states where the level keeps as many: a pass takes 1/16 of one over everything.
static constexpr u32 OPT_SAMPLE = 1024, OPT_EVERY = 16384;

// What each level runs.  The lazy family's depth D (neighbours walked) and rule follow the
// prototypes' sweeps against stock zstd at each level (E2, 16 MiB frames, text and binary);
// the optimal family's are its depth (as many neighbours by 8 bytes as by 4) and its states.
struct Plan {
  Family fam = FAM_NONE;
  // lazy
  // S: 4 KiB segments, one thread each.  16 KiB (the prototypes') left the card mostly idle
  // on a batch of 4 (4,096 threads): MEASURED, one H100, 1 GiB of a tar of system files,
  // -9 at batch 4, 0.71 s of parse at 16 KiB, 0.39 at 4, 0.34 at 2; the ratio moved
  // 0.01% at 4 and 0.06% at 2.
  u32 D = 0, lazy = 0, mml = 4, S = 4096, halo = 1024;
  // optimal
  int k8 = 0, k4 = 0;      // neighbours walked in the search on 8 bytes, and on 4
  int states = 1;          // ways kept at a position (k_parse)
  bool fine = false;       // --max on the cards alone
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
  if (level <= GZLV_LAZY_LEVEL_MAX) {
    p.fam = FAM_LAZY;
    static const u32 depth[] = { /*4*/ 2, 4, 6, 8, 12, 16, 24, 32, 64 };
    static const u32 rule[]  = { /*4*/ 1, 1, 1, 2, 2,  2,  2,  2,  2 };
    p.D = depth[level - 4]; p.lazy = rule[level - 4];
    p.mml = p.cp.minMatch < 4 ? 4 : p.cp.minMatch > 6 ? 6 : p.cp.minMatch;
  } else {
    // -13 to -15 since v0.19.19 (the lazy parse before: 2.5% larger on 2 GB of system files,
    // 29 to 45% on genes, in 0.3 of the card's time).  Half of a frame's time is
    // its two whole parses, so a shallower search saves little: MEASURED, 512 MiB, one H100,
    // ms: the searches 191 at 8 and 8 neighbours, 219 at 32 and 32, 268 at 128 and 64, 324 at
    // 256 and 256; the samples 207; the parses 497 at one state, 675 at two.
    p.fam = FAM_OPT;
    static const int k8[] = { /*13*/ 32, 64, 128, 128, 256, 512, 1024, 1024, 2048, 4096 };
    static const int k4[] = { /*13*/ 32, 64,  64,  64, 256, 256,  256,  256,  256, 1024 };
    static const int states[] = { /*13*/ 1, 1, 1, 2, 2, 2, 4, 4, 4, 8 };
    p.k8 = k8[level - 13]; p.k4 = k4[level - 13]; p.states = states[level - 13];
    p.S = p.states == 1 ? OPT_SEGMENT / 2 : OPT_SEGMENT;   // MEASURED: 0.86 of the time at one state, no less at two
    if (const int deep = level == 22 ? g_deep.load(std::memory_order_relaxed) : 0) {
      p.k8 = p.k4 = DEEP_K;
      if (deep == GZLV_MAX_CARDS) { p.fine = true; p.S = 2 * OPT_SEGMENT; } else p.deep = true;
    }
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
  u32 R = 262144, segPerRegion = 0, nreg = 0, cells = 0;
  u32 tile = 0;  // zero: the ordinary batch parse. Otherwise one frame at a time.
  size_t listBytes = 0, countBytes = 0, h3Bytes = 0;
  size_t traceRoom = 0, traceBytes = 0;         // bytes for the way back of the segments of a launch; if it has its own
  bool traceInPack = false;                     // or in dpack; or else in the sort buffers
  size_t deepBytes = 0, deepScan = 0;   // --max: a tile's candidates packed, their offsets; the scan's room
  size_t sortBytes = 0, scanBytes = 0, scanTBytes = 0;
  size_t device = 0, pinned = 0;
  // the frames' writing on the card (gzlv_encode.h), in the parse's buffers
  gzle::Room room;
  gzle::AgainRoom again;
  size_t spanBytes = 0;
  // The frames to be written again: in the sort buffers, or where the candidates were, if that is more.
  size_t again_bytes(bool lazy) const { return std::max(16 * spos, lazy ? B * fpos * 4 : listBytes); }
};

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
  z.S = p.S;
  z.segMax = (u32)((z.fpos + z.S - 1) / z.S);
  z.nsegMax = (u32)(B * z.segMax);
  const size_t F = z.fpos, A = z.spos;
  if (tileBytes) {
    if (p.fam != FAM_OPT || tileBytes < z.R) return false;
    // Each region owns all its price statistics in both passes.
    // And --max's areas: of 2 MiB at least, then.
    const size_t whole = p.fine ? (size_t)gzo::AREA : z.R;
    z.tile = (u32)std::min(F, std::max(whole, tileBytes / whole * whole));
  }
  size_t d = hist + B * z.fstride + B * VIEW;     // dsrc, dat and the rest
  d += 4 * A * 4;                                 // sort pairs, or positions and ranks for two keys
  if (p.fam == FAM_LAZY) {
    z.maxPer = (z.S + p.halo) / 4 + 4;            // every sequence covers 4 bytes or more
    d += B * F * 4;                                // candidates
  } else {
    z.maxPer = (z.S + OPT_HALO + 2) / 3 + 4;      // every sequence covers 3 bytes or more
    z.segPerRegion = z.R / z.S;
    z.nreg = (z.segMax + z.segPerRegion - 1) / z.segPerRegion;
    z.countBytes = z.tile ? z.tile : B * F;
    z.listBytes = z.countBytes * gzo::ROW * sizeof(uint4);
    if (z.tile) {
      // Before the first tile the list slab holds two full-frame radix keys
      // or the HC3 gather. All three uses are disjoint in stream order.
      z.listBytes = std::max(z.listBytes, A * sizeof(u64));
    } else {
      d += A * 8 + A * 4;                          // prefixes, one bm=11 fingerprint
    }
    if (p.cp.minMatch == 3) z.h3Bytes = (z.tile ? 1 : B) * F * sizeof(gzo::Match);
    d += z.listBytes + z.countBytes + z.h3Bytes;
    d += (size_t)B * z.nreg * (256 * 4 + gzo::STARTS * (gzo::STATS * 4 + 2 * sizeof(gzo::Price) + 4));   // histograms; statistics, prices, the best
    if (p.fine) {
      z.cells = (u32)((F + gzo::AREA - 1) / gzo::AREA) * (gzo::AREA / gzo::CELL);   // whole areas: no two frames share one
      d += B * (size_t)z.cells * (gzo::STATS * 4 + 2 * sizeof(gzo::Price) + 2 + 3 * 4);
    }
    d += (size_t)z.nsegMax * (4 + 12 + 4 + 4);                 // ends, their repeat offsets and literals, starts
    if (!p.deep) {
      // The parse's way back, for the segments of one launch.  It goes where the sorts were, or
      // where the sequences are packed after it, if either holds segments enough to keep a card
      // busy (an H100: 4096).  In tiles the sorts' positions are in use, and the card is short of
      // memory before it is short of work.
      const u32 most = z.S + OPT_HALO;
      const size_t each = 4 * (p.fine ? (size_t)(most + 1) * 8 : p.states == 1 ? gzo::one::trace_words(most) : p.states == 2 ? gzo::multi::trace_words<2>(most)
                               : p.states == 4 ? gzo::multi::trace_words<4>(most) : gzo::multi::trace_words<8>(most));
      // (A thread block's at least: gzo::one::PACK, of one state or more.)
      const size_t all = z.tile ? z.tile / z.S : z.nsegMax, enough = each * std::clamp<size_t>(all, gzo::one::PACK, z.tile ? 1024 : 4096);
      const size_t sorts = z.tile ? 0 : 16 * A, packed = (size_t)z.nsegMax * z.maxPer * sizeof(gzo::Seq);
      if (sorts >= enough) z.traceRoom = sorts;
      else if (packed >= enough) { z.traceRoom = packed; z.traceInPack = true; }
      else { z.traceRoom = z.traceBytes = enough; d += z.traceBytes; }
    }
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
  d += 2 * offsets;                            // counts and offsets
  // The writing's own: a span a segment and one more a frame, then five words a frame,
  // and what gzlv_rows.h finds in each cell.  Its
  // bytes go in the sort buffers (16 F) and its sequences (8 + 6 bytes each) in the
  // candidates: 4 F a frame at the lazy levels, whose matches cover 4 bytes or more; 5 F at
  // the others, of 3 or more, from lists of 48 F a frame, or 8 F in all when tiled.
  static_assert(BLK == gzle::Block);
  z.spanBytes = B * ((size_t)(z.segMax + 1) * sizeof(gzle::Span) + 5 * 4
                     + (size_t)gzle::cells_of(z.segMax, z.S) * sizeof(gzle::Found));
  d += z.spanBytes;
  z.room.steps = (u32)((F + gzle::Step - 1) / gzle::Step);
  z.room.blocks = 2 * z.room.steps;
  z.room.stride = z.room.bytes();
  z.room.seqStride = (p.fam == FAM_LAZY ? 4 : 5) * F;
  z.room.seqCap = (u32)(z.room.seqStride / 14);
  const size_t seqRoom = (p.fam == FAM_LAZY ? B * F * 4 : z.listBytes) / z.room.seqStride;
  z.room.waveFrames = maxChunk < MIN_GPU_FRAME ? 0 : (u32)std::min({ B, 16 * A / z.room.stride, seqRoom, (size_t)1024 });
  // One to be written again takes 14 F.
  z.again.size(F, z.S, z.segMax);
  z.again.room.waveFrames = (u32)std::min<size_t>(B, z.again_bytes(p.fam == FAM_LAZY) / z.again.stride);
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
  u32 window = 0, minMatch = 4, lencap = 0, wlog = 0;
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
  uint4 * dlist = nullptr; gzo::Match * dh3 = nullptr;   // optimal: rows of candidates
  u8 * dcnt = nullptr;
  // --max on the cards (parse_max): per cell its counters, prices, the best of those, and its
  // block; per 128 KiB how many blocks and bits, and the fewest bits yet
  u32 * dcell = nullptr, * dblocks = nullptr; uint16_t * dcut = nullptr;
  gzo::Price * dfine = nullptr, * dkept = nullptr; float * dbits = nullptr, * dlowc = nullptr;
  u32 * dhist = nullptr, * dcol = nullptr; gzo::Price * dprices = nullptr, * dbest = nullptr; float * dlow = nullptr;
  u32 * dend = nullptr, * drep = nullptr, * dstart = nullptr, * dlits = nullptr, * dtrace = nullptr;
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
    gzdeep::Baseline baseline;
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

// parse_regions for --max on the cards alone: `a` as it has it, `count` segments, `room` for the
// way back.  -22's two passes first, from each region's best start; then MAX_WIDE passes at eight
// states, each at the prices the last one's blocks came to, every other one without the blend, and
// every fourth again from the best yet; then the last pass, at the prices kept.  Its cuts are the
// writer's too (dcut).
//
// BOTH WAYS OF COMPARING.  The middle four passes compare the ways to a position by price_growth
// (gzlv_parse.h), the others by what they cost.  Neither is the better on all data: MEASURED, 4 MiB each,
// eight passes with it against eight without: records 0.4% smaller, a sales CSV 0.3%, a hex dump 5 times,
// and a ramp of floats 2.2 times larger.  The kept prices say which they were made for, so each 128 KiB
// has its better one.  The three fours against two without it (v0.19.26): those 0.4%, 0.3%, 5 times, the
// ramp 5% and a log 0.1% smaller; system files 0.04%.
//
// WHAT IS KEPT, of each 128 KiB, is the prices that WENT IN to its cheapest parse, not those that
// came out of it: the last pass is then the best one again, not a step past it.
//
// NOT FROM MORE STARTS.  MEASURED: from the four of starts[] too, ten passes more, 32 MiB of system
// files and ten of regular data were 0.02 to 0.06% smaller, and files spliced of unlike rows, text
// and noise (tool_gpu_rows_fuzz_gen.cpp) 0.4% larger: what is kept is chosen before gzlv_rows.h
// has seen the frame, so a wider choice there is not a better one.  As it is, 144 such files are
// 1% smaller than -22's together, and 7 of them more than 0.2% larger, by up to 1.1%.
static constexpr int MAX_WIDE = 12;
static constexpr float MAX_BLEND = 0.1f;         // of the area's average block (gzdeep.h's)
static constexpr u32 MAX_LAUNCH = 2048;          // segments: a launch is to stay short on any card
static void parse_max(gzlv_ctx & x, gzo::ParseArgs a, u32 nb, u32 fi, u32 first, u32 end, u32 count)
{
  using namespace gzo;
  const Sizes & z = x.z;
  constexpr u32 SPAN = CELL * CELLS;
  static_assert(SPAN * 2 == 262144);             // a region's prices are of two (k_cell_prices, Sizes::R)
  const size_t base = (size_t)fi * z.segMax;
  // From the tile's first 128 KiB on: to its end, or all of the batch's.
  const u32 g0 = first / SPAN, groups = nb > 1 ? nb * (z.cells / CELLS) : (end + SPAN - 1) / SPAN - g0;
  const u32 ncells = groups * CELLS;
  const size_t cell0 = (size_t)g0 * CELLS;
  u32 * const cells = x.dcell + cell0 * STATS, * const blocks = x.dblocks + g0;
  float * const bits = x.dbits + g0, * const low = x.dlowc + g0;
  uint16_t * const cut = x.dcut + (size_t)fi * z.cells + cell0;   // each frame's: the writer comes later
  a.cellsPerFrame = z.cells; a.collect = x.dcell;
  const auto from_cells = [&](const Price * p) { a.prices = p; a.priceSpan = CELL; a.pricesPerFrame = z.cells; };
  const u32 room = (u32)std::min<size_t>(z.traceRoom / ((z.S + OPT_HALO + 1) * 8 * 4), MAX_LAUNCH);    // (at eight states)
  const auto pass = [&](u32 k) {
    CK(cudaMemsetAsync(cells, 0, (size_t)ncells * STATS * 4, cudaStreamPerThread));
    if (k > 2) parse_fine<8>(a, count, room); else parse_fine<2>(a, count, MAX_LAUNCH);
    k_cell_sums<<<groups, 384>>>(cells);
    k_cell_cuts<<<groups, 256>>>(cells, cut, blocks, bits);
  };
  const auto price = [&](bool region, float blend, bool growth) {   // from the pass just made, for the next
    k_cell_prices<<<ncells, 64>>>(region, blend, growth, cells, cut, blocks, groups, x.dfine + cell0);
    from_cells(x.dfine);
  };
  const auto wide = [&](float blend, bool growth) {
    pass(8);
    k_keep<<<groups, 256>>>(bits, low, a.prices + cell0, x.dkept + cell0);
    price(false, blend, growth);
  };
  CK(cudaMemsetAsync(low, 0x7f, (size_t)groups * 4, cudaStreamPerThread));   // 3e38: none yet
  a.prices = x.dbest; a.priceSpan = z.R; a.pricesPerFrame = z.nreg;
  pass(2);
  price(true, 0, false);
  wide(0, false);
  for (int i = 0; i < MAX_WIDE; ++i) {
    if (i % 4 == 0) from_cells(x.dkept);
    wide(i & 1 ? 0 : MAX_BLEND, i / 4 == 1);
  }
  from_cells(x.dkept);
  a.start = x.dstart + base; a.seqs = x.dseqs + base * z.maxPer; a.counts = x.dcounts + base;
  pass(8);
  CK(cudaGetLastError());
}

// Run the passes on a batch, or on whole price regions of a single frame.
// Segment numbers, match distances, repcodes and the source stay frame-relative.
// In tiled mode only the final sequences, counts and starts survive to the next
// frame, so index those three outputs at the frame's original batch offset.
// Candidate rows stay within the tile. The source and the preceding segment's handoff
// remain available across tile boundaries.
static void parse_regions(gzlv_ctx & x, u32 nb, u32 fi, u32 first, u32 end)
{
  using namespace gzo;
  const Sizes & z = x.z;
  const u32 seg0 = first / z.S, segs = (end - first + z.S - 1) / z.S;
  const u32 reg0 = first / z.R, nreg = nb * ((end + z.R - 1) / z.R - reg0);
  const size_t base = (size_t)fi * z.segMax;
  const u32 K = (u32)x.p.states;
  ParseArgs a{};
  a.src = x.dsrc; a.at = x.dat + fi; a.nf = x.dnf + fi; a.nh = x.dnh + fi;
  a.rows = x.dlist; a.h3 = x.dh3; a.row = z.tile ? nullptr : x.drow + fi; a.listBase = first;
  a.S = z.S; a.H = OPT_HALO; a.segPerFrame = z.segMax; a.nseg = nb * z.segMax; a.maxPer = z.maxPer; a.window = x.window;
  a.segPerRegion = z.segPerRegion; a.regPerFrame = z.nreg; a.prices = x.dprices; a.upto = seg0 + segs;
  a.trace = x.dtrace ? x.dtrace : z.traceInPack ? (u32 *)x.dpack : x.dkey;   // the sorts are done; k_pack comes after
  // A tile's regions are some of the frame's: those of each set, `regs` apart, from reg0 on.
  Sets sets{};
  sets.regs = a.regPerSet = nb * z.nreg; sets.nreg = nreg;
  for (const Start & from : starts)
    if (K > 1 || from.lit) sets.s[sets.n++] = from;       // (one state: 0.03% at most, for 6% more time)
  const u32 tried = sets.n;
  u32 * const col = x.dcol + (size_t)reg0 * STATS;
  const auto pass = [&](u32 k) {
    CK(cudaMemset2DAsync(col, (size_t)sets.regs * STATS * 4, 0, (size_t)nreg * STATS * 4, sets.n, cudaStreamPerThread));
    parse_pass((int)k, a, sets.n, nb, segs, z.traceRoom);
  };
  const auto price = [&](Price * best) {
    k_prices<<<(sets.n * nreg + 31) / 32, 32>>>(sets, col, x.dprices + reg0, best, best ? x.dlow + reg0 : nullptr);
  };
  a.collect = x.dcol;
  CK(cudaMemset2DAsync(x.dlow + reg0, (size_t)sets.regs * 4, 0x7f, (size_t)nreg * 4, tried, cudaStreamPerThread));   // 3e38
  a.first = seg0; a.part = OPT_SAMPLE; a.stride = OPT_EVERY / z.S;
  k_start<<<(tried * nreg + 31) / 32, 32>>>(sets, x.dhist + (size_t)reg0 * 256, x.dprices + reg0);
  for (int i = 0; i < sets.s[0].passes; ++i) {
    while (sets.s[sets.n - 1].passes <= i) --sets.n;      // (they are in order of their passes)
    for (u32 t = 0; t < sets.n; ++t) sets.power[t] = i < sets.s[t].sharp ? 1.3f : 1.f;
    pass(std::min(K, 2u));
    price(x.dbest + reg0);
  }
  sets.n = tried;
  k_choose<<<(nreg + 31) / 32, 32>>>(sets, x.dbest + reg0, x.dlow + reg0);
  sets.n = 1; sets.power[0] = 1;
  a.prices = x.dbest; a.part = z.S; a.stride = 1; a.end = x.dend; a.rep = x.drep; a.lits = x.dlits;
  if (x.p.fine) { parse_max(x, a, nb, fi, first, end, nb * segs); return; }
  pass(K >= 4 ? 2 : 1);
  price(nullptr);
  a.prices = x.dprices;
  a.collect = nullptr; a.start = x.dstart + base; a.seqs = x.dseqs + base * z.maxPer; a.counts = x.dcounts + base;
  parse_pass((int)K, a, 1, nb, segs, z.traceRoom);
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
    k_hc3<<<G, 256>>>(w, n, x.window, x.lencap, pos.Current(), pfx, x.dh3, h);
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
  k_deep_count<<<G, 256>>>(count, x.dlist, h3, x.dcofs);
  CK(cudaGetLastError());
  size_t sb = x.z.deepScan;
  CK(cub::DeviceScan::ExclusiveSum(x.dcscan, sb, x.dcofs, x.dcofs, (int)(count + 1)));
  k_deep_pack<<<G, 256>>>(count, x.dlist, h3, x.dcofs, x.dpackc);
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
      k_walk<FMAX, false, false, false, true><<<G, 256>>>(w, n, 8, (u32)x.p.k8, x.window, 0xffffffffu, x.lencap,
          nullptr, o8.pos, nullptr, x.dlist, x.dcnt, 0xffffffffu, nullptr, nullptr, o8.rank, h + first, count);
      k_walk<FMAX, false, false, true, true><<<G, 256>>>(w, n, 4, (u32)x.p.k4, x.window, 0xffffffffu, x.lencap,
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

// The optimal family's batch: the searches, a group of frames at a time, then the parse of them all.
static void parse_opt(gzlv_ctx & x, u32 nb)
{
  using namespace gzo;
  const Sizes & z = x.z;
  const u32 nreg = z.nreg;
  CK(cudaMemsetAsync(x.dhist, 0, (size_t)nb * nreg * 256 * 4, cudaStreamPerThread));
  for (size_t gi = 0; gi + 1 < x.groups.size(); ++gi) {
    const Search q = search_of(x, gi);
    const u32 fi = q.first, n = q.n, h = q.h, G = (n + 255) / 256;
    if (n == 0) continue;   // a frame the CPU writes: its segments return empty
    const u64 * w = q.w;
    uint4 * list = x.dlist + x.hrow[fi] * ROW;
    u8 *cnt = x.dcnt + x.hrow[fi];
    k_keys<<<G, 256>>>(w, n, 8, x.dkey, x.dpos);
    CK(cudaGetLastError());
    CK(cub::DeviceRadixSort::SortPairs(x.dtemp, x.z.sortBytes, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n));
    // the k=8 walk, its neighbours' fingerprints first
    k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx, nullptr, x.dfp, true);   // its fingerprint here
    // The sorted keys/positions are in the second pair. The inputs are dead
    // until k=4 regenerates them, after the walk on this same stream.
    k_segflag<<<G, 256>>>(n, x.dkey2, x.dpfx, x.dkey);
    size_t st = z.scanTBytes;
    CK(cudaGetLastError());
    CK(cub::DeviceScan::InclusiveScan(x.dscant, st, x.dkey, x.dpos, MaxU32(), (int)n));
    const bool links = x.p.k8 >= LINKS_FROM;
    if (links) k_links<<<G, 256>>>(n, x.dkey2, x.dpos2, x.dkey);      // (the scan has read what was there)
    launch_walk8(x.p.k8, w, n, x.window, x.lencap, x.dkey2, x.dpos2, x.dpfx, list, cnt, x.dfp, x.dpos, h, q.piece, links ? x.dkey : nullptr);
    k_keys<<<G, 256>>>(w, n, 4, x.dkey, x.dpos);
    size_t sb = z.sortBytes;
    CK(cudaGetLastError());
    CK(cub::DeviceRadixSort::SortPairs(x.dtemp, sb, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n));
    k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx);
    launch_walk4(x.p.k4, w, n, x.window, x.lencap, x.dkey2, x.dpos2, x.dpfx, list, cnt, h, q.piece);
    if (x.minMatch == 3) {   // h3=3: the 24-bit sort
      k_keys<<<G, 256>>>(w, n, 3, x.dkey, x.dpos);
      size_t tmp = z.sortBytes;
      CK(cudaGetLastError());
      CK(cub::DeviceRadixSort::SortPairs(x.dtemp, tmp, x.dkey, x.dkey2, x.dpos, x.dpos2, (int)n, 0, 24));
      k_gather<<<G, 256>>>(w, n, x.dpos2, x.dpfx);
      k_hc3<<<G, 256>>>(w, n, x.window, x.lencap, x.dpos2, x.dpfx, x.dh3 + x.hrow[fi], h, q.piece);
    }
    for (u32 f = fi; f < q.end; ++f)
      if (x.hnf[f])
        k_hist_reg<<<dim3(8, nreg), 256>>>((const u8 *)w + x.hnh[f], x.hnf[f] - x.hnh[f], z.R, x.dhist + (size_t)f * nreg * 256);
  }
  CK(cudaMemsetAsync(x.dcounts + (size_t)nb * z.segMax, 0, 4, cudaStreamPerThread));
  parse_regions(x, nb, 0, 0, z.segMax * z.S);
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
    gzl::at_depth<2, 4, 6, 8, 12, 16, 24, 32, 64>(x.p.D, [&](auto D) {
      gzl::k_cand<decltype(D)::value><<<(n + gzl::CAND_BLOCK - 1) / gzl::CAND_BLOCK, gzl::CAND_BLOCK>>>(w, n, x.p.mml, x.window, x.dpos2, x.dcand + x.hrow[q.first], h, q.piece);
    });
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
// segment no sequence may be coded against a starting value (but in the one that opens the
// output, where the slots do hold them: write_view's `first`):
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
// A piece whose matches are all at one distance or two never has the filter's three: they become
// literals, or every offset is written in full.  So open it with three short copies at distances
// of their own (v0.19.18), some 15 bytes, and all that follow may repeat.  `out`: v with them in
// front of block `begin`, whose first byte is s. The distances are those of the first sequences
// and their multiples, or the nearest that will do. `h` bytes before s may be copied from.
// False: no three.
static bool opening(const ZSTD_Sequence * v, size_t count, const u8 * s, size_t h, size_t window,
                    std::vector<ZSTD_Sequence> & out, size_t begin = 0)
{
  constexpr size_t FIRST = 6, TIMES = 8, LOOK = 1024, LONG = 16, NEAR = 32768;
  out.clear();
  size_t off[FIRST * TIMES], got = 0, block = 0, end = begin;
  for (; end < count && (v[end].offset || v[end].matchLength); ++end) block += (size_t)v[end].litLength + v[end].matchLength;
  if (end == count) return false;
  block += v[end].litLength;
  for (size_t j = begin; j < count && j - begin < 256 && got < FIRST; ++j)
    if (v[j].offset && std::find(off, off + got, (size_t)v[j].offset) == off + got) off[got++] = v[j].offset;
  for (size_t j = 0, own = got; j < own; ++j)
    for (size_t k = 2; k <= TIMES; ++k)
      if (std::find(off, off + got, k * off[j]) == off + got) off[got++] = k * off[j];
  ZSTD_Sequence opener[3];
  size_t made = 0;
  size_t r[3] = {1, 4, 8}, p = 0, from = 0;      // as filter's: what may not come yet
  const size_t limit = std::min(block, LOOK);
  while (made < 3 && p + 3 * (3 - made) <= limit) {
    const size_t copyEnd = limit - 3 * (2 - made);
    size_t best = 0, len = 2;
    const auto look = [&](size_t o) {
      if (o > window || o > h + p || o == r[0] || o == r[1] || o == r[2] || o + 1 == r[0]) return;
      size_t l = 0;
      while (l < LONG && p + l < copyEnd && s[p + l] == *(s + p + l - o)) ++l;
      if (l > len) { len = l; best = o; }
    };
    for (size_t j = 0; j < got; ++j) look(off[j]);
    const size_t near = std::min({NEAR, window, h + p});
    if (!best && near >= 2) {
      const u8 * const here = s + p, * const lo = here - near;
      const u8 * hi = here - 1;
      while (!best && hi > lo) {
        const u8 * hit = (const u8 *)memrchr(lo, *here, (size_t)(hi - lo));
        if (!hit) break;
        look((size_t)(here - hit));
        hi = hit;
      }
    }
    if (!best) { ++p; continue; }
    opener[made++] = ZSTD_Sequence{ (u32)best, (u32)(p - from), (u32)len, 0 };
    r[2] = r[1]; r[1] = r[0]; r[0] = best;
    from = p += len;
  }
  if (made < 3) return false;
  // Copy the sequence list once, including any preceding blocks and the new opener.
  out.reserve(count + made);
  out.insert(out.end(), v, v + begin);
  out.insert(out.end(), opener, opener + made);
  size_t at = 0; u32 lits = 0;                   // then what is left of v's own from there on
  for (size_t j = begin; j <= end; ++j) {
    const size_t a = std::max(at, from), b = std::max(at + v[j].litLength, from);
    const size_t e = std::max(at + v[j].litLength + v[j].matchLength, from);
    lits += (u32)(b - a);
    at += (size_t)v[j].litLength + v[j].matchLength;
    if (j == end) out.push_back(ZSTD_Sequence{ 0, lits, 0, 0 });
    else if (e - b < 3) lits += (u32)(e - b);
    else { out.push_back(ZSTD_Sequence{ v[j].offset, lits, (u32)(e - b), 0 }); lits = 0; }
  }
  out.insert(out.end(), v + end + 1, v + count);
  return true;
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
    t.baseline = std::move(w.baseline);
    t.done = true;
  }
  t.at.reset(); t.c.reset();
}

// Write checked sequences and verify the result with its history and the repeat offsets
// appropriate to its position. Returns 0 on failure. `dropped` records the last filter's
// lost match bytes even if the writer subsequently uses full offsets.
static size_t write_once(ZSTD_CCtx * cc, int level, int wlog, const std::vector<ZSTD_Sequence> & v,
                         const u8 * s, size_t h, u32 n, void * dst, size_t cap, bool first, size_t & dropped)
{
  dropped = 0;
  // The segment that opens the output's frame needs no filter: the repeat offsets a frame
  // starts with are there.  MEASURED: 4 MiB of floats, each written eight times, have matches
  // at one distance alone, 4, which the filter lets no segment repeat: --max 527,886 bytes,
  // 485,298 without it (zstd --max 486,374).
  const bool one = g_one_frame.load(std::memory_order_relaxed) != 0 && !first;
  size_t r = 0;
  std::vector<bool> plain;
  std::vector<ZSTD_Sequence> fv;
  for (int pass = 0; pass < 4; ++pass) {          // as compress_seqs: until the blocks are as modelled
    const bool resolve = pass < 3;                // the last time every offset in full
    const ZSTD_Sequence * q = v.data(); size_t count = v.size();
    oneframe::Filtered f;
    if (one && resolve) {
      f = oneframe::filter(v.data(), v.size(), fv, n, pass ? &plain : nullptr);
      dropped = f.dropped;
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

// Write n bytes at s with up to h bytes of history. Try three opening distances when
// the repeat offset filter lost matches.
static size_t write_view(ZSTD_CCtx * cc, int level, int wlog, const std::vector<ZSTD_Sequence> & v,
                         const u8 * s, size_t h, u32 n, void * dst, size_t cap, bool first)
{
  // libzstd leaves offset validation to the caller, and the opener reads from the source.
  const size_t window = (size_t)1 << wlog;
  size_t at = 0;
  for (const ZSTD_Sequence & q : v) {
    at += q.litLength;
    if (at > n || q.matchLength > n - at || (q.matchLength && (!q.offset || q.offset > window || q.offset > h + at))) return 0;
    at += q.matchLength;
  }
  if (at != n) return 0;
  size_t dropped, again;
  const size_t r = write_once(cc, level, wlog, v, s, h, n, dst, cap, first, dropped);
  if (first || !g_one_frame.load(std::memory_order_relaxed) || (r && dropped <= 32)) return r;
  try {
    std::vector<ZSTD_Sequence> o;
    std::unique_ptr<u8[]> z;
    const auto try_opening = [&](size_t begin, size_t prefix) -> size_t {
      if (!oneframe::opening(v.data(), v.size(), s + prefix, h + prefix, window, o, begin)) return 0;
      if (!r) return write_once(cc, level, wlog, o, s, h, n, dst, cap, first, again);
      if (!z) z.reset(new u8[r]);
      const size_t t = write_once(cc, level, wlog, o, s, h, n, z.get(), r, first, again);
      if (!t || t >= r) return 0;
      memcpy(dst, z.get(), t);
      return t;
    };
    if (const size_t t = try_opening(0, 0)) return t;
    // Raw and RLE blocks can discard the first opener. A literal-only prefix has no
    // repeat offsets to establish, so also try opening at its first block with matches.
    size_t begin = 0, prefix = 0;
    while (begin < v.size() && !v[begin].matchLength && !v[begin].offset) prefix += v[begin++].litLength;
    if (begin && begin < v.size()) {
      if (const size_t t = try_opening(begin, prefix)) return t;
    }
    return r;
  } catch (const std::bad_alloc &) { return r; }   // the first is whole already
}

// Frame i from its tiles' parses.  0: not to be had, the caller's to write otherwise.
static size_t deep_frame(gzlv_ctx & x, size_t i, void * dst, size_t cap, ZSTD_CCtx * cc, bool first)
{
  if (i >= x.deep.size() || !x.deep[i].at.s) return 0;
  gzlv_ctx::Deep & D = x.deep[i];
  const size_t h = D.at.before;
  const u32 n = x.hlen[i];
  const u8 * s = D.at.s;
  u32 at = 0;
  bool changed = false;
  for (const gzlv_ctx::Tile & t : D.tiles) {
    if (!t.done || t.first != at) return 0;
    changed |= !t.baseline.seqs.empty();
    at += t.count;
  }
  if (at != n) return 0;
  std::vector<ZSTD_Sequence> v;
  const auto write = [&](bool baseline) {
    v.clear();
    for (const gzlv_ctx::Tile & t : D.tiles) {
      if (baseline && !t.baseline.seqs.empty()) deep_sequences(v, t.baseline.seqs, t.baseline.cuts);
      else deep_sequences(v, t.seqs, t.cuts);
    }
    return write_view(cc, x.level, D.at.wlog, v, s, h, n, dst, cap, first && !h);
  };
  if (!changed) return write(false);
  // Blocks share repeat offsets, and a joinable segment may have to write them in full.
  // Compare the two complete encodings using the same history and writer.
  const size_t baseline = write(true);
  if (!baseline) return write(false);
  std::unique_ptr<u8[]> keep(new (std::nothrow) u8[baseline]);
  if (!keep) return baseline;
  memcpy(keep.get(), dst, baseline);
  try {
    const size_t r = write(false);
    if (r && r < baseline) return r;
  } catch (const std::bad_alloc &) {}             // the baseline is already available
  memcpy(dst, keep.get(), baseline);
  return baseline;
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
    u32 parsed = opt ? x.hstart[g] - x.hnh[i] : sg * z.S;   // the segment's start, relative to the frame's payload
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
static size_t long_frame(gzlv_ctx & x, size_t i, void * dst, size_t cap, ZSTD_CCtx * cc, bool first)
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
  return write_view(cc, x.level, f.wlog, v, f.s, f.before, n, dst, cap, first && !f.before);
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
      // the level's window, or the frame where that is larger, as above (v0.19.19: -16 took
      // zstd's 4 MiB of its 16, -17 to -19 took 8).  MEASURED, 2 GB of system files: -16 2.7%
      // smaller and -17 to -19 0.9%, 26% and 13% on a library of GPU code, in the same time.
      x->window = (u32)std::max(F, (size_t)1 << p.cp.windowLog);
      x->wlog = ceil_log2(x->window);
      x->minMatch = p.cp.minMatch == 3 ? 3 : 4;
      x->lencap = 1024;
    }
    if (history) {
      // The one frame's window: every frame's header says it, and no offset passes it.  Just
      // short of 16 MiB where that is the window: an offset, and it plus 3, then fit the 24
      // bits used by the lazy parser's candidates.
      constexpr size_t Small = ((size_t)1 << 24) - 4;
      x->wlog = ceil_log2(window);
      x->window = (u32)(p.fam == FAM_LAZY || window <= Small + 4 ? std::min(window, Small) : window);
    }
    dmalloc(*x, x->dsrc, history + B * z.fstride);
    dmalloc(*x, x->dat, B * VIEW);
    x->drow = x->dat + B; x->dnf = (u32 *)(x->drow + B); x->dnh = x->dnf + B;
    dmalloc(*x, x->dkey, 4 * A * 4);   // one block of four: gzlv_encode_async's bytes go there
    x->dpos = x->dkey + A; x->dkey2 = x->dpos + A; x->dpos2 = x->dkey2 + A;
    if (!z.tile && p.fam == FAM_OPT) dmalloc(*x, x->dpfx, A * 8);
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
      dmalloc(*x, x->dhist, B * z.nreg * 256 * 4); dmalloc(*x, x->dcol, B * z.nreg * gzo::STARTS * gzo::STATS * 4);
      dmalloc(*x, x->dprices, B * z.nreg * gzo::STARTS * sizeof(gzo::Price)); dmalloc(*x, x->dbest, B * z.nreg * gzo::STARTS * sizeof(gzo::Price));
      dmalloc(*x, x->dlow, B * z.nreg * gzo::STARTS * 4);
      if (x->p.fine) {
        const size_t c = B * z.cells;
        dmalloc(*x, x->dcell, c * gzo::STATS * 4); dmalloc(*x, x->dcut, c * 2);
        dmalloc(*x, x->dfine, c * sizeof(gzo::Price)); dmalloc(*x, x->dkept, c * sizeof(gzo::Price));
        dmalloc(*x, x->dblocks, c * 4); dmalloc(*x, x->dbits, c * 4); dmalloc(*x, x->dlowc, c * 4);
      }
      if (z.traceBytes) dmalloc(*x, x->dtrace, z.traceBytes);
      dmalloc(*x, x->dend, (size_t)z.nsegMax * 4); dmalloc(*x, x->drep, (size_t)z.nsegMax * 12);
      dmalloc(*x, x->dstart, (size_t)z.nsegMax * 4); dmalloc(*x, x->dlits, (size_t)z.nsegMax * 4);
      if (!z.tile) {
        dmalloc(*x, x->dfp, A * 4);   // launch_bm8 instantiates Partial=true
        dmalloc(*x, x->dscant, z.scanTBytes);
      }
    }
    dmalloc(*x, x->dseqs, (size_t)z.nsegMax * z.maxPer * sizeof(gzo::Seq));
    dmalloc(*x, x->dpack, (size_t)z.nsegMax * z.maxPer * sizeof(gzo::Seq));
    dmalloc(*x, x->dcounts, ((size_t)z.nsegMax + 1) * 4);
    dmalloc(*x, x->doffs, ((size_t)z.nsegMax + 1) * 4);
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
    // card with 74 GiB held, the loser's launch out of memory growing the context's
    // stack; 2 of 3 rounds it rebuilt 384 MiB on the CPUs, 63-70 s where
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
// bad, block count and whether to write it again, then a list of those (gzlv_encode_more); and
// with what the cells find.
static gzle::Args writer_args(const gzlv_ctx & x)
{
  const Sizes & z = x.z;
  const bool opt = x.p.fam == FAM_OPT;
  gzle::Args a{};
  a.src = x.dsrc; a.word = x.dat; a.nf = x.dnf; a.nh = x.dnh; a.nframes = x.nb;
  a.counts = x.dcounts; a.offs = x.doffs; a.starts = opt ? x.dstart : nullptr;
  a.hits = x.dseqs;
  a.S = z.S; a.segMax = z.segMax; a.maxPer = z.maxPer; a.window = x.window; a.minKeep = opt ? 3 : 4; a.worth = opt ? 0 : 250;
  a.spans = x.dspans;
  if (x.p.fine) { a.cut = x.dcut; a.cells = z.cells; }
  a.bad = (u32 *)(x.dspans + x.batch * (z.segMax + 1)); a.nblk = a.bad + x.batch; a.more = a.nblk + x.batch;
  a.found = (gzle::Found *)(a.more + 2 * x.batch);
  a.room = z.room;
  a.wlog = x.wlog;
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

extern "C" int gzlv_encode_more(gzlv_ctx * x, const unsigned * frames, size_t count,
                                void * d_out_base, size_t out_stride, size_t * d_sizes, cudaStream_t stream)
{
  if (!x || !x->nb || !frames || count > x->nb || !d_out_base || !d_sizes) return (int)cudaErrorInvalidValue;
  if (!count || !x->z.again.room.waveFrames) return 0;
  bool on_parse_stream = false;
  std::vector<u32> list;   // keep the upload source alive through error cleanup
  (void)cudaGetLastError();   // as gzlv_parse_async: only this call's errors from here
  try {
    CK(cudaSetDevice(x->dev));
    list.assign(frames, frames + count);
    for (const u32 f : list) if (f >= x->nb) return (int)cudaErrorInvalidValue;
    CK(cudaEventRecord(x->evIn, stream));
    CK(cudaStreamWaitEvent(cudaStreamPerThread, x->evIn, 0));
    on_parse_stream = true;
    gzle::Args a = writer_args(*x);
    u32 * dlist = a.more + x->batch;
    CK(cudaMemcpyAsync(dlist, list.data(), list.size() * 4, cudaMemcpyHostToDevice, cudaStreamPerThread));
    a.out = (u8 *)d_out_base; a.outStride = out_stride; a.sizes = d_sizes;
    const Sizes & z = x->z;
    const bool lazy = x->p.fam == FAM_LAZY;
    u8 * const room = z.again_bytes(lazy) == 16 * z.spos ? (u8 *)x->dkey : lazy ? (u8 *)x->dcand : (u8 *)x->dlist;
    gzle::encode_again(a, z.again, room, dlist, (u32)count);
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
extern "C" void gzlv_set_deep(int how) { g_deep.store(how, std::memory_order_relaxed); }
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
extern "C" size_t gzlv_write_long(gzlv_ctx * x, size_t i, void * dst, size_t cap, void * zstd_cctx, int first)
{
#if GZLV_HAVE_SEQUENCES
  if (!x || !x->fetched || i >= x->nb || i >= x->looks.size() || !dst || !zstd_cctx || x->p.deep
      || !x->looks[i].s || x->looks[i].m.empty() || x->bad[i] || x->hlen[i] < MIN_GPU_FRAME) return 0;
  try { return long_frame(*x, i, dst, cap, (ZSTD_CCtx *)zstd_cctx, first != 0); }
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
                                   void * zstd_cctx, int verify, int first, int * how)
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
  if (x->p.deep && n >= MIN_GPU_FRAME && (r = deep_frame(*x, i, dst, cap, cc, first != 0))) {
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
