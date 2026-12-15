// gzenc.cu — gzstd's own GPU zstd encoder (v0.18.74), replacing nvCOMP's batched
// compressor on the GPU compress path.  One standard zstd frame per chunk (up to
// 16 MiB): a 2 MiB window, 128 KiB blocks, Huffman literals and FSE sequences
// coded on the card with fresh tables per block, no checksum (gzstd.cpp stamps
// the XXH64 trailer as it did for nvCOMP's frames).  Every frame decodes with
// stock zstd from 1.4.4 on; the bytes do not depend on the card, the stream, or
// the batch.  Developed as experiment E10 outside this tree, where its CPU
// reference path, round-trip tests and golden digests live.
//
// Single-policy batched Zstandard encoder. No runtime tables or allocator.
// Format constants and FSE conventions follow the Zstandard format (RFC 8878).
#include "gzenc.h"
#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace gzenc {
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 Frame = 16u << 20, Window = 2u << 20, Block = 128u << 10;
constexpr u32 Segment = 4096;
constexpr u32 Parts = Block / Segment, MaxSeq = Block / 4;
constexpr u32 Wave = 8, Threads = 128, Local = 2048;
constexpr u32 LongSpan = 1u << 20, HistoryTile = 32768;
constexpr u32 Warps = Threads / 32;
constexpr u32 Rows = 1u << 17, MapWords = 4 * Rows;
static_assert(Warps * Local * sizeof(u32) <= 32768, "shared history budget");
constexpr u32 HufLog = 11, StreamWords = (Block / 4 * HufLog) / 32 + 1;
enum { LL, OF, ML };

HD u32 smaller(u32 a, u32 b) { return a < b ? a : b; }
HD u32 ceilDiv(u32 x, u32 y) { return (x + y - 1) / y; }
HD u32 blocks(u32 n) { return n ? ceilDiv(n, Block) : 1; }
HD u32 mask(u32 n) { return (1u << n) - 1; } // n <= 26
HD u32 high(u32 x) { // x > 0
#ifdef __CUDA_ARCH__
    return 31 - __clz(x);
#else
    return 31 - __builtin_clz(x);
#endif
}
HD void le(u8 *dst, u64 x, u32 bytes) {
    for (u32 i = 0; i < bytes; ++i) dst[i] = u8(x >> (8 * i));
}
HD u64 load8(const u8 *p) {
    // Arbitrary byte alignment, no caller padding.
    u64 x = 0;
    for (u32 i = 0; i < 8; ++i) x |= u64(p[i]) << (i * 8);
    return x;
}
HD u32 equalBytes(u64 diff) {
    if (!diff) return 8;
#ifdef __CUDA_ARCH__
    return (__ffsll((long long)diff) - 1) / 8;
#else
    return __builtin_ctzll(diff) / 8;
#endif
}

// A scalar host invocation has one thread and one lane. Only the *_sync
// operations below require warp-wide participation.
HD u32 tid() {
#ifdef __CUDA_ARCH__
    return threadIdx.x;
#else
    return 0;
#endif
}
#ifdef __CUDA_ARCH__
constexpr u32 Lanes = 32, Workers = Threads;
#else
constexpr u32 Lanes = 1, Workers = 1;
#endif
HD void barrier() {
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
}
HD void syncWarp() {
#ifdef __CUDA_ARCH__
    __syncwarp();
#endif
}
HD void bump(u32 *p) {
#ifdef __CUDA_ARCH__
    atomicAdd(p, 1u);
#else
    ++*p;
#endif
}
HD void copyBytes(u8 *dst, const u8 *src, u32 n) {
    for (u32 i = tid(); i < n; i += Workers) dst[i] = src[i];
}

struct Event {
    u16 pos, before;       // match position and literals already copied, within segment
    u32 len, off;          // match length and wire Offset_Value
};
struct Parse {
    u32 count, literals, tail;
    Event match[Segment / 4]; // min match is 4, including repeat probes
};
struct Symbols {
    u32 value[3][MaxSeq];  // extra value : extra width : code
    u16 step[3][MaxSeq];   // low four bits are the emitted FSE width
};
struct Encoded {
    u8 literals[Block];
    u32 stream[4][StreamWords], seq[Block / 4];
    u8 tree[256], fseHeader[3][128], litHeader[5], seqHeader[4], jumps[6];
    u32 treeSize, fseSize[3], litSize, litHead, seqHead, seqSize;
    u32 streams, streamSize[4], kind, bytes; // bytes includes the block header
};
struct Work { Parse part[Parts]; Encoded out; };
static_assert(sizeof(Symbols) >= Block * sizeof(u32), "one hint per input byte");
static_assert(alignof(Work) <= 4 && alignof(Symbols) <= 4, "scratch alignment");

// The first arena holds the history, then parse records and encoded blocks.
// The second holds per-byte hints, then the symbols for entropy coding.
struct Layout {
    size_t left, stride;
    u32 nblocks;
    HD u8 *slot(void *p, u32 i) const { return (u8 *)p + i * stride; }
    HD Work *work(void *p, u32 i) const { return (Work *)slot(p, i); }
    HD u32 *candidates(void *p, u32 i) const { return (u32 *)(slot(p, i) + left); }
    HD Symbols *symbols(void *p, u32 i) const { return (Symbols *)candidates(p, i); }
};
inline u32 mapWords(u32 n) { return ceilDiv(n, LongSpan) * MapWords; }
inline Layout layout(u32 n) {
    u32 nb = blocks(n);
    size_t maps = size_t(mapWords(n)) * sizeof(u32);
    size_t a = nb * sizeof(Work);
    if (a < maps) a = maps;
    a = (a + 127) & ~size_t(127);
    return {a, a + nb * sizeof(Symbols), nb};
}

HD u32 hash8(u64 x) { return u32((x * 0x9e3779b185ebca87ull) >> 32); }
HD void insert(u32 *p, u32 x) {
#ifdef __CUDA_ARCH__
    atomicMin(p, x);
#else
    if (x < *p) *p = x;
#endif
}
HD u64 word(const u8 *s, u32 p, u32 n) {
#ifdef __CUDA_ARCH__
    // Do not round a load out of the caller's allocation, even at frame edges.
    if (!(uintptr_t(s) & 3) && (p & ~3u) + 12 <= n) {
        const u32 *w = (const u32 *)(s + (p & ~3u));
        u32 a = w[0], b = w[1], c = w[2], k = p * 8;
        return __funnelshift_r(a, b, k) | (u64(__funnelshift_r(b, c, k)) << 32);
    }
#else
    (void)n;
#endif
    return load8(s + p);
}
HD u32 hash4(u64 x) { return u32(x) * 0x9e3779b1u; }
HD void rankHint(u32 &best, u32 p, u32 q, u32 len) {
    u32 rank = (len << 24) | q;
    if (q < p && rank > best) best = rank;
}

// Sample the same 8-byte keys at both ends of a copy regardless of alignment.
// Select an endpoint minimum among the five overlapping four-byte hashes.
HD bool selectedKey(u64 x) {
    u32 edge = smaller(hash4(x), hash4(x >> 32));
    u32 inner = smaller(hash4(x >> 8), hash4(x >> 16));
    return edge < smaller(inner, hash4(x >> 24));
}

// Each hash row holds four quarter-MiB samples. Packing the position above
// the tag makes atomic minimum select the earliest position in each slice.
struct History {
    HD static u32 offset(u32 epoch, u32 h) {
        return epoch * MapWords + 4 * (h >> 15);
    }
    HD static void add(u32 *map, u32 p, u32 h) {
        u32 *row = map + offset(p / LongSpan, h);
        insert(row + ((p >> 18) & 3), (p << 12) | ((h >> 2) & 4095));
    }
#ifdef __CUDA_ARCH__
    using Row = uint4;
#else
    struct Row { u32 x, y, z, w; };
#endif
    HD static Row read(const u32 *ptr) {
#ifdef __CUDA_ARCH__
        // The batch API accepts scratch with just four-byte alignment.
        if (!(uintptr_t(ptr) & 15)) return *reinterpret_cast<const uint4 *>(ptr);
#endif
        return {ptr[0], ptr[1], ptr[2], ptr[3]};
    }
    HD static void considerRow(Row r, u32 epoch, u32 tag, u32 p, u32 age, u32 &best) {
        const u32 entries[4] = {r.x, r.y, r.z, r.w};
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 j = 0; j < 4; ++j) {
            u32 e = entries[j];
            u32 q = epoch * LongSpan + (e >> 12);
            // The entire previous MiB is in range. The other two are
            // clipped on opposite sides. Keep these predicates branchless.
            bool hit = (e != ~0u) & ((e & 4095) == tag);
            if (age == 0) hit &= q < p;
            if (age == 2) hit &= p - q < Window;
            u32 rank = hit ? (q | (8u << 24)) : 0;
            best = best > rank ? best : rank;
        }
    }
    HD static void lookup(const u32 *map, u32 h, u32 p, u32 &best) {
        u32 epoch = p / LongSpan;
        Row a = read(map + offset(epoch, h)), b{}, c{};
        if (epoch) b = read(map + offset(epoch - 1, h));
        if (epoch >= 2) c = read(map + offset(epoch - 2, h));
        u32 tag = (h >> 2) & 4095;
        considerRow(a, epoch, tag, p, 0, best);
        if (epoch) considerRow(b, epoch - 1, tag, p, 1, best);
        if (epoch >= 2) considerRow(c, epoch - 2, tag, p, 2, best);
    }
};

// A warp publishes only the last lane for each local slot. Earlier lanes
// forward the same predecessor a scalar left-to-right scan would see.
// Bits 8..31 carry the distance. A zero distance means the low byte counts
// positions to skip, up to the next hit or the end of the warp group.
HD void findHints(const u8 *src, u32 n, u32 base, const u32 *map,
                  u32 *cand, u32 *local) {
    constexpr u32 bits = 17; // 15-bit position in the 32 KiB tile
    constexpr u32 tag = (1u << bits) - 256;
    u32 lane = tid() % Lanes;
    for (u32 j = lane; j < Local; j += Lanes) local[j] = ~0u;
    syncWarp();
    u32 end = smaller(base + HistoryTile, n);
    for (u32 i = base; i < end; i += Lanes) {
        u32 p = i + lane;
        bool valid = p + 8 <= end;
        u64 x = valid ? word(src, p, n) : 0;
        u32 g = hash8(x), k = hash4(x), key = k >> 21;
        u32 entry = (p << bits) | (k & tag) | (g >> 24);
        u32 prev = local[key];
#ifdef __CUDA_ARCH__
#if __CUDA_ARCH__ >= 700
        u32 peers = __match_any_sync(~0u, key);
#else
        // CUDA architecture lists can include pre-Volta device code or PTX.
        u32 peers = ~0u;
        for (u32 bit = 1; bit < Local; bit <<= 1) {
            u32 set = __ballot_sync(~0u, (key & bit) != 0);
            peers &= (key & bit) ? set : ~set;
        }
#endif
        u32 earlier = peers & ((1u << lane) - 1);
        u32 forwarded = __shfl_sync(~0u, entry, high(earlier | 1));
        if (earlier) prev = forwarded;
        syncWarp();
        if (lane == high(peers)) local[key] = entry;
        syncWarp();
#else
        local[key] = entry;
#endif
        u32 best = 0, diff = prev ^ entry;
        if (!(diff & tag))
            rankHint(best, p, base + (prev >> bits), (diff & 255) ? 4 : 8);
        if (valid && (best >> 24) < 8 && selectedKey(x))
            History::lookup(map, g, p, best);
        u32 d = p - (best & 0xffffff);
        u32 hint = valid && best ? (d << 8) | (best >> 24) : 0;
#ifdef __CUDA_ARCH__
        u32 remaining = __ballot_sync(~0u, hint != 0) >> lane;
        if (!hint) hint = remaining ? __ffs(remaining) - 1 : 32 - lane;
#endif
        if (p < end) cand[p] = hint;
    }
#ifndef __CUDA_ARCH__
    u32 skip = 0;
    for (u32 p = end; p-- > base;) {
        if ((p & 31) == 31 || p + 1 == end) skip = 31 - (p & 31);
        if (cand[p]) skip = 0;
        else cand[p] = ++skip;
    }
#endif
}

HD u32 extend(const u8 *s, u32 p, u32 d, u32 end, u32 len) {
    while (p + len + 8 <= end) {
        u64 diff = word(s, p + len, end) ^ word(s, p + len - d, end);
        if (diff) return len + equalBytes(diff);
        len += 8;
    }
    while (p + len < end && s[p + len] == s[p + len - d]) ++len;
    return len;
}
struct Reps {
    u32 a, b, c; // zero means unknown, never referenced
    HD u32 encode(u32 d, bool hasLit) {
        if (hasLit && d == a) return 1;
        if (d == b) { b = a; a = d; return hasLit ? 2 : 1; }
        u32 v = d == c ? (hasLit ? 3 : 2) : (!hasLit && d + 1 == a ? 3 : d + 3);
        c = b; b = a; a = d;
        return v;
    }
};
HD void parseSegment(const u8 *src, u32 n, u32 base, const u32 *cand, Parse &out) {
    u32 end = smaller(base + Segment, n), anchor = base, p = base;
    u32 count = 0, lits = 0;
    Reps rep{0, 0, 0};
    while (p + 4 <= end) {
        u32 hit = cand[p], d = hit >> 8, len = hit & 255;
        // Like double-fast, try the previous distance after literals and
        // the second distance immediately after a match.
        u32 r = p == anchor ? rep.b : rep.a;
        // Preserve the two cheapest repeat opportunities. Then cross
        // a run of missing hints with one dependent candidate load.
        if (!d && (!rep.a || p >= anchor + 2)) { p += hit; continue; }
        // No hint length is trusted. Schedule the first words for the
        // hint and the independent repeat together, sharing the target.
        if (!(d | r)) { ++p; continue; }
        u32 rl = 0;
        if (p + 8 <= end) {
            u64 target = word(src, p, n);
            u64 repeat = r ? word(src, p - r, n) : 0;
            u64 source = d ? word(src, p - d, n) : 0;
            len = d ? equalBytes(target ^ source) : 0;
            rl = r ? equalBytes(target ^ repeat) : 0;
            if (len == 8) len = extend(src, p, d, end, 8);
            if (rl == 8 && r != d && len < 16) rl = extend(src, p, r, end, 8);
        } else {
            len = d ? extend(src, p, d, end, 0) : 0;
            if (r) rl = extend(src, p, r, end, 0);
        }
        if (len < 4 || (len == 4 && d > 4096 && d != r)) len = 0;
        if (r != d && len < 16 && rl >= 4 && rl + 1 >= len) { len = rl; d = r; }
        if (!len) { ++p; continue; }
        // Look through one or two bytes to recover sampled starts.
        // An unverified hint can only defer a match. On the next loop
        // the parser verifies from byte zero before emitting anything.
        if (len < 16) {
            u32 one = cand[p + 1], two = cand[p + 2];
            u32 jump = (one & 255) == 8 && (one >> 8) && (one >> 8) != d ? 1 : 2;
            u32 look = jump == 1 ? one : two, next = look >> 8;
            if ((look & 255) == 8 && next && next != d &&
                (len <= 6 || (len <= 14 && p + jump + 16 <= end &&
                 equalBytes(word(src, p + jump + 8, n) ^
                            word(src, p + jump + 8 - next, n)) >= len - 6))) {
                p += jump;
                continue;
            }
        }
        while (p > anchor && p > d && src[p - 1] == src[p - 1 - d]) { --p; ++len; }
        out.match[count++] = {u16(p - base), u16(lits), len, rep.encode(d, p != anchor)};
        lits += p - anchor;
        p += len;
        anchor = p;
    }
    out.tail = end - anchor;
    out.literals = lits + out.tail;
    out.count = count;
}

// ---- Small headers. NCount is forward, byte padded, without a stop bit.
// All entropy streams are written low bits first and end in a one bit.
struct HeaderBits {
    u8 *dst;
    u32 bytes, acc, used;
    HD void put(u32 v, u32 n) { // <= 10 bits
        acc |= (v & mask(n)) << used;
        used += n;
        while (used >= 8) { dst[bytes++] = u8(acc); acc >>= 8; used -= 8; }
    }
    HD u32 finish() {
        if (used) dst[bytes++] = u8(acc);
        return bytes;
    }
};

HD int predefined(u32 which, u32 i) {
    // Format, "Default Distributions". -1 consumes a state at the high end.
    if (which == OF) return i >= 24 ? -1 : (i >= 6 && i <= 8 ? 2 : 1);
    if (which == ML) return i >= 46 ? -1 : i == 1 ? 4 : i == 2 ? 3 : (i && i <= 8 ? 2 : 1);
    return i >= 32 ? -1 : i == 0 ? 4 : (i == 1 || i == 25) ? 3 :
           (i <= 12 || (i >= 16 && i <= 26)) ? 2 : 1;
}
struct Fse {
    int norm[53];
    u32 start[53], cursor[53], log, last;
    u8 spread[512];
    u16 next[512];

    // Give rare symbols a cell first. Distribute the remaining cells in
    // proportion to remaining occurrences, reserving one per later symbol.
    HD void normalize(const u32 *hist, u32 n, u32 alphabet, u32 bits) {
        log = bits;
        u32 left = 1u << log, total = n, live = 0;
        for (u32 s = 0; s < alphabet; ++s) {
            norm[s] = 0;
            if (!hist[s]) continue;
            if ((hist[s] << log) <= n) {
                norm[s] = 1;
                --left;
                total -= hist[s];
            } else ++live;
        }
        for (u32 s = 0; s < alphabet; ++s) {
            if (!hist[s] || norm[s]) continue;
            u32 f = (hist[s] * left + total / 2) / total;
            f = smaller(f ? f : 1, left - (--live));
            norm[s] = int(f);
            left -= f;
            total -= hist[s];
        }
    }
    HD u32 describe(u8 *dst) const {
        HeaderBits b{dst, 0, 0, 0};
        b.put(log - 5, 4);
        u32 remaining = (1u << log) + 1;
        for (u32 s = 0; remaining > 1; ) {
            u32 threshold = 1u << high(remaining);
            u32 cut = 2 * threshold - 1 - remaining;
            u32 f = u32(norm[s++]); // custom tables only use nonnegative counts
            u32 x = f + 1;
            if (x >= threshold) x += cut;
            b.put(x, high(remaining) + (x >= cut));
            remaining -= f;
            if (!f) {
                u32 run = 0;
                while (!norm[s]) { ++s; ++run; }
                while (run >= 3) { b.put(3, 2); run -= 3; }
                b.put(run, 2);
            }
        }
        return b.finish();
    }
    HD void build(u32 alphabet) {
        u32 size = 1u << log, limit = size;
        for (u32 s = 0; s < alphabet; ++s)
            if (norm[s] < 0) spread[--limit] = u8(s);
        u32 pos = 0, base = 0, step = size / 2 + size / 8 + 3;
        for (u32 s = 0; s < alphabet; ++s) {
            start[s] = cursor[s] = base;
            if (norm[s] < 0) { norm[s] = 1; ++base; continue; }
            base += norm[s];
            for (int i = 0; i < norm[s]; ++i) {
                spread[pos] = u8(s);
                do { pos = (pos + step) & (size - 1); } while (pos >= limit);
            }
        }
        for (u32 i = 0; i < size; ++i) next[cursor[spread[i]]++] = u16(size + i);
    }
    // States are biased by table size. The first state in a symbol's
    // contiguous range initializes the terminal symbol without emitting bits.
    HD u32 init(u32 s) const { return next[start[s]]; }
    HD u16 encode(u32 &state, u32 s) const {
        u32 f = norm[s], width = log - high(f);
        width -= state < (f << width);
        u16 bits = u16(((state & mask(width)) << 4) | width);
        state = next[start[s] + (state >> width) - f];
        return bits;
    }
    HD u32 setupSeq(u32 which, const u32 *hist, u32 n, u8 *dst, u32 &bytes) {
        u32 alphabet = which == LL ? 36 : which == ML ? 53 : 29;
        bytes = 0;
        for (u32 s = 0; s < alphabet; ++s) {
            if (n > 2 && hist[s] == n) {
                log = 0;
                start[s] = 0; norm[s] = 1; next[0] = 1;
                dst[0] = u8(s); bytes = 1;
                return 1; // RLE
            }
        }
        if (n < (which == OF ? 32u : 64u)) {
            log = which == OF ? 5 : 6;
            for (u32 s = 0; s < alphabet; ++s) norm[s] = predefined(which, s);
            build(alphabet);
            return 0;
        }
        u32 bits = (n >= 1024 ? 9 : n >= 256 ? 8 : 7) - (which == OF);
        normalize(hist, n, alphabet, bits);
        bytes = describe(dst);
        build(alphabet);
        return 2;
    }
};

// ---- Huffman. Sort leaf keys by frequency then byte. Merge two sorted
// queues, record parents, and visit parents before children for depths.
struct Huffman {
    u32 keys[256], nodes[512], parent[512], count[HufLog + 1], first[HufLog + 1];
    u32 code[256], weights[HufLog + 1];
    u8 weight[256];

    HD void sift(u32 i, u32 n) {
        u32 x = keys[i];
        while (i * 2 + 1 < n) {
            u32 j = i * 2 + 1;
            if (j + 1 < n && keys[j + 1] > keys[j]) ++j;
            if (x >= keys[j]) break;
            keys[i] = keys[j]; i = j;
        }
        keys[i] = x;
    }
    HD u32 make(const u32 *hist) { // at least two live bytes
        u32 n = 0, last = 0;
        for (u32 i = 0; i < 256; ++i) {
            code[i] = 0; weight[i] = 0;
            if (hist[i]) { keys[n++] = (hist[i] << 8) | i; last = i; }
        }
        for (u32 i = n / 2; i; ) sift(--i, n);
        for (u32 i = n - 1; i; --i) {
            u32 x = keys[0]; keys[0] = keys[i]; keys[i] = x;
            sift(0, i);
        }
        for (u32 i = 0; i < n; ++i) nodes[i] = keys[i] >> 8;
        u32 leaf = 0, inner = n, root = 2 * n - 2;
        for (u32 k = n; k <= root; ++k) {
            u32 sum = 0;
            for (u32 child = 0; child < 2; ++child) {
                u32 j = leaf < n && (inner == k || nodes[leaf] <= nodes[inner]) ? leaf++ : inner++;
                parent[j] = k;
                sum += nodes[j];
            }
            nodes[k] = sum;
        }
        for (u32 i = 0; i <= HufLog; ++i) count[i] = 0;
        u32 used = 0;
        nodes[root] = 0;
        for (u32 j = root; j; ) {
            --j;
            nodes[j] = nodes[parent[j]] + 1;
            if (j >= n) continue;
            u32 len = smaller(nodes[j], HufLog);
            ++count[len];
            used += 1u << (HufLog - len);
        }
        // Clamping deep leaves overfills the tree. Split one shorter leaf
        // and remove one longest leaf per excess unit of Kraft space.
        while (used > (1u << HufLog)) {
            u32 k = HufLog - 1;
            while (!count[k]) --k;
            --count[k]; count[k + 1] += 2; --count[HufLog]; --used;
        }
        u32 depth = HufLog;
        while (!count[depth]) --depth;
        u32 rank = 0, prefix = 0;
        for (u32 len = depth; len; --len) {
            first[len] = prefix;
            prefix = (prefix + count[len]) >> 1;
            for (u32 j = 0; j < count[len]; ++j) code[keys[rank++] & 255] = len;
        }
        for (u32 s = 0; s <= last; ++s) {
            u32 len = code[s];
            if (!len) continue;
            weight[s] = u8(depth + 1 - len);
            code[s] = (first[len]++ << 4) | len;
        }
        return last; // the highest symbol's weight is implicit
    }
    HD u32 header(u8 *dst, u32 last, Fse &f) {
        // At most 255 weights x 6 bits plus the NCount and stop bit.
        for (u32 i = 0; i <= HufLog; ++i) weights[i] = 0;
        for (u32 i = 0; i < last; ++i) ++weights[weight[i]];
        if (last > 2 && weights[weight[0]] != last) {
            f.normalize(weights, last, HufLog + 1, 6);
            u32 h = f.describe(dst + 1);
            f.build(HufLog + 1);
            HeaderBits bits{dst + 1 + h, 0, 0, 0};
            u32 states[2];
            for (u32 i = last; i; ) {
                --i;
                u32 &state = states[i & 1];
                if (i + 2 >= last) state = f.init(weight[i]);
                else {
                    u16 v = f.encode(state, weight[i]);
                    bits.put(v >> 4, v & 15);
                }
            }
            bits.put(states[1], f.log); bits.put(states[0], f.log);
            bits.put(1, 1);
            h += bits.finish();
            if (h < 128 && (last > 128 || h < (last + 1) / 2)) {
                dst[0] = u8(h);
                return h + 1;
            }
        }
        if (last > 128) return 0; // unrepresentable, send raw literals
        dst[0] = u8(127 + last);
        for (u32 i = 0; i < last; i += 2)
            dst[1 + i / 2] = u8(weight[i] << 4 | (i + 1 < last ? weight[i + 1] : 0));
        return 1 + (last + 1) / 2;
    }
};

// ---- Parallel backward-readable bitstreams. A warp visits a group in
// reverse source order. The scan gives each lane its disjoint bit interval.
// Adjacent intervals may touch the same zeroed word.
HD void mergeWord(u32 *p, u32 v) {
#ifdef __CUDA_ARCH__
    atomicOr(p, v);
#else
    *p |= v;
#endif
}
HD void putAt(u32 *dst, u32 pos, u64 value, u32 width) {
    if (!width) return;
    dst += pos / 32;
    u32 shift = pos & 31;
    u64 lo = value << shift;
    mergeWord(dst, u32(lo));
    if (shift + width > 32) mergeWord(dst + 1, u32(lo >> 32));
    if (shift + width > 64) mergeWord(dst + 2, u32(value >> (64 - shift)));
}
struct WarpBits {
    u32 *dst;
    u32 cap, pos; // bits
    HD void append(u32 a, u32 na, u64 b = 0, u32 nb = 0) {
        u32 width = na + nb, scan = width;
#ifdef __CUDA_ARCH__
        for (u32 step = 1; step < 32; step *= 2) {
            u32 other = __shfl_up_sync(~0u, scan, step);
            if (tid() % 32 >= step) scan += other;
        }
        u32 total = __shfl_sync(~0u, scan, 31);
#else
        u32 total = scan;
#endif
        if (pos + total <= cap) {
            u32 start = pos + scan - width;
            putAt(dst, start, a, na);
            putAt(dst, start + na, b, nb);
        }
        pos += total;
    }
    HD u32 close(u32 value = 0, u32 width = 0) const {
        if (pos + width + 1 > cap) return Block + 1; // force raw block
        if (tid() % Lanes == 0) putAt(dst, pos, value | (1u << width), width + 1);
        return (pos + width + 8) / 8;
    }
};
HD u32 packLiterals(u32 *dst, const u8 *lit, u32 n, const u32 *code) {
    WarpBits bits{dst, StreamWords * 32, 0};
    for (u32 i = 0; i < n; i += Lanes) {
        u32 j = i + tid() % Lanes;
        u32 v = j < n ? code[lit[n - 1 - j]] : 0;
        bits.append(v >> 4, v & 15);
    }
    return bits.close();
}

// The low 'bits' of LL, ML-3 or Offset_Value are exactly the extra bits.
HD u32 symbol(u32 code, u32 bits, u32 value) {
    return ((value & mask(bits)) << 11) | (bits << 6) | code;
}
HD u32 lengthSymbol(u32 v, bool match) {
    u32 base = match ? 32 : 16;
    if (v < base) return v;
    u32 x = v - base;
    if (x < 8) return symbol(base + x / 2, 1, v);
    if (x < 16) return symbol(base + 4 + (x - 8) / 4, 2, v);
    if (x < 32) return symbol(base + 6 + (x - 16) / 8, 3, v);
    if (!match && v < 64) return symbol(24, 4, v);
    if (match && v < 96) return symbol(40 + (v - 64) / 16, 4, v);
    if (match && v < 128) return symbol(42, 5, v);
    u32 b = high(v);
    return symbol((match ? 36 : 19) + b, b, v);
}
// A warp coalesces global accesses around the one serial recurrence.
// No state resets at tile boundaries.
constexpr u32 Tile = 256;
struct FseTile { u8 code[Tile]; u16 emitted[Tile]; };
HD void chain(Fse &f, const u32 *v, u16 *step, u32 n, FseTile &tile) {
    u32 lane = tid() % Lanes, state = 0;
    for (u32 end = n; end; ) {
        u32 len = smaller(end, Tile), start = end - len;
        for (u32 j = lane; j < len; j += Lanes) tile.code[j] = u8(v[start + j] & 63);
        syncWarp();
        if (!lane) {
            u32 j = len;
            if (end == n) {
                state = f.init(tile.code[--j]);
                tile.emitted[j] = 0;
            }
            while (j) {
                --j;
                tile.emitted[j] = f.encode(state, tile.code[j]);
            }
        }
        syncWarp();
        for (u32 j = lane; j < len; j += Lanes) step[start + j] = tile.emitted[j];
        end = start;
    }
    if (!lane) f.last = state & mask(f.log);
}
HD u32 packSequences(u32 *dst, const Symbols &s, u32 n, const Fse *f) {
    WarpBits bits{dst, Block * 8, 0};
    for (u32 k = 0; k < n; k += Lanes) {
        u32 j = k + tid() % Lanes;
        u32 a = 0, na = 0, nb = 0;
        u64 b = 0;
        if (j < n) {
            u32 i = n - 1 - j;
            u32 of = s.step[OF][i], ml = s.step[ML][i], ll = s.step[LL][i];
            a = (of >> 4) | ((ml >> 4) << (of & 15)) |
                ((ll >> 4) << ((of & 15) + (ml & 15)));
            na = (of & 15) + (ml & 15) + (ll & 15);
            ll = s.value[LL][i]; ml = s.value[ML][i]; of = s.value[OF][i];
            u32 l = (ll >> 6) & 31, m = (ml >> 6) & 31;
            b = (ll >> 11) | (u64(ml >> 11) << l) | (u64(of >> 11) << (l + m));
            nb = l + m + ((of >> 6) & 31);
        }
        bits.append(a, na, b, nb);
    }
    u32 shift = f[ML].log + f[OF].log;
    u32 v = f[ML].last | (f[OF].last << f[ML].log) | (f[LL].last << shift);
    return bits.close(v, shift + f[LL].log);
}

struct Scratch {
    u32 litHist[256], hist[3][53], mode[3];
    u32 seqStart[Parts], litStart[Parts], carry[Parts], nseq, nlit;
    Fse table[3];
    FseTile tile[3];
    Huffman huf;
};
static_assert(sizeof(Scratch) <= 32768, "keep within Volta shared memory budget");

HD void offsets(const Parse *part, Scratch &s, u32 nparts) {
    u32 count = 0, literals = 0, pending = 0;
    for (u32 k = 0; k < nparts; ++k) {
        s.seqStart[k] = count; s.litStart[k] = literals; s.carry[k] = pending;
        count += part[k].count;
        literals += part[k].literals;
        pending = (part[k].count ? 0 : pending) + part[k].tail;
    }
    s.nseq = count; s.nlit = literals;
}
// One warp per segment. Its first offset is always explicit, so adding
// pending literals across empty segments cannot change the repeat code.
HD void gather(const u8 *src, u32 n, Work &work, Symbols &sym, Scratch &s) {
    u32 lane = tid() % Lanes;
    for (u32 k = tid() / Lanes; k < ceilDiv(n, Segment); k += Workers / Lanes) {
        const Parse &part = work.part[k];
        const u8 *in = src + k * Segment;
        u8 *lit = work.out.literals + s.litStart[k];
        for (u32 j = lane; j < part.count; j += Lanes) {
            Event m = part.match[j];
            u32 prev = j ? part.match[j - 1].pos + part.match[j - 1].len : 0;
            u32 ll = m.pos - prev;
            for (u32 z = 0; z < ll; ++z) lit[m.before + z] = in[prev + z];
            if (!j) ll += s.carry[k];
            u32 i = s.seqStart[k] + j, of = high(m.off);
            sym.value[LL][i] = lengthSymbol(ll, false);
            sym.value[ML][i] = lengthSymbol(m.len - 3, true);
            sym.value[OF][i] = symbol(of, of, m.off);
            for (u32 c = 0; c < 3; ++c) bump(&s.hist[c][sym.value[c][i] & 63]);
        }
        u32 len = smaller(Segment, n - k * Segment);
        for (u32 j = lane; j < part.tail; j += Lanes)
            lit[part.literals - part.tail + j] = in[len - part.tail + j];
    }
}

HD void planLiterals(Encoded &out, Scratch &s) {
    out.streams = out.treeSize = 0;
    if (s.nlit < 32) return;
    u32 largest = 0;
    for (u32 i = 0; i < 256; ++i)
        if (s.litHist[i] > largest) largest = s.litHist[i];
    if (largest == s.nlit) return;
    u32 last = s.huf.make(s.litHist);
    out.treeSize = s.huf.header(out.tree, last, s.table[0]);
    if (out.treeSize) out.streams = s.nlit < 256 ? 1 : 4;
}
HD u32 literalHeader(Encoded &out, const Scratch &s) {
    u32 n = s.nlit;
    if (out.streams) {
        u32 bytes = out.treeSize + (out.streams == 4 ? 6 : 0);
        for (u32 i = 0; i < out.streams; ++i) {
            bytes += out.streamSize[i];
            if (out.streams == 4 && i < 3) le(out.jumps + 2 * i, out.streamSize[i], 2);
        }
        u32 format = out.streams == 1 ? 0 : n < 1024 ? 1 : n < 16384 ? 2 : 3;
        u32 w = format < 2 ? 10 : format == 2 ? 14 : 18;
        out.litHead = (4 + 2 * w) / 8;
        if (out.litHead + bytes < n + (n < 4096 ? 2 : 3)) {
            le(out.litHeader, 2 | (format << 2) | (n << 4) | (u64(bytes) << (4 + w)), out.litHead);
            return out.litHead + bytes;
        }
    }
    out.streams = out.treeSize = 0;
    bool rle = n > 1 && s.litHist[out.literals[0]] == n;
    out.litHead = n < 32 ? 1 : n < 4096 ? 2 : 3;
    u32 hdr = n < 32 ? n << 3 : (n << 4) | (n < 4096 ? 4 : 12);
    le(out.litHeader, hdr | u32(rle), out.litHead);
    out.litSize = rle ? 1 : n;
    return out.litHead + out.litSize;
}
HD u32 sequenceHeader(Encoded &out, const Scratch &s) {
    u32 n = s.nseq;
    u8 *dst = out.seqHeader;
    if (n < 128) *dst++ = u8(n);
    else if (n < 0x7f00) { *dst++ = u8(128 + (n >> 8)); *dst++ = u8(n); }
    else { *dst++ = 255; le(dst, n - 0x7f00, 2); dst += 2; }
    if (n) *dst++ = u8((s.mode[LL] << 6) | (s.mode[OF] << 4) | (s.mode[ML] << 2));
    out.seqHead = u32(dst - out.seqHeader);
    return out.seqHead + out.fseSize[LL] + out.fseSize[OF] + out.fseSize[ML] + out.seqSize;
}

HD bool constantBlock(const u8 *src, u32 n) {
    if (n < 2) return false;
    bool different = false;
    for (u32 i = tid() + 1; i < n; i += Workers)
        if (src[i] != src[0]) { different = true; break; }
#ifdef __CUDA_ARCH__
    return !__syncthreads_or(different);
#else
    return !different;
#endif
}

// One CTA per zstd block. All barriers are block-uniform. Only table
// construction and the three state recurrences need serial symbol order.
HD void encodeBlock(const u8 *src, u32 n, Work &work, Symbols &sym, Scratch &s) {
    Encoded &out = work.out;
    if (constantBlock(src, n)) {
        if (tid() == 0) { out.kind = 1; out.bytes = 4; }
        return;
    }
    if (tid() == 0) offsets(work.part, s, ceilDiv(n, Segment));
    for (u32 i = tid(); i < 256; i += Workers) s.litHist[i] = 0;
    for (u32 i = tid(); i < 3 * 53; i += Workers) s.hist[i / 53][i % 53] = 0;
    barrier();
    gather(src, n, work, sym, s);
    barrier();
    for (u32 i = tid(); i < s.nlit; i += Workers) bump(&s.litHist[out.literals[i]]);
    barrier();
    if (tid() == 0) planLiterals(out, s);
    barrier();
    // The Huffman weight writer has relinquished table[0].
    for (u32 c = tid() / Lanes; c < 3; c += Workers / Lanes) {
        if (tid() % Lanes == 0) {
            out.fseSize[c] = 0;
            if (s.nseq)
                s.mode[c] = s.table[c].setupSeq(c, s.hist[c], s.nseq, out.fseHeader[c], out.fseSize[c]);
        }
        if (s.nseq) chain(s.table[c], sym.value[c], sym.step[c], s.nseq, s.tile[c]);
    }
    for (u32 i = tid(); i < out.streams * StreamWords; i += Workers)
        out.stream[i / StreamWords][i % StreamWords] = 0;
    if (s.nseq)
        for (u32 i = tid(); i < Block / 4; i += Workers) out.seq[i] = 0;
    barrier();
    for (u32 k = tid() / Lanes; k < out.streams; k += Workers / Lanes) {
        u32 split = ceilDiv(s.nlit, out.streams);
        u32 len = smaller(split, s.nlit - split * k);
        u32 size = packLiterals(out.stream[k], out.literals + k * split, len, s.huf.code);
        if (tid() % Lanes == 0) out.streamSize[k] = size;
    }
    if (tid() / Lanes == 0) {
        u32 size = s.nseq ? packSequences(out.seq, sym, s.nseq, s.table) : 0;
        if (tid() == 0) out.seqSize = size;
    }
    barrier();
    if (tid() == 0) {
        u32 payload = literalHeader(out, s) + sequenceHeader(out, s);
        out.kind = payload < n ? 2 : 0;
        out.bytes = 3 + smaller(payload, n);
    }
}

// ---- Assembly. The stream kernel boundary publishes all block sizes.
// A fixed header handles tiny chunks and the empty frame too.
constexpr u32 FrameHead = 10;
HD void frameHeader(u8 *dst, u32 n) {
    le(dst, 0xfd2fb528u, 4);
    dst[4] = 0x80; // four-byte content size, no dictionary, no checksum
    dst[5] = (21 - 10) << 3;
    le(dst + 6, n, 4);
}
HD void appendBytes(u8 *&dst, const void *p, u32 n) {
    copyBytes(dst, (const u8 *)p, n);
    dst += n;
}
HD void assembleBlock(u8 *dst, const u8 *src, u32 n, const Encoded &e, bool last) {
    u32 size = e.kind == 1 ? n : e.bytes - 3;
    if (tid() == 0) le(dst, (size << 3) | (e.kind << 1) | u32(last), 3);
    dst += 3;
    if (e.kind != 2) {
        copyBytes(dst, src, e.kind == 1 ? 1 : n);
        return;
    }
    appendBytes(dst, e.litHeader, e.litHead);
    if (e.streams) {
        appendBytes(dst, e.tree, e.treeSize);
        if (e.streams == 4) appendBytes(dst, e.jumps, 6);
        for (u32 i = 0; i < e.streams; ++i) appendBytes(dst, e.stream[i], e.streamSize[i]);
    } else appendBytes(dst, e.literals, e.litSize);
    appendBytes(dst, e.seqHeader, e.seqHead);
    for (u32 i = 0; i < 3; ++i) appendBytes(dst, e.fseHeader[i], e.fseSize[i]);
    appendBytes(dst, e.seq, e.seqSize);
}

} // namespace gzenc

extern "C" size_t gzenc_max_output_bytes(size_t n) {
    if (n > gzenc::Frame) return 0;
    return gzenc::FrameHead + n + 3 * gzenc::blocks(uint32_t(n));
}

extern "C" size_t gzenc_temp_bytes(size_t batch, size_t n) {
    if (!batch || n > gzenc::Frame) return 0;
    size_t slots = batch < gzenc::Wave ? batch : gzenc::Wave;
    return slots * gzenc::layout(uint32_t(n)).stride;
}

#ifdef GZENC_HOST_REFERENCE
extern "C" size_t gzenc_compress_reference(const void *input, size_t bytes, void *output,
                                           void *temp, size_t tempBytes) {
    using namespace gzenc;
    size_t need = gzenc_temp_bytes(1, bytes);
    if (!need || tempBytes < need || !temp || (uintptr_t(temp) & 3) ||
        !output || (!input && bytes)) return 0;
    const u8 *src = (const u8 *)(bytes ? input : output);
    u8 *dst = (u8 *)output;
    u32 n = u32(bytes);
    Layout l = layout(n);
    u32 *map = (u32 *)temp, *cand = l.candidates(temp, 0);
    for (u32 i = 0; i < mapWords(n); ++i) map[i] = ~0u;
    for (u32 p = 0; p + 8 <= n; ++p) {
        u64 x = word(src, p, n);
        if (selectedKey(x)) History::add(map, p, hash8(x));
    }
    u32 local[Local];
    for (u32 p = 0; p < n; p += HistoryTile)
        findHints(src, n, p, map, cand, local);
    Work *w = l.work(temp, 0);
    for (u32 p = 0; p < n; p += Segment)
        parseSegment(src, n, p, cand, w[p / Block].part[(p % Block) / Segment]);
    frameHeader(dst, n);
    u32 pos = FrameHead;
    Scratch shared;
    for (u32 i = 0; i < l.nblocks; ++i) {
        u32 len = smaller(n - i * Block, Block);
        encodeBlock(src + i * Block, len, w[i], l.symbols(temp, 0)[i], shared);
        assembleBlock(dst + pos, src + i * Block, len, w[i].out, i + 1 == l.nblocks);
        pos += w[i].out.bytes;
    }
    return pos;
}
#endif

#ifdef __CUDACC__
namespace gzenc {
struct Batch {
    const void *const *in;
    const size_t *sizes;
    void *const *out;
    size_t *written;
    int *status;
    void *temp;
    Layout layout;
    u32 maxBytes;
    __device__ bool valid(u32 i) const {
        return sizes[i] <= maxBytes && (in[i] || !sizes[i]) && out[i];
    }
    __device__ const u8 *src(u32 i) const {
        return (const u8 *)(sizes[i] ? in[i] : out[i]); // never read for n == 0
    }
};
static __global__ void k_anchors(Batch b) {
    u32 i = blockIdx.y;
    if (!b.valid(i)) return;
    u32 n = u32(b.sizes[i]);
    const u8 *src = b.src(i);
    u32 *map = (u32 *)b.layout.slot(b.temp, i);
    // Four coalesced stripes amortize pointer loads and validation.
    for (u32 j = 0; j < 4; ++j) {
        u32 p = (4 * blockIdx.x + j) * blockDim.x + threadIdx.x;
        if (p + 8 > n) break;
        u64 x = word(src, p, n);
        if (selectedKey(x)) History::add(map, p, hash8(x));
    }
}
static __global__ void k_hints(Batch b) {
    __shared__ u32 local[Warps][Local];
    u32 i = blockIdx.y, warp = threadIdx.x / 32;
    u32 base = (blockIdx.x * Warps + warp) * HistoryTile;
    if (!b.valid(i) || base >= b.sizes[i]) return;
    findHints(b.src(i), u32(b.sizes[i]), base, (const u32 *)b.layout.slot(b.temp, i),
              b.layout.candidates(b.temp, i), local[warp]);
}
static __global__ void k_parse(Batch b) {
    u32 i = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
    if (!b.valid(i) || k * Segment >= b.sizes[i]) return;
    parseSegment(b.src(i), u32(b.sizes[i]), k * Segment, b.layout.candidates(b.temp, i),
                 b.layout.work(b.temp, i)[k / Parts].part[k % Parts]);
}
static __global__ void k_encode(Batch b) {
    __shared__ Scratch shared;
    u32 i = blockIdx.y, k = blockIdx.x;
    if (!b.valid(i) || k >= blocks(u32(b.sizes[i]))) return;
    encodeBlock(b.src(i) + k * Block, smaller(Block, u32(b.sizes[i]) - k * Block),
                b.layout.work(b.temp, i)[k], b.layout.symbols(b.temp, i)[k], shared);
}
static __global__ void k_assemble(Batch b) {
    __shared__ u32 start;
    u32 i = blockIdx.y, k = blockIdx.x;
    if (!b.valid(i)) {
        if (!k && !tid()) { b.status[i] = 1; b.written[i] = 0; }
        return;
    }
    u32 n = u32(b.sizes[i]), nb = blocks(n);
    if (k >= nb) return;
    u8 *dst = (u8 *)b.out[i];
    const Work *w = b.layout.work(b.temp, i);
    if (!tid()) {
        if (!k) frameHeader(dst, n);
        u32 pos = FrameHead;
        for (u32 j = 0; j < k; ++j) pos += w[j].out.bytes;
        start = pos;
        if (k + 1 == nb) { b.written[i] = pos + w[k].out.bytes; b.status[i] = 0; }
    }
    barrier();
    assembleBlock(dst + start, b.src(i) + k * Block, smaller(Block, n - k * Block),
                  w[k].out, k + 1 == nb);
}

// The benchmark supplies events through the same submission path. The
// production build contains no timing calls or event objects.
enum Stage { Clear, Index, Find, ParseStage, Encode, Assemble, StageCount };
#ifdef GZENC_TIMING
#define GZENC_MARK(stage) do { if (marks) { \
    err = cudaEventRecord(marks[(first / Wave) * StageCount + (stage)], stream); \
    if (err != cudaSuccess) { cudaGetLastError(); return err; } \
} } while (0)
#else
#define GZENC_MARK(stage) ((void)0)
#endif
static cudaError_t submit(const void *const *in, const size_t *sizes, size_t maxBytes,
                          size_t batch, void *temp, size_t tempBytes, void *const *out,
                          size_t *written, int *statuses, cudaStream_t stream,
                          cudaEvent_t *marks = nullptr) {
    (void)marks;
    size_t need = gzenc_temp_bytes(batch, maxBytes);
    if (!need || tempBytes < need || !temp || (uintptr_t(temp) & 3) ||
        !in || !sizes || !out || !written || !statuses) return cudaErrorInvalidValue;
    u32 n = u32(maxBytes);
    Layout l = layout(n);
    for (size_t first = 0; first < batch; ) {
        const size_t left = batch - first;
        const u32 count = left < Wave ? u32(left) : Wave;
        Batch b{in + first, sizes + first, out + first, written + first,
                statuses + first, temp, l, n};
        cudaError_t err;
        if (n) {
            size_t bytes = mapWords(n) * sizeof(u32);
            err = cudaMemset2DAsync(temp, l.stride, 255, bytes, count, stream);
            if (err != cudaSuccess) {
                cudaGetLastError(); // the caller may retry after releasing VRAM
                return err;
            }
            GZENC_MARK(Clear);
            k_anchors<<<dim3(ceilDiv(n, 256 * 4), count), 256, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(Index);
            k_hints<<<dim3(ceilDiv(n, HistoryTile * Warps), count), Threads, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(Find);
            k_parse<<<dim3(ceilDiv(n, Segment * Threads), count), Threads, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(ParseStage);
        } else {
            for (int i = Clear; i <= ParseStage; ++i) GZENC_MARK(i);
        }
        k_encode<<<dim3(l.nblocks, count), Threads, 0, stream>>>(b);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        GZENC_MARK(Encode);
        k_assemble<<<dim3(l.nblocks, count), Threads, 0, stream>>>(b);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        GZENC_MARK(Assemble);
        first += count;
    }
    return cudaSuccess;
}
#undef GZENC_MARK
} // namespace gzenc

extern "C" int gzenc_compress_async(const void *const *in, const size_t *sizes,
                                    size_t maxBytes, size_t batch, void *temp, size_t tempBytes,
                                    void *const *out, size_t *written, int *statuses,
                                    cudaStream_t stream) {
    return gzenc::submit(in, sizes, maxBytes, batch, temp, tempBytes, out, written, statuses, stream);
}
#endif
#undef HD
