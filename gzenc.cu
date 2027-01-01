// gzenc.cu — gzstd's own GPU zstd encoder (v0.18.74), replacing nvCOMP's batched
// compressor on the GPU compress path.  One standard zstd frame per chunk (up to
// 16 MiB): up to a 2 MiB window, 128 KiB blocks, literals and FSE sequences
// coded on the card with fresh tables per block, no checksum (gzstd.cpp stamps
// the XXH64 trailer as it did for nvCOMP's frames).  Every frame decodes with
// stock zstd from 1.4.4 on; the bytes do not depend on the card, the stream, or
// the batch.  Developed as experiment E10. GZENC_HOST_REFERENCE builds
// the same parser and entropy coder for scalar tests without CUDA.
//
// Every level searches one table in shared memory (k_near at level 3, v0.19.23, k_tile
// at the others, v0.19.20), and a second pass proves what it found (k_far, k_proof).
// Level 3 then also looks in an index of its whole 2 MiB window. Levels 1 and 2 have
// level 3's parse, the negative levels zstd's accelerated walk and raw literals. A
// verified record run can replace the independent segment search.
// Only the policy lookup runs on the host.
// Format constants and FSE conventions follow the Zstandard format (RFC 8878).
#include "gzenc.h"
#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>
#include "gzent.h"

namespace gzenc {
constexpr u32 Frame = 16u << 20, Window = 2u << 20;
constexpr u32 Segment = 4096;
constexpr u32 Parts = Block / Segment, MaxSeq = Block / 4;
// Frames launched together: 256 MiB of them (v0.19.20; eight frames of any size before).
// A launch of eight leaves a large card idle at its tail: 10.9 GB/s for 15.4 at sixteen on
// an H100 at -1.  Frames of 1 MiB went eight MiB at a time.
constexpr u32 WaveBytes = 256u << 20, WaveMax = 256;
constexpr u32 LongSpan = 1u << 20;
constexpr u32 Span = 256u << 10, FarRowLog = 16;   // levels 1, 2 and --fast=N
constexpr u32 Warps = Threads / 32;
constexpr u32 Rows = 1u << 17, MapWords = 4 * Rows;
constexpr u32 StreamWords = (Block / 4 * HufLog) / 32 + 1;
HD u32 blocks(u32 n) { return n ? ceilDiv(n, Block) : 1; }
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

struct Event {
    u16 pos, before;       // match position and literals already copied, within segment
    u32 len, off;          // match length and wire Offset_Value
};
// Between the record and parse kernels a proposal can instead be two
// initial search distances. Only the final parse reaches the entropy coder.
constexpr u32 RepeatSeed = ~0u;
struct Seed { u32 afterLiteral, immediate; };
struct Parse {
    u32 count, literals, tail;
    // For link: the last three distances of this segment's own copies, the latest first,
    // how many of them there are, and the copy that brought each in, the earliest first.
    u32 last[3];
    u16 known, fresh[3];
    union {
        Event match[Segment / 4]; // min match is 4, including repeat probes
        Seed seed;
    };
};
struct Symbols {
    u32 value[3][MaxSeq];  // extra value : extra width : code
    u16 step[3][MaxSeq];   // low four bits are the emitted FSE width
};
// The coder's views of one block's Symbols.
struct SymbolCodes {
    const u32 *v;
    HD u32 operator()(u32 i) const { return v[i] & 63; }
};
struct SymbolFields {
    const Symbols &s;
    HD Fields get(u32 i) const {
        Fields f;
        for (u32 c = 0; c < 3; ++c) {
            u32 v = s.value[c][i];
            f.step[c] = s.step[c][i];
            f.extra[c] = v >> 11;
            f.width[c] = (v >> 6) & 31;
        }
        return f;
    }
    HD u32 width(u32 i) const { // all its bits
        u32 n = 0;
        for (u32 c = 0; c < 3; ++c) n += (s.step[c][i] & 15) + ((s.value[c][i] >> 6) & 31);
        return n;
    }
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
inline u32 wave(size_t maxBytes) {
    size_t n = WaveBytes / (maxBytes ? maxBytes : 1);
    return n < 1 ? 1 : n > WaveMax ? WaveMax : u32(n);
}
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
// The words that hold the bytes from p on, and the byte of the first where p is.  Asking is
// apart from using: a shift waits for its word, and with it every read asked for after it.
// A word is read if a byte of it is the input's.  It is then inside the caller's allocation, and
// its other bytes, up to three before or after, may be anyone's, written meanwhile: they are
// shifted out or lie past n.  Byte reads at the edges instead took 3 ms a GiB more on an H100.
struct Words { u32 a, b, c, k; };
template<u32 Count>
HD Words wordsAt(const u8 *s, u32 p, u32 n) {
    Words x{0, 0, 0, 0};
#ifdef __CUDA_ARCH__
    const u32 *w = (const u32 *)(uintptr_t(s + p) & ~uintptr_t(3));
    x.k = u32(uintptr_t(s + p) & 3);
    x.a = w[0];
    if ((const u8 *)(w + 1) < s + n) x.b = w[1];
    if (Count > 2 && (const u8 *)(w + 2) < s + n) x.c = w[2];
#else
    for (u32 i = 0; i < 4 * Count && p + i < n; ++i)
        (i < 4 ? x.a : i < 8 ? x.b : x.c) |= u32(s[p + i]) << (i % 4 * 8);
#endif
    return x;
}
// Of two words five bytes at least, all that a hash of the table takes; of three words the
// eight bytes at p and the eight at p + 1.  From n on they are anything.
HD u64 fiveBytes(Words x) { return (x.a | (u64(x.b) << 32)) >> (x.k * 8); }
HD u64 bytesAt(Words x) { return fiveBytes(x) | ((u64(x.c) << 1) << (63 - x.k * 8)); }
HD u64 bytesAfter(Words x) { return ((x.a | (u64(x.b) << 32)) >> 8 >> (x.k * 8)) | (u64(x.c) << (56 - x.k * 8)); }
HD u32 hash4(u64 x) { return u32(x) * 0x9e3779b1u; }
// Sample the same 8-byte keys at both ends of a copy regardless of alignment: two in
// three, those with an end's four-byte hash below the middle's. (Two in five until
// v0.19.23: DNA then took 1.07 of zstd's size, now 1.02, for 1 ms a GiB.)
HD bool selectedKey(u64 x) {
    return smaller(hash4(x), hash4(x >> 32)) < hash4(x >> 16);
}

// Each hash row holds four quarter-MiB samples. Packing the position above
// the tag makes atomic minimum select the earliest position in each slice.
// The rows of one MiB lie side by side, 2 MiB of them, and the blocks at work are near
// each other: the card's cache then holds most of what they write.  v0.19.23 laid the
// rows of one HASH side by side, a row for each MiB, to look three up in one read or two;
// the writes of a frame then went all over 32 MiB, more than an older card's cache.
// MEASURED, k_anchors on system files, ms a GiB, by hash / by MiB: GTX 1080 Ti (2.75 MiB
// of cache) 393 / 84, V100 (6 MiB) 123 / 23, H100 (50 MiB) 11.0 / 12.4.
struct History {
    HD static u32 offset(u32 epoch, u32 h) {
        return epoch * MapWords + 4 * (h >> 15);
    }
    HD static void add(u32 *map, u32 p, u32 h) {
        u32 *slot = map + offset(p / LongSpan, h) + ((p >> 18) & 3);
        const u32 entry = (p << 12) | ((h >> 2) & 4095);
        // In a repetitive file most positions come after the slot's own, and the read is
        // cheaper than the update: MEASURED on a log, 48 -> 11 ms a GiB.
        if (*slot > entry) insert(slot, entry);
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
    // From the row of p's own MiB back, to the first with a hit: a later position ranks
    // higher (considerRow), so the older rows could not change it.  Most reads miss the
    // cache: MEASURED, k_far, ms a GiB, all three / until a hit: 1080 Ti 348 / 325, V100
    // 60 / 58, H100 14.3 / 13.6.  `best` is 0 on entry.
    HD static void lookup(const u32 *map, u32 h, u32 p, u32 &best) {
        const u32 epoch = p / LongSpan, tag = (h >> 2) & 4095;
        for (u32 age = 0; age < 3 && age <= epoch && !best; ++age)
            considerRow(read(map + offset(epoch - age, h)), epoch - age, tag, p, age, best);
    }
};

// Bits 8..30 carry the distance, the low byte the length, up to eight bytes compared by the
// second pass; bit 31 marks the one candidate nothing has compared, the far index's at level 3.
// A zero distance means the low byte counts positions to skip, up to the next hit or the end
// of the warp group.
constexpr u32 Unproven = 1u << 31;
static_assert(Window < 1u << 23, "a distance in 23 bits");
HD u32 hintDistance(u32 hint) { return (hint >> 8) & mask(23); }
HD u32 skipHint(u32 hint, u32 lane) {
#ifdef __CUDA_ARCH__
    u32 remaining = __ballot_sync(~0u, hint != 0) >> lane;
    if (!hint) hint = remaining ? __ffs(remaining) - 1 : 32 - lane;
#endif
    return hint;
}
#ifndef __CUDA_ARCH__
inline void scalarSkips(u32 *cand, u32 base, u32 end) {
    u32 skip = 0;
    for (u32 p = end; p-- > base;) {
        if ((p & 31) == 31 || p + 1 == end) skip = 31 - (p & 31);
        if (cand[p]) skip = 0;
        else cand[p] = ++skip;
    }
}
#endif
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
    HD void push(u32 d) {
        if (d == a) return;
        if (d != b) c = b;
        b = a; a = d;
    }
    // The wire's value for a segment's copy number `count`. Only the first `known` of these
    // distances are the segment's own; the others are a guess from the bytes before it, and
    // the first copy at one of those has its distance written out (until link).
    HD u32 code(u32 d, bool hasLit, u32 &known, u32 count, Parse &out) const {
        const u32 at = d == a ? 0 : d == b ? 1 : d == c ? 2 : 3;
        if (at < known) return hasLit ? at + 1 : at;   // never 0: a copy ends where its distance does
        const bool less = !hasLit && known && d + 1 == a;
        if (known < 3) out.fresh[known++] = u16(less ? ~0u : count);
        return less ? 3 : d + 3;
    }
    HD u32 encode(u32 d, bool hasLit) {
        if (hasLit && d == a) return 1;
        if (d == b) { b = a; a = d; return hasLit ? 2 : 1; }
        u32 v = d == c ? (hasLit ? 3 : 2) : (!hasLit && d + 1 == a ? 3 : d + 3);
        c = b; b = a; a = d;
        return v;
    }
};
// The parse begins `lead` bytes before the segment and keeps nothing of those but their last
// distances: the segment's first copies then repeat a distance the segment before it is
// likely to have used as well, and link can write that in short.  MEASURED at 512 bytes,
// size over zstd's: lines of hexdump 1.84 -> 1.59, JSON 1.062 -> 1.047; 4 ms a GiB.
constexpr u32 Lead = 512;
// One loop and one place where it reads: a turn is a position visited or eight more bytes of a
// match compared.  With a loop inside for the match, the 32 lanes of a warp waited at every turn
// for the longest match among them: counted on system files at -1, 3,134 rounds of comparing a
// warp where a lane needs 258 (v0.19.27).  Every turn moves p, len or rl forward.
HD void parseSegment(const u8 *src, u32 n, u32 base, const u32 *cand, Parse &out, u32 lead) {
    const u32 stop = smaller(base + Segment, n);
    u32 anchor = base - smaller(lead, base), p = anchor, end = p < base ? base : stop;
    u32 count = 0, lits = 0, known = 0;
    Reps rep{0, 0, 0};
    enum { Visit, Extend, ExtendRepeat };
    u32 state = Visit, d = 0, len = 0, rl = 0, after = 0;
    for (;;) {
        if (p + 4 > end) {
            if (end == stop) break;
            end = stop;
            anchor = p = base;
            count = lits = known = 0;
            continue;
        }
        // Like double-fast, try the previous distance after literals and
        // the second distance immediately after a match.
        const u32 r = p == anchor && count ? rep.b : rep.a;
        const u32 at = p + (state == Visit ? 0 : state == Extend ? len : rl), back = state == Extend ? d : r;
        // All that a turn may need is asked for together, before the hint is known.
        const u32 hit = cand[p], one = cand[p + 1], two = cand[p + 2];
        const Words x = wordsAt<3>(src, at, n), y = wordsAt<3>(src, at - back, n);
        const u32 same = back ? smaller(equalBytes(bytesAt(x) ^ bytesAt(y)), end - at) : 0;
        if (state == Visit) {
            d = hintDistance(hit);
            // Preserve the two cheapest repeat opportunities. Then cross
            // a run of missing hints with one dependent candidate load.
            if (!d && (!rep.a || p >= anchor + 2)) { p += hit; continue; }
            if (!(d | r)) { ++p; continue; }
            rl = same;
            // The repeat one byte on, from the same words; 9: another distance was read.
            after = r == rep.a ? equalBytes(bytesAfter(x) ^ bytesAfter(y)) : 9;
            len = !d || (hit & Unproven) ? 0 : smaller(hit & 255, end - p);
            if (d && ((hit & Unproven) || len == 8) && p + len < end) { state = Extend; continue; }
        } else if (state == Extend) {
            len += same;
            if (same == 8 && p + len < end) continue;
        } else {
            rl += same;
            if (same == 8 && p + rl < end) continue;
        }
        if (state != ExtendRepeat && rl == 8 && r != d && len < 16 && p + rl < end) {
            state = ExtendRepeat;
            continue;
        }
        state = Visit;
        if (len < 4 || (len == 4 && d > 4096 && d != r)) len = 0;
        // A repeat costs next to nothing, a new distance its bits: a byte of match for four.
        if (r != d && len < 16 && rl >= 4 && rl + 1 + high(d | 1) / 4 >= len) { len = rl; d = r; }
        if (!len) { ++p; continue; }
        // A repeat one byte on, no shorter than this match: a new distance costs two
        // bytes or more and loses the row's.  MEASURED, size over zstd's at 1, 2 and 3 on
        // rows with two counters (index,3*index,ok): 1.33, 1.73, 3.28 -> 1.08, 0.88, 1.18;
        // system files 0.1 to 0.4% smaller; 2 ms a GiB.
        if (len < 16 && d != r && d != rep.a && rep.a && p + 9 <= end) {
            u32 ahead = after < 9 ? after : equalBytes(word(src, p + 1, n) ^ word(src, p + 1 - rep.a, n));
            if (ahead == 8 && len > 8) ahead = extend(src, p + 1, rep.a, smaller(end, p + 25), 8);
            if (ahead >= 4 && ahead >= len) { ++p; continue; }
        }
        // Look through one or two bytes to recover sampled starts, but not past a repeat
        // (v0.19.23: rows of 20 bytes 1.47 -> 1.19 of zstd's size, system files 0.2% smaller).
        // An unproven hint can only defer a match: its own visit compares it from byte zero.
        if (len < 16 && d != r) {
            u32 jump = (one & 255) == 8 && hintDistance(one) && hintDistance(one) != d ? 1 : 2;
            u32 look = jump == 1 ? one : two, next = hintDistance(look);
            if ((look & 255) == 8 && next && next != d &&
                (len <= 6 || (len <= 14 && p + jump + 16 <= end &&
                 equalBytes(word(src, p + jump + 8, n) ^
                            word(src, p + jump + 8 - next, n)) >= len - 6))) {
                p += jump;
                continue;
            }
        }
        while (p > anchor && p > d && src[p - 1] == src[p - 1 - d]) { --p; ++len; }
        if (end == stop)
            out.match[count] = {u16(p - base), u16(lits), len, rep.code(d, p != anchor, known, count, out)};
        rep.push(d);
        ++count;
        lits += p - anchor;
        p += len;
        anchor = p;
    }
    out.last[0] = rep.a; out.last[1] = rep.b; out.last[2] = rep.c;
    out.known = u16(known);
    out.tail = end - anchor;
    out.literals = lits + out.tail;
    out.count = count;
}

// ---- Levels 1, 2 and --fast=N. The window and the acceleration are the library's
// policy for this frame (even the short last one), not the stream's allocation size
// or a batch maximum.
struct Fast {
    u32 wlog, step;
    u32 rowLog;            // of the far index, level 2 only; 0 for none
};
// A negative-level probe needs step + 8 bytes in its block and the
// first segment starts at byte one. Record proposals need another
// segment and a step smaller than that segment.
HD bool fastRawOnly(u32 n, int level) {
    if (level >= 0) return false;
    const u32 step = u32(-level);
    return n <= step + 8 || step > Block - 8;
}
inline Fast fastPlan(int level, size_t n) {
    const auto c = ZSTD_getCParams(level, n, 0);
    // A frame of one tile has all of its history in the table.
    return {smaller(c.windowLog, high(Window)), level < 0 ? u32(-level) : 1u,
            level == 2 && n > Span ? FarRowLog : 0};
}

// Publish in input order, independently of warp scheduling.
HD void seedSlot(u32 *slot, u32 entry) {
#ifdef __CUDA_ARCH__
    atomicMax(slot, entry);
#else
    if (*slot < entry) *slot = entry;
#endif
}
// Level 2 also looks past its table: one prefix in eight, chosen by content, has a
// row per window with four time slices. Two vector reads cover the whole legal
// history, including gaps, without a carry between slices.
constexpr u32 FarMask = 7;
HD u32 farHash(u64 x) { return u32(((x << 16) * 227718039650203ull) >> 32); }   // six bytes, zstd's prime
inline u32 fastMapWords(u32 n, Fast f) {
    return f.rowLog ? ceilDiv(n, 1u << f.wlog) * (4u << f.rowLog) : 0;
}
HD u32 prefixRow(Fast f, u32 h, u32 epoch) {
    return ((epoch << f.rowLog) | (h >> (32 - f.rowLog))) * 4;
}
HD u32 prefixTag(u32 h) { return (h >> 2) & 1023; }
HD void seedPrefix(u32 *map, Fast f, u32 p, u32 h) {
    if ((h & FarMask) != 1) return;
    u32 row = prefixRow(f, h, p >> f.wlog);
    u32 slice = (p >> (f.wlog - 2)) & 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Drop a contending update only when a participating lane has an
    // earlier position in this very slot. Atomic max orders the groups.
    u32 same = __match_any_sync(__activemask(), row + slice);
    if (p > __shfl_sync(same, p, __ffs(same) - 1)) return;
#endif
    // Complement so atomicMax selects the earliest position and the
    // common zero clear decodes to a tag outside the ten-bit alphabet.
    u32 entry = ((p & mask(f.wlog)) << 11) | prefixTag(h);
    seedSlot(map + row + slice, ~entry);
}
HD u32 prefixHit(History::Row row, u32 base, u32 tag, u32 p, u32 window) {
    u32 entries[] = {row.x, row.y, row.z, row.w};
    u32 best = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (u32 j = 0; j < 4; ++j) {
        u32 v = ~entries[j], q = base + (v >> 11);
        // Position plus one reserves zero. Unsigned subtraction rejects
        // both a future writer and a distance beyond the window.
        bool ok = ((v & 2047) == tag) & (p - (q + 1) < window);
        if (ok && best <= q) best = q + 1;
    }
    return best;
}

// ---- The table search. One block of 128 threads walks a 256 KiB tile in order, 128
// positions a step: every thread reads the slot of its own position, then the even
// ones publish. The table is a shared one of 32 KiB, so a step reads nothing of the
// card's memory but its own positions. (The sampled global tables this replaces, v0.19.5,
// spent the search waiting on random reads of it: 35 of the 100 ms a GiB took at -1.)
// A tile starts with the last 128 KiB before it in the table.
// Nothing is proven here: 128 threads would wait at every step for the slowest random
// read.  That is the second pass's, in no order.  MEASURED on an H100, system files, the
// whole encoder, a GiB (v0.19.26): -2 96 -> 77 ms, --fast=1 65 -> 61, -1 70 -> 67, and
// the same bytes.
// A position's own group is not visible to it: a period under 128 bytes is found one
// period or more further back, at the cost of the first group of a run.
// AN EIGHTH OF THE TABLE IS KEPT for one prefix in 128, chosen by content, so a few
// entries outlive the tile's 65,536 publishing positions: without it a period near the
// table's reach was always overwritten (16-bit counters, 128 KiB: no match at all at -1,
// now 60 to 1), for 0.2 to 0.6% on real files.  Level 2 has the far index instead, for a
// frame of more than one tile.
// The order inside a group does not matter (every read is before every write, and a
// slot keeps the latest), so the scalar reference walks the same groups in a loop.
constexpr u32 Group = 128, Prime = 128u << 10, TileSlots = 8192, TileKept = 1024, TileTag = 13;
static_assert(TileSlots * sizeof(u32) <= 32768, "shared table budget");
static_assert(((Prime + Span + Group) >> (32 - TileTag)) == 0, "a position plus one above the tag");
// entry 0: no whole word here.  hint: what the slot held, until tableHint.
struct Probe { u32 key, entry, hint; };
template<bool Near = false>
HD u32 tileHash(u64 x) { return Near ? hash4(x) : u32(((x << 24) * 0x9e3779b185ebca87ull) >> 32); }   // or five bytes
// The sample's bits are above the tag's and below the kept part's key.
HD u32 tileKey(u32 h, bool keep) {
    if (!keep) return h >> (32 - high(TileSlots));
    if (((h >> TileTag) & 127) == 1) return TileSlots - TileKept + (h >> (32 - high(TileKept)));
    return u32((u64(h) * (TileSlots - TileKept)) >> 32);
}
HD u32 tileEntry(u32 p, u32 from, u32 h) { return ((p - from + 1) << TileTag) | (h & mask(TileTag)); }
HD u32 tileFrom(u32 base) { return base > Prime ? base - Prime : 0; }
template<bool Near>
HD Probe tableProbe(Words x, u32 n, u32 from, u32 p, const u32 *tab, bool keep) {   // x: two at p
    Probe s{0, 0, 0};
    if (p + 8 > n) return s;
    const u32 h = tileHash<Near>(fiveBytes(x));
    s.key = tileKey(h, keep);
    s.entry = tileEntry(p, from, h);
    s.hint = tab[s.key];
    return s;
}
// A slot of this position's tag: its distance, unproven, over a length of 0; or 0.
HD u32 tableHint(Probe s) {
    if (!s.entry || !s.hint || ((s.hint ^ s.entry) & mask(TileTag))) return 0;
    return ((s.entry >> TileTag) - (s.hint >> TileTag)) << 8;
}
HD void tilePublish(u32 *tab, Probe s) {
    if (s.entry) seedSlot(tab + s.key, s.entry);
}
// Thread t's share of the bytes before the tile. No group order: atomicMax.
template<bool Near = false>
HD void tileWarm(const u8 *src, u32 n, u32 from, u32 base, u32 *tab, u32 t, bool keep) {
    for (u32 p = from + 2 * t; p < base && p + 8 <= n; p += 2 * Group) {
        u32 h = tileHash<Near>(fiveBytes(wordsAt<2>(src, p, n)));
        seedSlot(tab + tileKey(h, keep), tileEntry(p, from, h));
    }
}
// The far index's latest position plus one, or 0.
HD u32 farLookup(const u32 *map, Fast f, u32 p, u64 x) {
    u32 h = farHash(x);
    if ((h & FarMask) != 1) return 0;
    const u32 window = 1u << f.wlog, epoch = p >> f.wlog, start = epoch << f.wlog, tag = prefixTag(h);
    History::Row here = History::read(map + prefixRow(f, h, epoch)), prior{};
    if (epoch) prior = History::read(map + prefixRow(f, h, epoch - 1));
    u32 best = prefixHit(here, start, tag, p, window);
    if (epoch) {
        u32 older = prefixHit(prior, start - window, tag, p, window);
        if (older > best) best = older;
    }
    return best;
}
// The distance to `last` (a position plus one) and up to eight equal bytes, or 0.
HD u32 proveHint(const u8 *src, u32 n, u32 p, u64 x, u32 last, Fast f) {
    u32 d = p + 1 - last;
    if (d > (1u << f.wlog)) return 0;
    u32 len = equalBytes(x ^ word(src, p - d, n));
    return len >= 4 ? (d << 8) | len : 0;
}
// The second pass over position p: the length of the table's distance, or without four
// equal bytes there the far index's.  Far selects that lookup once per launch, not per
// position.
template<bool Far>
HD u32 tileProof(const u8 *src, u32 n, u32 p, u32 hint, const u32 *map, Fast f) {
    if (p + 8 > n) return 0;
    const u64 x = word(src, p, n);   // before the test for a distance: 0.4-0.7 ms a GiB sooner on an H100
    const u32 d = hint >> 8;
    hint = d ? proveHint(src, n, p, x, p + 1 - d, f) : 0;
    if (Far && !hint && f.rowLog)
        if (const u32 last = farLookup(map, f, p, x)) hint = proveHint(src, n, p, x, last, f);
    return hint;
}
// Only even positions publish, and the walk of a negative level probes in pairs: on
// records of an even size it can meet the start of a match at an odd position for a long
// way.  An odd position without a hint takes its neighbour's distance when its own byte
// agrees.  MEASURED at --fast=7, size over zstd's: 16-bit samples 1.19 -> 0.74, 8-byte
// counters 5.5 -> 1.6, files 0.4 to 2% smaller.  The other levels' parse looks back itself.
HD bool oddLane(u32 t) { return (t & 1) && t % 32 != 31; }   // its neighbour is in its warp (Lanes is 1 on the host)
HD u32 oddHint(const u8 *src, u32 p, u32 hint, u32 next) {
    u32 d = next >> 8;
    if (hint || !d || d > p || src[p] != src[p - d]) return hint;
    return (d << 8) | smaller((next & 255) + 1, 8);
}
// Level 3 fills the same table by four bytes, over tiles of 128 KiB, and every position
// publishes and sees the ones before it in its own warp as well: a match of zstd's is
// mostly a near one, and by five bytes or without the odd positions the system files came
// out 1 to 2% larger.  MEASURED on an H100, the whole of level 3 on system files:
// 123 -> 105 ms a GiB, and 1.010 -> 1.001 of zstd's size.
constexpr u32 NearSpan = 128u << 10, NearPrime = 32u << 10;
HD u32 nearFrom(u32 base) { return base > NearPrime ? base - NearPrime : 0; }
// The second pass, in no order: the near match's length, and where that is under eight
// bytes a longer one from the index of the whole window (by its tag alone: Unproven).
HD u32 farHint(const u8 *src, u32 n, u32 p, u32 hint, const u32 *map) {
    if (p + 8 > n) return 0;
    const u64 x = word(src, p, n);
    if (const u32 d = hint >> 8) {
        const u32 len = equalBytes(x ^ word(src, p - d, n));
        hint = len >= 4 ? (d << 8) | len : 0;
        if (len == 8) return hint;
    }
    if (!selectedKey(x)) return hint;
    u32 best = 0;
    History::lookup(map, hash8(x), p, best);
    return best ? Unproven | ((p - (best & 0xffffff)) << 8) | 8 : hint;
}
HD void seedFar(const u8 *src, u32 n, u32 p, Fast f, u32 *map) {
    if (p + 8 <= n) seedPrefix(map, f, p, farHash(word(src, p, n)));
}

HD void parseFast(const u8 *src, u32 n, u32 base, Fast f, const u32 *cand, Parse &out, Seed seed) {
    u32 stop = smaller((base & ~(Block - 1)) + Block, n);
    u32 end = smaller(base + Segment, n), anchor = base, count = 0, lits = 0;
    u32 p = base + (base == 0), run = p;
    // Search history can be inferred. Decoder history cannot: a previous
    // segment may have used a different parse or its block gone raw.
    Reps rep{seed.afterLiteral, seed.immediate, 0}, wire{};
    bool second = false;
    while (p + 8 <= end && p + f.step + 8 <= stop) {
        u32 hit = cand[p], d = hit >> 8, len = d ? (hit & 255) : 0, limit = anchor;
        const u32 stride = f.step + ((p - run) >> 7);
        // Only the first two pairs test a repeat. Skip empty hint ranges
        // without losing the phase of the accelerated pair walk.
        if (!d && p >= anchor + 4) {
            if (stride == 1 && p - run + hit <= 128) {
                p += hit;
                second ^= bool(hit & 1);
            } else {
                u32 next = p + hit;
                do {
                    p += second ? f.step + ((p - run) >> 7) : 1;
                    second = !second;
                } while (p < next);
            }
            continue;
        }
        // Catch up just one byte on a repeat, preserving acceleration.
        u32 probe = p + 1 + stride;
        if (!len && !second && rep.a && probe + 8 <= end &&
            u32(word(src, probe, n)) == u32(word(src, probe - rep.a, n))) {
            p = probe;
            limit = p - 1;
            d = rep.a;
            len = extend(src, p, d, end, 4);
        } else if (len == 8) {
            len = extend(src, p, d, end, 8);
        }
        if (!len) {
            p += second ? stride : 1;
            second = !second;
            continue;
        }
        while (p > limit && p > d && src[p - 1] == src[p - 1 - d]) { --p; ++len; }
        for (;;) {
            u32 off = rep.encode(d, p != anchor);
            if (seed.afterLiteral) off = wire.encode(d, p != anchor);
            out.match[count++] = {u16(p - base), u16(lits), len, off};
            lits += p - anchor;
            p += len;
            anchor = p;
            if (!rep.b || p + 8 > end ||
                u32(word(src, p, n)) != u32(word(src, p - rep.b, n))) break;
            d = rep.b;
            len = extend(src, p, d, end, 4);
        }
        run = p;
        second = false;
    }
    out.count = count;
    out.known = 0;         // link knows the distances of a record run only
    out.tail = end - anchor;
    out.literals = lits + out.tail;
}

// A repeat history cannot be passed from one independent parse to the
// next. Recover a stable distance from a cycling column instead. As in
// gzlv, allow a carry on the first row and try the slowest column first.
// Five bytes fit a literal and our shortest copy. Limit a row to one word.
HD u32 changedByte(u64 diff, u32 w) {
    if (w < 8) diff &= (1ull << (8 * w)) - 1;
    u32 col = equalBytes(diff);
    return col < w && !(diff & ~(255ull << (8 * col))) ? col : w;
}
HD u32 rowCycle(const u8 *s, u32 base, u32 end, u32 w) {
    for (u32 p = base; p <= base + w; p += w) {
        u32 b = changedByte(word(s, p, end) ^ word(s, p + w, end), w);
        if (b == w || s[p + b + w] == s[p + b + 2 * w]) continue;
        for (u32 k = 2; k <= 256 && p + b + k * w < end; ++k)
            if (s[p + b] == s[p + b + k * w]) return k;
    }
    return 0;
}

// Verify all full rows, even those the sparse parse will leave literal.
// All selected copies end within this segment. A partial row is literal.
HD bool checkRows(const u8 *src, u32 p, u32 d, u32 w, u32 rows, u32 end, u32 lane) {
    for (u32 i = lane; i < rows; i += Lanes) {
        u32 q = p + i * w;
        if (q + 8 <= end) {
            if (equalBytes(word(src, q, end) ^ word(src, q - d, end)) < w - 1) return false;
        } else {
            for (u32 j = 0; j < w - 1; ++j)
                if (src[q + j] != src[q + j - d]) return false;
        }
    }
    return true;
}

// Two or more digits may change together. Look for the cycle at the
// trailing edge of the changing columns. Test three values so a carry
// in a slower column does not win on a coincidental single-byte repeat.
HD u32 pairCycle(const u8 *s, u32 base, u32 end, u32 w) {
    for (u32 i = base; i < base + w; ++i) {
        const u8 *p = s + i;
        if (p[0] == p[w] || p[w] == p[2*w] ||
            p[1] != p[1+w] || p[1+w] != p[1+2*w]) continue;
        for (u32 k = 2; k <= 256 && i + (k+2)*w < end; ++k)
            if (p[0] == p[k*w] && p[w] == p[(k+1)*w] && p[2*w] == p[(k+2)*w]) return k;
    }
    return 0;
}

// Four alternating copies cover two rows. For odd widths the last
// absorbs the two extra bytes. The shortest legal copy here is four.
HD bool pairMatches(const u8 *s, u32 p, u32 w, u32 a, u32 b) {
    u32 m = w / 2;
    for (u32 j = 0; j < 4; ++j) {
        u32 q = p + j*m, d = j & 1 ? b : a;
        u32 len = j == 3 ? 2*w - 3*m : m;
        for (u32 i = 0; i < len; ++i)
            if (s[q + i] != s[q + i - d]) return false;
    }
    return true;
}

HD u32 votes(bool ok) {
#ifdef __CUDA_ARCH__
    return __ballot_sync(~0u, ok);
#else
    return ok;
#endif
}
HD u32 bitsSet(u32 x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}

// Compact complete pairs in order. An occasional carry can spoil a pair.
// Leave it literal and use the second repeat with literals (2) to resume.
// A failed proposal may scratch events, but never publishes a count.
HD bool emitPairs(const u8 *s, u32 base, u32 end, u32 w, u32 phase,
                  u32 a, u32 b, u32 lane, int level, Parse &out) {
    u32 m = w / 2, span = 2*w, pairs = (end - base - phase) / span;
    u32 done = 0, prev = 0;
    for (u32 i = 0; i < pairs; i += Lanes) {
        u32 p = phase + (i + lane) * span;
        u32 hits = votes(i + lane < pairs && pairMatches(s, base + p, w, a, b));
        u32 earlier = hits & ((1u << lane) - 1);
        if (level > 0 && (hits & (1u << lane))) {
            u32 k = done + bitsSet(earlier);
            u32 anchor = earlier ? phase + (i + high(earlier) + 1) * span : prev;
            for (u32 j = 0; j < 4; ++j) {
                u32 len = j == 3 ? span - 3*m : m;
                u32 off = !k && j < 2 ? (j ? b : a) + 3 : 1 + u32(!j && p != anchor);
                out.match[4*k+j] = {u16(p + j*m), u16((j ? p : anchor) - k*span), len, off};
            }
        }
        done += bitsSet(hits);
        if (hits) prev = phase + (i + high(hits) + 1) * span;
        // Require at least 15/16 coverage to pay for the extra sequences.
        if (smaller(i + Lanes, pairs) - done > pairs / 16) break;
    }
    syncWarp(); // the next attempt can reuse these slots from other lanes
    if (done * span * 16 < (end - base) * 15) return false;
    if (!lane && level < 0) {
        // With adjacent probe pairs, an even phase starts on the first
        // probe (the immediate repeat), an odd phase after a literal.
        // Once the walk skips bytes parity no longer identifies a probe:
        // try the first proposed distance at the next pair, then the other.
        out.seed = level == -1 && !(phase & 1) ? Seed{b, a} : Seed{a, b};
        out.count = RepeatSeed;
    } else if (!lane) {
        out.count = 4 * done;
        out.tail = end - base - prev;
        out.literals = end - base - done * span;
        out.last[0] = b; out.last[1] = a; out.known = 2; out.fresh[0] = 0; out.fresh[1] = 1;
    }
    return true;
}

HD bool pairParse(const u8 *src, u32 base, u32 end, u32 window, u32 lane, int level, Parse &out) {
    // One lane per width, then one per (phase, order). A warp can try
    // both orders of up to 16 phases. Iterate set bits in input order.
    for (u32 first = 8; first <= 16; first += Lanes) {
        u32 width = first + lane;
        u32 cycle = width <= 16 ? pairCycle(src, base, end, width) : 0;
        u32 choices = votes(cycle != 0);
        while (choices) {
            u32 pick = high(choices & -choices), w = first + pick, k = cycle;
            choices &= choices - 1;
#ifdef __CUDA_ARCH__
            k = __shfl_sync(~0u, cycle, pick);
#endif
            u32 d = w, limit = smaller(base, window);
            while (d <= limit / k) d *= k;
            for (; d > w; d /= k) {
                // Reject a plain periodic copy. The usual parser can
                // cover that with one match instead of four per pair.
                if (extend(src, base, d, base + w, 0) == w) continue;
                for (u32 j = 0; j < 2*w; j += Lanes) {
                    u32 t = j + lane;
                    u32 starts = votes(t < 2*w && pairMatches(src, base + t % w, w,
                                                              t < w ? w : d, t < w ? d : w));
                    while (starts) {
                        u32 x = j + high(starts & -starts);
                        starts &= starts - 1;
                        if (emitPairs(src, base, end, w, x % w, x < w ? w : d,
                                      x < w ? d : w, lane, level, out)) return true;
                    }
                }
            }
        }
    }
    return false;
}

// One warp per segment. Dense probes take every row. When a probe pair
// spans more than two rows, take two copies per stride rounded up to
// whole rows. For intermediate steps keep the ordinary accelerated walk.
// The first distance is explicit even if the preceding segment used it.
HD void recordParse(const u8 *src, u32 n, u32 base, u32 window, int level, Parse &out) {
    u32 step = level < 0 ? u32(-level) : 1;
    u32 end = smaller(base + Segment, n), lane = tid() % Lanes;
    if (base && end - base >= 4 * 8 && step < end - base) {
        for (u32 w = 5; w <= 8; ++w) {
            if (step > 1 && step < 2 * w) continue;
            u32 cycle = rowCycle(src, base, end, w);
            if (!cycle) continue;
            u32 d = w, limit = smaller(base, window);
            while (d <= limit / cycle) d *= cycle;
            for (; d > w; d /= cycle) {
                u32 b = changedByte(word(src, base, end) ^ word(src, base - d, end), w);
                if (b == w) continue;
                u32 first = base + b + 1, rows = (end - base - b) / w;
                bool valid = checkRows(src, first, d, w, rows, end, lane);
#ifdef __CUDA_ARCH__
                valid = __all_sync(~0u, valid);
#endif
                if (!valid) continue;
                u32 period = step == 1 ? 2 : ceilDiv(step + 1, w);
                u32 count = 2 * (rows / period) + smaller(2, rows % period);
                for (u32 j = lane; j < count; j += Lanes) {
                    u32 pos = first - base + (j / 2 * period + j % 2) * w;
                    // One literal per earlier row, plus the leading
                    // phase and any full gaps before the previous row.
                    u32 before = j ? b + j + (j - 1) / 2 * (period - 2) * w : 0;
                    out.match[j] = {u16(pos), u16(before), w - 1, j ? 1 : d + 3};
                }
                if (!lane) {
                    u32 last = (count - 1) / 2 * period + (count - 1) % 2;
                    out.count = count;
                    out.tail = end - first - last * w - (w - 1);
                    out.literals = end - base - count * (w - 1);
                    out.last[0] = d; out.known = 1; out.fresh[0] = 0;
                }
                return;
            }
        }
    }
    // At negative levels, seed the ordinary accelerated search only
    // while two probes and the step fit the shortest alternating copy
    // (four bytes). A dense replacement would defeat acceleration.
    if (step + 2 <= 4 && base && end - base >= 4 * 16 &&
        pairParse(src, base, end, window, lane, level, out)) return;
    if (!lane) out.count = 0;
}

// The entropy tables are shared by a whole block. A few isolated
// record runs add many short copies without making their codes cheap.
// Keep the proposals only where records are the majority of the block.
HD bool keepRecord(const Parse &part, u32 records, u32 parts, Seed &seed) {
    if (2 * records <= parts || !part.count) return false;
    if (part.count != RepeatSeed) return true;
    seed = part.seed;
    return false;
}

struct Scratch {
    alignas(16) u32 litHist[256], hist[3][53], mode[3];
    u32 seqStart[Parts], litStart[Parts], carry[Parts], skip[Parts], nseq, nlit;
    Fse table[3];
    Huffman huf;
};
static_assert(sizeof(Scratch) <= 32768, "keep within Volta shared memory budget");

// The segments were parsed apart, and each wrote the first copy at a distance in full. The
// decoder's last three distances at a segment's start (`last`, zero for unknown: a block
// starts so, the one before it may be raw) are those of the segments before it, so a copy
// at one of them takes its short code, and a segment's first copy that only goes on with
// the copy before it is joined to that (skip).  After three distances of its own a segment
// needs none of this.  MEASURED, size over zstd's: a page of text again and again
// 1.085 -> 1.030, 16-bit samples 1.025 -> 0.973.
HD void link(Parse &p, u32 *last, Event *&prior, u32 pending, u32 &skip) {
    u32 own[3] = {0, 0, 0};
    for (u32 i = 0; i < p.known; ++i) {
        const u32 j = p.fresh[i];
        // Written as the last distance less one: the decoder then has that distance twice if an
        // earlier segment's was the same, and only this segment's own are known from here.
        if (j == 0xffff) { last[0] = last[1] = last[2] = 0; break; }
        Event &e = p.match[j];
        const u32 d = e.off - 3;
        const bool lit = j ? e.pos != p.match[j - 1].pos + p.match[j - 1].len : e.pos || pending;
        own[i] = d;
        if (!j && !lit && d == last[0]) { prior->len += e.len; skip = 1; continue; }
        // The decoder's list here: the i own ones, then what is left of the earlier.
        u32 at = i;
        for (u32 q = 0; q < 3 && at < 3; ++q) {
            const u32 x = last[q];
            if (!x || (i && x == own[0]) || (i > 1 && x == own[1])) continue;
            if (x == d) { e.off = lit ? at + 1 : at; break; }
            ++at;
        }
    }
    if (p.count > skip) prior = &p.match[p.count - 1];
    u32 now[3] = {0, 0, 0}, have = 0;
    for (; have < p.known; ++have) now[have] = p.last[have];
    for (u32 q = 0; q < 3 && have && have < 3; ++q)
        if (last[q] && last[q] != now[0] && last[q] != now[1]) now[have++] = last[q];
    for (u32 q = 0; q < 3; ++q) last[q] = now[q];
}
HD void offsets(Parse *part, Scratch &s, u32 nparts) {
    u32 count = 0, literals = 0, pending = 0, last[3] = {0, 0, 0};
    Event *prior = nullptr;                // the last copy so far
    for (u32 k = 0; k < nparts; ++k) {
        s.skip[k] = 0;
        if (part[k].count) link(part[k], last, prior, pending, s.skip[k]);
        s.seqStart[k] = count; s.litStart[k] = literals; s.carry[k] = pending;
        count += part[k].count - s.skip[k];
        literals += part[k].literals;
        pending = (part[k].count ? 0 : pending) + part[k].tail;
    }
    s.nseq = count; s.nlit = literals;
}
// One warp per segment. The literals pending across empty segments go to its first
// copy, whose short code, if it has one, link chose with them.
HD void gather(const u8 *src, u32 n, Work &work, Symbols &sym, Scratch &s) {
    u32 lane = tid() % Lanes;
    for (u32 k = tid() / Lanes; k < ceilDiv(n, Segment); k += Workers / Lanes) {
        const Parse &part = work.part[k];
        const u8 *in = src + k * Segment;
        u8 *lit = work.out.literals + s.litStart[k];
        for (u32 j = lane; j < part.count; j += Lanes) {
            if (j < s.skip[k]) continue;
            Event m = part.match[j];
            u32 prev = j ? part.match[j - 1].pos + part.match[j - 1].len : 0;
            u32 ll = m.pos - prev;
            for (u32 z = 0; z < ll; ++z) lit[m.before + z] = in[prev + z];
            if (!j) ll += s.carry[k];
            u32 i = s.seqStart[k] + j - s.skip[k], of = high(m.off);
            sym.value[LL][i] = lengthSymbol(ll, false);
            sym.value[ML][i] = lengthSymbol(m.len - 3, true);
            sym.value[OF][i] = symbol(of, of, m.off);
            for (u32 c = 0; c < 3; ++c) { const u32 code = sym.value[c][i] & 63; sym.step[c][i] = u16(code); bump(&s.hist[c][code]); }
        }
        u32 len = smaller(Segment, n - k * Segment);
        for (u32 j = lane; j < part.tail; j += Lanes)
            lit[part.literals - part.tail + j] = in[len - part.tail + j];
    }
}

// One CTA per zstd block. All barriers are block-uniform. Only table
// construction and the three state recurrences need serial symbol order.
HD void encodeBlock(const u8 *src, u32 n, Work &work, Symbols &sym, Scratch &s,
                    int level, bool rawOnly) {
    const bool huffman = level > 0;
    Encoded &out = work.out;
    if (constantBlock(src, n)) {
        if (tid() == 0) { out.kind = 1; out.bytes = 4; }
        return;
    }
    if (rawOnly) {
        if (!tid()) { out.kind = 0; out.bytes = 3 + n; }
        return;
    }
    if (tid() == 0) offsets(work.part, s, ceilDiv(n, Segment));
    for (u32 i = tid(); i < 256; i += Workers) s.litHist[i] = 0;
    for (u32 i = tid(); i < 3 * 53; i += Workers) s.hist[i / 53][i % 53] = 0;
    barrier();
    if (!huffman && !s.nseq) {
        if (!tid()) { out.kind = 0; out.bytes = 3 + n; }
        return;
    }
    gather(src, n, work, sym, s);
    barrier();
    // A zero histogram also keeps literalHeader from choosing RLE for
    // negative levels. Whole-block RLE above is independent of literals.
    if (huffman)
        for (u32 i = tid(); i < s.nlit; i += Workers) bump(&s.litHist[out.literals[i]]);
    barrier();
    u16 *const step[3] = {sym.step[0], sym.step[1], sym.step[2]};
    planBlock(out, s, huffman, [&](u32 c) { return SymbolCodes{sym.value[c]}; }, step);
    for (u32 i = tid(); i < out.streams * StreamWords; i += Workers)
        out.stream[i / StreamWords][i % StreamWords] = 0;
    if (s.nseq)
        for (u32 i = tid(); i < Block / 4; i += Workers) out.seq[i] = 0;
    barrier();
    for (u32 k = tid() / Lanes; k < out.streams; k += Workers / Lanes) {
        u32 split = ceilDiv(s.nlit, out.streams);
        u32 len = smaller(split, s.nlit - split * k);
        u32 size = packLiterals(out.stream[k], StreamWords * 32, out.literals + k * split, len, s.huf.code);
        if (tid() % Lanes == 0) out.streamSize[k] = size;
    }
    const u32 size = s.nseq ? packSequences(out.seq, Block * 8, SymbolFields{sym}, s.nseq, s.table, s.huf.count) : 0;
    if (tid() == 0) out.seqSize = size;
    barrier();
    if (tid() == 0) {
        u32 payload = literalHeader(out, s, out.literals) + sequenceHeader(out, s);
        out.kind = payload < n ? 2 : 0;
        out.bytes = 3 + smaller(payload, n);
    }
}

// ---- Assembly. The stream kernel boundary publishes all block sizes.
// A fixed header handles tiny chunks and the empty frame too.
constexpr u32 FrameHead = 10;
HD void frameHeader(u8 *dst, u32 n, u32 wlog) {
    le(dst, 0xfd2fb528u, 4);
    dst[4] = 0x80; // four-byte content size, no dictionary, no checksum
    dst[5] = (wlog - 10) << 3;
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
    size_t slots = batch < gzenc::wave(n) ? batch : gzenc::wave(n);
    return slots * gzenc::layout(uint32_t(n)).stride;
}

#ifdef GZENC_HOST_REFERENCE
extern "C" size_t gzenc_compress_reference(const void *input, size_t bytes, void *output,
                                           void *temp, size_t tempBytes, int level) {
    using namespace gzenc;
    if (!level || level > 3 || level < ZSTD_minCLevel()) return 0;
    size_t need = gzenc_temp_bytes(1, bytes);
    if (!need || tempBytes < need || !temp || (uintptr_t(temp) & 3) ||
        !output || (!input && bytes)) return 0;
    const u8 *src = (const u8 *)(bytes ? input : output);
    u8 *dst = (u8 *)output;
    u32 n = u32(bytes);
    Layout l = layout(n);
    u32 *map = (u32 *)temp, *cand = l.candidates(temp, 0);
    Work *w = l.work(temp, 0);
    Fast f = level == 3 ? Fast{} : fastPlan(level, n);
    u32 wlog = level == 3 ? 21 : f.wlog;
    const bool rawOnly = fastRawOnly(n, level);
    if (level < 3 && !rawOnly) {
        for (u32 i = 0; i < fastMapWords(n, f); ++i) map[i] = 0;
        if (f.rowLog) for (u32 p = 0; p < n; ++p) seedFar(src, n, p, f, map);
        u32 tab[TileSlots];
        for (u32 base = 0; base < n; base += Span) {
            for (u32 j = 0; j < TileSlots; ++j) tab[j] = 0;
            for (u32 t = 0; t < Group; ++t) tileWarm(src, n, tileFrom(base), base, tab, t, !f.rowLog);
            const u32 end = smaller(base + Span, n);
            for (u32 q = base; q < end; q += Group) {
                Probe s[Group];
                u32 hint[Group];
                for (u32 t = 0; t < Group; ++t) {
                    s[t] = tableProbe<false>(wordsAt<2>(src, q + t, n), n, tileFrom(base), q + t, tab, !f.rowLog);
                    hint[t] = tileProof<true>(src, n, q + t, tableHint(s[t]), map, f);
                }
                for (u32 t = 0; t < Group; ++t) {
                    if (level < 0 && oddLane(t)) hint[t] = oddHint(src, q + t, hint[t], hint[t + 1]);
                    if (q + t < end) cand[q + t] = hint[t];
                    if (!(t & 1)) tilePublish(tab, s[t]);
                }
            }
            scalarSkips(cand, base, end);
        }
    } else if (level == 3) {
        for (u32 i = 0; i < mapWords(n); ++i) map[i] = ~0u;
        for (u32 p = 0; p + 8 <= n; ++p) {
            u64 x = word(src, p, n);
            if (selectedKey(x)) History::add(map, p, hash8(x));
        }
        u32 tab[TileSlots];
        for (u32 base = 0; base < n; base += NearSpan) {
            const u32 from = nearFrom(base), end = smaller(base + NearSpan, n);
            for (u32 j = 0; j < TileSlots; ++j) tab[j] = 0;
            for (u32 t = 0; t < Group; ++t) tileWarm<true>(src, n, from, base, tab, t, false);
            for (u32 q = base; q < end; q += Group) {
                Probe s[Group];
                for (u32 t = 0; t < Group; ++t) {
                    s[t] = tableProbe<true>(wordsAt<2>(src, q + t, n), n, from, q + t, tab, false);
                    for (u32 j = t & ~31u; j < t; ++j)      // earlierPeers
                        if (s[t].entry && s[j].entry && s[j].key == s[t].key) s[t].hint = s[j].entry;
                }
                for (u32 t = 0; t < Group; ++t) {
                    if (q + t < end) cand[q + t] = farHint(src, n, q + t, tableHint(s[t]), map);
                    tilePublish(tab, s[t]);
                }
            }
            scalarSkips(cand, base, end);
        }
    }
    if (!rawOnly) {
        for (u32 base = 0; base < n; base += Block) {
            Parse *part = w[base / Block].part;
            u32 np = ceilDiv(smaller(Block, n - base), Segment), records = 0;
            for (u32 k = 0; k < np; ++k) {
                recordParse(src, n, base + k * Segment, 1u << wlog, level, part[k]);
                records += part[k].count != 0;
            }
            for (u32 k = 0; k < np; ++k) {
                Seed seed{};
                if (keepRecord(part[k], records, np, seed)) continue;
                u32 p = base + k * Segment;
                if (level < 0) parseFast(src, n, p, f, cand, part[k], seed);
                else parseSegment(src, n, p, cand, part[k], level == 3 ? Lead : 0);
            }
        }
    }
    frameHeader(dst, n, wlog);
    u32 pos = FrameHead;
    Scratch shared;
    for (u32 i = 0; i < l.nblocks; ++i) {
        u32 len = smaller(n - i * Block, Block);
        encodeBlock(src + i * Block, len, w[i], l.symbols(temp, 0)[i], shared, level, rawOnly);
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
    int level;
    u32 split;             // parseSplit
    Fast fast[WaveMax];
    __device__ bool valid(u32 i) const {
        return sizes[i] <= maxBytes && (in[i] || !sizes[i]) && out[i];
    }
    __device__ bool rawOnly(u32 i) const {
        return fastRawOnly(u32(sizes[i]), level);
    }
    __device__ const u8 *src(u32 i) const {
        return (const u8 *)(sizes[i] ? in[i] : out[i]); // never read for n == 0
    }
};
static_assert(sizeof(Batch) <= 4096, "kernel parameters, every architecture");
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
// The lanes before this one in its warp with its key.  `have`: this lane has a key.
static __device__ u32 earlierPeers(u32 key, bool have, u32 lane) {
#if __CUDA_ARCH__ >= 700
    const u32 peers = __match_any_sync(~0u, have ? key : ~lane);
#else
    // Pascal has no match instruction: a vote for each bit of the key.
    u32 peers = votes(have);
    for (u32 bit = 1; bit < TileSlots; bit <<= 1) {
        const u32 set = votes((key & bit) != 0);
        peers &= (key & bit) ? set : ~set;
    }
    if (!have) return 0;
#endif
    return peers & mask(lane);
}
// The walk asks for the bytes of EARLY steps at once and keeps them in the thread's registers.
// A step used to ask for its own, and all 128 threads then waited for the card's memory, with too
// few blocks on a processor to fill the time.  MEASURED on an H100, the walk alone, ms a GiB,
// 1 / 4 / 8 steps: -1 12.3 / 8.1 / 7.5, -3 8.3 / 5.3 / 4.8.  A window in shared memory gives no
// more and takes the room of a table on cards with 96 KiB of it.
constexpr u32 Early = 8;
struct EarlyWords {
    Words at[Early];
    __device__ EarlyWords(const u8 *src, u32 n, u32 p) {
#pragma unroll
        for (u32 k = 0; k < Early; ++k, p += Group) at[k] = p < n ? wordsAt<2>(src, p, n) : Words{0, 0, 0, 0};
    }
};
static __global__ void k_near(Batch b) {
    __shared__ u32 tab[TileSlots];
    const u32 i = blockIdx.y, base = blockIdx.x * NearSpan, t = threadIdx.x;
    if (!b.valid(i) || base >= b.sizes[i]) return;
    const u32 n = u32(b.sizes[i]), end = smaller(base + NearSpan, n), from = nearFrom(base);
    const u8 *src = b.src(i);
    u32 *cand = b.layout.candidates(b.temp, i);
    for (u32 j = t; j < TileSlots; j += Group) tab[j] = 0;
    __syncthreads();
    tileWarm<true>(src, n, from, base, tab, t, false);
    __syncthreads();
    for (u32 o = base; o < end; o += Early * Group) {
        const EarlyWords x(src, n, o + t);
#pragma unroll
        for (u32 k = 0; k < Early && o + k * Group < end; ++k) {
            const u32 p = o + k * Group + t;
            Probe s = tableProbe<true>(x.at[k], n, from, p, tab, false);
            __syncthreads();   // every read of the table is done, and the warp whole for the votes
#if __CUDA_ARCH__ < 700
            const u32 peers = earlierPeers(s.key, s.entry != 0, t % 32);
            const u32 entry = __shfl_sync(~0u, s.entry, high(peers | 1));
            if (peers) s.hint = entry;
#endif
            if (p < end) cand[p] = tableHint(s);
            tilePublish(tab, s);
            __syncthreads();
        }
    }
}
// A position sees the ones before it in its warp, which the table did not hold yet.  That changes
// nothing in the table, so it need not hold up the walk (k_near) where a match instruction makes
// it cheap: here the latest lane with the same key stands in for what the slot held.  Its tag is
// not compared: under another tag the first four bytes differ, and farHint finds no match.
// MEASURED on an H100, both passes, ms a GiB: 19.9 like this; with votes for the match, 24.3
// there and 25.5 here.
static __global__ void k_far(Batch b) {
    const u32 i = blockIdx.y;
    if (!b.valid(i)) return;
    const u32 n = u32(b.sizes[i]);
    const u8 *src = b.src(i);
    const u32 *map = (const u32 *)b.layout.slot(b.temp, i);
    u32 *cand = b.layout.candidates(b.temp, i);
    for (u32 j = 0; j < 4; ++j) {
        const u32 p = (4 * blockIdx.x + j) * blockDim.x + threadIdx.x;
        u32 hint = p < n ? cand[p] : 0;
#if __CUDA_ARCH__ >= 700
        const u32 lane = threadIdx.x % Lanes;
        const bool have = p + 8 <= n;
        const u32 key = have ? tileKey(tileHash<true>(fiveBytes(wordsAt<2>(src, p, n))), false) : 0;
        if (const u32 peers = earlierPeers(key, have, lane)) hint = (lane - high(peers)) << 8;
#endif
        hint = p < n ? farHint(src, n, p, hint, map) : 0;
        syncWarp();
        hint = skipHint(hint, threadIdx.x % Lanes);
        if (p < n) cand[p] = hint;
    }
}
static __global__ void k_records(Batch b) {
    u32 i = blockIdx.y, k = blockIdx.x * Warps + threadIdx.x / 32;
    if (!b.valid(i) || b.rawOnly(i) || k * Segment >= b.sizes[i]) return;
    u32 window = b.level == 3 ? Window : 1u << b.fast[i].wlog;
    recordParse(b.src(i), u32(b.sizes[i]), k * Segment, window,
                b.level, b.layout.work(b.temp, i)[k / Parts].part[k % Parts]);
}
template<bool Accelerated>
static __global__ void k_parse(Batch b) {
    static_assert(Parts == 32 && Threads % Parts == 0, "one warp votes on one block");
    // `split` warps to a block, every one of which counts its records and then walks the segments of its own lanes.
    const u32 warp = blockIdx.x * Warps + threadIdx.x / 32, lane = threadIdx.x % 32;
    const u32 i = blockIdx.y, k = warp / b.split * Parts + lane;
    if (!b.valid(i) || b.rawOnly(i)) return;
    const u32 n = u32(b.sizes[i]), p = k * Segment;
    const bool active = p < n;
    Work *w = b.layout.work(b.temp, i);
    const bool record = active && w[k / Parts].part[k % Parts].count;
    const u32 records = bitsSet(votes(record)), parts = bitsSet(votes(active));
    if (b.split > 1) __syncthreads();   // the other warps of the block have counted before a segment is written
    if (!active || lane % b.split != warp % b.split) return;
    Parse &part = w[k / Parts].part[k % Parts];
    Seed seed{};
    if (keepRecord(part, records, parts, seed)) return;
    u32 *cand = b.layout.candidates(b.temp, i);
    if (Accelerated) parseFast(b.src(i), n, p, b.fast[i], cand, part, seed);
    else parseSegment(b.src(i), n, p, cand, part, b.level == 3 ? Lead : 0);
}
static __global__ void k_seed_far(Batch b) {
    u32 i = blockIdx.y;
    if (!b.valid(i) || !b.fast[i].rowLog) return;
    u32 n = u32(b.sizes[i]);
    for (u32 j = 0; j < 4; ++j) {
        u32 p = (4 * blockIdx.x + j) * blockDim.x + threadIdx.x;
        if (p >= n) break;
        seedFar(b.src(i), n, p, b.fast[i], (u32 *)b.layout.slot(b.temp, i));
    }
}
static __global__ void k_tile(Batch b) {
    __shared__ u32 tab[TileSlots];
    const u32 i = blockIdx.y, base = blockIdx.x * Span, t = threadIdx.x;
    if (!b.valid(i) || b.rawOnly(i) || base >= b.sizes[i]) return;
    const u32 n = u32(b.sizes[i]), end = smaller(base + Span, n), from = tileFrom(base);
    const u8 *src = b.src(i);
    const bool keep = !b.fast[i].rowLog;   // by the frame: a launch at level 2 can hold one without a far index
    u32 *cand = b.layout.candidates(b.temp, i);
    for (u32 j = t; j < TileSlots; j += Group) tab[j] = 0;
    __syncthreads();
    tileWarm(src, n, from, base, tab, t, keep);
    __syncthreads();
    for (u32 o = base; o < end; o += Early * Group) {
        const EarlyWords x(src, n, o + t);
#pragma unroll
        for (u32 k = 0; k < Early && o + k * Group < end; ++k) {
            const u32 p = o + k * Group + t;
            const Probe s = tableProbe<false>(x.at[k], n, from, p, tab, keep);
            __syncthreads();   // every read of the table is done
            if (p < end) cand[p] = tableHint(s);
            if (!(t & 1)) tilePublish(tab, s);
            __syncthreads();
        }
    }
}
template<bool Far, bool Odd>
static __global__ void k_proof(Batch b) {
    const u32 i = blockIdx.y, t = threadIdx.x;
    if (!b.valid(i) || b.rawOnly(i)) return;
    const u32 n = u32(b.sizes[i]);
    const u8 *src = b.src(i);
    const Fast f = b.fast[i];
    const u32 *map = (const u32 *)b.layout.slot(b.temp, i);
    u32 *cand = b.layout.candidates(b.temp, i);
    for (u32 j = 0; j < 4; ++j) {
        const u32 p = (4 * blockIdx.x + j) * blockDim.x + t;
        u32 hint = p < n ? tileProof<Far>(src, n, p, cand[p], map, f) : 0;
        syncWarp();
        if (Odd) {
            const u32 next = __shfl_sync(~0u, hint, (t + 1) % 32);
            if (oddLane(t)) hint = oddHint(src, p, hint, next);
            syncWarp();
        }
        hint = skipHint(hint, t % Lanes);
        if (p < n) cand[p] = hint;
    }
}
static __global__ void k_encode(Batch b) {
    __shared__ Scratch shared;
    u32 i = blockIdx.y, k = blockIdx.x;
    if (!b.valid(i) || k >= blocks(u32(b.sizes[i]))) return;
    encodeBlock(b.src(i) + k * Block, smaller(Block, u32(b.sizes[i]) - k * Block),
                b.layout.work(b.temp, i)[k], b.layout.symbols(b.temp, i)[k], shared,
                b.level, b.rawOnly(i));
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
        if (!k) frameHeader(dst, n, b.level == 3 ? 21 : b.fast[i].wlog);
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
enum Stage { Clear, Index, Near, Find, Records, ParseStage, Encode, Assemble, StageCount };
#ifdef GZENC_TIMING
#define GZENC_MARK(stage) do { if (marks) { \
    err = cudaEventRecord(marks[(first / perWave) * StageCount + (stage)], stream); \
    if (err != cudaSuccess) { cudaGetLastError(); return err; } \
} } while (0)
#else
#define GZENC_MARK(stage) ((void)0)
#endif
// The warps that share a block's 32 segments in the parse.  A warp waits for its slowest lane, so
// fewer segments a warp take less time where the card has room for more warps, and more where it
// has not: one processor's registers hold about 36 of them.  MEASURED on an H100 (132
// processors), the parse of -3, ms a GiB at one, two and four warps: 2,048 blocks 22.0, 19.7
// and 27.8; 1,024 blocks 38, 33 and 32; 512 blocks 72, 59 and 51.
static cudaError_t parseSplit(u32 blocks, u32 &split) {
    int device = 0, processors = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) { cudaGetLastError(); return err; }
    split = 1;
    while (split < Warps && u64(blocks) * split * 2 <= u64(processors) * 40) split *= 2;
    return cudaSuccess;
}
static cudaError_t submit(const void *const *in, const size_t *sizes, size_t maxBytes,
                          size_t batch, void *temp, size_t tempBytes, void *const *out,
                          size_t *written, int *statuses, cudaStream_t stream,
                          int level, const size_t *hostSizes, cudaEvent_t *marks = nullptr) {
    (void)marks;
    if (!level || level > 3 || level < ZSTD_minCLevel() || !hostSizes) return cudaErrorInvalidValue;
    size_t need = gzenc_temp_bytes(batch, maxBytes);
    if (!need || tempBytes < need || !temp || (uintptr_t(temp) & 3) ||
        !in || !sizes || !out || !written || !statuses) return cudaErrorInvalidValue;
    u32 n = u32(maxBytes);
    Layout l = layout(n);
    const u32 perWave = wave(maxBytes);
    for (size_t first = 0; first < batch; ) {
        const size_t left = batch - first;
        const u32 count = left < perWave ? u32(left) : perWave;
        Batch b{in + first, sizes + first, out + first, written + first,
                statuses + first, temp, l, n, level, 1, {}};
        cudaError_t err;
        u32 searchBytes = n, clearWords = 0;
        if (level < 3) {
            searchBytes = 0;
            // Only launch dimensions are shared. Pass each policy by value
            // so a second stream cannot change one while a kernel runs.
            for (u32 i = 0; i < count; ++i) {
                if (hostSizes[first + i] > n) continue;
                u32 size = u32(hostSizes[first + i]);
                b.fast[i] = fastPlan(level, size);
                if (!size || fastRawOnly(size, level)) continue;
                if (searchBytes < size) searchBytes = size;
                u32 words = fastMapWords(size, b.fast[i]);
                if (clearWords < words) clearWords = words;
            }
        }
        const bool search = searchBytes != 0;
        if (search && (err = parseSplit(ceilDiv(searchBytes, Block) * count, b.split)) != cudaSuccess) return err;
        if (!search) {
            for (int i = Clear; i <= ParseStage; ++i) GZENC_MARK(i);
        } else if (level < 3) {
            if (clearWords) {
                err = cudaMemset2DAsync(temp, l.stride, 0, clearWords * sizeof(u32), count, stream);
                if (err != cudaSuccess) { cudaGetLastError(); return err; }
            }
            GZENC_MARK(Clear);
            if (clearWords) {
                k_seed_far<<<dim3(ceilDiv(searchBytes, 256 * 4), count), 256, 0, stream>>>(b);
                if ((err = cudaGetLastError()) != cudaSuccess) return err;
            }
            GZENC_MARK(Index);
            k_tile<<<dim3(ceilDiv(searchBytes, Span), count), Group, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(Near);
            dim3 proofs(ceilDiv(searchBytes, 256 * 4), count);
            if (clearWords)     k_proof<true, false><<<proofs, 256, 0, stream>>>(b);
            else if (level > 0) k_proof<false, false><<<proofs, 256, 0, stream>>>(b);
            else                k_proof<false, true><<<proofs, 256, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
        } else {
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
            k_near<<<dim3(ceilDiv(n, NearSpan), count), Group, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(Near);
            k_far<<<dim3(ceilDiv(n, 256 * 4), count), 256, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
        }
        if (search) {
            GZENC_MARK(Find);
            k_records<<<dim3(ceilDiv(searchBytes, Segment * Warps), count), Threads, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(Records);
            dim3 grid(ceilDiv(ceilDiv(searchBytes, Block) * b.split, Warps), count);
            if (level < 0)
                k_parse<true><<<grid, Threads, 0, stream>>>(b);
            else
                k_parse<false><<<grid, Threads, 0, stream>>>(b);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
            GZENC_MARK(ParseStage);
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
                                    cudaStream_t stream, int level, const size_t *hostSizes) {
    return gzenc::submit(in, sizes, maxBytes, batch, temp, tempBytes, out, written, statuses, stream, level, hostSizes);
}
#endif
#undef HD
