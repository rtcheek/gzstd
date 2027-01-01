// gzent.h -- the GPU encoders' entropy coding: FSE tables, Huffman literals, the
// parallel bitstreams and a block's section headers. gzenc.cu (levels up to 3) and
// gzlv.cu (4 to 22) both write their frames with it. Moved out of gzenc.cu in
// v0.19.11, when levels 4 to 22 stopped needing libzstd's writer on the host.
//
// Format constants and FSE conventions follow the Zstandard format (RFC 8878).
// Without __CUDACC__ this is a scalar coder, one thread and one lane.
#pragma once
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

constexpr u32 Block = 128u << 10, Threads = 128;
constexpr u32 HufLog = 11;
enum { LL, OF, ML };

HD u32 smaller(u32 a, u32 b) { return a < b ? a : b; }
HD u32 ceilDiv(u32 x, u32 y) { return (x + y - 1) / y; }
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
// What the lanes of a warp have between them, all of them asking; one lane has only its own.
HD u32 lanesWith(bool mine) {
#ifdef __CUDA_ARCH__
    return __popc(__ballot_sync(~0u, mine));
#else
    return mine;
#endif
}
HD u32 maxOfLanes(u32 v) {
#ifdef __CUDA_ARCH__
#pragma unroll
    for (u32 d = 16; d; d >>= 1) { const u32 x = __shfl_xor_sync(~0u, v, d); if (x > v) v = x; }
    v = __shfl_sync(~0u, v, 0);      // (the same in all already: for scripts/check-warp-sync.py to know)
#endif
    return v;
}
HD u32 fromNextLane(u32 v) { // the last lane: its own
#ifdef __CUDA_ARCH__
    return __shfl_down_sync(~0u, v, 1);
#else
    return v;
#endif
}
// Of the lanes with the same `v`, of so many bits: how many there are, and how many below.
HD u32 lanesAlike(u32 v, u32 bits, u32 &below) {
#ifdef __CUDA_ARCH__
    u32 same = ~0u;
    for (u32 b = 0; b < bits; ++b) {
        const bool set = v >> b & 1;
        const u32 with = __ballot_sync(~0u, set);
        same &= set ? with : ~with;
    }
    below = __popc(same & ((1u << (tid() % Lanes)) - 1));
    return __popc(same);
#else
    (void)v; (void)bits;
    below = 0;
    return 1;
#endif
}
HD void copyBytes(u8 *dst, const u8 *src, u32 n) {
    for (u32 i = tid(); i < n; i += Workers) dst[i] = src[i];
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
// Built by a warp: its first lane plans, all of them lay the cells out.
template<u32 Symbols, u32 Cells>
struct FseOf {
    int norm[Symbols];
    u32 start[Symbols], cursor[Symbols], code[Symbols], log, last;
    u8 spread[Cells];
    u16 next[Cells];

    // Give rare symbols a cell first. Distribute the remaining cells in
    // proportion to remaining occurrences, reserving one per later symbol.
    HD void normalize(const u32 *hist, u32 n, u32 alphabet, u32 bits) { // one lane's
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
    // The whole warp's.  fixed: the format's own table, whose rarest symbols (-1) have the last cells.
    HD void build(u32 alphabet, bool fixed) {
        const u32 lane = tid() % Lanes, size = 1u << log, step = size / 2 + size / 8 + 3;
        if (!lane) {
            u32 limit = size, pos = 0, base = 0;
            if (fixed)
                for (u32 s = 0; s < alphabet; ++s) if (norm[s] < 0) spread[--limit] = u8(s);
            for (u32 s = 0; s < alphabet; ++s) {
                const int f = norm[s];
                start[s] = cursor[s] = base;
                if (f < 0) norm[s] = 1;
                base += f < 0 ? 1 : f;
                if (fixed)
                    for (int i = 0; i < f; ++i) {
                        spread[pos] = u8(s);
                        do { pos = (pos + step) & (size - 1); } while (pos >= limit);
                    }
            }
        }
        syncWarp();
        for (u32 s = 0; s < alphabet; ++s) {
            const u32 f = norm[s], base = start[s];
            if (!fixed) for (u32 i = lane; i < f; i += Lanes) spread[(base + i) * step & (size - 1)] = u8(s);
            // Cells of a symbol leave width bits of the state behind, or one fewer (encode).
            if (s % Lanes == lane && f) {
                const u32 width = log - high(f);
                code[s] = ((width << 10) - (f << width)) << 16 | ((base - f) & 0xffff);
            }
        }
        syncWarp();
        // A symbol's states in order, from start on.
        for (u32 first = 0; first < size; first += Lanes) {
            const u32 i = first + lane, s = i < size ? spread[i] : 63;
            u32 before, at = 0;
            const u32 all = lanesAlike(s, 6, before);
            if (i < size) { at = cursor[s] + before; next[at] = u16(size + i); }
            syncWarp();
            if (i < size && before + 1 == all) cursor[s] = at + 1;
            syncWarp();
        }
    }
    // States are biased by table size. The first state in a symbol's
    // contiguous range initializes the terminal symbol without emitting bits.
    HD u32 init(u32 s) const { return next[start[s]]; }
    // One step of the state, by code[symbol]: the bits it leaves, and in the low four how many.
    HD u16 encode(u32 &state, u32 code) const {
        const u32 width = u32(int(state) + (int(code) >> 16)) >> 10;
        const u16 bits = u16(((state & mask(width)) << 4) | width);
        state = next[int(state >> width) + int(int16_t(code))];
        return bits;
    }
    // One lane's: how the table is sent (0: the format's; 1: one symbol; 2: its own), and its header.
    HD u32 plan(u32 which, const u32 *hist, u32 n, u8 *dst, u32 &bytes) {
        const u32 alphabet = symbols(which);
        bytes = 0;
        for (u32 s = 0; s < alphabet; ++s) {
            if (n > 2 && hist[s] == n) {
                log = 0;
                for (u32 j = 0; j < alphabet; ++j) norm[j] = j == s;
                dst[0] = u8(s); bytes = 1;
                return 1;
            }
        }
        if (n < (which == OF ? 32u : 64u)) {
            log = which == OF ? 5 : 6;
            for (u32 s = 0; s < alphabet; ++s) norm[s] = predefined(which, s);
            return 0;
        }
        u32 bits = (n >= 1024 ? 9 : n >= 256 ? 8 : 7) - (which == OF);
        normalize(hist, n, alphabet, bits);
        bytes = describe(dst);
        return 2;
    }
    HD static u32 symbols(u32 which) { return which == LL ? 36 : which == ML ? 53 : 29; }
};
using Fse = FseOf<53, 512>;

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
    HD void append(u64 a, u32 na, u64 b = 0, u32 nb = 0) { // na < 64 where nb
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
            const u32 start = pos + scan - width;
            const bool both = width <= 64;       // nearly always: one value
            putAt(dst, start, both && nb ? a | b << na : a, both ? width : na);
            if (!both) putAt(dst, start + na, b, nb);
        }
        pos += total;
    }
    HD u32 close(u32 value, u32 width, bool writes) const {
        if (pos + width + 1 > cap) return Block + 1; // force raw block
        if (writes) putAt(dst, pos, value | (1u << width), width + 1);
        return (pos + width + 8) / 8;
    }
};
// ---- Huffman. Leaf keys in order of frequency, then byte: every thread places its own.
// Then one warp's: its first lane merges two sorted queues and records parents, and all of
// them take the depths.
struct Huffman {
    u32 keys[256], nodes[512], parent[512], count[Lanes > HufLog ? Lanes : HufLog + 1], first[HufLog + 1];
    u32 code[256];
    u8 weight[256];
    FseOf<HufLog + 1, 64> fse;       // of the weights

    // Every thread of the block.  The bytes that do not come at all are first, code 0.
    HD void sort(const u32 *hist) {
#ifdef __CUDA_ARCH__
        static_assert(2 * Workers == 256);
        const u32 a = tid(), b = a + Workers, ka = hist[a] << 8 | a, kb = hist[b] << 8 | b;
        u32 ra = 0, rb = 0;
        for (u32 j = 0; j < 256; j += 4) {
            const uint4 h = *(const uint4 *)(hist + j);
            const u32 x = h.x << 8 | j, y = h.y << 8 | (j + 1), z = h.z << 8 | (j + 2), w = h.w << 8 | (j + 3);
            ra += (x < ka) + (y < ka) + (z < ka) + (w < ka);
            rb += (x < kb) + (y < kb) + (z < kb) + (w < kb);
        }
        keys[ra] = ka; keys[rb] = kb;
        code[a] = code[b] = 0;
#else
        for (u32 i = 0; i < 256; ++i) { keys[i] = hist[i] << 8 | i; code[i] = 0; }
        for (u32 i = 128; i; ) sift(--i, 256);
        for (u32 i = 255; i; --i) {
            u32 x = keys[0]; keys[0] = keys[i]; keys[i] = x;
            sift(0, i);
        }
#endif
    }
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
    // A warp's, at least two live bytes: the codes, and how many leaves have each length
    // (count).  Returns the highest live byte.
    HD u32 make(u32 &longest) {
        const u32 lane = tid() % Lanes;
        u32 dead = 0;
        for (u32 bit = 128; bit; bit >>= 1) if (keys[dead + bit - 1] < 256) dead += bit;
        const u32 n = 256 - dead, root = 2 * n - 2, *leaves = keys + dead;
        u32 last = 0;
        for (u32 i = lane; i < n; i += Lanes) {
            const u32 k = leaves[i];
            nodes[i] = k >> 8;
            if ((k & 255) > last) last = k & 255;
        }
        last = maxOfLanes(last);
        syncWarp();
        if (!lane) {
            constexpr u32 None = ~0u;
            u32 leaf = 0, inner = n, a = nodes[0], b = None;
            for (u32 k = n; k <= root; ++k) {
                u32 sum = 0;
                for (u32 child = 0; child < 2; ++child) {
                    if (a <= b) { parent[leaf++] = k; sum += a; a = leaf < n ? nodes[leaf] : None; }
                    else { parent[inner++] = k; sum += b; b = inner < k ? nodes[inner] : None; }
                }
                nodes[k] = sum;
                if (inner == k) b = sum;
            }
            nodes[root] = 0;
            for (u32 j = root; j-- > n; ) nodes[j] = nodes[parent[j]] + 1;
        }
        syncWarp();
        u32 held = 0;                 // lane l counts the leaves of length l
        for (u32 at = 0; at < n; at += Lanes) {
            const u32 i = at + lane, len = i < n ? smaller(nodes[parent[i]] + 1, HufLog) : 0;
            for (u32 l = 1; l <= HufLog; ++l) {
                const u32 c = lanesWith(len == l);
                if (Lanes == 1) count[l] = (at ? count[l] : 0) + c;
                else if (l == lane) held += c;
            }
        }
        if (Lanes > 1) count[lane] = held;
        else count[0] = 0;
        syncWarp();
        if (!lane) {
            u32 used = 0;
            for (u32 l = 1; l <= HufLog; ++l) used += count[l] << (HufLog - l);
            // Clamping deep leaves overfills the tree. Split one shorter leaf
            // and remove one longest leaf per excess unit of Kraft space.
            while (used > (1u << HufLog)) {
                u32 k = HufLog - 1;
                while (!count[k]) --k;
                --count[k]; count[k + 1] += 2; --count[HufLog]; --used;
            }
        }
        syncWarp();
        u32 over[HufLog + 1], depth = 1;     // over[l]: the leaves longer than l, the rarest
        over[HufLog] = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 l = HufLog; l; --l) {
            const u32 c = count[l];
            if (c && l > depth) depth = l;
            over[l - 1] = over[l] + c;
        }
        longest = depth;
        if (!lane) {
            u32 prefix = 0;
            for (u32 l = depth; l; --l) { first[l] = prefix; prefix = (prefix + count[l]) >> 1; }
        }
        for (u32 i = lane; i < n; i += Lanes) {
            u32 len = 1;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (u32 l = 1; l < HufLog; ++l) len += i < over[l];
            code[leaves[i] & 255] = len;
        }
        syncWarp();
        for (u32 at = 0; at < 256; at += Lanes) {      // codes of a length go up with the bytes
            const u32 s = at + lane, len = code[s];
            u32 before;
            const u32 all = lanesAlike(len, 4, before), value = first[len] + before;
            weight[s] = u8(len ? depth + 1 - len : 0);
            if (len) code[s] = value << 4 | len;
            syncWarp();
            if (len && before + 1 == all) first[len] = value + 1;
            syncWarp();
        }
        return last; // the highest symbol's weight is implicit
    }
    // A warp's: the tree's description, at most 128 bytes, and their number.
    HD u32 header(u8 *dst, u32 last, u32 depth) {
        const u32 lane = tid() % Lanes, live = 256 - absent(), top = weight[last];
        u32 *const weights = nodes, *const words = parent;     // how many bytes have each; the bits
        u16 *const steps = (u16 *)(nodes + 64);
        for (u32 w = lane; w <= HufLog; w += Lanes)
            weights[w] = !w ? last + 1 - live : w > depth ? 0 : count[depth + 1 - w] - (w == top);
        for (u32 i = lane; i < 64; i += Lanes) words[i] = 0;
        syncWarp();
        u32 size = 0;
        if (last > 2 && weights[weight[0]] != last) {
            if (!lane) {
                fse.normalize(weights, last, HufLog + 1, 6);
                fse.cursor[0] = fse.describe(dst + 1);
            }
            syncWarp();
            const u32 h = fse.cursor[0];
            syncWarp();
            fse.build(HufLog + 1, false);
            syncWarp();
            // Two states, for the even bytes and the odd; at most 255 weights x 6 bits.
            for (u32 which = lane; which < 2; which += Lanes) {
                u32 i = last - 1 - ((last - 1 - which) & 1);
                u32 state = fse.init(weight[i]);
                steps[i] = 0;
                while (i >= 2) { i -= 2; steps[i] = fse.encode(state, fse.code[weight[i]]); }
                fse.cursor[which] = state;
            }
            syncWarp();
            WarpBits bits{words, 64 * 32, 0};
            for (u32 at = 0; at < last; at += Lanes) {
                const u32 j = at + lane, v = j < last ? steps[last - 1 - j] : 0;
                bits.append(v >> 4, v & 15);
            }
            const u32 states = (fse.cursor[1] & mask(fse.log)) | (fse.cursor[0] & mask(fse.log)) << fse.log;
            const u32 all = h + bits.close(states, 2 * fse.log, !lane);
            syncWarp();
            if (all < 128 && (last > 128 || all < (last + 1) / 2)) {
                for (u32 i = lane; i < all - h; i += Lanes) dst[1 + h + i] = u8(words[i / 4] >> (8 * (i % 4)));
                if (!lane) dst[0] = u8(all);
                size = all + 1;
            }
        }
        if (size || last > 128) return size; // 0: unrepresentable, send raw literals
        if (!lane) dst[0] = u8(127 + last);
        for (u32 i = 2 * lane; i < last; i += 2 * Lanes)
            dst[1 + i / 2] = u8(weight[i] << 4 | (i + 1 < last ? weight[i + 1] : 0));
        return 1 + (last + 1) / 2;
    }
    HD u32 absent() const {
        u32 dead = 0;
        for (u32 bit = 128; bit; bit >>= 1) if (keys[dead + bit - 1] < 256) dead += bit;
        return dead;
    }
};

// Four literals a lane at a time, the last first: at most 44 bits.
HD u32 packLiterals(u32 *dst, u32 cap, const u8 *lit, u32 n, const u32 *code) {
    WarpBits bits{dst, cap, 0};
    for (u32 i = 0; i < n; i += 4 * Lanes) {
        const u32 j = i + 4 * (tid() % Lanes);
        u64 v = 0;
        u32 width = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 k = 0; k < 4; ++k) {
            const u32 c = j + k < n ? code[lit[n - 1 - j - k]] : 0;
            v |= u64(c >> 4) << width;
            width += c & 15;
        }
        bits.append(v, width);
    }
    return bits.close(0, 0, tid() % Lanes == 0);
}

// The low 'bits' of LL, ML-3 or Offset_Value are exactly the extra bits. This
// packing holds 21 of them: an offset code past 21 needs its own fields.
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
// A table's states, from the last sequence to the first: each leaves bits, and the next depends
// on it.  EVERY LANE TAKES A STRETCH OF THEM: it starts a little past it from a state that need
// not be the right one, and by its own stretch has mostly fallen in with the states of the whole
// (two states that emit the same symbol end in one, or in neighbours).  Where the lane above
// ended elsewhere than this one began, it goes over its stretch again as far as the two part,
// until all agree.  step holds sequence i's symbol for this table, and then what it leaves;
// code(i) is that symbol, for those gone over.
template<class Codes>
HD void chain(Fse &f, const Codes &code, u16 *step, u32 n) {
    constexpr u32 Ahead = 24;
    const u32 lane = tid() % Lanes, each = ceilDiv(n, Lanes), lo = smaller(n, lane * each), hi = smaller(n, lo + each);
    u32 state = 0;
    if (lo < hi && hi < n) {
        u32 j = smaller(hi + Ahead, n) - 1;
        state = f.init(step[j]);
        while (j > hi) f.encode(state, f.code[step[--j]]);
    }
    syncWarp();
    u32 in = state;                   // the state its stretch begins with; and `state`, ends with
    if (lo < hi) {
        u32 j = hi;
        if (hi == n) { state = f.init(step[--j]); step[j] = 0; }
        u32 ahead = j > lo ? f.code[step[j - 1]] : 0;         // asked for before it is needed
        while (j > lo) {
            const u32 c = ahead;
            --j;
            if (j > lo) ahead = f.code[step[j - 1]];
            step[j] = f.encode(state, c);
        }
    }
    for (;;) {
        const u32 above = fromNextLane(state);
        const bool todo = lo < hi && hi < n && above != in;
        if (!lanesWith(todo)) break;
        if (todo) {
            u32 now = above, was = in, j = hi;
            while (j > lo && now != was) {
                const u32 c = f.code[code(--j)];
                f.encode(was, c);
                step[j] = f.encode(now, c);
            }
            if (now != was) state = now;     // else it ends as it did
            in = above;
        }
    }
    if (!lane) f.last = state & mask(f.log);
}
// One sequence as the bitstream takes it: each table's state bits and their
// width (Fse::encode), each code's extra bits and theirs.
struct Fields { u32 step[3], extra[3], width[3]; };
// The whole block's: a warp takes a stretch of the sequences, from the last on, once each knows
// how many bits come before it (before: Workers / Lanes and one more, of shared memory).
// Returns the bytes, to every thread.
template<class Seqs>
HD u32 packSequences(u32 *dst, u32 cap, const Seqs &s, u32 n, const Fse *f, u32 *before) {
    constexpr u32 Warps = Workers / Lanes;
    const u32 lane = tid() % Lanes, own = tid() / Lanes;
    const u32 each = ceilDiv(ceilDiv(n, Warps), Lanes) * Lanes, lo = smaller(n, own * each), hi = smaller(n, lo + each);
    if (Warps > 1) {
        u32 width = 0;
        for (u32 j = lo + lane; j < hi; j += Lanes) width += s.width(n - 1 - j);
#ifdef __CUDA_ARCH__
#pragma unroll
        for (u32 d = 16; d; d >>= 1) width += __shfl_xor_sync(~0u, width, d);
#endif
        if (!lane) before[own + 1] = width;
        if (!tid()) before[0] = 0;
        barrier();
        if (!tid()) for (u32 w = 1; w <= Warps; ++w) before[w] += before[w - 1];
        barrier();
    }
    WarpBits bits{dst, cap, Warps > 1 ? before[own] : 0};
    for (u32 k = lo; k < hi; k += Lanes) {
        const u32 j = k + lane;
        u32 a = 0, na = 0, nb = 0;
        u64 b = 0;
        if (j < hi) {
            const Fields q = s.get(n - 1 - j);
            u32 of = q.step[OF], ml = q.step[ML], ll = q.step[LL];
            a = (of >> 4) | ((ml >> 4) << (of & 15)) |
                ((ll >> 4) << ((of & 15) + (ml & 15)));
            na = (of & 15) + (ml & 15) + (ll & 15);
            u32 l = q.width[LL], m = q.width[ML];
            b = q.extra[LL] | (u64(q.extra[ML]) << l) | (u64(q.extra[OF]) << (l + m));
            nb = l + m + q.width[OF];
        }
        bits.append(a, na, b, nb);
    }
    if (Warps > 1) bits.pos = before[Warps];
    u32 shift = f[ML].log + f[OF].log;
    u32 v = f[ML].last | (f[OF].last << f[ML].log) | (f[LL].last << shift);
    return bits.close(v, shift + f[LL].log, !tid());
}

// Out is a block's record: gzenc.cu's Encoded, gzlv_encode.h's Coded. Shared is
// its shared memory. Both name the fields used here alike.
// Every thread of the block, once its symbols are counted: a warp a table, with its states,
// and one the literals' code.
template<class Out, class Shared, class Codes>
HD void planBlock(Out &out, Shared &s, bool huffman, const Codes &codes, u16 *const *step) {
    const u32 lane = tid() % Lanes;
    if (huffman) s.huf.sort(s.litHist);
    barrier();
    const bool tree = huffman && s.nlit >= 32 && s.huf.keys[255] >> 8 != s.nlit;
    u32 last = 0, depth = 0;
    for (u32 c = tid() / Lanes; c < 4; c += Workers / Lanes) {
        if (c == 3) { if (tree) last = s.huf.make(depth); }
        else if (!lane) {
            out.fseSize[c] = 0;
            if (s.nseq) s.mode[c] = s.table[c].plan(c, s.hist[c], s.nseq, out.fseHeader[c], out.fseSize[c]);
        }
    }
    // THE WARP MUST BE WHOLE BEFORE build() AND chain().  Without this barrier the compiler joined
    // the two tests of nseq, and lane 0 met the others only after the chain: Volta and later wait
    // at its __syncwarp, but on Pascal that is no instruction, and 31 lanes copied out states lane 0
    // had not computed.  v0.19.11 and .12 wrote corrupt frames there, at -4 to -22, exit 0
    // (scripts/check-warp-sync.py looks for this shape in every kernel).
    barrier();
    for (u32 c = tid() / Lanes; c < 4; c += Workers / Lanes) {
        if (c == 3) {
            const u32 size = tree ? s.huf.header(out.tree, last, depth) : 0;
            if (!lane) { out.treeSize = size; out.streams = !size ? 0 : s.nlit < 256 ? 1 : 4; }
        } else if (s.nseq) {
            s.table[c].build(Fse::symbols(c), s.mode[c] == 0);
            chain(s.table[c], codes(c), step[c], s.nseq);
        }
    }
    barrier();
}
template<class Out, class Shared>
HD u32 literalHeader(Out &out, const Shared &s, const u8 *literals) {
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
    bool rle = n > 1 && s.litHist[literals[0]] == n;
    out.litHead = n < 32 ? 1 : n < 4096 ? 2 : 3;
    u32 hdr = n < 32 ? n << 3 : (n << 4) | (n < 4096 ? 4 : 12);
    le(out.litHeader, hdr | u32(rle), out.litHead);
    out.litSize = rle ? 1 : n;
    return out.litHead + out.litSize;
}
template<class Out, class Shared>
HD u32 sequenceHeader(Out &out, const Shared &s) {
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

} // namespace gzenc
