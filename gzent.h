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
HD u32 packLiterals(u32 *dst, u32 cap, const u8 *lit, u32 n, const u32 *code) {
    WarpBits bits{dst, cap, 0};
    for (u32 i = 0; i < n; i += Lanes) {
        u32 j = i + tid() % Lanes;
        u32 v = j < n ? code[lit[n - 1 - j]] : 0;
        bits.append(v >> 4, v & 15);
    }
    return bits.close();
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
// A warp coalesces global accesses around the one serial recurrence.
// No state resets at tile boundaries.
constexpr u32 Tile = 256;
struct FseTile { u8 code[Tile]; u16 emitted[Tile]; };
// code(i) is sequence i's symbol for this table.
template<class Codes>
HD void chain(Fse &f, const Codes &code, u16 *step, u32 n, FseTile &tile) {
    u32 lane = tid() % Lanes, state = 0;
    for (u32 end = n; end; ) {
        u32 len = smaller(end, Tile), start = end - len;
        for (u32 j = lane; j < len; j += Lanes) tile.code[j] = u8(code(start + j));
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
// One sequence as the bitstream takes it: each table's state bits and their
// width (Fse::encode), each code's extra bits and theirs.
struct Fields { u32 step[3], extra[3], width[3]; };
template<class Seqs>
HD u32 packSequences(u32 *dst, u32 cap, const Seqs &s, u32 n, const Fse *f) {
    WarpBits bits{dst, cap, 0};
    for (u32 k = 0; k < n; k += Lanes) {
        u32 j = k + tid() % Lanes;
        u32 a = 0, na = 0, nb = 0;
        u64 b = 0;
        if (j < n) {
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
    u32 shift = f[ML].log + f[OF].log;
    u32 v = f[ML].last | (f[OF].last << f[ML].log) | (f[LL].last << shift);
    return bits.close(v, shift + f[LL].log);
}

// Out is a block's record: gzenc.cu's Encoded, gzlv_encode.h's Coded. Shared is
// its shared memory. Both name the fields used here alike.
template<class Out, class Shared>
HD void planLiterals(Out &out, Shared &s) {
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
