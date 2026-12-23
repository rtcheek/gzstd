// gzdec.cu -- gzstd's own batched GPU zstd decoder (v0.18.75), replacing nvCOMP's batched
// decompressor on every GPU decode path.  Prototype D1 (gpu-zstd-encoder/decode): blocks entropy-decode
// in parallel, and each frame's sequences execute across many CTAs in ordered 8 KiB pages.  Reads any
// dictionary-free frame with a declared content size of at most 128 MiB (16 before v0.19.11); the caller verifies XXH64.

// Batched, dictionary-free Zstandard decoder. See D1.md for the staging,
// workspace bounds and verification procedure. No libzstd calls in this file.
#include "gzdec.h"
#include <stdint.h>

#ifdef __CUDACC__
#include <cuda/atomic>
#include <new>
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace d1 {
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
// 128 MiB: the largest frame gzstd's cards write (--ultra -22's window).  It was
// 16 MiB, nvCOMP's cap, until v0.19.11, but nothing here needs that: a larger
// frame takes more rounds, and its page directory 57 KiB more of workspace.
constexpr u32 MaxFrame = 128u << 20, MaxBlock = 128u << 10;
// Small batches can keep a whole typical frame's tuples and literals live.
// Pool includes the frame directories. Never allocate on the submission path.
constexpr u32 Slots = 1536, Arena = 16u << 20, Pool = 1280u << 20;
constexpr u32 Threads = 512, Page = 8192, Parts = MaxBlock / Page;
constexpr u32 MaxJobs = MaxFrame / Page + Slots;
static_assert(Page % Threads == 0 && MaxBlock % Page == 0);
enum { LL, OF, ML, Weight };
enum { Raw, Rle, Compressed, Repeat };

HD u32 smaller(u32 x, u32 y) { return x < y ? x : y; }
HD u32 high(u32 x) { // x != 0
#ifdef __CUDA_ARCH__
    return 31 - __clz(x);
#else
    return 31 - __builtin_clz(x);
#endif
}
HD u32 mask(u32 n) { return (1u << n) - 1; } // 0..31
HD u32 le(const u8 *p, u32 n) {
    u32 x = 0;
    for (u32 i = 0; i < n; ++i) x |= u32(p[i]) << (8 * i);
    return x;
}
HD u32 tid() {
#ifdef __CUDA_ARCH__
    return threadIdx.x;
#else
    return 0;
#endif
}
HD void sync() {
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
}
HD bool any(bool p) {
#ifdef __CUDA_ARCH__
    return __syncthreads_or(p);
#else
    return p;
#endif
}

struct Span {
    const u8 *p;
    u32 n;
    HD void skip(u32 k) { p += k; n -= k; } // k already checked
};
struct Reps { u32 a, b, c; };
struct History {
    Span tree, tables[3]; // owner literal payload and owner sequence headers
};
struct Block {
    Span lit, tree, seq, owner[3];
    u32 kind, mode, streams, literals, count, at;
    // Written by the entropy CTA and consumed only in subsequent kernels.
    u32 size, tail;
    Reps end;
    bool failed;
    // First tuple whose output intersects each 8 KiB page, or count for
    // a literal tail. At most floor(128 KiB / 3) tuples per block.
    uint16_t first[Parts];
    u32 base;
    Reps incoming;
};
// J bounds the page directory: MaxJobs for the batched decoder's frames, more
// for a streamed frame's larger rounds (v0.19.9), whose own type leaves the
// batched Frame's size, and so its workspace arithmetic, untouched.
template<u32 J> struct FrameT {
    const u8 *next;
    size_t left;
    History history;
    u32 window, expected, produced, count;
    Reps reps;
    int status;
    bool last;
    // The lowest output address a match may read: 0 for a whole frame; for a
    // streamed job, the start of the history before its output (v0.19.9).
    u32 floor;
    u32 jobs, ticket, published, stop;
    u32 job[J]; // packed (block, page within block)
    Block blocks[Slots];
};
using Frame = FrameT<MaxJobs>;

HD int header(Frame &f, const u8 *p, size_t n, u8 *out, size_t cap) {
    f.last = false;
    f.produced = f.count = 0;
    if (!p || n < 5) return GZDEC_CORRUPT;
    u32 magic = le(p, 4), flags = p[4];
    if ((magic & ~15u) == 0x184d2a50) return GZDEC_UNSUPPORTED;
    if (magic != 0xfd2fb528u || (flags & 8)) return GZDEC_CORRUPT;
    bool single = flags & 32;
    u32 fc = flags >> 6, dc = flags & 3, trailer = flags & 4;
    u32 fs = fc ? 1u << fc : u32(single), ds = dc ? 1u << (dc - 1) : 0;
    if (!fs) return GZDEC_UNSUPPORTED;
    u32 bytes = 5 + !single + ds + fs;
    if (n < bytes + trailer + 3) return GZDEC_CORRUPT;
    const u8 *q = p + 5;
    if (!single) {
        u32 w = *q++, log = 10 + (w >> 3);
        if (log > 31) return GZDEC_UNSUPPORTED; // stock 64-bit maximum
        u32 base = 1u << log;
        f.window = smaller(MaxFrame, base + (base >> 3) * (w & 7));
    }
    if (le(q, ds)) return GZDEC_UNSUPPORTED;
    q += ds;
    if (fs == 8 && le(q + 4, 4)) return GZDEC_OUTPUT_TOO_LARGE;
    f.expected = le(q, smaller(fs, 4)) + (fs == 2 ? 256 : 0);
    if (f.expected > MaxFrame || f.expected > cap || (f.expected && !out))
        return GZDEC_OUTPUT_TOO_LARGE;
    if (single) f.window = f.expected;
    f.next = p + bytes;
    f.left = n - bytes - trailer;
    f.history = {};
    f.reps = {1, 4, 8};
    f.floor = 0;
    return GZDEC_OK;
}

HD u32 modeOf(Span seq, u32 c) { return (seq.p[0] >> (6 - 2 * c)) & 3; }

// Only inspect the section headers. An owner points to the modes byte, so
// locating a repeated table never requires following a chain of repeats.
HD bool describe(Block &b, Span s, u32 limit, History &h) {
    if (s.n < 2) return false;
    u32 format = (s.p[0] >> 2) & 3;
    b.mode = s.p[0] & 3;
    u32 bytes;
    if (b.mode < Compressed) {
        u32 nb = !(format & 1) ? 1 : format == 1 ? 2 : 3;
        if (nb > s.n) return false;
        b.literals = le(s.p, nb) >> (nb == 1 ? 3 : 4);
        bytes = b.mode == Raw ? b.literals : 1;
        s.skip(nb);
    } else {
        u32 nb = format < 2 ? 3 : format + 2, bits = nb * 4 - 2;
        if (nb > s.n) return false;
        b.streams = format ? 4 : 1;
        b.literals = (le(s.p, 3) >> 4) & mask(bits);
        bytes = le(s.p + nb - 3, 3) >> (24 - bits);
        if (!bytes || (format && b.literals < 6)) return false;
        s.skip(nb);
    }
    if (b.literals > limit || bytes >= s.n) return false;
    b.lit = {s.p, bytes};
    if (b.mode == Compressed) h.tree = b.lit;
    if (b.mode >= Compressed && !(b.tree = h.tree).n) return false;
    s.skip(bytes);
    u32 count = *s.p;
    s.skip(1);
    if (count >= 128) {
        u32 nb = count == 255 ? 2 : 1;
        if (nb > s.n) return false;
        count = ((count - 128) << 8) + le(s.p, nb);
        s.skip(nb);
    }
    b.count = count;
    if (!count) return s.n == 0;
    if (3 * count + b.literals > limit || s.n < 2 || (*s.p & 3)) return false;
    b.seq = s;
    for (u32 c = 0; c < 3; ++c) {
        if (modeOf(s, c) != Repeat) h.tables[c] = s;
        else if (!(b.owner[c] = h.tables[c]).n) return false;
    }
    return true;
}

// Only Huffman literals need staging. Each tuple gets one aligned 64-bit
// word. The cheapest possible match uses three bytes of regenerated output.
HD u32 space(u32 literals, u32 count) { return ((literals + 7) & ~7u) + count * 8; }
constexpr u32 MinArena = (MaxBlock / 3 + 1) * 8;
// Keep the original 512-block grid for small arenas. The two larger
// grids can combine the directories from two or three old 5 MiB rounds.
HD constexpr u32 slotLimit(u32 arena) {
    return arena <= (5u << 20) ? 512 : arena <= (10u << 20) ? 1024 : Slots;
}
// The arena that holds a whole frame of `most` output bytes, in one round.
HD constexpr u32 whole(u32 most) { return (most / 3 + 1) * 8 + 7 * Slots; }
// The rounds to launch for a batch whose largest frame has `most` output bytes.
// If a byte-limited round stops early it used more than arena - MinArena; a
// directory-limited one consumed slotLimit(arena) blocks, counted as if they
// averaged 4 KiB.  What is left after them (smaller blocks still, or a short
// workspace) finish() decodes, so this bounds the work done in parallel and not
// the result.  Until v0.19.11 every batch launched for 16 MiB frames: 19 rounds of
// six kernels for a batch of 1 MiB frames, 18 of them empty.
HD constexpr u32 rounds(u32 arena, u32 most) {
    constexpr u32 smallestFull = (Pool / 512 - sizeof(Frame)) & ~7u;
    static_assert(smallestFull > MinArena);
    // A short arena may pass MinArena by a few bytes only, and dividing by those would
    // launch hundreds of thousands: 10 there, as before, and finish() does the rest.
    u32 bytes = 1;
    if (whole(most) > arena) {
        if (arena < smallestFull) bytes = 10;
        else {
            u32 step = arena - MinArena;
            bytes = (whole(most) + step - 1) / step;
        }
    }
    u32 blocks = (most / 4096 + slotLimit(arena) - 1) / slotLimit(arena);
    return bytes > blocks ? bytes : blocks;
}
// Stream: a streamed job's input ends after a whole block that is not the
// frame's last; the next job continues the frame (v0.19.9).
template<bool Stream = false, class F>
HD int scan(F &f, u32 arena, u32 slots) {
    u32 used = 0, limit = smaller(f.window, MaxBlock);
    f.count = 0;
    while (!f.last && f.count < slots) {
        if (Stream && !f.left) break;
        if (f.left < 3) return GZDEC_CORRUPT;
        u32 word = le(f.next, 3), kind = (word >> 1) & 3, size = word >> 3;
        u32 bytes = kind == Rle ? 1 : size;
        if (kind == 3 || size > limit || bytes > limit || bytes > f.left - 3)
            return GZDEC_CORRUPT;
        Block &b = f.blocks[f.count];
        b.kind = kind;
        b.failed = false;
        b.count = 0;
        b.lit = {f.next + 3, bytes};
        b.literals = b.size = size;
        b.mode = kind;
        b.at = used;
        if (kind == Compressed) {
            // Commit provenance only after the block fits this round.
            History h = f.history;
            if (!describe(b, b.lit, limit, h)) return GZDEC_CORRUPT;
            b.size = b.literals;
            u32 need = space(b.mode >= Compressed ? b.literals : 0, b.count);
            if (need > arena - used) break;
            used += need;
            f.history = h;
        }
        ++f.count;
        f.last = word & 1;
        f.next += bytes + 3;
        f.left -= bytes + 3;
    }
    return f.last && f.left ? GZDEC_CORRUPT : GZDEC_OK;
}

// Backward reader. The low 'have' bits hold pending input, highest first.
// Read aligned interior words, peeling the two short ends without padding.
struct Reverse {
    const u8 *p;
    u64 acc;
    u32 left, have, ahead;

    // Overlap the next aligned word load with the current state updates.
    // left counts prefetched bytes too, so exact end checks are unchanged.
    HD u32 peek() const {
        if (left < 4) return 0;
#ifdef __CUDA_ARCH__
        return *reinterpret_cast<const u32 *>(p + (left - 4));
#else
        return le(p + (left - 4), 4);
#endif
    }

    HD bool init(Span s) {
        if (!s.n || !s.p[s.n - 1]) return false;
        p = s.p;
        left = s.n - 1;
        have = high(p[left]);
        acc = p[left] & mask(have);
        u32 peel = smaller(left, u32(uintptr_t(p + left) & 3));
        left -= peel;
        have += 8 * peel;
        acc = (acc << (8 * peel)) | le(p + left, peel);
        ahead = peek();
        return true;
    }
    HD void refill() { // called with have < 32
        if (left >= 4) {
            left -= 4;
            acc = (acc << 32) | ahead;
            ahead = peek();
            have += 32;
        } else {
            acc = (acc << (8 * left)) | le(p, left);
            have += 8 * left;
            left = 0;
        }
    }
    HD bool take(u32 n, u32 &v) { // 0..31
        if (have < n) {
            refill();
            if (have < n) return false;
        }
        have -= n;
        v = u32(acc >> have) & mask(n);
        return true;
    }
    HD bool empty() const { return !left && !have; }
};

// Normalized counts are forward, LSB first. Only the last partial byte
// may contain unused bits. The alphabet bounds both loops, including runs.
struct Forward {
    Span s;
    u32 pos;
    HD bool get(u32 n, u32 &x) {
        if (pos + n > 8 * s.n) return false;
        u32 byte = pos >> 3, shift = pos & 7;
        u32 v = s.p[byte];
        if (n + shift > 8) v |= u32(s.p[byte + 1]) << 8;
        if (n + shift > 16) v |= u32(s.p[byte + 2]) << 16;
        x = (v >> shift) & mask(n);
        pos += n;
        return true;
    }
};
struct Distribution {
    int freq[53];
    u32 log, symbols;
    HD bool read(Span &s, u32 alphabet, u32 maxLog) {
        Forward r{s, 0};
        if (!r.get(4, log) || (log += 5) > maxLog) return false;
        u32 left = 1u << log, live = 0;
        symbols = 0;
        while (left) {
            if (symbols == alphabet) return false;
            u32 bits = high(left + 1), threshold = 1u << bits;
            u32 cut = 2 * threshold - 2 - left, x;
            if (!r.get(bits, x)) return false;
            if (x >= cut) {
                u32 bit;
                if (!r.get(1, bit)) return false;
                if (bit) x += threshold - cut;
            }
            int f = int(x) - 1;
            freq[symbols++] = f;
            if (f) {
                left -= f < 0 ? 1 : f;
                ++live;
            } else {
                u32 run;
                do {
                    if (!r.get(2, run) || symbols + run >= alphabet) return false;
                    for (u32 j = 0; j < run; ++j) freq[symbols++] = 0;
                } while (run == 3);
            }
        }
        s.skip((r.pos + 7) / 8);
        return live >= 2;
    }
};

// Format default distributions, identical to gzenc.cu's predefined().
HD int predefined(u32 c, u32 i) {
    if (c == OF) return i >= 24 ? -1 : (i >= 6 && i <= 8 ? 2 : 1);
    if (c == ML) return i >= 46 ? -1 : i == 1 ? 4 : i == 2 ? 3 : (i && i <= 8 ? 2 : 1);
    return i >= 32 ? -1 : !i ? 4 : (i == 1 || i == 25) ? 3 :
           (i <= 12 || (i >= 16 && i <= 26)) ? 2 : 1;
}

// One 32-bit lookup per alphabet. LL and ML-3 baselines are multiples
// of 2^extra, so only the small multiplier needs storing.
struct Cell {
    u32 v;
    HD u32 next() const { return v & 511; }
    HD u32 bits() const { return (v >> 9) & 15; }
    HD u32 extra() const { return (v >> 13) & 31; }
    HD u32 base() const { return (v >> 18) << extra(); }
};
HD Cell cell(u32 c, u32 s, u32 next, u32 bits) {
    u32 extra = 0, mul = s;
    if (c == OF) { extra = s; mul = 1; }
    if (c == LL || c == ML) {
        u32 low = c == LL ? 16 : 32;
        if (s >= low) {
            u32 x = s - low;
            if (x < 4) { extra = 1; mul = low / 2 + x; }
            else if (x < 6) { extra = 2; mul = (low + 8) / 4 + x - 4; }
            else if (x < 8) { extra = 3; mul = (low + 16) / 8 + x - 6; }
            else if (x == 8 || (c == ML && x == 9)) {
                extra = 4; mul = (low + 32) / 16 + x - 8;
            } else if (c == ML && x == 10) { extra = 5; mul = 3; }
            else { extra = s - (c == LL ? 19 : 36); mul = 1; }
        }
    }
    return {next | (bits << 9) | (extra << 13) | (mul << 18)};
}

// Spread -1 entries downwards, then visit normal slots in a full cycle
// (odd step modulo a power of two). The validated counts fill exactly N.
HD void build(Distribution &d, u32 c, Cell *tab) {
    u32 n = 1u << d.log, top = n, step = n / 2 + n / 8 + 3;
    for (u32 i = 0; i < d.symbols; ++i)
        if (d.freq[i] < 0) tab[--top].v = i;
    u32 pos = 0;
    for (u32 i = 0; i < d.symbols; ++i) {
        int f = d.freq[i];
        if (f < 0) { d.freq[i] = 1; continue; }
        for (int j = 0; j < f; ++j) {
            tab[pos].v = i;
            do { pos = (pos + step) & (n - 1); } while (pos >= top);
        }
    }
    for (u32 i = 0; i < n; ++i) {
        u32 sym = tab[i].v, rank = d.freq[sym]++;
        u32 bits = d.log - high(rank);
        tab[i] = cell(c, sym, (rank << bits) - n, bits);
    }
}

struct SeqTables {
    Distribution d;
    Cell ll[512], of[256], ml[512];
    HD bool parse(Span &p, u32 mode, u32 c, Cell *tab, u32 &log) {
        u32 alphabet = c == LL ? 36 : c == OF ? 32 : 53;
        if (mode == Rle) {
            if (!p.n || *p.p >= alphabet) return false;
            if (tab) tab[0] = cell(c, *p.p, 0, 0);
            log = 0;
            p.skip(1);
            return true;
        }
        if (mode == Compressed) {
            if (!d.read(p, alphabet, c == OF ? 8 : 9)) return false;
        } else {
            d.log = c == OF ? 5 : 6;
            d.symbols = c == OF ? 29 : alphabet;
            for (u32 i = 0; i < d.symbols; ++i) d.freq[i] = predefined(c, i);
        }
        log = d.log;
        if (tab) build(d, c, tab);
        return true;
    }
    HD bool table(const Block &b, Span &p, u32 c, Cell *tab, u32 &log) {
        u32 mode = modeOf(b.seq, c);
        if (mode != Repeat) return parse(p, mode, c, tab, log);
        Span origin = b.owner[c], q = origin;
        q.skip(1);
        for (u32 j = 0; j < c; ++j) {
            u32 m = modeOf(origin, j);
            if (m != Repeat && !parse(q, m, j, nullptr, log)) return false;
        }
        return parse(q, modeOf(origin, c), c, tab, log);
    }
};

// A symbol represents one of the three incoming repeats less a nonnegative
// delta. At most MaxBlock/3 decrements are possible. Concrete offsets below
// the tag must pass the window check before packing.
constexpr u32 Tag = 1u << 28;
HD u32 resolve(u32 x, Reps r) {
    if (x < Tag) return x;
    u32 a = (x & 3) == 0 ? r.a : (x & 3) == 1 ? r.b : r.c;
    u32 sub = (x - Tag) >> 2;
    return a > sub ? a - sub : 0;
}
HD u32 update(Reps &r, u32 value, bool zero) {
    if (value <= 3) {
        u32 index = value + zero;
        if (index == 1) return r.a;
        if (index == 2) { u32 b = r.b; r.b = r.a; return r.a = b; }
        value = index == 3 ? r.c : r.a >= Tag ? r.a + 4 : r.a - 1;
    } else value -= 3;
    r = {value, r.a, r.b};
    return value;
}

HD bool sequences(Block &b, u32 limit, u32 window, u64 *seq, SeqTables &t) {
    Span data = b.seq;
    data.skip(1);
    u32 al, ao, am, l, o, m;
    if (!t.table(b, data, LL, t.ll, al) || !t.table(b, data, OF, t.of, ao) ||
        !t.table(b, data, ML, t.ml, am)) return false;
    Reverse r;
    if (!r.init(data) || !r.take(al, l) || !r.take(ao, o) || !r.take(am, m)) return false;
    Reps reps{Tag, Tag + 1, Tag + 2};
    u32 size = b.literals, tail = size, count = b.count;
    u32 page = 0;
    for (u32 i = 0; i < count; ++i) {
        Cell lc = t.ll[l], oc = t.of[o], mc = t.ml[m];
        u32 ov, mv, lv, bits;
        // Reserve all extra and transition bits at once in the common
        // case. A final sequence has no state updates. Even with zero-bit
        // fields the largest shift below is the original have (<= 63).
        u32 transitions = i + 1 == count ? 0 : lc.bits() + mc.bits() + oc.bits();
        u32 total = transitions + lc.extra() + mc.extra() + oc.extra();
        if (r.have < 32 && r.left) r.refill();
        if (total <= r.have) {
            r.have -= total;
            u32 shift = r.have + transitions;
            bits = u32(r.acc >> r.have) & mask(transitions);
            lv = u32(r.acc >> shift) & mask(lc.extra());
            mv = u32(r.acc >> (shift + lc.extra())) & mask(mc.extra());
            ov = u32(r.acc >> (shift + lc.extra() + mc.extra())) & mask(oc.extra());
        } else {
            // Large offsets and unusually long runs can span several words.
            if (!r.take(oc.extra(), ov) || !r.take(mc.extra(), mv) ||
                !r.take(lc.extra(), lv) || !r.take(transitions, bits)) return false;
        }
        // The next three lookups depend only on these state bits.
        o = oc.next() + (bits & mask(oc.bits()));
        bits >>= oc.bits();
        m = mc.next() + (bits & mask(mc.bits()));
        l = lc.next() + (bits >> mc.bits());
        u32 ll = lc.base() + lv, ml = mc.base() + mv + 3, value = oc.base() + ov;
        if (ll > tail || ml > limit - size || value > window + 3) return false;
        size += ml;
        tail -= ll;
        u32 offset = update(reps, value, ll == 0);
        if (!offset) return false;
        // Store cumulative literal count and inclusive output end. Both fit
        // in 17 bits. Any CTA can recover a run from just two adjacent words.
        u32 end = size - tail;
        while (page * Page < end) b.first[page++] = uint16_t(i);
        seq[i] = (b.literals - tail) | (u64(end - 1) << 17) | (u64(offset) << 34);
    }
    while (page * Page < size) b.first[page++] = uint16_t(count);
    b.end = reps;
    b.size = size;
    b.tail = tail;
    return r.empty();
}

constexpr u32 HLog = 11, HSize = 1 << HLog, Prefixes = HSize / 2;
struct Huffman {
    Distribution d;
    Cell table[64];
    u8 weight[256];
    u32 rank[HLog + 1];
    // Two adjacent 11-bit prefixes share one entry. A different outcome
    // on bit eleven can only affect the last symbol in the result.
    u32 pair[Prefixes];
    Span streams[4];

    HD bool weights(Span &s, u32 &n) {
        u32 h = *s.p;
        s.skip(1);
        if (h >= 128) {
            n = h - 127;
            u32 bytes = (n + 1) / 2;
            if (s.n < bytes) return false;
            for (u32 i = 0; i < n; ++i)
                weight[i] = (s.p[i / 2] >> (i & 1 ? 0 : 4)) & 15;
            s.skip(bytes);
            return true;
        }
        if (s.n < h) return false;
        Span desc{s.p, h};
        s.skip(h);
        if (!d.read(desc, HLog + 1, 6)) return false;
        build(d, Weight, table);
        Reverse r;
        u32 a, b;
        if (!r.init(desc) || !r.take(d.log, a) || !r.take(d.log, b)) return false;
        n = 0;
        while (n < 254) {
            Cell c = table[a];
            weight[n++] = u8(c.base());
            u32 bits;
            if (!r.take(c.bits(), bits)) {
                // Weight FSE terminates by overflow, unlike a sequence
                // stream. The other state's symbol is the last one.
                weight[n++] = u8(table[b].base());
                return true;
            }
            a = b;
            b = c.next() + bits;
        }
        return false;
    }
    HD bool prepare(const Block &b) {
        Span tree = b.tree;
        u32 n;
        if (!weights(tree, n)) return false;
        for (u32 i = 0; i <= HLog; ++i) rank[i] = 0;
        u32 total = 0;
        for (u32 i = 0; i < n; ++i) {
            u32 w = weight[i];
            if (w > HLog) return false;
            ++rank[w];
            total += (1u << w) >> 1;
        }
        if (!total || total >= HSize) return false;
        u32 depth = high(total) + 1, rest = (1u << depth) - total;
        if (rest & (rest - 1)) return false;
        weight[n++] = u8(high(rest) + 1);
        ++rank[weight[n - 1]];
        if (rank[1] < 2 || (rank[1] & 1)) return false;
        // Canonical codes occupy increasing weight, then symbol, order.
        u32 pos = 0;
        for (u32 w = 1; w <= depth; ++w) {
            u32 count = rank[w];
            rank[w] = pos;
            pos += count << (w - 1 + HLog - depth);
        }
        for (u32 i = 0; i < n; ++i) {
            u32 w = weight[i];
            if (!w) continue;
            u32 bits = depth + 1 - w, len = 1u << (HLog - bits);
            u32 first = rank[w];
            if (bits == HLog) {
                if (first & 1) pair[first >> 1] |= i << 16;
                else pair[first >> 1] = i | (bits << 24);
            } else {
                for (u32 j = 0; j < len / 2; ++j)
                    pair[(first >> 1) + j] = i | (bits << 24);
            }
            rank[w] += len;
        }
        Span data = b.mode == Repeat ? b.lit : tree;
        if (b.streams == 4) {
            if (data.n < 10) return false;
            const u8 *jumps = data.p;
            data.skip(6);
            for (u32 i = 0; i < 3; ++i) {
                u32 bytes = le(jumps + i * 2, 2);
                if (!bytes || bytes >= data.n) return false;
                streams[i] = {data.p, bytes};
                data.skip(bytes);
            }
        }
        streams[b.streams - 1] = data;
        return true;
    }

    // For an even prefix append the second symbol if it fits. When
    // exactly eleven bits are needed, the odd prefix has the same length
    // (a sibling leaf), but may end in a different byte.
    HD u32 expanded(u32 i) const {
        u32 a = pair[i], bits = a >> 24;
        if (bits == HLog) return a;
        u32 j = (i << bits) & (Prefixes - 1);
        u32 b = pair[j], both = bits + (b >> 24);
        if (both > HLog) return a;
        u32 alt = pair[j | (1u << (bits - 1))] & 255;
        return a | ((b & 255) << 8) | (alt << 16) | (both << 28);
    }
    HD void expand() {
#ifdef __CUDA_ARCH__
        constexpr u32 stride = 32;
        u32 lane = tid() % stride;
#else
        constexpr u32 stride = 1;
        u32 lane = 0;
#endif
        // Finish all reads before replacing the single-symbol table.
        u32 next[Prefixes / stride];
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 k = 0; k < Prefixes / stride; ++k)
            next[k] = expanded(k * stride + lane);
#ifdef __CUDA_ARCH__
        __syncwarp();
#pragma unroll
#endif
        for (u32 k = 0; k < Prefixes / stride; ++k)
            pair[k * stride + lane] = next[k];
    }
    HD bool stream(Span s, u8 *out, u32 n) const {
        Reverse r;
        if (!r.init(s)) return false;
        for (u32 i = 0; i < n; ) {
            if (r.have < HLog && r.left) r.refill();
            u32 index = r.have < HLog ? u32(r.acc) << (HLog - r.have) :
                                        u32(r.acc >> (r.have - HLog));
            u32 entry = pair[(index >> 1) & (Prefixes - 1)], both = entry >> 28;
            bool two = both && i + 1 < n;
            u32 first = (entry >> 24) & 15, width = two ? both : first;
            if (width > r.have) return false;
            r.have -= width;
            bool odd = index & 1;
            out[i++] = u8(odd && first == HLog ? entry >> 16 : entry);
            if (two) out[i++] = u8(odd && both == HLog ? entry >> 16 : entry >> 8);
        }
        return r.empty();
    }
};

struct Entropy { Huffman h; SeqTables t; };
HD u64 *tuples(u8 *arena, const Block &b) { return reinterpret_cast<u64 *>(arena + b.at); }
HD u8 *staged(u8 *arena, const Block &b) { return arena + b.at + b.count * 8; }

// Warp 0 runs the serial FSE recurrence while warp 1 builds its own table
// and decodes literals. Host calls run both paths in program order.
HD void entropy(Block &b, u32 window, u8 *arena, Entropy &work) {
    if (b.kind != Compressed) return;
    bool bad = false;
    if (!tid() && b.count)
        bad = !sequences(b, smaller(window, MaxBlock), window, tuples(arena, b), work.t);
#ifdef __CUDA_ARCH__
    constexpr u32 stride = 32;
    u32 lane = tid() % stride;
    bool huff = tid() / stride == 1;
#else
    constexpr u32 stride = 1, lane = 0;
    bool huff = true;
#endif
    if (huff && b.mode >= Compressed) {
        bool invalid = !lane && !work.h.prepare(b);
#ifdef __CUDA_ARCH__
        invalid = __any_sync(0xffffffffu, invalid);
        __syncwarp();
#endif
        if (invalid) bad = true;
        else {
            work.h.expand();
#ifdef __CUDA_ARCH__
            __syncwarp();
#endif
            u32 chunk = (b.literals + b.streams - 1) / b.streams;
            for (u32 i = lane; i < b.streams; i += stride) {
                u32 start = i * chunk;
                bad |= !work.h.stream(work.h.streams[i], staged(arena, b) + start,
                                      smaller(chunk, b.literals - start));
            }
        }
    }
    if (any(bad) && !tid()) b.failed = true;
}

template<class F> HD u8 *scratch(F &f) { return reinterpret_cast<u8 *>(&f + 1); }

// Resolve one constant-size summary per block. No worker is launched on
// partially validated output ranges, even when the last block is malformed.
// Stream: the job's output need only fit its capacity; the caller checks the
// frame's declared size across jobs (v0.19.9).
template<bool Stream = false, class F>
HD int place(F &f) {
    f.jobs = f.ticket = f.stop = 0;
    f.published = f.produced;
    for (u32 i = 0; i < f.count; ++i) {
        Block &b = f.blocks[i];
        if (b.failed || b.size > f.expected - f.produced) return GZDEC_CORRUPT;
        b.incoming = f.reps;
        b.base = f.produced;
        f.produced += b.size;
        if (b.count) {
            f.reps = {resolve(b.end.a, b.incoming), resolve(b.end.b, b.incoming),
                      resolve(b.end.c, b.incoming)};
        }
        // Sum ceil(size / Page) <= MaxFrame / Page + Slots.
        for (u32 p = 0; p * Page < b.size; ++p) f.job[f.jobs++] = i * Parts + p;
    }
    return !Stream && f.last && f.produced != f.expected ? GZDEC_CORRUPT : GZDEC_OK;
}

struct Run {
    u32 literal, start, match, end, offset;
};
HD Run unpack(const u64 *words, u32 i, Reps incoming) {
    u64 prev = i ? words[i - 1] : 0, w = words[i];
    u32 literal = u32(prev) & mask(17), start = i ? (u32(prev >> 17) & mask(17)) + 1 : 0;
    u32 ll = (u32(w) & mask(17)) - literal;
    return {literal, start, start + ll, (u32(w >> 17) & mask(17)) + 1,
            resolve(u32(w >> 34), incoming)};
}

// A link is a local index [0, Page), an absolute earlier output address
// biased by Page, or a literal index biased by Literal. No output sentinels.
constexpr u32 Literal = 1u << 31;
struct Links {
    u32 v[Page];
    u32 ticket, prefix, stopped;
};
#ifdef __CUDA_ARCH__
constexpr u32 Workers = Threads, Team = 4;
#else
constexpr u32 Workers = 1, Team = 1;
#endif

HD void expandRun(Links &s, Run r, u32 base, u32 begin, u32 end, u32 lane, u32 step) {
    u32 start = r.start > begin ? r.start : begin;
    u32 stop = smaller(end, r.match);
    for (u32 j = start + lane; j < stop; j += step)
        s.v[j - begin] = Literal + r.literal + (j - r.start);
    start = r.match > begin ? r.match : begin;
    stop = smaller(end, r.end);
    for (u32 j = start + lane; j < stop; j += step) {
        // Collapse overlap to a single reference into the original period.
        u32 d = j - r.match;
        if (d >= r.offset) d %= r.offset;
        u32 source = base + r.match - r.offset + d;
        s.v[j - begin] = source < base + begin ? Page + source : source - (base + begin);
    }
}

HD bool makeLinks(Links &s, const Block &b, u32 window, u32 floor, const u64 *words, u32 part) {
    u32 begin = part * Page, end = smaller(begin + Page, b.size);
    // Include the boundary tuple if it straddles the end. Clipping also
    // handles a literal or match which spans several pages.
    u32 first = b.first[part];
    u32 limit = end == b.size ? b.count : smaller(b.count, b.first[part + 1] + 1);
    bool bad = false;
    for (u32 k = first; k < limit; k += Workers / Team) {
        u32 i = k + tid() / Team;
        Run r{};
        if (i < limit) {
            r = unpack(words, i, b.incoming);
            if (!r.offset || r.offset > window || r.offset > b.base + r.match - floor) {
                bad = true;
                r = {};
            }
        }
#ifdef __CUDA_ARCH__
        // Most runs use four lanes. Give very long runs a whole warp.
        bool wide = r.end - r.start > 128;
        constexpr u32 All = 0xffffffffu;
        u32 todo = __ballot_sync(All, wide && tid() % Team == 0);
        if (!wide) expandRun(s, r, b.base, begin, end, tid() % Team, Team);
        for (; todo; todo &= todo - 1) {
            int owner = __ffs(todo) - 1;
            Run big{__shfl_sync(All, r.literal, owner), __shfl_sync(All, r.start, owner),
                    __shfl_sync(All, r.match, owner), __shfl_sync(All, r.end, owner),
                    __shfl_sync(All, r.offset, owner)};
            expandRun(s, big, b.base, begin, end, tid() % 32, 32);
        }
#else
        expandRun(s, r, b.base, begin, end, 0, 1);
#endif
    }
    u32 tail = b.size - b.tail;
    for (u32 j = (tail > begin ? tail : begin) + tid(); j < end; j += Workers)
        s.v[j - begin] = Literal + (b.literals - b.tail) + (j - tail);
    return !any(bad);
}

// All links go strictly left. In each pass replace a link by its target's
// link. Readers finish before anyone rewrites the shared table. After log2
// passes even a chain spanning the entire page must have terminated.
constexpr u32 PerThread = Page / Workers;
struct Values { u32 v[PerThread]; };
HD bool collapse(Links &s, Values &a, u32 n) {
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (u32 k = 0; k < PerThread; ++k) {
        u32 i = k * Workers + tid();
        a.v[k] = i < n ? s.v[i] : Literal;
    }
    for (u32 span = 1; span < Page; span *= 2) {
        bool more = false;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 k = 0; k < PerThread; ++k) {
            u32 x = a.v[k];
            if (x < Page) x = s.v[x];
            a.v[k] = x;
            more |= x < Page;
        }
        if (!any(more)) return true;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 k = 0; k < PerThread; ++k) s.v[k * Workers + tid()] = a.v[k];
        sync();
    }
    return false;
}

#ifdef __CUDACC__
// Older code targets lack scoped atomics. Keep their device-scope
// load/store ordering with an atomic operation and the matching fence.
__device__ inline u32 acquire(u32 &x) {
#if __CUDA_ARCH__ >= 700
    return cuda::atomic_ref<u32, cuda::thread_scope_device>(x).load(cuda::memory_order_acquire);
#else
    u32 value = atomicAdd(&x, 0u);
    __threadfence();
    return value;
#endif
}
__device__ inline void publish(u32 &x, u32 value) {
#if __CUDA_ARCH__ >= 700
    cuda::atomic_ref<u32, cuda::thread_scope_device>(x).store(value, cuda::memory_order_release);
#else
    __threadfence();
    atomicExch(&x, value);
#endif
}
#endif
enum Result { Complete, Invalid, Deferred };

// Only the last gather of references to in-flight pages needs the hand-off.
// Acquire by the CTA leader followed by a barrier makes the prefix visible
// to every lane. A bounded wait can always yield to a later kernel.
template<class F>
HD bool awaitPrefix(F &f, Links &s, u32 base) {
#ifdef __CUDA_ARCH__
    if (!tid()) {
        u32 attempts = 0;
        while (acquire(f.published) < base) {
            if (++attempts == 4096 || atomicAdd(&f.stop, 0u)) {
                atomicOr(&f.stop, 1u);
                s.stopped = 1;
                break;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(64);
#endif
        }
    }
    sync();
    return !s.stopped;
#else
    (void)f; (void)s; (void)base;
    return true;
#endif
}

template<bool concurrent, class F>
HD Result page(F &f, u8 *out, Links &s, u32 job) {
    const Block &b = f.blocks[job / Parts];
    u32 part = job % Parts, begin = Page * part, base = b.base + begin;
    u32 n = smaller(Page, b.size - begin);
    const u8 *lit = b.mode >= Compressed ? staged(scratch(f), b) : b.lit.p;
    bool rle = b.mode == Rle;
    if (!b.count) {
        for (u32 i = tid(); i < n; i += Workers) out[base + i] = lit[rle ? 0 : begin + i];
        sync();
        if (concurrent && !awaitPrefix(f, s, base)) return Deferred;
    } else {
        Values a;
        if (!makeLinks(s, b, f.window, f.floor, tuples(scratch(f), b), part) || !collapse(s, a, n))
            return Invalid;
        // Literals and references into the already published prefix can
        // issue immediately. Save the other source positions in registers.
        u32 visible = concurrent ? s.prefix : base;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 k = 0; k < PerThread; ++k) {
            u32 i = k * Workers + tid(), x = a.v[k];
            // Select the tagged address first, then issue one predicated
            // load per byte. Do not form a pointer to an unavailable byte.
            bool literal = x >= Literal;
            uintptr_t origin = literal ? uintptr_t(lit) - Literal : uintptr_t(out) - Page;
            u32 index = literal && rle ? Literal : x;
            bool ready = literal || x < visible + Page;
            if (i < n && ready) a.v[k] = *reinterpret_cast<const u8 *>(origin + index);
        }
        // Loaded bytes are below Page. Source indices still biased by
        // Page are pending, and are safe to read only after the acquire.
        sync();
        if (concurrent && !awaitPrefix(f, s, base)) return Deferred;
        if (visible != base) {
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (u32 k = 0; k < PerThread; ++k) {
                u32 x = a.v[k];
                if (x >= Page && x < Literal) a.v[k] = out[x - Page];
            }
        }
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (u32 k = 0; k < PerThread; ++k) {
            u32 i = k * Workers + tid();
            if (i < n) out[base + i] = u8(a.v[k]);
        }
        sync();
    }
#ifdef __CUDA_ARCH__
    if (concurrent && !tid()) publish(f.published, base + n);
#endif
    return Complete;
}

// Remaining work after bounded deferral, or the serial reference path.
// All concurrent workers have left the kernel before a replay can write.
template<class F>
HD bool drain(F &f, u8 *out, Links &s) {
    for (u32 i = 0; i < f.jobs; ++i) {
        u32 job = f.job[i];
        if (f.blocks[job / Parts].base + Page * (job % Parts) < f.published) continue;
        if (page<false>(f, out, s, job) != Complete) return false;
        sync();
    }
    return true;
}

HD void finish(Frame &f, u32 arena, u8 *out, Entropy &e, Links &s) {
    for (;;) {
        bool done = f.status || f.last;
        sync();
        if (done) break;
        if (!tid()) f.status = scan(f, arena, 1);
        sync();
        if (f.status) break;
        entropy(f.blocks[0], f.window, scratch(f), e);
        sync();
        if (!tid()) f.status = place(f);
        sync();
        if (f.status) break;
        if (!drain(f, out, s)) { if (!tid()) f.status = GZDEC_CORRUPT; break; }
        sync();
    }
}

HD u32 available(size_t bytes, u32 frames) {
    size_t stride = bytes / frames;
    if (stride < sizeof(Frame) + MinArena) return 0;
    return stride > sizeof(Frame) + Arena ? Arena : u32(stride - sizeof(Frame)) & ~7u;
}
} // namespace d1

extern "C" size_t gzdec_temp_bytes(size_t batch, size_t max_out_bytes, size_t total_out_bytes) {
    using namespace d1;
    if (!batch || batch > 512 || max_out_bytes > MaxFrame) return 0;
    (void)total_out_bytes; // static per-slot ownership, no cross-frame allocator
    u32 bytes = whole(u32(max_out_bytes));
    bytes = bytes < MinArena ? MinArena : smaller(bytes, Arena);
    // The launcher aligns each frame's stride. Keep that rounding out of the
    // total bound so a partial batch can always reuse a full batch's workspace.
    size_t total = batch * (sizeof(Frame) + bytes);
    return total < Pool ? total : Pool;
}

#ifdef GZDEC_HOST_REFERENCE
extern "C" int gzdec_decompress_reference(const void *input, size_t bytes, void *output,
                                          size_t capacity, size_t *written,
                                          void *temp, size_t temp_bytes) {
    using namespace d1;
    if (!written) return GZDEC_UNSUPPORTED;
    *written = 0;
    u32 arena = available(temp_bytes, 1);
    if (!temp || (uintptr_t(temp) & 7) || !arena) return GZDEC_UNSUPPORTED;
    Frame &f = *static_cast<Frame *>(temp);
    u8 *out = static_cast<u8 *>(output);
    f.status = header(f, (const u8 *)input, bytes, out, capacity);
    Entropy e;
    Links s;
    for (u32 i = 0; i < rounds(arena, capacity > MaxFrame ? MaxFrame : u32(capacity)) && !f.status && !f.last; ++i) {
        f.status = scan(f, arena, slotLimit(arena));
        if (f.status) break;
        for (u32 j = 0; j < f.count; ++j) entropy(f.blocks[j], f.window, scratch(f), e);
        f.status = place(f);
        // Simulate workers that claimed their tickets before earlier pages
        // published. Alternate fresh and stale snapshots, then defer one job
        // to exercise the same repair path as a timed-out device worker.
        u32 initial = f.published;
        for (u32 j = 0; !f.status && j + 1 < f.jobs; ++j) {
            s.prefix = (j & 1) ? initial : f.published;
            u32 job = f.job[j];
            if (page<true>(f, out, s, job) != Complete) f.status = GZDEC_CORRUPT;
            else {
                const Block &b = f.blocks[job / Parts];
                f.published = b.base + smaller(b.size, (job % Parts + 1) * Page);
            }
        }
        if (!f.status && !drain(f, out, s)) f.status = GZDEC_CORRUPT;
    }
    finish(f, arena, out, e, s);
    if (!f.status) *written = f.produced;
    return f.status;
}
#endif

#ifdef __CUDACC__
namespace d1 {
struct Batch {
    const void *const *in;
    const size_t *bytes, *caps;
    void *const *out;
    size_t *sizes;
    int *statuses;
    u8 *temp;
    u32 arena;
    __device__ Frame &frame(u32 i) const {
        return *reinterpret_cast<Frame *>(temp + i * (sizeof(Frame) + arena));
    }
};

static __global__ void k_scan(Batch b, bool first) {
    u32 i = blockIdx.x;
    if (tid()) return;
    Frame &f = b.frame(i);
    if (first) f.status = header(f, (const u8 *)b.in[i], b.bytes[i], (u8 *)b.out[i], b.caps[i]);
    f.count = 0;
    if (!f.status && !f.last) f.status = scan(f, b.arena, slotLimit(b.arena));
}
static __global__ void k_entropy(Batch b) {
    __shared__ Entropy e;
    Frame &f = b.frame(blockIdx.y);
    u32 k = blockIdx.x;
    if (!f.status && k < f.count) entropy(f.blocks[k], f.window, scratch(f), e);
}
static __global__ void k_place(Batch b) {
    Frame &f = b.frame(blockIdx.x);
    if (!tid() && !f.status) f.status = place(f);
}

// Tickets are taken only by running CTAs. A launch-order inversion cannot
// strand an earlier page in an unscheduled CTA. No unbounded polling.
static __global__ __launch_bounds__(Threads, 2) void k_execute(Batch b) {
    __shared__ Links s;
    u32 i = blockIdx.x;
    Frame &f = b.frame(i);
    if (f.status || !f.jobs) return;
    for (;;) {
        if (!tid()) {
            s.stopped = atomicAdd(&f.stop, 0u);
            s.ticket = atomicAdd(&f.ticket, 1u);
            s.prefix = acquire(f.published);
        }
        sync();
        if (s.stopped || s.ticket >= f.jobs) return;
        Result rc = page<true>(f, (u8 *)b.out[i], s, f.job[s.ticket]);
        if (rc != Complete) {
            if (!tid() && rc == Invalid) atomicOr(&f.stop, 2u);
            return;
        }
        sync();
    }
}

static __global__ void k_drain(Batch b) {
    __shared__ Links s;
    u32 i = blockIdx.x;
    Frame &f = b.frame(i);
    if (f.status || !f.stop) return;
    if ((f.stop & 2) || !drain(f, (u8 *)b.out[i], s)) {
        sync();
        if (!tid()) f.status = GZDEC_CORRUPT;
    }
}
static __global__ void k_finish(Batch b) {
    // Entropy and execution are separated by a CTA barrier in this tail.
    __shared__ union { Entropy e; Links s; } work;
    u32 i = blockIdx.x;
    Frame &f = b.frame(i);
    finish(f, b.arena, (u8 *)b.out[i], work.e, work.s);
    if (!tid()) {
        b.statuses[i] = f.status;
        b.sizes[i] = f.status ? 0 : f.produced;
    }
}
} // namespace d1

// Optional event hooks for the supplied d1-stages driver.
#ifdef D1_TIMING
#include "d1-timing.h"
#include <stdio.h>

namespace d1_profile {
Counts *rows = nullptr;
unsigned nrounds;

// One thread per frame in the untimed pass. For a single frame even the
// largest directory totals fit 32 bits. The host sums frames in 64 bits.
static __global__ void k_counts(d1::Batch b, Counts *dest, unsigned frames) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames) return;
    const d1::Frame &f = b.frame(i);
    Counts t{};
    if (!f.status) {
        t.blocks = f.count;
        for (unsigned k = 0; k < f.count; ++k) {
            const d1::Block &x = f.blocks[k];
            if (x.kind == d1::Raw) t.rawBytes += x.size;
            else if (x.kind == d1::Rle) t.rleBytes += x.size;
            else {
                ++t.compressed;
                t.seqBlocks += x.count != 0;
                t.sequences += x.count;
                t.literals += x.literals;
                if (x.mode >= d1::Compressed) {
                    ++t.hufBlocks;
                    t.hufLiterals += x.literals;
                }
            }
        }
    }
    dest[i] = t;
}

cudaError_t occupancy(int &entropySlots) {
    int dev;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    cudaDeviceProp prop;
    if ((err = cudaGetDeviceProperties(&prop, dev)) != cudaSuccess) return err;
    printf("%s sm_%d%d, %d SMs, %zu shared bytes/SM, %d threads/SM\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.sharedMemPerMultiprocessor, prop.maxThreadsPerMultiProcessor);
    auto report = [&](const char *name, auto kernel, int threads, bool isEntropy) -> cudaError_t {
        cudaFuncAttributes attr;
        int blocks;
        cudaError_t rc = cudaFuncGetAttributes(&attr, kernel);
        if (rc != cudaSuccess) return rc;
        rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0);
        if (rc != cudaSuccess) return rc;
        printf("  %-11s threads=%3d regs=%3d shared=%5zu B CTAs/SM=%2d occupancy=%5.1f%%\n",
               name, threads, attr.numRegs, attr.sharedSizeBytes, blocks,
               100.0 * blocks * threads / prop.maxThreadsPerMultiProcessor);
        if (!blocks || threads > attr.maxThreadsPerBlock) return cudaErrorInvalidConfiguration;
        if (isEntropy) entropySlots = blocks * prop.multiProcessorCount;
        return cudaSuccess;
    };
    using namespace d1;
#define REPORT(fn, threads) if ((err = report(#fn, fn, threads, false)) != cudaSuccess) return err
    REPORT(k_scan, 32);
    if ((err = report("k_entropy", k_entropy, 64, true)) != cudaSuccess) return err;
    REPORT(k_place, 32);
    REPORT(k_execute, Threads);
    REPORT(k_drain, Threads);
    REPORT(k_finish, Threads);
    REPORT(k_counts, 32);
#undef REPORT
    return cudaSuccess;
}
} // namespace d1_profile
extern "C" {
cudaEvent_t d1_ev[4096];
char d1_round[4096], d1_kind[4096];
int d1_nev, d1_timing;
}
#define MARK(r,kind) do { if (d1_timing && d1_nev < 4096) { \
    int j = d1_nev++; d1_round[j] = d1_profile::Digits[r]; \
    d1_kind[j] = kind; \
    if (!d1_ev[j] && (err = cudaEventCreate(&d1_ev[j])) != cudaSuccess) return err; \
    if ((err = cudaEventRecord(d1_ev[j], stream)) != cudaSuccess) return err; \
} } while (0)
#else
#define MARK(r,kind) ((void)0)
#endif
extern "C" cudaError_t gzdec_decompress_async(const void *const *in, const size_t *bytes,
                                             const size_t *caps, size_t *sizes, size_t batch,
                                             void *temp, size_t temp_bytes, void *const *out,
                                             int *statuses, size_t max_out, cudaStream_t stream) {
    using namespace d1;
    if (!batch || batch > 512 || !in || !bytes || !caps || !sizes || !out ||
        !statuses || !temp || (uintptr_t(temp) & 7) || max_out > MaxFrame) return cudaErrorInvalidValue;
    u32 frames = u32(batch), arena = available(temp_bytes, frames);
    if (!arena) return cudaErrorInvalidValue;
    Batch b{in, bytes, caps, out, sizes, statuses, (u8 *)temp, arena};
    cudaError_t err;
    u32 workers = smaller(32, (1024 + frames - 1) / frames);
    for (u32 r = 0; r < rounds(arena, u32(max_out)); ++r) {
        MARK(r, 'b');
        k_scan<<<frames, 32, 0, stream>>>(b, !r);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        MARK(r, 's');
#ifdef D1_TIMING
        if (!d1_timing && d1_profile::rows) {
            if (r >= d1_profile::MaxRounds) return cudaErrorInvalidValue;
            d1_profile::nrounds = r + 1;
            d1_profile::k_counts<<<(frames + 31) / 32, 32, 0, stream>>>(
                b, d1_profile::rows + r * frames, frames);
            if ((err = cudaGetLastError()) != cudaSuccess) return err;
        }
#endif
        k_entropy<<<dim3(slotLimit(arena), frames), 64, 0, stream>>>(b);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        MARK(r, 'e');
        k_place<<<frames, 32, 0, stream>>>(b);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        MARK(r, 'p');
        k_execute<<<dim3(frames, workers), Threads, 0, stream>>>(b);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        MARK(r, 'x');
        k_drain<<<frames, Threads, 0, stream>>>(b);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        MARK(r, 'd');
    }
    MARK(15, 'b');
    k_finish<<<frames, Threads, 0, stream>>>(b);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    MARK(15, 'f');
    return cudaSuccess;
}
#undef MARK
#endif
namespace d1 {
// ---- One frame of any length, streamed as consecutive jobs (v0.19.9) ----
// A single-frame file (stock zstd, `tar --zstd`, gzstd --sliding-window) is one
// long chain of blocks, of any length: the batched decoder takes 128 MiB at most.  Here
// the HOST walks the block headers and submits JOBS of whole blocks, in order.
// A job is one round of the same stages on a frame SLOT; what carries from job
// to job lives in Persist: the table owners (after each scan), the repeat
// offsets (after each place) and the history.  Two slots let job k+1 scan and
// entropy-decode on one stream while job k places and executes on another
// (MEASURED, 2 GiB of zstd -3 text on an H100, serial: entropy 415 ms and
// execute 493 ms of 1.05 s).
//
// Memory does not carry: input and output buffers are reused, so after each
// scan the owner spans are copied into a carry half of their own (by job
// parity: a span may already live in the other half), and the last `window`
// bytes of output are copied ahead of the next job's output.  An output buffer
// is [window bytes | job output]: the output always starts at offset `window`,
// the history ends there, and `floor` stops a match short of whatever lies
// before the history (a frame's first jobs have less than a window of it).
constexpr u32 JobBlocks = Slots;
constexpr u32 StreamJobs = JobBlocks * Parts + JobBlocks;
// Concrete offsets stay clear of the symbolic repeat tag (Tag = 1 << 28).
constexpr u32 StreamWindow = 1u << 27;
constexpr size_t JobCap = size_t(JobBlocks) * MaxBlock;
constexpr size_t JobInput = JobCap + 3 * size_t(JobBlocks);
// The caller sums space() per job (gzdec_block_need) and keeps it under this,
// so one round always takes the whole job.
constexpr u32 StreamArena = 128u << 20;
using StreamFrame = FrameT<StreamJobs>;

struct Persist {
    int status; u32 produced, last, prefix; // gzdec_stream_result of the last finished job
    u64 total;
    History history;                        // owners after the last scanned job
    Reps reps;                              // after the last placed job
    u32 window, scanned, failed;
};
HD constexpr size_t align256(size_t x) { return (x + 255) & ~size_t(255); }
HD constexpr size_t slotBytes() { return align256(sizeof(StreamFrame) + StreamArena); }
struct StreamLayout {
    size_t slot[2], carry, in[2], out[2], total;
};
HD StreamLayout streamLayout(size_t window) {
    StreamLayout l{};
    size_t at = align256(sizeof(Persist));
    for (int i = 0; i < 2; ++i) { l.slot[i] = at; at += slotBytes(); }
    l.carry = at; at += 2 * 4 * size_t(MaxBlock);
    for (int i = 0; i < 2; ++i) { l.in[i] = at; at = align256(at + JobInput); }
    for (int i = 0; i < 2; ++i) { l.out[i] = at; at = align256(at + window + JobCap); }
    l.total = at;
    return l;
}
// A compressed block's arena need, as scan() will count it; MinArena when its
// headers cannot be read (the device then finds the damage).
HD u32 blockNeed(const u8 *p, size_t n) {
    if (n < 2) return MinArena;
    u32 mode = p[0] & 3, format = (p[0] >> 2) & 3, nb, literals, bytes;
    if (mode < Compressed) {
        nb = !(format & 1) ? 1 : format == 1 ? 2 : 3;
        if (nb > n) return MinArena;
        literals = le(p, nb) >> (nb == 1 ? 3 : 4);
        bytes = mode == Raw ? literals : 1;
    } else {
        nb = format < 2 ? 3 : format + 2;
        u32 bits = nb * 4 - 2;
        if (nb > n) return MinArena;
        literals = (le(p, 3) >> 4) & mask(bits);
        bytes = le(p + nb - 3, 3) >> (24 - bits);
    }
    size_t at = size_t(nb) + bytes;
    if (at >= n || literals > MaxBlock) return MinArena;
    u32 count = p[at];
    if (count >= 128) {
        u32 more = count == 255 ? 2 : 1;
        if (at + 1 + more > n) return MinArena;
        count = ((count - 128) << 8) + le(p + at + 1, more);
    }
    if (count > MaxBlock / 3) return MinArena;
    return space(mode >= Compressed ? literals : 0, count);
}
} // namespace d1

extern "C" size_t gzdec_block_need(const void *payload, size_t bytes) {
    return d1::blockNeed(static_cast<const d1::u8 *>(payload), bytes);
}
extern "C" unsigned gzdec_stream_job_blocks(void) { return d1::JobBlocks; }
extern "C" size_t gzdec_stream_job_cap(void) { return d1::JobCap; }
extern "C" size_t gzdec_stream_job_input(void) { return d1::JobInput; }
extern "C" size_t gzdec_stream_job_arena(void) { return d1::StreamArena; }
extern "C" size_t gzdec_stream_bytes(size_t window) {
    return window && window <= d1::StreamWindow ? d1::streamLayout(window).total : 0;
}

#ifdef __CUDACC__
namespace d1 {
// Entropy stream: begin, scan, promote, entropy.
static __global__ void k_sbegin(Persist *ps, StreamFrame *slot, int first, const u8 *in, size_t bytes,
                                u32 window) {
    if (threadIdx.x || blockIdx.x) return;
    Persist &P = *ps;
    StreamFrame &f = *slot;
    if (first) {
        P = Persist{};
        P.reps = {1, 4, 8};
        P.window = window;
    }
    // Blocks after the last one are corrupt input, as in a whole frame.
    f.status = P.failed ? GZDEC_CORRUPT : P.scanned ? GZDEC_CORRUPT : GZDEC_OK;
    f.history = P.history;
    f.window = window;
    f.last = false;
    f.next = in;
    f.left = bytes;
    f.count = f.jobs = 0;
}
static __global__ void k_sscan(Persist *ps, StreamFrame *slot) {
    if (threadIdx.x || blockIdx.x) return;
    StreamFrame &f = *slot;
    if (!f.status) {
        f.status = scan<true>(f, StreamArena, JobBlocks);
        if (!f.status && f.left && !f.last) f.status = GZDEC_UNSUPPORTED;
    }
    if (f.status) ps->failed = 1;
    else ps->scanned = f.last;
}
// One CTA per owner span: copy it into this job's carry half unless an earlier
// span is the same one, and point Persist at the copy.  The slot's blocks keep
// pointing at the originals, which stay put until this job's entropy is done.
static __global__ void k_spromote(Persist *ps, const StreamFrame *slot, u8 *half) {
    const StreamFrame &f = *slot;
    if (f.status) return;
    u32 j = blockIdx.x;
    const Span old[4] = {f.history.tree, f.history.tables[0], f.history.tables[1], f.history.tables[2]};
    if (!old[j].n) return;
    u32 k = 0;
    while (old[k].p != old[j].p) ++k;
    if (k == j)
        for (u32 i = threadIdx.x; i < old[j].n; i += blockDim.x) half[j * MaxBlock + i] = old[j].p[i];
    if (threadIdx.x) return;
    Span *now[4] = {&ps->history.tree, &ps->history.tables[0], &ps->history.tables[1], &ps->history.tables[2]};
    *now[j] = {half + k * MaxBlock, old[j].n};
}
static __global__ void k_sentropy(StreamFrame *slot) {
    __shared__ Entropy e;
    StreamFrame &f = *slot;
    u32 k = blockIdx.x;
    if (!f.status && k < f.count) entropy(f.blocks[k], f.window, scratch(f), e);
}
// Execution stream: place, execute, drain, end, prefix.
static __global__ void k_splace(Persist *ps, StreamFrame *slot, u32 cap) {
    if (tid() || blockIdx.x) return;
    Persist &P = *ps;
    StreamFrame &f = *slot;
    if (!f.status && P.status) f.status = P.status; // an earlier job failed
    if (f.status) return;
    f.reps = P.reps;
    f.floor = f.window - P.prefix;
    f.produced = f.window;
    f.expected = f.window + cap;
    f.status = place<true>(f);
    if (!f.status) P.reps = f.reps;
}
static __global__ __launch_bounds__(Threads, 2) void k_sexecute(StreamFrame *slot, u8 *out) {
    __shared__ Links s;
    StreamFrame &f = *slot;
    if (f.status || !f.jobs) return;
    for (;;) {
        if (!tid()) {
            s.stopped = atomicAdd(&f.stop, 0u);
            s.ticket = atomicAdd(&f.ticket, 1u);
            s.prefix = acquire(f.published);
        }
        sync();
        if (s.stopped || s.ticket >= f.jobs) return;
        Result rc = page<true>(f, out, s, f.job[s.ticket]);
        if (rc != Complete) {
            if (!tid() && rc == Invalid) atomicOr(&f.stop, 2u);
            return;
        }
        sync();
    }
}
static __global__ void k_sdrain(StreamFrame *slot, u8 *out) {
    __shared__ Links s;
    StreamFrame &f = *slot;
    if (f.status || !f.stop) return;
    if ((f.stop & 2) || !drain(f, out, s)) {
        sync();
        if (!tid()) f.status = GZDEC_CORRUPT;
    }
}
static __global__ void k_send(Persist *ps, const StreamFrame *slot) {
    if (threadIdx.x || blockIdx.x) return;
    Persist &P = *ps;
    const StreamFrame &f = *slot;
    if (f.status) {
        P.status = f.status;
        P.produced = 0;
        return;
    }
    u32 produced = f.produced - f.window;
    P.produced = produced;
    P.last = f.last;
    P.total += produced;
    P.prefix = smaller(f.window, P.prefix + produced);
    P.status = GZDEC_OK;
}
// The next job's history: the last P.prefix bytes before this output's end.
static __global__ void k_sprefix(const Persist *ps, const u8 *out, u8 *next) {
    const Persist &P = *ps;
    if (P.status || P.last) return;
    u32 n = P.prefix, w = P.window;
    const u8 *src = out + w + P.produced - n;
    u8 *dst = next + w - n;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, step = gridDim.x * blockDim.x;
    if (((uintptr_t(src) ^ uintptr_t(dst)) & 15) == 0) {
        u32 head = smaller(n, u32((16 - (uintptr_t(dst) & 15)) & 15));
        if (i < head) dst[i] = src[i];
        u32 words = (n - head) / 16;
        const uint4 *s4 = reinterpret_cast<const uint4 *>(src + head);
        uint4 *d4 = reinterpret_cast<uint4 *>(dst + head);
        for (u32 j = i; j < words; j += step) d4[j] = s4[j];
        for (u32 j = head + words * 16 + i; j < n; j += step) dst[j] = src[j];
    } else {
        for (u32 j = i; j < n; j += step) dst[j] = src[j];
    }
}
} // namespace d1

struct gzdec_stream {
    int device;
    size_t window, frameWindow; // capacity; the frame in progress
    d1::StreamLayout lay;
    d1::u8 *base;
    cudaStream_t e, x, c;           // entropy, execution, copy
    cudaEvent_t scanned[2], done[2], fetched[2];
    bool fetchPending[2];
};

extern "C" gzdec_stream *gzdec_stream_create(size_t window, int *err) {
    using namespace d1;
    int e = 0;
    gzdec_stream *g = nullptr;
    if (err) *err = 0;
    if (!window || window > StreamWindow) { if (err) *err = int(cudaErrorInvalidValue); return nullptr; }
    g = new (std::nothrow) gzdec_stream{};
    if (!g) { if (err) *err = int(cudaErrorMemoryAllocation); return nullptr; }
    g->window = window;
    g->lay = streamLayout(window);
    cudaError_t rc = cudaGetDevice(&g->device);
    if (!rc) rc = cudaMalloc(reinterpret_cast<void **>(&g->base), g->lay.total);
    if (!rc) rc = cudaStreamCreateWithFlags(&g->e, cudaStreamNonBlocking);
    if (!rc) rc = cudaStreamCreateWithFlags(&g->x, cudaStreamNonBlocking);
    if (!rc) rc = cudaStreamCreateWithFlags(&g->c, cudaStreamNonBlocking);
    for (int i = 0; i < 2 && !rc; ++i) {
        rc = cudaEventCreateWithFlags(&g->scanned[i], cudaEventDisableTiming);
        if (!rc) rc = cudaEventCreateWithFlags(&g->done[i], cudaEventDisableTiming | cudaEventBlockingSync);
        if (!rc) rc = cudaEventCreateWithFlags(&g->fetched[i], cudaEventDisableTiming | cudaEventBlockingSync);
    }
    if (rc) e = int(rc);
    if (e) {
        if (err) *err = e;
        // Partial construction: free what exists.
        if (g->base) cudaFree(g->base);
        if (g->e) cudaStreamDestroy(g->e);
        if (g->x) cudaStreamDestroy(g->x);
        if (g->c) cudaStreamDestroy(g->c);
        for (int i = 0; i < 2; ++i) {
            if (g->scanned[i]) cudaEventDestroy(g->scanned[i]);
            if (g->done[i]) cudaEventDestroy(g->done[i]);
            if (g->fetched[i]) cudaEventDestroy(g->fetched[i]);
        }
        delete g;
        return nullptr;
    }
    return g;
}

extern "C" void gzdec_stream_destroy(gzdec_stream *g) {
    if (!g) return;
    cudaStreamSynchronize(g->e);
    cudaStreamSynchronize(g->x);
    cudaStreamSynchronize(g->c);
    cudaFree(g->base);
    cudaStreamDestroy(g->e);
    cudaStreamDestroy(g->x);
    cudaStreamDestroy(g->c);
    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(g->scanned[i]);
        cudaEventDestroy(g->done[i]);
        cudaEventDestroy(g->fetched[i]);
    }
    delete g;
}

extern "C" int gzdec_stream_submit(gzdec_stream *g, unsigned job, const void *h_in, size_t in_bytes,
                                   unsigned nblocks, size_t cap, size_t window, void *h_result) {
    using namespace d1;
    if (!g || !h_in || !in_bytes || in_bytes > JobInput || !nblocks || nblocks > JobBlocks ||
        cap > JobCap || !window || window > g->window || !h_result ||
        (job && window != g->frameWindow))
        return int(cudaErrorInvalidValue);
    if (!job) g->frameWindow = window;
    int b = job & 1;
    Persist *P = reinterpret_cast<Persist *>(g->base);
    StreamFrame *slot = reinterpret_cast<StreamFrame *>(g->base + g->lay.slot[b]);
    u8 *in = g->base + g->lay.in[b];
    u8 *out = g->base + g->lay.out[b], *next = g->base + g->lay.out[b ^ 1];
    u8 *half = g->base + g->lay.carry + size_t(b) * 4 * MaxBlock;
    cudaError_t rc = cudaSuccess;
    // Job k-2 used this slot, its input buffer and its output buffer.
    if (job >= 2) rc = cudaStreamWaitEvent(g->e, g->done[b], 0);
    if (!rc) rc = cudaMemcpyAsync(in, h_in, in_bytes, cudaMemcpyHostToDevice, g->e);
    if (rc) return int(rc);
    k_sbegin<<<1, 32, 0, g->e>>>(P, slot, job == 0, in, in_bytes, u32(window));
    k_sscan<<<1, 32, 0, g->e>>>(P, slot);
    k_spromote<<<4, 256, 0, g->e>>>(P, slot, half);
    k_sentropy<<<nblocks, 64, 0, g->e>>>(slot);
    if ((rc = cudaGetLastError()) || (rc = cudaEventRecord(g->scanned[b], g->e))) return int(rc);
    if ((rc = cudaStreamWaitEvent(g->x, g->scanned[b], 0))) return int(rc);
    if (g->fetchPending[b]) {
        if ((rc = cudaStreamWaitEvent(g->x, g->fetched[b], 0))) return int(rc);
        g->fetchPending[b] = false;
    }
    k_splace<<<1, 32, 0, g->x>>>(P, slot, u32(cap));
    k_sexecute<<<32, Threads, 0, g->x>>>(slot, out);
    k_sdrain<<<1, Threads, 0, g->x>>>(slot, out);
    k_send<<<1, 32, 0, g->x>>>(P, slot);
    k_sprefix<<<64, 256, 0, g->x>>>(P, out, next);
    if ((rc = cudaGetLastError())) return int(rc);
    if ((rc = cudaMemcpyAsync(h_result, P, sizeof(gzdec_stream_result), cudaMemcpyDeviceToHost, g->x)))
        return int(rc);
    return int(cudaEventRecord(g->done[b], g->x));
}

extern "C" int gzdec_stream_fetch(gzdec_stream *g, unsigned job, size_t offset, void *h_out,
                                  size_t bytes) {
    if (!g || !h_out || offset > d1::JobCap || bytes > d1::JobCap - offset) return int(cudaErrorInvalidValue);
    int b = job & 1;
    cudaError_t rc = cudaStreamWaitEvent(g->c, g->done[b], 0);
    if (!rc && bytes)
        rc = cudaMemcpyAsync(h_out, g->base + g->lay.out[b] + g->frameWindow + offset, bytes,
                             cudaMemcpyDeviceToHost, g->c);
    if (!rc) rc = cudaEventRecord(g->fetched[b], g->c);
    if (!rc) g->fetchPending[b] = true;
    return int(rc);
}

extern "C" int gzdec_stream_wait(gzdec_stream *g, unsigned job) {
    return g ? int(cudaEventSynchronize(g->done[job & 1])) : int(cudaErrorInvalidValue);
}

extern "C" int gzdec_stream_fetch_wait(gzdec_stream *g, unsigned job) {
    return g ? int(cudaEventSynchronize(g->fetched[job & 1])) : int(cudaErrorInvalidValue);
}
#endif

#undef HD
