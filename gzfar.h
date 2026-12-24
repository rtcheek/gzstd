#pragma once
// gzfar: the matches further back than a card reaches.  The input's last `window` bytes, up
// to 2 GiB, stay in host memory with an index of every 32nd position's next 32 bytes: any
// repeat of 63 bytes or more is found, as far as the index keeps its source (the newest 8 of
// a hash).  A position is indexed only once it is out of the card's reach, so an entry is
// never lost to one the card finds itself; and always at the same point of the input, so
// what is found does not depend on the threads.
// A SECOND INDEX, OF EVERY 4TH POSITION'S 12 BYTES, WAS NOT WORTH IT: MEASURED, 512 MiB of
// system files, ten times the repeats (26 MiB) and the output 0.004% smaller.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <set>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace gzfar {
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;

struct Match { u32 pos, len, off; };             // in the piece; how far back

class History {
 public:
  static constexpr u32 UNIT = 32, WAYS = 8;
  // `pieces` of up to `piece` bytes may be in use at once (take/done).
  History(size_t window, size_t piece, size_t pieces) : win(window), size((window + piece * (pieces + 1) + 0xfffff) & ~(size_t)0xfffff) {
#ifdef _WIN32
    throw std::bad_alloc();
#else
    // The ring twice over, one mapping behind the other: any run of it is one run of memory.
    const int fd = memfd_create("gzstd-history", MFD_CLOEXEC);
    if (fd < 0) throw std::bad_alloc();
    void * p = ftruncate(fd, (off_t)size) ? MAP_FAILED : mmap(nullptr, 2 * size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p != MAP_FAILED) {
      ring = (u8 *)p;
      for (int k = 0; k < 2 && p != MAP_FAILED; ++k)
        p = mmap(ring + (size_t)k * size, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    }
    close(fd);
    if (p == MAP_FAILED) { drop(); throw std::bad_alloc(); }
    while (((size_t)WAYS << bits) * UNIT < window) ++bits;
    try { table.assign((size_t)WAYS << bits, 0); } catch (...) { drop(); throw; }
#endif
  }
  ~History() { drop(); }
  History(const History &) = delete;
  History & operator=(const History &) = delete;

  size_t window() const { return win; }
  // The bytes a run of this shape holds.
  static size_t bytes(size_t window, size_t piece, size_t pieces) { return window + piece * (pieces + 1) + window / UNIT * 8 * 2; }

  // Room for the next piece, once the pieces still in use leave it: false if `stop` came
  // true first.  Pieces are taken in the input's order, one thread at a time.
  template<class Stop> bool take(size_t n, u64 & start, u8 *& at, size_t & before, Stop stop) {
    std::unique_lock<std::mutex> lk(m);
    // A piece in use reads from `win` before its start on.
    cv.wait(lk, [&] { return stop() || used.empty() || *used.begin() + size >= end + n + win; });
    if (stop()) return false;
    start = end;
    used.insert(start);
    at = ring + size + start % size;             // the second copy: what comes before runs on below it
    if (start % size + n > size) at -= size;
    before = (size_t)std::min<u64>(start, win);
    return true;
  }
  void done(u64 start) { { std::lock_guard<std::mutex> lk(m); used.erase(start); } cv.notify_all(); }
  void wake() { { std::lock_guard<std::mutex> lk(m); } cv.notify_all(); }

  // The piece [start, start+n), now at `at`: its matches from more than `near` back, by
  // position.
  std::vector<Match> add(u64 start, const u8 * at, size_t n, size_t near, unsigned threads) {
    constexpr size_t Step = (size_t)8 << 20, Slice = (size_t)256 << 10;
    std::vector<Match> all;
    for (size_t x = 0; x < n; x += Step) {
      const size_t e = std::min(n, x + Step), slices = (e - x + Slice - 1) / Slice;
      // What the last of these positions may copy from and the card could not give it.
      const u64 out = start + e > near ? start + e - near : 0;
      if (out > indexed) {
        index(indexed, at - ((ptrdiff_t)start - (ptrdiff_t)indexed), out - indexed, at + n);
        indexed = out;
      }
      if (!indexed) continue;
      std::vector<std::vector<Match>> found(slices);
      std::atomic<size_t> next{0};
      std::mutex em;
      std::exception_ptr err;                    // whichever thread's: one that left a thread would end the program
      auto work = [&] {
        try {
          for (size_t k; (k = next.fetch_add(1)) < slices;) scan(start, at, n, x + k * Slice, std::min(e, x + (k + 1) * Slice), near, found[k]);
        } catch (...) {
          std::lock_guard<std::mutex> lk(em);
          err = std::current_exception();
          next.store(slices);
        }
      };
      std::vector<std::thread> t;
      try { while (t.size() + 1 < std::min<size_t>(threads, slices)) t.emplace_back(work); } catch (...) {}   // fewer, then
      work();
      for (std::thread & y : t) y.join();
      if (err) std::rethrow_exception(err);
      for (const auto & f : found) all.insert(all.end(), f.begin(), f.end());
    }
    std::lock_guard<std::mutex> lk(m);
    end = start + n;
    return all;
  }

 private:
  static u32 common(const u8 * a, const u8 * b, size_t most) {
    size_t l = 0;
    for (; l + 8 <= most; l += 8) {
      u64 x, y;
      std::memcpy(&x, a + l, 8); std::memcpy(&y, b + l, 8);
      if (x != y) return (u32)(l + ((u32)__builtin_ctzll(x ^ y) >> 3));
    }
    while (l < most && a[l] == b[l]) ++l;
    return (u32)l;
  }
  static u64 hash(const u8 * p) {
    u64 h = 0x9E3779B97F4A7C15ull;
    for (u32 k = 0; k < UNIT; k += 8) {
      u64 a;
      std::memcpy(&a, p + k, 8);
      h = ((h ^ (h >> 32)) + a) * 0xD6E8FEB86659FD93ull;
    }
    return h ^ (h >> 29);
  }
  size_t slot(u64 h) const { return (size_t)(h >> (64 - bits)) * WAYS; }
  // An entry: the hash's low half, and the position in UNITs, off by one so that 0 is none.
  void index(u64 start, const u8 * at, size_t n, const u8 * stop) {
    constexpr size_t Ahead = 16;
    u64 h[Ahead], prev = 0;
    size_t p = (size_t)((UNIT - start % UNIT) % UNIT);
    while (p < n && at + p + UNIT <= stop) {
      size_t m = 0;
      for (; m < Ahead && p + m * UNIT < n && at + p + m * UNIT + UNIT <= stop; ++m) {
        h[m] = hash(at + p + m * UNIT);
        __builtin_prefetch(&table[slot(h[m])], 1);
      }
      for (size_t i = 0; i < m; ++i) {
        if (h[i] == prev) continue;              // a run: its first is enough
        prev = h[i];
        u64 * e = &table[slot(h[i])];
        std::memmove(e + 1, e, (WAYS - 1) * sizeof *e);
        e[0] = ((u64)(u32)((start + p + i * UNIT) / UNIT + 1) << 32) | (u32)h[i];
      }
      p += m * UNIT;
    }
  }
  void scan(u64 start, const u8 * at, size_t n, size_t from, size_t to, size_t near, std::vector<Match> & out) const {
    constexpr size_t Ahead = 32;
    u64 h[Ahead];
    if (n < UNIT) return;
    const size_t last = std::min(to, n - UNIT + 1);
    u32 first = 0;                               // where the last match written begins
    for (size_t p = from; p < last;) {
      const size_t m = std::min(Ahead, last - p);
      for (size_t i = 0; i < m; ++i) { h[i] = hash(at + p + i); __builtin_prefetch(&table[slot(h[i])]); }
      size_t skip = p + m;
      for (size_t i = 0; i < m; ++i) {
        const u64 * e = &table[slot(h[i])];
        const size_t q = p + i;
        const u64 here = start + q;
        const u8 * a = at + q;
        Match best{0, 0, 0};
        for (u32 k = 0; k < WAYS && e[k]; ++k) {
          if ((u32)e[k] != (u32)h[i]) continue;
          const u32 unit = (u32)(e[k] >> 32) - 1;
          const u64 off = (u64)(u32)((u32)(here / UNIT) - unit) * UNIT + here % UNIT;
          if (off <= near || off > win || off > here) continue;
          const u8 * b = a - off;
          u32 l = common(a, b, to - q);
          if (l < UNIT) continue;
          size_t back = 0;
          const size_t room = (size_t)std::min<u64>(q - from, here - off);
          while (back < room && a[-1 - (ptrdiff_t)back] == b[-1 - (ptrdiff_t)back]) ++back;
          l += (u32)back;
          if (l > best.len) best = Match{ (u32)(q - back), l, (u32)off };
        }
        if (!best.len) continue;
        if (best.pos < first) { best.len -= first - best.pos; best.pos = first; }   // in order, begins and ends both
        first = best.pos;
        out.push_back(best);
        skip = std::max(q + 1, (size_t)best.pos + best.len - (UNIT - 1));   // one that begins inside it, from its end on
        break;
      }
      p = skip;
    }
  }
  void drop() {
#ifndef _WIN32
    if (ring) munmap(ring, 2 * size);
#endif
    ring = nullptr;
  }

  const size_t win, size;
  u8 * ring = nullptr;
  unsigned bits = 10;
  std::vector<u64> table;
  u64 indexed = 0;                               // the input before it is in the table
  std::mutex m;
  std::condition_variable cv;
  std::set<u64> used;
  u64 end = 0;
};
}  // namespace gzfar
