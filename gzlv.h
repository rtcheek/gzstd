#pragma once
#include <stddef.h>
#include <cuda_runtime_api.h>

// gzlv: gzstd's GPU encoder for the zstd levels gzenc (one fixed, -3-class policy) does
// not run.  The card finds the matches, parses each frame and writes it, entropy coding
// included (v0.19.11); a frame it does not write the host does, with libzstd's
// ZSTD_compressSequences at the level asked for.  See gzlv.cu's opening comment.
//
// One context per CUDA stream.  Its life:
//   gzlv_parse_async  enqueues one batch on the caller's stream (frames already in VRAM);
//   gzlv_encode_async enqueues the frames' writing behind it, into the caller's VRAM.  Frames
//                     it reports as the host's (GZLV_FRAME_HOST) need the next two steps:
//   gzlv_fetch        after that stream completes: the sequences and the frames to the host
//                     (gzlv_fetch_host: the sequences only, where the caller kept the frames);
//   gzlv_write_frame  each frame on any thread (distinct frames in parallel), into host memory.
// The context holds the batch from parse to the last write; the next parse may follow.
// Every int return is a cudaError_t (0 = success).

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gzlv_ctx gzlv_ctx;

// 1 when this build serves `level` on the card: libzstd 1.5.0 or later, and a level this
// encoder has a parse for (4 to 22).  0 otherwise; the caller keeps its own policy.
int gzlv_level_supported(int level);
// To this level the card's parse is the lazy one, about 2 GB/s on an H100, and small; past it
// (-13 since v0.19.19, -16 before) the optimal one, a quarter of that and slower, with about
// 1.2 GiB of workspace per 16 MiB frame, unless in tiles.
#define GZLV_LAZY_LEVEL_MAX 12
// The largest frame, in bytes, a context at `level` takes (0: the level is not served).
// No CUDA call: the caller asks before its devices start.
size_t gzlv_frame_max(int level);

// max_chunk is a positive byte count, at most 16 MiB for levels 4-19 or 128 MiB
// for 20-22. The full windows at 20, 21, 22 take 32, 64, 128 MiB respectively.
// Smaller chunks cap the available history. Both size queries return 0 for
// unsupported shapes, including batches whose sequence offsets may overflow.
//
// Device bytes per context, in addition to the caller's input and output.
size_t gzlv_device_bytes(int level, size_t batch, size_t max_chunk);
// Estimated pinned bytes once gzlv_fetch has run (its input copy and sequence buffer are
// allocated then), before registration rounding or growth of the sequence buffer.
size_t gzlv_host_bytes(int level, size_t batch, size_t max_chunk);
// The largest frame gzlv_write_frame writes for `bytes` of input (ZSTD_compressBound).
size_t gzlv_frame_bound(size_t bytes);

// On the current device.  NULL with *err set (a cudaError_t, or cudaErrorInvalidValue for
// an unsupported request) on failure.
gzlv_ctx * gzlv_create(int level, size_t batch, size_t max_chunk, int * err);
// Optional low-memory parse for levels past GZLV_LAZY_LEVEL_MAX. Pass the same tile_bytes to
// sizing and creation. Zero selects the ordinary batch parse. Otherwise use
// at least 256 KiB, rounded down to whole 256 KiB price regions. One eighth
// of max_chunk (16 MiB at 128 MiB) is enough to reuse the sort key storage.
// Only candidate rows are tiled. Match history, frame boundaries, writer,
// pinned host sizing and the async interface are unchanged.
size_t gzlv_device_bytes_tiled(int level, size_t batch, size_t max_chunk, size_t tile_bytes,
                               size_t history, size_t window);
// history, window (v0.19.14, both or neither): for the segments of one frame
// (gzlv_set_one_frame).  Each frame may copy from the `history` bytes before it (a multiple
// of 8, at most 128 MiB), at distances to `window` (a power of two, at most 128 MiB: 16 MiB
// serves levels 4-19 fully), which its header then says.  VRAM grows with (history +
// max_chunk) / max_chunk, but for the match lists; the parse's time by its sorts.
gzlv_ctx * gzlv_create_tiled(int level, size_t batch, size_t max_chunk, size_t tile_bytes,
                             size_t history, size_t window, int * err);
void gzlv_destroy(gzlv_ctx * ctx);

// Parse `nb` frames: frame i is h_sizes[i] bytes at d_in_base + i * in_stride (device).
// The work runs after everything already on `stream`, and `stream` waits for it.
int gzlv_parse_async(gzlv_ctx * ctx, const void * d_in_base, size_t in_stride,
                     const size_t * h_sizes, size_t nb, cudaStream_t stream);
// As gzlv_parse_async, for frames that follow one another in one input: each takes its history
// from the frames before it in the batch, and the first from the `before` bytes at d_before
// (VRAM), those just ahead of it (0: the input's start).
int gzlv_parse_after_async(gzlv_ctx * ctx, const void * d_in_base, size_t in_stride,
                           const size_t * h_sizes, size_t nb,
                           const void * d_before, size_t before, cudaStream_t stream);

// Write the batch just parsed, right after gzlv_parse_async, on the same thread and stream:
// frame i into d_out_base + i * out_stride (at least gzlv_frame_bound of its size), its size
// into d_sizes[i] and 0 into d_status[i] -- a zstd frame with its content size and without
// the checksum, as gzenc's.  GZLV_FRAME_HOST in d_status[i] instead: that frame is the
// host's to write (one under 64 KiB, or a parse out of bounds), by gzlv_fetch and
// gzlv_write_frame, which serve any frame of the batch until the next parse.
#define GZLV_FRAME_HOST 2
// The frame is whole and in place, and has rows in it (counters, columns, records):
// gzlv_encode_more should make it smaller.
#define GZLV_FRAME_MORE 16
int gzlv_encode_async(gzlv_ctx * ctx, void * d_out_base, size_t out_stride, size_t * d_sizes,
                      int * d_status, cudaStream_t stream);

// After gzlv_encode_async's work completes, and before the next parse: encode `count` frames
// of the batch again, from their rows (gzlv_rows.h), in the same places.  A frame that makes
// smaller is replaced, and its size in d_sizes; the statuses stay.  On the calling thread, with
// the work ordered on `stream` as gzlv_parse_async's.
int gzlv_encode_more(gzlv_ctx * ctx, const unsigned * frames, size_t count,
                     void * d_out_base, size_t out_stride, size_t * d_sizes, cudaStream_t stream);

// Waits for `stream`, then copies the batch's sequences and its frames to the host.
int gzlv_fetch(gzlv_ctx * ctx, cudaStream_t stream);
// As gzlv_fetch, but the writer reads frame i from h_src + i * h_stride, the caller's
// host copy of the input, which must hold until the batch's last gzlv_write_frame: the
// frames are not copied back.
int gzlv_fetch_host(gzlv_ctx * ctx, cudaStream_t stream, const void * h_src, size_t h_stride);

// Writes frame i of the fetched batch into dst (cap bytes): a zstd frame at the context's
// level, with its content size and WITHOUT the content checksum (the caller stamps it, as
// for gzenc's frames).  zstd_cctx: the calling thread's own ZSTD_CCtx.  verify != 0 also
// decodes the frame and compares it with the input.  Returns the frame's size, or 0.
// *how (optional): 0 written from the card's parse, 1 compressed on the CPU instead (a
// small or degenerate frame, or a parse past its bounds), 2 failed.  first != 0 with
// gzlv_set_one_frame: this segment opens the output's frame.
size_t gzlv_write_frame(gzlv_ctx * ctx, size_t i, void * dst, size_t cap,
                        void * zstd_cctx, int verify, int first, int * how);

// --max (v0.19.15): while on, a context of level 22 only finds matches, all a deep search
// has, and brings them to the host, which parses there (gzdeep.h).  Process-wide; set before
// the first size query of a run, cleared after its last write.  gzlv_parse_async then returns
// when the lists are on the host, and every frame is the host's (GZLV_FRAME_HOST).  Before
// gzlv_write_frame(i), run gzlv_deep_part for each of frame i's gzlv_deep_parts, on any
// threads, each with a ZSTD_CCtx of its own.  gzlv_deep_supported: libzstd 1.5.4 or later.
//
// GZLV_MAX_CARDS (v0.19.21), in place of 1, is --gpu-only --max: the cards parse too, as hard as
// they can (gzlv.cu's parse_max), and write the frames as at any level.  Not a word of the above
// goes for it, but that it is process-wide, for level 22, and set and cleared when that is.
enum { GZLV_MAX_CARDS = 2 };
int gzlv_deep_supported(void);
void gzlv_set_deep(int how);
size_t gzlv_deep_parts(gzlv_ctx * ctx, size_t i);
void gzlv_deep_part(gzlv_ctx * ctx, size_t i, size_t part, void * zstd_cctx);
// --long (v0.19.15).  For frame i of the next parse: its bytes at `at` on the host, with the
// `before` bytes ahead of it in the input just below them, both to stay until its frame is
// written; it may copy from up to 1 << wlog back, and m holds `count` matches from there
// (position in the frame, length, distance; by position), beside those the card finds.
// gzlv_write_frame takes them in with --max.  Otherwise gzlv_write_long, after the fetch,
// writes the frame again with those that pay: its size, or 0 (none does, or it cannot be
// had) and the frame there was stands.  0 from gzlv_far: refused.
int gzlv_far(gzlv_ctx * ctx, size_t i, const void * at, size_t before, int wlog,
             const unsigned (*m)[3], size_t count);
size_t gzlv_write_long(gzlv_ctx * ctx, size_t i, void * dst, size_t cap, void * zstd_cctx, int first);

// --sliding-window (v0.19.9): while on, every frame written is a SEGMENT -- it decodes the
// same after any other zstd blocks, so frames can be joined under one header: no sequence
// is coded against the repeat offsets a frame starts with.  But for the one written with
// `first`, which may be, and so has to open the output.  Process-wide; set before the
// first write of a run, cleared after its last.  gzlv_one_frame_guarded counts the frames
// the segment writer could not prove with repcodes (written with resolution off, or stored).
void gzlv_set_one_frame(int on);
unsigned long long gzlv_one_frame_guarded(void);

#ifdef __cplusplus
}
#endif
