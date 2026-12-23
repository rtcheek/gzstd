#pragma once
#include <stddef.h>
#if defined(__CUDACC__) || !defined(GZDEC_HOST_REFERENCE)
#include <cuda_runtime_api.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GZDEC_OK = 0,
    GZDEC_CORRUPT = 1,
    GZDEC_OUTPUT_TOO_LARGE = 2,
    GZDEC_UNSUPPORTED = 3
};

// One standard frame with a known size <= 128 MiB and no dictionary per entry.
// The checksum, if present, is consumed but MUST be verified by the caller.
// Returns zero for invalid batch (outside 1..512) or max_out_bytes > 128 MiB.
size_t gzdec_temp_bytes(size_t batch, size_t max_out_bytes, size_t total_out_bytes);

#if defined(__CUDACC__) || !defined(GZDEC_HOST_REFERENCE)
// Device arrays and payloads must remain live until stream completion. Provide
// 8-byte aligned scratch. All writable regions must be mutually disjoint and
// disjoint from inputs, including across concurrent submissions. No padding.
// The return value covers submission only. On frame error, size is zero and
// the contents within that frame's output capacity are unspecified.
// max_out_bytes: the largest output in the batch, which sets how many rounds of
// kernels are launched. Too small a value costs speed, never correctness.
cudaError_t gzdec_decompress_async(const void *const *d_in_ptrs, const size_t *d_in_sizes,
                                   const size_t *d_out_caps, size_t *d_out_sizes, size_t batch,
                                   void *d_temp, size_t temp_bytes,
                                   void *const *d_out_ptrs, int *d_statuses,
                                   size_t max_out_bytes, cudaStream_t stream);
#endif

// ---- One frame of any length, streamed (v0.19.9) ----
// For a frame the batched decoder cannot take: larger than 128 MiB, or with no
// declared size.  The caller parses the frame header (no dictionary, window at
// most 128 MiB), walks the block headers, and submits the frame's blocks in
// order as JOBS of whole blocks, numbered from 0 within the frame:
//   - at most gzdec_stream_job_blocks() blocks and gzdec_stream_job_input()
//     bytes (block headers included, the checksum never);
//   - `cap`, the job's output bound, at most gzdec_stream_job_cap(): 128 KiB
//     (or the window, if smaller) per compressed block, a raw or RLE block's
//     own size. A job of empty blocks may have a zero bound;
//   - the sum of gzdec_block_need() over its compressed blocks' payloads at
//     most gzdec_stream_job_arena().
// Job k+1 may be submitted before job k is done; job k+2 only after
// gzdec_stream_wait(g, k) succeeds (its host input may then be reused) and
// job k's output is fetched.  Finish every job before a new frame's job 0.
// The result of job k (gzdec_stream_result, into pinned host memory) is valid
// after that wait succeeds; fetch then copies its `produced` bytes out.  A
// failed job fails every later one.  Verify the checksum and the declared
// size from the output: neither is checked here.
typedef struct {
    int status;        // GZDEC_*
    unsigned produced; // output bytes
    unsigned last;     // the job held the frame's last block
    unsigned prefix;   // history bytes now ahead of the next job's output
} gzdec_stream_result;
typedef struct gzdec_stream gzdec_stream;
size_t gzdec_stream_bytes(size_t window);   // device bytes; zero if unsupported
unsigned gzdec_stream_job_blocks(void);
size_t gzdec_stream_job_cap(void);
size_t gzdec_stream_job_input(void);
size_t gzdec_stream_job_arena(void);
size_t gzdec_block_need(const void *payload, size_t bytes);   // host
#if defined(__CUDACC__) || !defined(GZDEC_HOST_REFERENCE)
// On the current device, for frames with windows up to `window`.
gzdec_stream *gzdec_stream_create(size_t window, int *err);
void gzdec_stream_destroy(gzdec_stream *g);
// These return cudaError_t values.
int gzdec_stream_submit(gzdec_stream *g, unsigned job, const void *h_in, size_t in_bytes,
                        unsigned nblocks, size_t cap, size_t window, void *h_result);
// Copies `bytes` of job k's output from `offset`, in as many pieces as the
// caller likes, all before job k+2 is submitted.
int gzdec_stream_fetch(gzdec_stream *g, unsigned job, size_t offset, void *h_out, size_t bytes);
// Blocking CUDA waits. Run them on the device thread under the caller's deadline.
int gzdec_stream_wait(gzdec_stream *g, unsigned job);
int gzdec_stream_fetch_wait(gzdec_stream *g, unsigned job);
#endif

#ifdef GZDEC_HOST_REFERENCE
// Test-only, one frame. Supply gzdec_temp_bytes(1, capacity, capacity) scratch.
int gzdec_decompress_reference(const void *input, size_t bytes, void *output,
                               size_t capacity, size_t *written, void *temp, size_t temp_bytes);
#endif

#ifdef __cplusplus
}
#endif
