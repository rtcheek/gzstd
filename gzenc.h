#pragma once
#include <stddef.h>

// The reference-only build also works with an ordinary C++ compiler without CUDA.
#if defined(__CUDACC__) || !defined(GZENC_HOST_REFERENCE)
#include <cuda_runtime_api.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Batch must be nonempty, maximum chunk size is 0..16 MiB. Unsupported requests return zero.
// Each output bound excludes the caller's optional four-byte checksum.
size_t gzenc_temp_bytes(size_t batch, size_t max_chunk_bytes);
size_t gzenc_max_output_bytes(size_t max_chunk_bytes);

#if defined(__CUDACC__) || !defined(GZENC_HOST_REFERENCE)
// h_in_sizes is the host mirror of d_in_sizes, consumed during submission.
// Levels ZSTD_minCLevel()..-1 and 1..3. All other arrays and scratch are on the
// current device. Scratch must be at least four-byte aligned. Keep them live
// until stream completion. Writable regions must be disjoint from each other
// and from inputs, including across overlapping submissions.
//
// Returns a cudaError_t value for submission. On completion each status is
// 0 for success, 1 for an oversized chunk, null output or null nonempty input.
// Invalid entries have output size zero. An empty input produces a frame.
int gzenc_compress_async(const void *const *d_in_ptrs, const size_t *d_in_sizes,
                         size_t max_chunk_bytes, size_t batch,
                         void *d_temp, size_t temp_bytes,
                         void *const *d_out_ptrs, size_t *d_out_sizes,
                         int *d_statuses, cudaStream_t stream,
                         int level, const size_t *h_in_sizes);
#endif

#ifdef GZENC_HOST_REFERENCE
// Test-only, one frame in host memory. Use the same bounds with batch = 1.
// Returns the encoded length or zero on invalid arguments.
size_t gzenc_compress_reference(const void *input, size_t bytes, void *output,
                                void *temp, size_t temp_bytes, int level);
#endif

#ifdef __cplusplus
}
#endif
