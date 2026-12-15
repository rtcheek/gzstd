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

// One standard frame with a known size <= 16 MiB and no dictionary per entry.
// The checksum, if present, is consumed but MUST be verified by the caller.
// Returns zero for invalid batch (outside 1..512) or max_out_bytes > 16 MiB.
size_t gzdec_temp_bytes(size_t batch, size_t max_out_bytes, size_t total_out_bytes);

#if defined(__CUDACC__) || !defined(GZDEC_HOST_REFERENCE)
// Device arrays and payloads must remain live until stream completion. Provide
// 8-byte aligned scratch. All writable regions must be mutually disjoint and
// disjoint from inputs, including across concurrent submissions. No padding.
// The return value covers submission only. On frame error, size is zero and
// the contents within that frame's output capacity are unspecified.
cudaError_t gzdec_decompress_async(const void *const *d_in_ptrs, const size_t *d_in_sizes,
                                   const size_t *d_out_caps, size_t *d_out_sizes, size_t batch,
                                   void *d_temp, size_t temp_bytes,
                                   void *const *d_out_ptrs, int *d_statuses, cudaStream_t stream);
#endif

#ifdef GZDEC_HOST_REFERENCE
// Test-only, one frame. Supply gzdec_temp_bytes(1, capacity, capacity) scratch.
int gzdec_decompress_reference(const void *input, size_t bytes, void *output,
                               size_t capacity, size_t *written, void *temp, size_t temp_bytes);
#endif

#ifdef __cplusplus
}
#endif
