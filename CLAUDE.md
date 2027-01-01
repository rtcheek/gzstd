# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

```bash
cmake -B build
cmake --build build -j$(nproc)
./build/gzstd --version
```

Key CMake options:
- `USE_GPU` (default: ON) — GPU backend: gzstd's own CUDA kernels (`gzenc.cu` to level 3, `gzlv.cu` 4-22, `gzdec.cu`, `gpuverify.cu`); auto-disables without the CUDA toolkit and nvcc. No nvCOMP since v0.19.0; the old name `USE_NVCOMP` still works, with a deprecation warning
- `BUILD_STATIC` (default: OFF) — static linking for portable binaries

To install the binary (nothing needs bundling beside it):
```bash
cmake --install build --prefix ./dist
```

See `BUILD.md` for conda setup and static linking details.

## Releasing

`RELEASING.md` is the pre-tag checklist. Tagging *is* deployment (a `v*` tag triggers the
Actions portable build and hosts auto-install), so there is no staging step. Most
importantly: **build BOTH configurations** — `USE_GPU=ON` and `USE_GPU=OFF` — before
tagging. The CPU-only build is the one nobody compiles and it has hidden two separate
defects, including four versions where it did not compile at all.

## Tests

```bash
./gzstd-test.sh ./build/gzstd         # the default run
./gzstd-test.sh ./build-cpu/gzstd     # CPU-only build (USE_GPU=OFF) — cheap, ~2-3 min
./gzstd-test.sh -e ./build/gzstd      # OPT-IN, see below
scripts/zstd-matrix.sh                # older zstd releases, 1.4.4-1.5.7 (RELEASING 4c)
scripts/zstd-matrix.sh --build-only   # no suite: compiles both builds against each, ~3 min
```

**ASK BEFORE STARTING A SUITE. It is not a reflex before commits, and never was worth what it
cost.** This file used to say "before every commit"; that instruction produced sessions where
the suite ran four times in an hour and found none of that session's defects — every one came
from a targeted reproduction or an independent review. A suite run also blocks further editing,
because bash reads `gzstd-test.sh` incrementally and a mid-run edit corrupts it.

**The fast loop is a targeted reproduction of the actual defect** — ten lines of shell, an
answer in seconds, and the thing that actually catches regressions. Run that freely after every
change. Then say what you changed, say what you verified, and let the maintainer decide whether
a suite run is worth the wall clock. The same applies to bumping `GZSTD_VERSION`: nothing is
committed until the maintainer commits it, so rebuilding at one version while iterating is
expected. Ask before bumping.

**The default run is the normal one** when one is called for. Reach for `-e` only when the change is substantial
enough to warrant it — always for `parse_args`, argument parsing, bundled-flag expansion or
the zstd-compat flag layer, whose test sections are `$EXTENSIVE`-gated and therefore never
run by default. The same holds since v0.19.10 for GPU selection and ranking, the GPU batch
tuner and the driver watchdogs: 32 of their cells are `-e` only, so a change there needs `-e`. On the 8-GPU server the extensive run costs ~20-30 min (958 cells in 27m43s,
2026-11-25) against ~10-20 min for the default (591 cells in 19m21s down to 581 in 10m32s);
both swing with the shared host's load.

**When you do run `-e`, do not also run the default** — `-e` is a strict superset. Every
extensive gate is `if $EXTENSIVE; then … fi` and none exclude, so running both repeats the
default's tests for another 10-20 min of nothing.

**The CPU-only run is orthogonal to both** — a different *binary*, not a smaller test
selection. `USE_GPU=OFF` compiles ~50 conditional regions the other way, which no number
of tests against the GPU build can reach. It is also the cheapest of the three, and the
configuration where defects hide.

**The zstd matrix is orthogonal again** — a different *library*: `scripts/zstd-matrix.sh` builds
CPU-only gzstd against each older zstd release (the distributions' own, from 1.4.4) and runs the
suite beside that release's own zstd CLI. Every other run links 1.6.0, and five defects in v0.18.72
showed only on older libraries. Run it when a change touches the libzstd API, the zstd-compat
flags or the one-frame writer; it is a suite per version, so ask.

GPU tests are automatically skipped if no GPU is detected, so the CPU-only run reports a
lower total (skips, not failures).

## Benchmarks

```bash
./gzstd-gendata.sh 512         # generate 2.5 GiB test data (5 compressibility profiles)
./gzstd-benchmark.sh           # baseline rows: default, cpu-only, gpu-only, hybrid, adapt
./gzstd-benchmark.sh --cpus 4,8,16,all --tar --list   # CPU-allowance axis + --tar rows; --list prints, runs nothing
```

Results written to `benchmark-results.json`.  Every row records what the run DID (GPU share, cards,
CPU threads, from `--stats-json`) and flags one that did not run as its label asks: a default or
`--hybrid` run starts its GPUs only where they pay, so a label is a request, not a description.

## Architecture

**Single-file monolith**: the host side is ~76,900 lines in `gzstd.cpp`; the GPU code is in `gzenc.cu`, `gzlv.cu` (with `gzlv_parse.h`, the parsers from -13; `gzlv_encode.h`, the blocks; `gzlv_rows.h`, regular records), `gzent.h` (the entropy coder of both), `gzdec.cu` and `gpuverify.cu`. Read the architecture comment at the top of the file first.

### Data flow

```
INPUT → [Reader] → [TaskQueue] → [CPU workers / GPU workers] → [ResultStore] → [Writer] → OUTPUT
```

- **TaskQueue**: Thread-safe deque; CPU workers call `pop_one`, GPU workers call `pop_batch_greedy`
- **ResultStore**: Out-of-order accumulator keyed by sequence number — ensures frames are written in order despite parallel completion
- **FrameThrottle**: Counting semaphore that blocks workers when buffered output exceeds 4 GiB (resumes at 2 GiB) — prevents OOM on fast CPUs + slow disks
- **DirectWriter**: O_DIRECT file writer (4 KiB-aligned, sparse-aware); also reopens stdout with O_DIRECT if redirected to a regular file
- **HybridSched**: Adaptive CPU/GPU work-sharing scheduler based on observed EMA throughput; GPU sets `gpus_waiting_` flag so CPU yields rather than racing

### Compression paths

| Mode | Entry point | Workers |
|------|-------------|---------|
| CPU-only | `compress_cpu_mt` | N CPU threads, `ZSTD_compress2` per frame |
| GPU | `compress_gpu` | batched GPU encoder (gzenc.cu; gzlv.cu from -4, which parses and writes the frames) + optional CPU hybrid |
| Hybrid | same, `HybridSched` decides | adaptive CPU/GPU split per frame |

### Decompression paths

| Mode | Entry point | Workers |
|------|-------------|---------|
| CPU-only | `decompress_cpu_mt` | N CPU threads, `ZSTD_decompress` per frame |
| GPU | `decompress_gpu` | batched GPU decoder (gzdec.cu) + CPU rescue for failed frames |
| Seek-extract | `tarx::build_seek_plan` + `seek_feed` | `-d --tar ARCHIVE MEMBER...` on an indexed archive: preads + decompresses only the frames the selection touches |

Frames with compression ratio < 2% (trivially compressed) are always routed to CPU to avoid PCIe D2H cost.

### Key classes

| Class | Role |
|-------|------|
| `Options` | All CLI config; passed by value through every path |
| `Meter` | Atomic counters for progress (bytes read/written, task counts) |
| `TaskQueue` | Thread-safe work queue with CV wakeups |
| `ResultStore` | Sequence-ordered output accumulator |
| `FrameThrottle` | High/low-water backpressure semaphore |
| `AsyncWritePool` | Background write thread; decouples workers from NVMe latency |
| `HybridSched` | CPU/GPU throughput tracker and dispatch policy |
| `StreamCtx` | Per-GPU-stream state (batches, CUDA buffers) |
| `AdaptGovernor` | `--adapt` regime classifier + action driver (per-operation tick thread); actions consume its published globals — no governor→worker pointers |

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Runtime error |
| 2 | Bad usage |
| 3 | I/O error (disk full, permissions) |
| 4 | Data error (corrupt input, integrity failure) |
| 5 | All GPUs failed (VRAM exhaustion, driver error) |
| 6 | `--keep-going`: finished, but some frames failed checksum (unverified) |
| 7 | `--keep-going`: finished, but some data could not be decoded (incomplete) |

### Adding a new CLI flag

1. Add field to `Options` struct
2. Parse in `parse_args`
3. Thread through all relevant compress/decompress paths (CPU and GPU)

### Performance notes

- Documented optimization attempts (successful and failed) are in `CHANGELOG.md` — read before trying anything that sounds clever
- `ROADMAP.md` lists planned work and open design questions
- `--adapt` (v0.15.x, opt-in) adapts scheduling to the measured environment and persists per-machine verdicts to `${XDG_CACHE_HOME:-~/.cache}/gzstd/profile.json`; its test hooks (`GZSTD_DEBUG_ADAPT_REGIME`, `GZSTD_DEBUG_ADAPT_RATES`, `GZSTD_DEBUG_ADAPT_STALL`) make the governor's actions deterministic in the suite
- Verbosity levels (`-v`, `-vv`, `-vvv`) expose Meter counters and timing for profiling
