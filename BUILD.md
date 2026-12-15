# Building gzstd

## Prerequisites

- C++17 compiler with `<filesystem>`: GCC 8+ (GCC 8 links `libstdc++fs` automatically) or Clang 5+
- CMake 3.18+
- Zstd 1.4.4+ (headers + library): `conda install zstd`, `apt install libzstd-dev` or `dnf install libzstd-devel`.
  **1.6.0 is recommended**; the releases build it in.  Each version from 1.4.4 to 1.6.0 is supported and was
  tested (v0.18.72) -- 1.4.4 with and without its worker threads, 1.4.8, 1.5.0, 1.5.1, 1.5.4, 1.5.5, 1.5.7 --
  which covers the distributions' own: RHEL 8 1.4.4, Ubuntu 22.04 1.4.8, RHEL 9 1.5.1, Debian 12 1.5.4,
  Ubuntu 24.04 1.5.5, Debian 13 1.5.7.  What an older zstd changes:
  - gzstd's frames are byte-identical to the `zstd` of the release it was built against, not to 1.6.0's;
  - decompressing with `--no-check` needs zstd 1.4.7+; built against an older zstd, it refuses and says so;
  - zstd before 1.5.0 has no row match finder (`--[no-]row-match-finder` is ignored, with a warning);
  - a libzstd built without its worker threads (RHEL 8's) runs `--sliding-window` on one thread, with a warning.

**For GPU support (optional):**
- CUDA Toolkit 12+ with `nvcc` (the tests build with 12.8, the release with 12.6).  That is all:
  the GPU encoder and decoder are gzstd's own kernels (`gzenc.cu`, `gzdec.cu`), and nvCOMP is not
  used since v0.19.0
- NVIDIA driver (optional at runtime — NVML is dlopen'd; without a driver gzstd runs CPU-only)

## RHEL / Rocky / Alma 8

The system toolchain is enough (GCC 8.5, AppStream CMake, zstd 1.4.4), CPU-only:

```bash
sudo dnf install gcc-c++ cmake libzstd-devel libacl-devel
cmake -B build && cmake --build build -j$(nproc)
```

`libacl-devel` is optional (it enables `--acls`).  Built against the system zstd, decompressing with
`--no-check` is not available (zstd 1.4.7+), and `--version` reports `[zstd 1.4.4, single-threaded]`:
RHEL 8's libzstd is built without zstd's own threads (its `zstd` command has them: it carries its own
copy of the library).  That costs only `--sliding-window`, which then
runs on one thread (gzstd warns); every other mode compresses frames on gzstd's own threads.  For a
multithreaded zstd, build one and point CMake at it:

```bash
curl -LO https://github.com/facebook/zstd/releases/download/v1.6.0/zstd-1.6.0.tar.gz
tar xf zstd-1.6.0.tar.gz && make -C zstd-1.6.0/lib -j$(nproc) libzstd.a-mt
cmake -B build -DGZSTD_ZSTD_EXPLICIT=ON -DZSTD_INCLUDE_DIR=$PWD/zstd-1.6.0/lib \
      -DZSTD_LIBRARY=$PWD/zstd-1.6.0/lib/libzstd.a
cmake --build build -j$(nproc)
```

Both builds were confirmed on Rocky 8.10 with GCC 8.5 (with zstd 1.5.7, before v0.18.72): the
system one reports `[zstd 1.4.4, single-threaded]`, this one `[zstd 1.5.7, multithreaded]`.

Releases from v0.18.10 also run here as shipped, with the pinned zstd multithreaded built in (1.5.7,
1.6.0 from v0.18.72).  Since
v0.18.22 the release workflow starts every release binary on Rocky Linux 8.10 (glibc 2.28) and
round-trips a file, a pipe and a tar archive there before it is published.

## Quick Start (from scratch)

```bash
git clone https://github.com/rtcheek/gzstd.git
cd gzstd
cmake -B build
cmake --build build -j$(nproc)
./build/gzstd --version
```

## Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `USE_GPU` | ON | Enable the GPU backend (auto-disables if the CUDA toolkit or `nvcc` is not found). It was `USE_NVCOMP` through v0.18.75; that name still works, with a deprecation warning, and an old build directory's cached value is carried over once |
| `BUILD_STATIC` | OFF | Link statically for portable binaries |

### Shared Build (default)

```bash
cmake -B build
cmake --build build -j$(nproc)
```

Requires all shared libraries (zstd, cudart) to be on `LD_LIBRARY_PATH` or in the RPATH at runtime. The RPATH is automatically configured for `$ORIGIN`, conda prefixes, and common system paths.

### The library search path never includes the current directory (since v0.18.3)

The binary is built with its install RPATH (`BUILD_WITH_INSTALL_RPATH`), so `./build/gzstd`, the
installed binary and the release artifact all carry the same RUNPATH: `$ORIGIN` and its
neighbours, the conda prefix when one is active, and the directory of any shared zstd or
CUDA runtime the build linked from outside the system's own library directories.

Through v0.18.2 CMake's build-tree RPATH ended in an **empty element**, which the dynamic loader reads
as the current working directory. The binary then loaded `libnvidia-ml.so.1`, `libcufile.so.0` or
`libcuda.so.1` from whatever directory it ran in, ahead of the driver's own, and ran that library's
constructors. The release workflow ships the build-tree binary, so every release carried it.
`scripts/build-portable.sh` now refuses a binary with an empty or relative search-path element, and
the suite checks the binary it tests.

To use a library of your own instead of the system's, put it next to the binary (`$ORIGIN`) or name
its directory in `LD_LIBRARY_PATH`.

### Static Build (portable)

```bash
cmake -B build -DBUILD_STATIC=ON
cmake --build build -j$(nproc)
```

Links zstd, libstdc++, libgcc, libacl, and CUDA runtime statically. The resulting binary only needs glibc at runtime; the NVIDIA driver is optional (CUDA and NVML are discovered at runtime, with CPU-only fallback when absent).

**Static zstd archive required — and it must be MULTITHREADED.** `BUILD_STATIC=ON`
links `libzstd.a`. zstd's own Makefile builds the static library single-threaded
unless asked, and distributions ship it that way (Ubuntu's `libzstd-dev` does), so
`--sliding-window` then runs on one thread. Build it from a zstd release instead and
point CMake at it — opt in to the explicit pair so cached results from an older
build directory do not silently override package discovery:
```bash
make -C zstd-1.6.0/lib -j libzstd.a-mt            # static, with worker threads
cmake -B build -DBUILD_STATIC=ON -DGZSTD_ZSTD_EXPLICIT=ON \
      -DZSTD_INCLUDE_DIR=$PWD/zstd-1.6.0/lib -DZSTD_LIBRARY=$PWD/zstd-1.6.0/lib/libzstd.a
```
`gzstd --version` names the zstd it was linked with and whether it has worker threads,
e.g. `[zstd 1.6.0, multithreaded]`. Likewise `--acls`
needs `libacl.a`/`libattr.a` (`apt install libacl1-dev libattr1-dev`); without
them the binary builds but `--acls`/`--xattrs` are unavailable.

A GPU build made this way is about 13 MB and needs nothing but glibc: with no nvCOMP to link
(v0.19.0), the CUDA runtime is the only GPU library in it, and it is static.

### Maximally Portable Build (single self-contained binary)

For distribution, you want one binary that runs on essentially any Linux x86_64 machine from 2020+, with or without an NVIDIA driver — no CUDA toolkit, no libstdc++ ABI mismatch. The wrapper script `scripts/build-portable.sh` does this in one command:

```bash
scripts/build-portable.sh
```

What it does:
1. Downloads the pinned zstd release tarball (`ZSTD_VERSION`, checked against `ZSTD_SHA256` on every run; cached at `~/.cache/gzstd-zstd/`).  Through v0.18.75 it also fetched NVIDIA's nvCOMP tarball for its static library.
2. Spins up a Docker container running `nvidia/cuda:12.6.0-devel-ubuntu20.04`. Its glibc is 2.31, but a binary needs only the symbol versions it binds, and the script refuses a binary that needs any newer than 2.28 (RHEL/Rocky 8). Until v0.18.10 one function bound `log2@GLIBC_2.29`, so no release started on RHEL 8.
3. Builds zstd inside the container as a static, multithreaded library (`make libzstd.a-mt`), then gzstd with `BUILD_STATIC=ON`, pointing CMake at that zstd; the GPU kernels are compiled by the container's nvcc. The build fails unless CMake enabled the GPU backend with 6.1 (Pascal) as the oldest architecture, the binary carries `sm_61` code, and it reports `(MT-CPU + GPU + Hybrid)` and `[zstd <ZSTD_VERSION>, multithreaded]`. (Until v0.17.93 it linked Ubuntu 20.04's `libzstd.a` — zstd 1.4.4, single-threaded — and `--sliding-window` failed in every release.)
4. Statically links the CUDA runtime, libstdc++, libgcc, and libzstd into a single executable.

Output: `build-portable/gzstd`, ~12-15 MB (60-80 MB through v0.18.75, with nvCOMP in it).

**Runtime requirements on target:**
- glibc ≥ 2.28 from v0.18.10 (RHEL/Rocky/Alma 8+, Debian 10+, Ubuntu 18.10+, Fedora 29+). v0.18.9 and earlier need 2.29 and stop with "version `GLIBC_2.29' not found" on RHEL 8.
- NVIDIA driver — optional. Since v0.13.55 NVML is loaded via dlopen at runtime, so the binary starts (and runs CPU-only) on machines without any NVIDIA driver. With a driver present, GPU paths work as usual.
- For the GPU paths, a GPU of compute capability 6.1 or newer: Pascal (GTX 10xx, TITAN X/Xp, Quadro P) and later, since v0.19.0 (7.0, Volta, through v0.18.75, where nvCOMP 5.2 set the floor). A Pascal card needs NVIDIA's 580 driver branch or older, the last to support it (and, like every card, 525 or newer, the minimum for the release's CUDA 12 runtime). Older cards, such as Maxwell (GTX 9xx) and the 6.0 P100, are treated as absent: gzstd runs on the CPU without starting CUDA, and `--gpu-only` refuses with exit 2 and names the card (v0.17.77). A build made with CUDA 13 raises the floor to 7.5 (Turing), because CUDA 13 compiles for neither Pascal nor Volta.
- That's it. No CUDA toolkit, no Python, no nothing.

**Customizing:**

```bash
# use a different base image (another CUDA, or an older glibc)
scripts/build-portable.sh --base-image nvidia/cuda:12.6.0-devel-ubuntu18.04

# rebuild from scratch
scripts/build-portable.sh --clean

# re-download zstd (don't use cache)
scripts/build-portable.sh --no-cache

scripts/build-portable.sh --help
```

### Automated release builds (GitHub Actions)

`.github/workflows/release-portable.yml` runs the same recipe in CI on every tag push:

```bash
# Tag a release; the workflow builds and attaches the binary automatically.
git tag v0.13.2
git push origin v0.13.2
```

The workflow:
1. Checks out the repo on `ubuntu-22.04`
2. Restores the cached zstd source tarball (key includes the version and checksum)
3. Runs `scripts/build-portable.sh`
4. Smoke-tests the binary: it must report the GPU backend, then CPU round trips (GitHub-hosted runners don't have GPUs)
5. Packages `gzstd-<version>-linux-x86_64.tar.gz` with the binary + LICENSE + CHANGELOG.md
6. Generates a SHA-256 checksum file
7. On tag push: attaches both files to the GitHub release (creates the release if needed, with auto-generated release notes)
8. On manual run (Actions tab → Run workflow): uploads as a workflow artifact instead, so you can test the build without cutting a real release

Required repo settings: under Settings → Actions → General → Workflow permissions, "Read and write permissions" must be enabled (so the workflow can publish releases).

### Installing

```bash
cmake --install build --prefix ./dist        # dist/bin/gzstd
```

Only the binary is installed.  Through v0.18.75 a static build against a shared-only nvCOMP
copied `libnvcomp.so` beside it here; nothing needs bundling now.

### CPU-Only Build

```bash
cmake -B build-cpu -DUSE_GPU=OFF
cmake --build build-cpu -j$(nproc)
```

No CUDA or GPU dependencies required.  Build it in its own directory, `build-cpu`, next to the GPU
build in `build`: reconfiguring `build` with `-DUSE_GPU=OFF` turns the GPU build into a CPU-only
one.  Run its tests with `./gzstd-test.sh ./build-cpu/gzstd`.  `USE_GPU=OFF` compiles a few dozen
conditional regions the other way, so `RELEASING.md` requires BOTH builds before a tag.

### Choosing the zstd and libacl a build uses

A build compiles against whichever zstd and libacl CMake finds first, and that may not be the
pair you meant -- an older system zstd, or one from a different conda env.  Configure from the
same environment for every build directory (with conda: activate the env that holds zstd, or
set `CONDA_PREFIX` to it on the command line), and check what was picked up:

```bash
cmake -B build-cpu -DUSE_GPU=OFF 2>&1 | grep -E 'Zstd|ACL'
#   -- Zstd found (manual): /path/to/env/lib/libzstd.so
#   -- ACL/xattr support: enabled (/usr/lib/x86_64-linux-gnu/libacl.so)
grep -E '^(ZSTD|ACL)_(LIBRARY|INCLUDE_DIR)' build-cpu/CMakeCache.txt
./build-cpu/gzstd --version          # ... [zstd 1.6.0, multithreaded]
ldd ./build-cpu/gzstd | grep -E 'zstd|acl|stdc'
```

`--version` names the zstd the binary actually loaded and whether it has worker threads; a
`single-threaded` zstd runs `--sliding-window` on one thread, and zstd older than 1.4.7 cannot
decompress with `--no-check`.  If libacl is not found the build still succeeds, but `--acls`
fails at run time (`apt install libacl1-dev` or `dnf install libacl-devel`).

**To point the build at the right ones:**

- **zstd:** CMake tries, in order, CMake's own zstd package, a `zstd.pc` pkg-config file, then
  `$CONDA_PREFIX`, `$ZSTD_ROOT` and `$ZSTD_PREFIX`, then `libzstd.pc`.  To name one exactly and
  skip all of that:
  ```bash
  cmake -B build-cpu -DUSE_GPU=OFF -DGZSTD_ZSTD_EXPLICIT=ON \
        -DZSTD_INCLUDE_DIR=/path/to/zstd/include -DZSTD_LIBRARY=/path/to/zstd/lib/libzstd.so
  ```
  (Give both; for a source tree, `zstd-1.6.0/lib` and `zstd-1.6.0/lib/libzstd.a` -- see the
  RHEL section above for building a multithreaded `libzstd.a-mt`.)
- **libacl:** it is looked up in the standard system paths and `CMAKE_PREFIX_PATH`, not in
  `$CONDA_PREFIX`.  Name it with `-DACL_INCLUDE_DIR=/path/include -DACL_LIBRARY=/path/lib/libacl.so`,
  or add its prefix with `-DCMAKE_PREFIX_PATH=/path`.
- **Reconfigure from scratch after changing either.**  CMake caches what it found, so a new
  `CONDA_PREFIX` or an installed package is ignored by an existing build directory.  Use
  `cmake --fresh -B build-cpu ...` (CMake 3.24+) or delete `build-cpu/CMakeCache.txt` first.

**The configure environment also sets the RPATH.**  When `CONDA_PREFIX` is set, its `lib` is added
to the binary's run-time search path, ahead of the system libraries.  Configuring from the wrong
env (e.g. conda's `base`, whose `libstdc++` is older than the compiler's) builds cleanly and then
fails at start-up with ``version `GLIBCXX_3.4.xx' not found``.  So run the binary after every
build, and check `readelf -d build-cpu/gzstd | grep RUNPATH` names the env you meant.  Even an
existing build directory takes the RPATH from the shell that reconfigures it.

**A build uses the compilers its directory was configured with**, whatever env is active when you
run `cmake --build`.  A conda env that ships compilers (`gcc_linux-64`, `gxx_linux-64`,
`binutils`, `cuda-nvcc`) puts its own `ld` first on PATH when activated and sets
`NVCC_PREPEND_FLAGS=-ccbin=<its c++>`, and both are read again at every build step.  So the link
passes `-B<directory of CMAKE_LINKER>/`, and every nvcc call replays the `NVCC_PREPEND_FLAGS` of
the directory's FIRST configure (cached as `GZSTD_NVCC_PREPEND_FLAGS`, empty = unset; change it
with `-DGZSTD_NVCC_PREPEND_FLAGS=...`).  Before this (v0.18.50 and earlier checkouts) a
system-configured directory built in such a shell failed both ways: `undefined reference to
__libc_*@GLIBC_PRIVATE` at the link (the env's `ld` with its own sysroot) and `cuda_runtime.h: No
such file` from nvcc (the env's c++ as its host compiler).  To build with the env's compilers
instead, configure a NEW directory with the env active; it records the env's toolchain and builds
the same from any shell.

## Conda Environment Example

```bash
conda create -n gzstd -c conda-forge zstd cuda-nvcc cuda-cudart-dev
conda activate gzstd                 # or use a system CUDA toolkit: CMake finds nvcc on PATH
cmake -B build
cmake --build build -j$(nproc)
```

## Deploying to Another Machine

**Option 1: Install target (recommended)**
```bash
cmake --install build --prefix ./dist
scp -r dist/bin/ user@target:~/gzstd/
```

**Option 2: Manual copy**
```bash
scp build/gzstd user@target:~/gzstd/
```

A shared build still needs the target to have the zstd and CUDA runtime it linked (`ldd
build/gzstd`); a library copied next to the binary is found, because its RPATH includes `$ORIGIN`.
The static build (above) needs neither.

## Verifying the Build

```bash
# Check version and GPU support
./build/gzstd --version

# Run the test suite
./gzstd-test.sh

# Run benchmarks
./gzstd-benchmark.sh
```
