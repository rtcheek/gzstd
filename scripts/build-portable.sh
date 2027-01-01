#!/usr/bin/env bash
# build-portable.sh — produce a maximally-portable static gzstd binary.
#
# Combines:
#   * Build inside an old-glibc container (Ubuntu 20.04 → glibc 2.31)
#   * Static-link libcudart_static / libstdc++ / libgcc / libzstd.  The GPU
#     backend is gzstd's own kernels, compiled by the container's nvcc; no
#     nvCOMP since v0.19.0 (this script fetched NVIDIA's nvCOMP tarball for
#     its libnvcomp_static.a until then)
#   * zstd built from a pinned, checksummed release tarball, static AND
#     multithreaded (v0.17.93).  This used to link Ubuntu 20.04's libzstd.a --
#     zstd 1.4.4, built single-threaded, as zstd's own Makefile builds every
#     static library unless asked -- so --sliding-window died at once in every
#     release ("ZSTD_CCtx_setParameter(nbWorkers): Unsupported parameter"), and
#     the shipped encoder was older than the one every test used.
#
# Result: build-portable/gzstd, ~12-15 MB (60-80 with nvCOMP), runs on any Linux x86_64 with
# glibc ≥ 2.28 (the symbol-version check below enforces this target).  The NVIDIA
# driver is optional; GPU paths engage when it is available.
#
# Usage:   scripts/build-portable.sh [options]
#          scripts/build-portable.sh --help
#
# Requirements on the build host:
#   * docker (with --gpus support not required for the build itself)
#   * curl, sha256sum, python3
#   * ~100 MB free disk for the zstd tarball + build artifacts

set -euo pipefail

# -------- defaults --------
BASE_IMAGE="${BASE_IMAGE:-nvidia/cuda:12.6.0-devel-ubuntu20.04}"
BUILD_DIR="${BUILD_DIR:-build-portable}"
# zstd: the version every test runs against (conda-forge zstd in the dev setup).
# Changing ZSTD_VERSION requires the matching ZSTD_SHA256 from the zstd release
# page (zstd-X.Y.Z.tar.gz.sha256).  Its own cache directory, which the release
# workflow caches.
ZSTD_VERSION="${ZSTD_VERSION:-1.6.0}"
ZSTD_SHA256="${ZSTD_SHA256:-2ba599ae2a257976278e7e71e998433a387bfd18aa7b78678229fd5d84f5e9b8}"
ZSTD_CACHE="${ZSTD_CACHE:-$HOME/.cache/gzstd-zstd}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

  --base-image IMAGE     Docker image for the build host (default: $BASE_IMAGE)
  --build-dir DIR        Output build directory (default: $BUILD_DIR)
  --zstd-version VER     zstd release to build (default: $ZSTD_VERSION; needs ZSTD_SHA256)
  --clean                Wipe build directory before building
  --no-cache             Re-download zstd even if cached
  --help                 Show this message

Environment variables override defaults (BASE_IMAGE, BUILD_DIR, ZSTD_VERSION,
ZSTD_SHA256, ZSTD_CACHE).  The CUDA toolkit is the base image's.
EOF
}

CLEAN=false
NO_CACHE=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --zstd-version)   ZSTD_VERSION="$2"; shift 2 ;;
    --base-image)     BASE_IMAGE="$2"; shift 2 ;;
    --build-dir)      BUILD_DIR="$2"; shift 2 ;;
    --clean)          CLEAN=true; shift ;;
    --no-cache)       NO_CACHE=true; shift ;;
    --help|-h)        usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

# -------- preflight --------
command -v docker >/dev/null 2>&1 || { echo "ERROR: docker not found"; exit 1; }
command -v curl   >/dev/null 2>&1 || { echo "ERROR: curl not found"; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { echo "ERROR: sha256sum not found"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found (check-warp-sync.py)"; exit 1; }

# Resolve repo root from script location so this works from any cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

[[ -f "$REPO_ROOT/CMakeLists.txt" ]] || {
  echo "ERROR: $REPO_ROOT does not look like the gzstd repo (no CMakeLists.txt)"; exit 1;
}

# -------- fetch zstd --------
ZSTD_TARBALL="zstd-${ZSTD_VERSION}.tar.gz"
ZSTD_URL="https://github.com/facebook/zstd/releases/download/v${ZSTD_VERSION}/${ZSTD_TARBALL}"
ZSTD_SRC="$ZSTD_CACHE/zstd-${ZSTD_VERSION}"
mkdir -p "$ZSTD_CACHE"
if $NO_CACHE; then
  rm -rf "$ZSTD_SRC" "$ZSTD_CACHE/$ZSTD_TARBALL"
fi
if [[ ! -f "$ZSTD_CACHE/$ZSTD_TARBALL" ]]; then
  echo "Fetching zstd $ZSTD_VERSION ..."
  curl -L --fail -o "$ZSTD_CACHE/$ZSTD_TARBALL.part" "$ZSTD_URL"
  mv "$ZSTD_CACHE/$ZSTD_TARBALL.part" "$ZSTD_CACHE/$ZSTD_TARBALL"
fi
# Verified every run, cached or not: a cache can hold a bad file as well as a
# download can deliver one.
echo "$ZSTD_SHA256  $ZSTD_CACHE/$ZSTD_TARBALL" | sha256sum -c - || {
  echo "ERROR: $ZSTD_TARBALL does not match ZSTD_SHA256 ($ZSTD_SHA256)"
  rm -f "$ZSTD_CACHE/$ZSTD_TARBALL"
  exit 1
}
rm -rf "$ZSTD_SRC"
tar -xzf "$ZSTD_CACHE/$ZSTD_TARBALL" -C "$ZSTD_CACHE"
[[ -f "$ZSTD_SRC/lib/zstd.h" ]] || { echo "ERROR: zstd source layout changed (no lib/zstd.h)"; exit 1; }

# -------- clean output dir if requested --------
if $CLEAN; then
  rm -rf "$REPO_ROOT/$BUILD_DIR"
fi

# -------- build --------
# The host owns the directory and can remove the container's output files.
PTX_DIR=$(mktemp -d "$REPO_ROOT/.ptx61.XXXXXX")
trap 'rm -rf -- "$PTX_DIR"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Building inside $BASE_IMAGE ..."
# --entrypoint bash: the CUDA image's own entrypoint prints its banner, license
# text and, with no GPU passed in (none is needed to build), "WARNING: The NVIDIA
# Driver was not detected" before it runs the command.  It only prints, so the
# build skips it and the release log carries no warning that is not ours.
docker run --rm \
  --entrypoint bash \
  -v "$REPO_ROOT":/src \
  -v "$ZSTD_SRC":/zstd-src:ro \
  -v "$PTX_DIR":/ptx61 \
  -w /src \
  -e BUILD_DIR="$BUILD_DIR" \
  -e ZSTD_VERSION="$ZSTD_VERSION" \
  -e DEBIAN_FRONTEND=noninteractive \
  -e TZ=Etc/UTC \
  "$BASE_IMAGE" \
  -c '
    # The configure/version checks below use tee; a failed producer must fail
    # the build even when tee succeeds (including on a reused build directory).
    set -euo pipefail
    # tzdata pulls in a timezone prompt under interactive frontends; pin it
    # before apt-get install so the package installs unattended.
    ln -snf /usr/share/zoneinfo/Etc/UTC /etc/localtime
    echo Etc/UTC > /etc/timezone
    apt-get update -qq
    # NB: not installing cmake from apt — Ubuntu 20.04 ships 3.16, our
    # CMakeLists.txt requires 3.18+.  We download an official Kitware
    # binary instead.
    # libacl1-dev/libattr1-dev: static POSIX-ACL libs for --acls (they ship
    # libacl.a / libattr.a).  --xattrs needs only glibc.  Without these the
    # binary still builds but --acls is a silent no-op, so the release smoke
    # test asserts ACL support is actually present.
    # No libzstd-dev: Ubuntu 20.04 ships zstd 1.4.4 and its static archive is
    # single-threaded.  The zstd built below is the only one in the container.
    # Logged like the zstd build below and shown only on failure: -qq does not
    # quiet package scripts, and two of them print a warning on every build
    # that is not one (ca-certificates: rehash skipping its own bundle file;
    # debconf: apt-utils not installed).
    apt-get install -y -qq --no-install-recommends \
      build-essential libacl1-dev libattr1-dev \
      pkg-config xz-utils ca-certificates curl >/tmp/apt-install.log 2>&1 || {
      tail -40 /tmp/apt-install.log; echo "ERROR: apt-get install failed"; exit 1; }
    # zstd, static and MULTITHREADED: libzstd.a-mt, not libzstd.a.
    cp -a /zstd-src /tmp/zstd
    make -C /tmp/zstd/lib -j"$(nproc)" libzstd.a-mt >/tmp/zstd-build.log 2>&1 || {
      tail -40 /tmp/zstd-build.log; echo "ERROR: zstd build failed"; exit 1; }
    CMAKE_VER=3.30.5
    curl -fsSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VER}/cmake-${CMAKE_VER}-linux-x86_64.tar.gz" \
      | tar -xz -C /opt
    export PATH="/opt/cmake-${CMAKE_VER}-linux-x86_64/bin:$PATH"
    cmake --version
    cmake -B "$BUILD_DIR" \
      -DBUILD_STATIC=ON \
      -DGZSTD_ZSTD_EXPLICIT=ON \
      -DZSTD_INCLUDE_DIR=/tmp/zstd/lib \
      -DZSTD_LIBRARY=/tmp/zstd/lib/libzstd.a \
      -DCMAKE_BUILD_TYPE=Release 2>&1 | tee /tmp/gzstd-cfg.log
    grep -q "Zstd (explicit): /tmp/zstd/lib/libzstd.a" /tmp/gzstd-cfg.log || {
      echo "ERROR: CMake did not take the zstd built here"; exit 1; }
    # The release binary must ship with --acls/--xattrs.  ACL support is
    # optional in CMake (libacl not found -> still builds), so assert it was
    # actually enabled rather than silently shipping a no-op --acls.
    grep -q "ACL/xattr support: enabled" /tmp/gzstd-cfg.log || {
      echo "ERROR: ACL/xattr support was NOT enabled (libacl1-dev missing in build container)"
      exit 1
    }
    # And with the GPU backend.  It is optional in CMake too (no CUDA toolkit or
    # no nvcc -> CPU-only), and nothing else here would notice its absence: the
    # release runners have no GPU, so every smoke test passes on a CPU-only binary.
    grep -q "GPU backend     : ENABLED" /tmp/gzstd-cfg.log || {
      echo "ERROR: the GPU backend was NOT enabled (no CUDA toolkit or nvcc in the build container)"
      exit 1
    }
    # And for Pascal (6.1, GTX 10xx) as the oldest GPU (v0.19.0).  CMake adds
    # sm_61 only for CUDA 12; a base image moved to CUDA 13 would build a release
    # that every Pascal (and Volta) card in the fleet silently stops using.
    grep -q "gzstd GPU kernels: oldest compute capability 61 " /tmp/gzstd-cfg.log || {
      echo "ERROR: the GPU kernels are not built for compute capability 6.1 (Pascal):"
      grep "oldest compute capability" /tmp/gzstd-cfg.log || true
      exit 1
    }
    cmake --build "$BUILD_DIR" -j"$(nproc)"
    # The binary must report the zstd built here, with its worker threads.
    "$BUILD_DIR/gzstd" --version | tee /tmp/gzstd-ver.txt
    grep -qF "[zstd ${ZSTD_VERSION}, multithreaded]" /tmp/gzstd-ver.txt || {
      echo "ERROR: the binary does not report zstd ${ZSTD_VERSION}, multithreaded"; exit 1; }
    grep -qF "(MT-CPU + GPU + Hybrid)" /tmp/gzstd-ver.txt || {
      echo "ERROR: the binary does not report the GPU backend"; exit 1; }
    # The binary itself must carry sm_61 machine code, not just the configure log.
    CUOBJDUMP=$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)
    # To a file first: under pipefail, grep -q exiting at the first match
    # killed tee and cuobjdump with SIGPIPE and failed a binary that had it.
    "$CUOBJDUMP" --list-elf "$BUILD_DIR/gzstd" > /tmp/gzstd-elf.txt || {
      echo "ERROR: cuobjdump could not list the device code in the binary"; exit 1; }
    grep -q "sm_61" /tmp/gzstd-elf.txt || {
      echo "ERROR: the binary carries no sm_61 (Pascal) code:"; cat /tmp/gzstd-elf.txt; exit 1; }
    echo "GPU code: $(grep -o "sm_[0-9]*" /tmp/gzstd-elf.txt | sort -uV | tr "\n" " ")"
    # And the Pascal kernels as THIS nvcc compiles them, for check-warp-sync.py below
    # (the container has no python3).
    NVCC=$(sed -n "s/^CMAKE_CUDA_COMPILER:[^=]*=//p" "$BUILD_DIR/CMakeCache.txt")
    [[ -x "$NVCC" ]] || { echo "ERROR: could not find the build CUDA compiler"; exit 1; }
    umask 022
    for f in gzenc gzlv gzdec gpuverify; do
      stream=()
      if [[ "$f" == gzlv ]]; then stream=(--default-stream=per-thread -DGZLV_ONE_BODY); fi
      "$NVCC" -ptx -O3 -DNDEBUG -std=c++17 "${stream[@]}" -w -arch=compute_61 \
        -I/tmp/zstd/lib "$f.cu" -o "/ptx61/$f.ptx"
    done
  '

# -------- verify --------
BIN="$REPO_ROOT/$BUILD_DIR/gzstd"
[[ -x "$BIN" ]] || { echo "ERROR: build did not produce $BIN"; exit 1; }

# No warp-wide operation where a warp's lanes are split (v0.19.13): right on every card
# from Volta on, and corrupt frames at exit 0 on Pascal, which no machine that builds or
# tests a release has.  On the kernels as the container's nvcc compiled them.
python3 "$SCRIPT_DIR/check-warp-sync.py" "$PTX_DIR"/{gzenc,gzlv,gzdec,gpuverify}.ptx || {
  echo "ERROR: Pascal PTX check failed"; exit 1; }

# The library search path must not reach the CURRENT DIRECTORY (v0.18.3).  An
# empty RUNPATH/RPATH element means the current directory to the dynamic loader,
# and a relative one is resolved against it: the binary would then load
# libnvidia-ml.so.1, libcufile.so.0 or libcuda.so.1 out of wherever it is run,
# ahead of the driver's own.  Every release through v0.18.2 shipped an empty
# element (CMake's build-tree RPATH; this script ships the build-tree binary).
# CMakeLists.txt now builds with the install RPATH; this refuses a regression.
command -v readelf >/dev/null 2>&1 || { echo "ERROR: readelf not found (binutils)"; exit 1; }
rpaths=$(readelf -d "$BIN" | sed -n 's/.*Library r\(un\)\{0,1\}path: \[\(.*\)\]$/\2/p')
while IFS= read -r rp; do
  [[ -z "$rp" ]] && continue
  case ":$rp:" in *::*)
    echo "ERROR: $BIN has an EMPTY library search path element (= the current directory): [$rp]"; exit 1 ;;
  esac
  IFS=: read -r -a rp_elems <<< "$rp"
  for e in "${rp_elems[@]}"; do
    case "$e" in /*|'$ORIGIN'|'$ORIGIN/'*) ;;
      *) echo "ERROR: $BIN has a RELATIVE library search path element '$e': [$rp]"; exit 1 ;;
    esac
  done
done <<< "$rpaths"
echo "Library search path: ${rpaths:-<none>} (no empty or relative element)"

# THE GLIBC FLOOR IS 2.28, RHEL/ROCKY 8's (v0.18.10).  The container's glibc is
# 2.31, but a binary needs only the symbol VERSIONS it actually binds, and every
# one was 2.22 or older except log2@GLIBC_2.29, from one debug test hook: so no
# release since the Ubuntu 20.04 container would start on RHEL 8 ("version
# `GLIBC_2.29' not found"), although BUILD.md promised RHEL 8.  This refuses a
# binary that needs anything newer than GLIBC_MAX, and names the symbols.
GLIBC_MAX=2.28
glibc_need=$(readelf -W --version-info "$BIN" | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' \
             | sed 's/^GLIBC_//' | sort -Vu | tail -1)
[[ -n "$glibc_need" ]] || { echo "ERROR: could not read the glibc symbol versions of $BIN"; exit 1; }
if [[ "$(printf '%s\n%s\n' "$glibc_need" "$GLIBC_MAX" | sort -V | tail -1)" != "$GLIBC_MAX" ]]; then
  echo "ERROR: $BIN needs glibc $glibc_need, newer than the $GLIBC_MAX floor (RHEL/Rocky 8). Symbols:"
  readelf -W --dyn-syms "$BIN" | grep -oE "[^ ]+@GLIBC_${glibc_need}( |$)" | sort -u | sed 's/^/  /'
  exit 1
fi
echo "glibc: needs $glibc_need (floor $GLIBC_MAX)"

echo
echo "=== Result ==="
ls -lh "$BIN"
echo
echo "=== Runtime dependencies (should not include libcudart/libstdc++/libzstd/libnvidia-ml) ==="
ldd "$BIN" || true
echo
echo "=== Static linkage (each should read 'static' — none should be a dynamic dep) ==="
for lib in libzstd libcudart libstdc++ libacl libattr libnvidia-ml; do
  if ldd "$BIN" 2>/dev/null | grep "$lib" >/dev/null; then
    printf "  %-14s DYNAMIC  <-- not statically linked!\n" "$lib:"
  else
    printf "  %-14s static\n" "$lib:"
  fi
done

echo
echo "=== ACL/xattr support ==="
# The in-container configure asserted 'ACL/xattr support: enabled' (the build
# aborts otherwise), so reaching here means --acls/--xattrs are compiled in.
echo "  compiled in : yes (configure assertion passed)"
if command -v setfacl >/dev/null 2>&1 && command -v setfattr >/dev/null 2>&1; then
  probe="$(mktemp -d)"
  if setfacl -m "u:$(id -u):rwx" "$probe" 2>/dev/null \
     && setfattr -n user.gz -v v "$probe" 2>/dev/null; then
    mkdir -p "$probe/src" "$probe/out"; echo data > "$probe/src/f"
    setfacl  -m "u:$(id -u):rwx" "$probe/src/f" 2>/dev/null
    setfattr -n user.gz -v v "$probe/src/f" 2>/dev/null
    if "$BIN" --cpu-only -q -f -o "$probe/a.tar.zst" --tar --acls --xattrs "$probe/src" 2>/dev/null \
       && "$BIN" --cpu-only -d -q --tar --acls --xattrs -C "$probe/out" "$probe/a.tar.zst" 2>/dev/null; then
      F="$(find "$probe/out" -type f -name f -print -quit)"
      if getfacl -cpn "$F" 2>/dev/null | grep "user:$(id -u):rwx" >/dev/null \
         && [ "$(getfattr -n user.gz --only-values "$F" 2>/dev/null)" = v ]; then
        echo "  live test   : OK (ACL + xattr restored)"
      else
        echo "  live test   : FAILED — ACL/xattr not restored"
      fi
    else
      echo "  live test   : skipped (binary did not run on this host)"
    fi
  else
    echo "  live test   : skipped (this filesystem doesn't support ACL/xattr)"
  fi
  rm -rf "$probe"
else
  echo "  live test   : skipped (setfacl/setfattr not installed)"
fi

echo
echo "Output: $BIN"
echo "Copy to any Linux x86_64 with glibc >= $glibc_need (NVIDIA driver optional: GPU paths engage when present)."
