#!/usr/bin/env bash
# zstd-matrix.sh — build gzstd against older zstd releases and run the suite on each.
#
# gzstd links libzstd dynamically and supports every zstd from 1.4.4, but the dev
# builds and the release all use one (1.6.0), and the suite only tests the library
# built in.  Building against the older ones found five defects in v0.18.72, none
# visible on 1.6.0: SIGFPE in the memory estimate before 1.6.0, 1.4.4's worker
# threads ignoring -B# for an input one read holds, 1.5.0's row match finder switch
# numbered the other way round, no memory warning without worker threads -- and a
# suite that assumed zstd 1.5.7's CLI.  The default versions are the distributions'
# own: RHEL 8 1.4.4 (built without worker threads: 1.4.4-st), Ubuntu 22.04 1.4.8,
# RHEL 9 1.5.1, Debian 12 1.5.4, Ubuntu 24.04 1.5.5, Debian 13 1.5.7; plus 1.4.4
# with threads and 1.5.0, the first with the row match finder.
#
# For each version it builds, from the pinned, checksummed release tarball, the
# shared library and that release's own zstd CLI (so the suite's byte-identity
# cells compare against the same release), then a CPU-only gzstd against the
# library with CMake (USE_GPU=OFF, GZSTD_ZSTD_EXPLICIT), checks that --version
# reports that library, and runs gzstd-test.sh with that zstd first on PATH.
# Where nvcc is found it also compiles the GPU build against the library, and no more:
# the GPU code calls libzstd too, and from v0.19.9 to v0.19.14 it did not compile
# against 1.5.0 or 1.5.1 (RHEL 9), which a CPU-only build cannot show.
# Everything runs from a snapshot of the tracked files taken at the start, so the
# repo can be edited while it runs (bash reads a running gzstd-test.sh as it goes).
#
# Usage:   scripts/zstd-matrix.sh [options] [VERSION...]
#   VERSION         1.4.4-st (no worker threads; also 1.4.8-st), 1.4.4, 1.4.8, 1.5.0, 1.5.1, 1.5.4,
#                   1.5.5, 1.5.7, 1.6.0 (default: all but 1.6.0, which the dev builds use)
#   -e, --extensive run gzstd-test.sh -e instead of the default run
#   --cli=path      use the zstd on PATH beside every build, not the release's own
#                   (the byte-identity cells then skip: a CLI of another version)
#   --build-only    build and check --version; run no suite
#   --no-gpu        do not compile the GPU build
#   -j N            suites run at once (default 1: the suite has timing cells)
#   --dir DIR       work directory (default ${XDG_CACHE_HOME:-~/.cache}/gzstd/zstd-matrix);
#                   tarballs and zstd builds are kept there and reused
#
# A suite run is a suite run: ASK before starting one (CLAUDE.md).  CPU-only, the
# default run takes a few minutes a version.  Exit: 0 when every build reports its
# library and every suite passes, 1 otherwise, 2 for bad usage.
# Requirements: curl, sha256sum, make, a C/C++ compiler, cmake 3.18+, git.

set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
DIR=${XDG_CACHE_HOME:-$HOME/.cache}/gzstd/zstd-matrix
EXT=""; CLI=own; BUILD_ONLY=false; GPU=auto; JOBS=1; VERSIONS=()

# Each pin is the release's own .sha256 (github.com/facebook/zstd/releases).
declare -A SHA256=(
  [1.4.4]=59ef70ebb757ffe74a7b3fe9c305e2ba3350021a918d168a046c6300aeea9315
  [1.4.8]=32478297ca1500211008d596276f5367c54198495cf677e9439f4791a4c69f24
  [1.5.0]=5194fbfa781fcf45b98c5e849651aa7b3b0a008c6b72d4a0db760f3002291e94
  [1.5.1]=e28b2f2ed5710ea0d3a1ecac3f6a947a016b972b9dd30242369010e5f53d7002
  [1.5.4]=0f470992aedad543126d06efab344dc5f3e171893810455787d38347343a4424
  [1.5.5]=9c4396cc829cfae319a6e2615202e82aad41372073482fce286fac78646d3ee4
  [1.5.7]=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
  [1.6.0]=2ba599ae2a257976278e7e71e998433a387bfd18aa7b78678229fd5d84f5e9b8
)
DEFAULT_VERSIONS=(1.4.4-st 1.4.4 1.4.8 1.5.0 1.5.1 1.5.4 1.5.5 1.5.7)

usage() { sed -n '/^# Usage:/,/^# Requirements:/p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "zstd-matrix: $*" >&2; exit 2; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -e|--extensive) EXT=-e ;;
    --cli=path) CLI=path ;;
    --cli=own) CLI=own ;;
    --build-only) BUILD_ONLY=true ;;
    --no-gpu) GPU=no ;;
    -j) [[ $# -ge 2 && $2 =~ ^[1-9][0-9]*$ ]] || die "-j needs a count"; JOBS=$2; shift ;;
    -j[1-9]*) JOBS=${1#-j}; [[ $JOBS =~ ^[1-9][0-9]*$ ]] || die "-j needs a count" ;;
    --dir) [[ $# -ge 2 ]] || die "--dir needs a directory"; DIR=$2; shift ;;
    --dir=*) DIR=${1#--dir=} ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) VERSIONS+=("$1") ;;
  esac
  shift
done
[[ ${#VERSIONS[@]} -gt 0 ]] || VERSIONS=("${DEFAULT_VERSIONS[@]}")
for t in "${VERSIONS[@]}"; do
  [[ -n "${SHA256[${t%-st}]:-}" ]] || die "no pinned checksum for zstd ${t%-st} (known: $(printf "%s\n" "${!SHA256[@]}" | sort -V | tr "\n" " "))"
  [[ $t != *-st || ${t%-st} == 1.4.* ]] || die "$t: -st is for 1.4.x (from 1.5.0 zstd's shared library has worker threads)"
done
for c in curl sha256sum make cmake git; do command -v "$c" >/dev/null || die "needs $c"; done

if [[ $GPU == auto ]]; then command -v nvcc >/dev/null && GPU=yes || GPU=no; fi
NPROC=$(nproc 2>/dev/null || echo 4)
mkdir -p "$DIR/dl" "$DIR/zstd" "$DIR/build" "$DIR/logs" || die "cannot create $DIR"
DIR=$(cd "$DIR" && pwd)

# Builds see no compiler or zstd settings from the caller's environment: a conda
# env's CPPFLAGS name its own zstd.h, and 1.6.0's header over a 1.4.4 library is a
# build that reports 1.4.4 and is neither (it died with SIGFPE).
clean_env() {
  env -u CPPFLAGS -u CFLAGS -u CXXFLAGS -u LDFLAGS -u CC -u CXX -u CONDA_PREFIX \
      -u ZSTD_ROOT -u ZSTD_PREFIX -u PKG_CONFIG_PATH -u MAKEFLAGS -u MFLAGS "$@"
}

# ---- snapshot ----
TREE="$DIR/tree"
rm -rf "$TREE" && mkdir -p "$TREE" || die "cannot create $TREE"
(cd "$REPO" && git ls-files -z | xargs -0 cp --parents -t "$TREE") || die "snapshot of $REPO failed"
SNAP="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
git -C "$REPO" diff --quiet HEAD 2>/dev/null || SNAP+=" + uncommitted changes"
echo "zstd-matrix: $SNAP -> $TREE"

# ---- zstd: tarball, library, CLI ----
fetch() {   # fetch VERSION
  local v=$1 f="$DIR/dl/zstd-$1.tar.gz"
  if [[ ! -s $f ]]; then
    curl -fsSL -o "$f.part" "https://github.com/facebook/zstd/releases/download/v$v/zstd-$v.tar.gz" \
      && mv "$f.part" "$f" || { rm -f "$f.part"; echo "download of zstd $v failed"; return 1; }
  fi
  [[ $(sha256sum "$f" | cut -d' ' -f1) == "${SHA256[$v]}" ]] \
    || { echo "zstd-$v.tar.gz does not match its pinned sha256; delete $f to fetch it again"; return 1; }
}

# The shared library.  Through 1.4.x it is built without worker threads unless
# asked (libzstd-mt: 1.4.4 names the target, later releases match it with a %-mt
# rule); from 1.5.0 it has them by default, and libzstd-mt asks for them anyway.
# The headers go into one include directory (1.4.x keeps zdict.h and
# zstd_errors.h in subdirectories).
build_lib() {   # build_lib TAG -> $DIR/zstd/TAG/{src/lib/,include/}
  local t=$1 v=${1%-st} out="$DIR/zstd/$1" target=libzstd-mt h
  [[ $t == *-st ]] && target=libzstd
  [[ -f $out/.done && $(< "$out/.done") == "$target" ]] && return 0
  rm -rf "$out" && mkdir -p "$out/src" "$out/include" || return 1
  tar xzf "$DIR/dl/zstd-$v.tar.gz" -C "$out/src" --strip-components=1 || return 1
  clean_env make -C "$out/src/lib" -j"$NPROC" "$target" > "$out/build.log" 2>&1 \
    || { echo "zstd $t library build failed (see $out/build.log)"; return 1; }
  for h in zstd.h zdict.h zstd_errors.h; do
    cp "$(find "$out/src/lib" -maxdepth 2 -name "$h" | head -1)" "$out/include/" \
      || { echo "zstd $t: no $h"; return 1; }
  done
  echo "$target" > "$out/.done"
}

# The release's own CLI, in a tree of its own (1.4.4's programs/ clean also
# removes lib/libzstd.so).  HAVE_PTHREAD=1: 1.4.4's probe for it fails on a
# current compiler and builds a CLI without worker threads, whose -T and -B do
# nothing and so cannot be the suite's oracle.
build_cli() {   # build_cli VERSION -> $DIR/zstd/cli-VERSION/bin/zstd
  local v=$1 out="$DIR/zstd/cli-$1" a
  [[ -f $out/.done ]] && return 0
  rm -rf "$out" && mkdir -p "$out/src" "$out/bin" || return 1
  tar xzf "$DIR/dl/zstd-$v.tar.gz" -C "$out/src" --strip-components=1 || return 1
  clean_env make -C "$out/src/programs" -j"$NPROC" zstd HAVE_PTHREAD=1 > "$out/build.log" 2>&1 \
    || { echo "zstd $v CLI build failed (see $out/build.log)"; return 1; }
  cp "$out/src/programs/zstd" "$out/bin/" || return 1
  for a in unzstd zstdcat zstdmt; do ln -sf zstd "$out/bin/$a"; done
  [[ $("$out/bin/zstd" --version 2>&1) == *"v$v"* ]] || { echo "zstd $v CLI reports $("$out/bin/zstd" --version 2>&1)"; return 1; }
  touch "$out/.done"
}

# gzstd, CPU-only, against that library: the CMake path BUILD.md gives.
build_gzstd() {   # build_gzstd TAG -> $DIR/build/TAG/gzstd
  local t=$1 z="$DIR/zstd/$1" b="$DIR/build/$1"
  clean_env cmake -S "$TREE" -B "$b" -DUSE_GPU=OFF -DGZSTD_ZSTD_EXPLICIT=ON \
      -DZSTD_INCLUDE_DIR="$z/include" -DZSTD_LIBRARY="$z/src/lib/libzstd.so" > "$b.configure.log" 2>&1 \
    && clean_env cmake --build "$b" -j"$NPROC" > "$b.build.log" 2>&1 \
    || { echo "gzstd against zstd $t failed to build (see $b.configure.log, $b.build.log)"; return 1; }
}

# The GPU build against that library: compiled and linked, never run.
build_gpu() {   # build_gpu TAG -> $DIR/build/TAG-gpu/gzstd
  local t=$1 z="$DIR/zstd/$1" b="$DIR/build/$1-gpu" got
  [[ $GPU == yes ]] || return 0
  rm -f "$b/gzstd"
  clean_env cmake -S "$TREE" -B "$b" -DUSE_GPU=ON -DGZSTD_ZSTD_EXPLICIT=ON \
      -DZSTD_INCLUDE_DIR="$z/include" -DZSTD_LIBRARY="$z/src/lib/libzstd.so" > "$b.configure.log" 2>&1 \
    && clean_env cmake --build "$b" -j"$NPROC" > "$b.build.log" 2>&1 && [[ -x $b/gzstd ]] \
    && got=$("$b/gzstd" --version 2>/dev/null) && [[ $got == *"(MT-CPU + GPU"* ]] \
    || { echo "the GPU build of gzstd against zstd $t failed (see $b.configure.log, $b.build.log)"; return 1; }
}

# --version names the library loaded at run time: a build that found another one
# (a system libzstd through a missing rpath) is caught here, not by the suite.
check_gzstd() {   # check_gzstd TAG
  local t=$1 want got
  want="[zstd ${t%-st}, $([[ $t == *-st ]] && echo single-threaded || echo multithreaded)]"
  got=$("$DIR/build/$t/gzstd" --version 2>&1)
  [[ $got == *"$want"* ]] || { echo "gzstd against zstd $t reports: $got (wanted $want)"; return 1; }
}

# Three phases: the downloads one at a time; each release's CLI once (1.4.4 and
# 1.4.4-st share one); then each tag's library and gzstd.  Every step is in
# parallel across what it builds, and a tag's failure is reported with its log.
declare -A STATE=() VOK=() CLIOK=()
echo "zstd-matrix: building ${VERSIONS[*]} in $DIR$([[ $GPU == yes ]] && echo ", the GPU build too" || echo "; no GPU build ($(command -v nvcc >/dev/null && echo --no-gpu || echo no nvcc))")"
UNIQ=($(printf '%s\n' "${VERSIONS[@]%-st}" | awk '!seen[$0]++'))
for v in "${UNIQ[@]}"; do
  if out=$(fetch "$v" 2>&1); then VOK[$v]=1; else echo "  $out"; fi
done
pids=(); pv=()
if [[ $CLI == own ]]; then
  for v in "${UNIQ[@]}"; do
    [[ -n ${VOK[$v]:-} ]] || continue
    build_cli "$v" > "$DIR/logs/cli-$v.prepare" 2>&1 & pids+=($!); pv+=("$v")
  done
  for i in "${!pv[@]}"; do
    if wait "${pids[$i]}"; then CLIOK[${pv[$i]}]=1; else sed 's/^/  /' "$DIR/logs/cli-${pv[$i]}.prepare"; fi
  done
fi
pids=(); pv=()
for t in "${VERSIONS[@]}"; do
  v=${t%-st}
  if [[ -z ${VOK[$v]:-} ]]; then STATE[$t]="download failed"; continue; fi
  if [[ $CLI == own && -z ${CLIOK[$v]:-} ]]; then STATE[$t]="CLI build failed"; continue; fi
  { build_lib "$t" && build_gzstd "$t" && check_gzstd "$t" && build_gpu "$t"; } > "$DIR/logs/$t.prepare" 2>&1 & pids+=($!); pv+=("$t")
done
for i in "${!pv[@]}"; do
  t=${pv[$i]}
  if wait "${pids[$i]}"; then STATE[$t]=built
  else STATE[$t]="build failed"; sed 's/^/  /' "$DIR/logs/$t.prepare"; fi
done

# ---- suites ----
declare -A RESULT=() SECS=()
run_suite() {   # run_suite TAG
  local t=$1 p="$PATH" t0 rc
  [[ $CLI == own ]] && p="$DIR/zstd/cli-${t%-st}/bin:$PATH"
  rm -f "$DIR/logs/$t.rc" "$DIR/logs/$t.suite"
  t0=$(date +%s)
  (cd "$TREE" && PATH="$p" ./gzstd-test.sh $EXT "$DIR/build/$t/gzstd") > "$DIR/logs/$t.suite" 2>&1
  rc=$?
  echo "$rc $(( $(date +%s) - t0 ))" > "$DIR/logs/$t.rc"
}
if ! $BUILD_ONLY; then
  running=0
  for t in "${VERSIONS[@]}"; do
    [[ ${STATE[$t]} == built ]] || continue
    echo "zstd-matrix: suite${EXT:+ $EXT} against zstd $t ($([[ $CLI == own ]] && echo "its own zstd CLI" || echo "the zstd on PATH"))"
    run_suite "$t" &
    (( ++running >= JOBS )) && { wait -n; (( running-- )); }
  done
  wait
fi

# ---- summary ----
strip() { sed 's/\x1b\[[0-9;]*[A-Za-z]//g; s/\r/\n/g' "$1"; }
fail=0
printf '\n%-10s %-30s %7s %7s %7s %8s  %s\n' zstd "gzstd reports" passed failed skipped time result
for t in "${VERSIONS[@]}"; do
  ver=$([[ -x $DIR/build/$t/gzstd ]] && "$DIR/build/$t/gzstd" --version 2>&1 | grep -o '\[zstd[^]]*\]' || echo -)
  if [[ ${STATE[$t]} != built ]]; then
    printf '%-10s %-30s %7s %7s %7s %8s  %s\n' "$t" "$ver" - - - - "${STATE[$t]}"; fail=1; continue
  fi
  if $BUILD_ONLY; then printf '%-10s %-30s %7s %7s %7s %8s  %s\n' "$t" "$ver" - - - - built; continue; fi
  rc=?; secs=0; [[ -f $DIR/logs/$t.rc ]] && read -r rc secs < "$DIR/logs/$t.rc"
  line=$(strip "$DIR/logs/$t.suite" | grep -E 'Passed +[0-9]+ .*Total:' | tail -1)
  p=$(grep -oE 'Passed +[0-9]+' <<<"$line" | grep -oE '[0-9]+'); f=$(grep -oE 'Failed +[0-9]+' <<<"$line" | grep -oE '[0-9]+')
  s=$(grep -oE 'Skipped +[0-9]+' <<<"$line" | grep -oE '[0-9]+')
  res=pass; [[ $rc == 0 && -n "$p" && ${f:-1} == 0 ]] || { res="FAIL (exit $rc)"; fail=1; }
  printf '%-10s %-30s %7s %7s %7s %5dm%02ds  %s\n' "$t" "$ver" "${p:--}" "${f:--}" "${s:--}" $((secs / 60)) $((secs % 60)) "$res"
done
if ! $BUILD_ONLY; then
  for t in "${VERSIONS[@]}"; do
    [[ -f $DIR/logs/$t.suite ]] || continue
    strip "$DIR/logs/$t.suite" | grep -E '\[FAIL\]|✗' | grep -v 'Total:' | sed "s/^ */  $t: /" | head -20
  done
  echo "Logs: $DIR/logs/<version>.suite"
fi
exit $fail
