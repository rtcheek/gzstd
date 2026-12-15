#!/usr/bin/env bash
#======================================================================
# gzstd-gds-check.sh — is this host ready for `gzstd --gds-only`?
#
# --gds-only reads the input straight from NVMe into GPU memory by
# peer-to-peer DMA, so the uncompressed bytes never enter host memory.  It
# is narrow: it needs four things from the platform, and when any one is
# missing cuFile quietly falls back to a host bounce buffer that returns
# the right bytes at nearly the same speed.  That silent fallback is the
# whole reason this script exists.
#
# THE RULE THIS SCRIPT IS BUILT ON: every static signal can lie.
#   * cuFileBufRegister returning success does NOT mean transfers are
#     routed peer-to-peer -- it succeeds in compat mode too.
#   * The nvidia-fs module being LOADED does not mean it WORKS.  A kernel
#     update can leave it loading cleanly while every BAR1 map fails.
#   * An aligned-transfer count does NOT prove routing; it counts
#     eligibility.
# So the authority here is a REAL READ: run one and watch the kernel
# module's own BAR1 map counter.  Every other check below exists only to
# explain WHY that read failed.
#
# AND THE COUNTER ITSELF IS ONLY HALF-RELIABLE, which this script must not
# overstate.  It is SYSTEM-WIDE, so:
#   * it did NOT move  -> DECISIVE.  Nothing was routed peer-to-peer.
#   * it DID move      -> CONSISTENT with peer-to-peer, but not exclusive:
#     another GDS client on this host moves the same counter.
#   * it cannot be read -> INCONCLUSIVE.  Missing evidence is not evidence of
#     compat-mode routing.
# gzstd's own preflight uses it in the negative direction only, for exactly
# this reason.  So before trusting a positive, this script samples the
# counter while idle; if it is already moving on its own, somebody else is
# using GDS and the result is reported as unattributable rather than as
# proof.  A per-process routing signal would settle it outright, but
# cuFile's own per-process counters are unusable here (their teardown
# crashes when the library is dlopen'd).
#
# Usage: ./gzstd-gds-check.sh [options]
#   --path DIR      directory to test on -- use the filesystem you will
#                   actually read from (default: current directory)
#   --gzstd PATH    gzstd binary (default: $GZSTD_BIN, ./build/gzstd, then PATH)
#   -h, --help      this help
#
# Exit: 0 = LIKELY READY  (the read worked, the counter moved, and nothing
#                          else was seen using GDS -- strong evidence, and the
#                          most this host can support without a per-process
#                          routing signal)
#       1 = NOT READY     (decisive: no counter movement, a degraded run, or a
#                          failed read)
#       2 = usage error
#       3 = INCONCLUSIVE  (the BAR1 evidence was unavailable or could not be
#                          attributed to this run)
#
# There is deliberately no plain "READY".  Attribution needs a per-process
# signal this platform does not currently provide, so claiming it would be the
# same over-reach this script exists to catch.
#
# Runs entirely as an ordinary user.  It writes one temporary file under
# --path and removes it.  Nothing is installed, loaded or changed.
#======================================================================
VERSION="1.0"
set -uo pipefail

GZ="${GZSTD_BIN:-}"
TESTDIR="."
while [ $# -gt 0 ]; do
  case "$1" in
    --path)
      [ $# -ge 2 ] || { echo "gzstd-gds-check.sh: missing value for --path" >&2; exit 2; }
      TESTDIR="$2"; shift 2 ;;
    --gzstd)
      [ $# -ge 2 ] || { echo "gzstd-gds-check.sh: missing value for --gzstd" >&2; exit 2; }
      GZ="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "gzstd-gds-check.sh: unknown option '$1' (try --help)" >&2; exit 2 ;;
  esac
done

if [ -z "$GZ" ]; then
  if [ -x ./build/gzstd ]; then GZ=./build/gzstd
  else GZ="$(command -v gzstd 2>/dev/null || true)"; fi
fi

fail=0; diag_fail=0; warn=0; inconclusive=0
ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
no()   { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; fail=1; }
diag_no() { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; diag_fail=1; }
note() { printf '  \033[33mWARN\033[0m  %s\n' "$*"; warn=1; }
info() { printf '        %s\n' "$*"; }
hdr()  { printf '\n\033[1m%s\033[0m\n' "$*"; }

printf '\033[1mgzstd-gds-check.sh v%s\033[0m — GPUDirect Storage readiness\n' "$VERSION"

# ---------------------------------------------------------------- binary
hdr "0. gzstd binary"
if [ -z "$GZ" ] || ! [ -x "$GZ" ]; then
  no "no gzstd binary found (set GZSTD_BIN or use --gzstd)"
  echo; echo "Cannot continue without gzstd."; exit 1
fi
ok "$GZ ($("$GZ" --version 2>/dev/null | head -1))"
# The functional check runs from a private directory below.  Preserve the
# caller-relative binary spelling by making it absolute before changing cwd.
case "$GZ" in
  /*) GZ_RUN="$GZ" ;;
  *)  GZ_RUN="$(pwd -P)/$GZ" ;;
esac
# "(MT-CPU + GPU + Hybrid)" since v0.19.0; "+ nvCOMP +" before it.
if "$GZ" -V 2>&1 | grep -qE '\+ (GPU|nvCOMP) \+'; then
  ok "built with the GPU backend (GPU support compiled in)"
else
  diag_no "this binary is CPU-only (built with USE_GPU=OFF or without CUDA) -- --gds-only cannot work"
  info "Rebuild with the CUDA toolkit (USE_GPU=ON, the default), or use a GPU build."
fi

# ------------------------------------------------------------ gate 1: BAR1
hdr "1. GPU: does the PCI BAR1 aperture cover VRAM? (needs resizable BAR)"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  note "nvidia-smi not found -- cannot check BAR1; the functional test below still decides"
else
  bar_bad=0; bar_seen=0
  while IFS=, read -r idx name mem; do
    idx="${idx// /}"; mem="${mem// MiB/}"; mem="${mem// /}"
    b1=$(nvidia-smi -i "$idx" -q 2>/dev/null | awk '/BAR1 Memory Usage/{f=1} f&&/Total/{gsub(/[^0-9]/,"",$0); print; exit}')
    [ -z "${b1:-}" ] && continue
    bar_seen=1
    if [ "$b1" -ge "$mem" ] 2>/dev/null; then
      ok "GPU$idx$name: BAR1 ${b1} MiB >= VRAM ${mem} MiB"
    else
      diag_no "GPU$idx$name: BAR1 ${b1} MiB < VRAM ${mem} MiB -- cannot do peer-to-peer"
      bar_bad=1
    fi
  done < <(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null)
  if [ "$bar_bad" = 1 ]; then
    info "This is the usual disqualifier on consumer cards (often 256 MiB fixed)."
    info "Enable Resizable BAR / Above-4G Decoding in firmware if the card supports it;"
    info "many GeForce cards cannot qualify at all.  Use --direct-stage instead."
  fi
  [ "$bar_seen" = 0 ] && note "no GPUs reported by nvidia-smi"
fi

# -------------------------------------------------------- gate 2: nvidia-fs
hdr "2. nvidia-fs kernel module"
NVFS_VER=""
if [ -r /sys/module/nvidia_fs/version ]; then
  NVFS_VER="$(cat /sys/module/nvidia_fs/version 2>/dev/null)"
  ok "loaded, version $NVFS_VER"
elif modinfo nvidia_fs >/dev/null 2>&1; then
  NVFS_VER="$(modinfo nvidia_fs 2>/dev/null | awk '/^version:/{print $2}')"
  diag_no "built (version ${NVFS_VER:-unknown}) but NOT LOADED"
  info "Load it with: sudo modprobe nvidia-fs"
  info "If it does not load at boot, your vendor's package may omit"
  info "/etc/modules-load.d/nvidia-fs.conf -- NVIDIA's own package ships it."
else
  diag_no "not installed"
  info "Install nvidia-fs-dkms (NVIDIA's CUDA repo has it), then: sudo modprobe nvidia-fs"
fi

# The version gate.  nvidia-fs before 2.26.6 marks its shadow-buffer VMA
# VM_IO, and the kernel's check_vma_flags() returns -EFAULT for VM_IO, so
# pinning that buffer fails and every BAR1 map errors out.  Older kernels
# happened to satisfy the pin on a fast path that never consulted VMA
# flags; newer ones do not.  The module still loads and still reports a
# healthy version -- only the maps fail.
if [ -n "$NVFS_VER" ]; then
  if [ "$(printf '%s\n2.26.6\n' "$NVFS_VER" | sort -V | head -1)" = "$NVFS_VER" ] \
     && [ "$NVFS_VER" != "2.26.6" ]; then
    note "nvidia-fs $NVFS_VER is older than 2.26.6"
    info "Versions before 2.26.6 fail on kernels that enforce VMA flags during"
    info "page pinning: the module loads fine and every BAR1 map returns -EFAULT."
    info "If the functional test below fails, upgrade nvidia-fs first."
  else
    ok "version $NVFS_VER has the VM_IO shadow-buffer fix (>= 2.26.6)"
  fi
fi

if [ -r /proc/driver/nvidia-fs/stats ]; then
  ok "/proc/driver/nvidia-fs/stats readable (counters available)"
else
  diag_no "/proc/driver/nvidia-fs/stats not readable -- cannot verify routing"
  info "Without this counter nothing can prove transfers are peer-to-peer."
fi

# ------------------------------------------------------- gate 3: userspace
hdr "3. cuFile userspace"
if ldconfig -p 2>/dev/null | grep -q 'libcufile\.so'; then
  ok "libcufile present: $(ldconfig -p 2>/dev/null | grep -m1 'libcufile\.so' | awk '{print $NF}')"
else
  diag_no "libcufile not found -- install gds-tools / libcufile"
fi

# ------------------------------------------------ gate 4: filesystem + O_DIRECT
hdr "4. filesystem at --path ($TESTDIR)"
if ! [ -d "$TESTDIR" ] || ! [ -w "$TESTDIR" ]; then
  diag_no "$TESTDIR is not a writable directory"
else
  fstype="$(stat -f -c %T "$TESTDIR" 2>/dev/null || echo unknown)"
  case "$fstype" in
    ext2/ext3|ext4|xfs) ok "filesystem type: $fstype (cuFile-supported)" ;;
    tmpfs|overlayfs|nfs|fuseblk|zfs|btrfs)
        diag_no "filesystem type: $fstype -- cuFile will not do peer-to-peer here"
        info "Test against a local ext4/xfs mount on the NVMe you will actually read from." ;;
    *)  note "filesystem type: $fstype (unrecognised; the functional test decides)" ;;
  esac
  # cuFile silently requires O_DIRECT; a mount that refuses it cannot work.
  if command -v python3 >/dev/null 2>&1; then
    if python3 - "$TESTDIR" 2>/dev/null <<'PY'
import os,sys,tempfile
d=sys.argv[1]
fd=None;p=None
try:
    f,p=tempfile.mkstemp(dir=d); os.close(f)
    fd=os.open(p,os.O_RDONLY|os.O_DIRECT); sys.exit(0)
except Exception: sys.exit(1)
finally:
    if fd is not None: os.close(fd)
    if p: os.unlink(p)
PY
    then ok "O_DIRECT accepted here"
    else diag_no "O_DIRECT refused on this filesystem -- cuFile cannot use it"; fi
  fi
fi

# ------------------------------------------------------- THE FUNCTIONAL TEST
hdr "5. THE AUTHORITY: does a real read actually go peer-to-peer?"
bar1_ok() { awk '/Bar1-map/{for(i=1;i<=NF;i++) if($i ~ /^ok=/){sub(/ok=/,"",$i); print $i; exit}}' \
              /proc/driver/nvidia-fs/stats 2>/dev/null; }
# IS ANYONE ELSE USING GDS RIGHT NOW?  The counter is system-wide, so sample
# it while we are not reading.  This cannot prove exclusivity during the later
# read, but any movement here is enough to disqualify attribution.
gds_busy=0; gds_idle_known=0
b1_idle="$(bar1_ok)"; sleep 2; b1_idle2="$(bar1_ok)"
if [ -n "${b1_idle:-}" ] && [ -n "${b1_idle2:-}" ]; then
  gds_idle_known=1
  if [ "$b1_idle2" != "$b1_idle" ]; then
    gds_busy=1
    note "another process is doing GDS on this host (BAR1 moved $b1_idle -> $b1_idle2 while idle)"
  fi
else
  note "the BAR1 counter was not readable throughout the idle sample"
fi
b1_before="$(bar1_ok)"
work="$(mktemp -d "${TESTDIR%/}/.gdscheck.XXXXXX" 2>/dev/null)"
if [ -z "$work" ]; then
  no "cannot create a temporary directory in $TESTDIR"
else
    # Work relative to a cwd that pins this mode-0700 directory.  A writer in
    # the parent can rename the directory, but cannot substitute a symlink for
    # input/output/stderr underneath our held cwd and make -f or redirection
    # overwrite some unrelated target.
    (
      cd -- "$work" || exit 1
      # Close the mkdir->chdir exchange window: if another uid replaced the
      # name before cd, it cannot make the replacement both ours, mode 0700,
      # and empty.  Once these checks pass, that uid cannot modify this cwd.
      dir_meta="$(stat -Lc '%u:%a' . 2>/dev/null)"
      first_entry="!unreadable!"
      find_ok=0
      if first_entry="$(find . -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)"; then
        find_ok=1
      fi
      if [ "$dir_meta" != "$(id -u):700" ] || [ "$find_ok" != 1 ] \
         || [ -n "$first_entry" ]; then
        no "temporary work directory was replaced or is not private: $work"
        exit 1
      fi
      # Sweep every plain file, not just the three we create: libcufile drops a
      # cufile.log into the working directory whenever it initialises, which
      # left the whole temp dir behind on a successful run.  gzstd v0.17.60+
      # redirects that log to its cache directory; the sweep stays for older
      # binaries and for a CUFILE_LOGFILE_PATH that points here.  Depth-1 and
      # non-directory only, so this stays as non-recursive as the named form.
      trap 'find . -mindepth 1 -maxdepth 1 ! -type d -delete 2>/dev/null' EXIT
      trap 'exit 1' HUP INT TERM
      # Big enough that the read is real; small enough to be polite on a busy box.
      probe_bytes=""
      if head -c 67108864 /dev/urandom > input 2>/dev/null; then
        probe_bytes="$(wc -c < input 2>/dev/null)"
      fi
      if [ "$probe_bytes" != 67108864 ]; then
        no "cannot write the 64 MiB probe input in $TESTDIR"
        exit 1
      fi
      "$GZ_RUN" -f --gds-only input -o output >/dev/null 2>stderr; rc=$?
      b1_after="$(awk '/Bar1-map/{for(i=1;i<=NF;i++) if($i ~ /^ok=/){sub(/ok=/,"",$i); print $i; exit}}' \
                  /proc/driver/nvidia-fs/stats 2>/dev/null)"
      if [ "$rc" -eq 0 ] \
         && grep -qiE 'cuFileBufRegister failed|rebuilding CPU-only|[1-9][0-9]* unaligned/bounced transfers|[1-9][0-9]* members cuFile would not take' stderr; then
        no "gzstd exited 0 only after the requested GDS path degraded or was rebuilt"
        sed -n '1,6p' stderr | sed 's/^/        /'
      elif [ "$rc" -eq 0 ] \
         && { [ -z "${b1_before:-}" ] || [ -z "${b1_after:-}" ]; }; then
        note "gzstd's read worked, but the BAR1 map counter was not readable"
        info "Routing cannot be verified without before-and-after counter values."
        exit 3
      elif [ "$rc" -eq 0 ] && grep -qi 'Bar1-map never moved' stderr \
         && [ "$b1_after" -ne "$b1_before" ] 2>/dev/null; then
        note "gzstd's own sampling saw no BAR1 movement; the outer counter moved"
        info "but that movement cannot be attributed to this read."
        exit 3
      elif [ "$rc" -eq 0 ] && [ -n "${b1_before:-}" ] && [ -n "${b1_after:-}" ] \
         && [ "$b1_after" -gt "$b1_before" ] 2>/dev/null; then
        if [ "$gds_busy" = 1 ]; then
          # Somebody else was moving this counter before we started, so the
          # movement below is not ours to claim.  Say so instead of counting it.
          note "BAR1 maps moved $b1_before -> $b1_after, but another GDS client on"
          info "this host is also moving that counter, so this run cannot be"
          info "attributed.  Re-run when the host is otherwise idle for a stronger"
          info "signal.  Nothing here indicates a fault."
          exit 3
        elif [ "$gds_idle_known" = 0 ]; then
          note "BAR1 maps moved $b1_before -> $b1_after, but competing activity"
          info "could not be checked because the idle sample was unavailable."
          exit 3
        else
          ok "a real read moved the BAR1 map counter ($b1_before -> $b1_after)"
          info "No competing GDS activity was observed during the idle sample."
          info "That is strong evidence, not per-process attribution."
        fi
        exit 0
      elif [ "$rc" -eq 0 ] && [ "$b1_after" -eq "$b1_before" ] 2>/dev/null; then
        no "gzstd ran, but the BAR1 map counter did not move ($b1_before -> $b1_after)"
        info "Transfers are bouncing through host memory -- this is the silent fallback."
      elif [ "$rc" -eq 0 ]; then
        note "gzstd's read worked, but the BAR1 counter changed unexpectedly"
        info "($b1_before -> $b1_after); routing cannot be determined."
        exit 3
      else
        no "gzstd --gds-only refused or failed (exit $rc)"
        sed -n '1,6p' stderr | sed 's/^/        /'
      fi
      exit 1
    ); sub_rc=$?
    case "$sub_rc" in
      0) ;;
      3) inconclusive=1 ;;
      *) fail=1 ;;
    esac
    # Never recurse here: if the parent-directory name was exchanged, rmdir can
    # remove at most a substituted empty directory, not data.
  rmdir -- "$work" 2>/dev/null || note "temporary directory could not be removed: $work"
fi

# ---------------------------------------------------------------- verdict
hdr "VERDICT"
if [ "$fail" = 0 ] && [ "$inconclusive" = 1 ]; then
  printf '  \033[33mINCONCLUSIVE\033[0m — the read worked, but the BAR1 evidence was\n'
  printf '  unavailable or could not be attributed to this run.\n'
  info "Nothing here establishes either peer-to-peer routing or a fault."
  exit 3
fi
if [ "$fail" = 0 ]; then
  printf '  \033[32mLIKELY READY\033[0m — the read worked, the BAR1 counter moved, and no\n'
  printf '  competing GDS activity was observed during the idle sample.  That is strong\n'
  printf '  evidence, not attribution: the counter is system-wide and no per-process\n'
  printf '  routing signal exists here.\n'
  [ "$diag_fail" = 1 ] && info "(the functional result overrides one or more static checks above)"
  [ "$warn" = 1 ] && info "(warnings above are worth reading, but nothing blocks you)"
  exit 0
fi
printf '  \033[31mNOT READY\033[0m — --gds-only cannot do peer-to-peer here.\n\n'
cat <<'EOF'
  This is not a gzstd defect and usually is not fixable in software: the
  four requirements above are platform properties.  gzstd refuses rather
  than pretending, because a silent host bounce is the failure this mode
  exists to avoid.

  USE --direct-stage INSTEAD.  It is the portable ~95% of --gds-only:
  O_DIRECT reads landing straight in the GPU staging buffer, with the
  same device-side checksum.  It needs NONE of the four requirements
  above -- no cuFile, no nvidia-fs, no resizable BAR, no special
  filesystem -- and on measured hosts it recovers most of the host-CPU
  saving, because peer-to-peer DMA itself was only ever a small part of it.

      gzstd --direct-stage BIGFILE -o BIGFILE.zst
EOF
exit 1
