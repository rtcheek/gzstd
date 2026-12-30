# Releasing gzstd

**Tagging is deployment.** A `v*` tag triggers the Actions portable build and hosts
auto-install it. There is no staging step, so everything below happens *before* the tag.

This checklist exists because several defects reached the tail end of a release arc
undetected — each one in something nobody routinely exercised. Every item below is here
because it caught a real bug, not because it seemed prudent.

---

## 1. Build BOTH configurations

```bash
cmake -B build            && cmake --build build -j$(nproc)                # GPU (default)
cmake -B build-cpu -DUSE_GPU=OFF && cmake --build build-cpu -j$(nproc)  # CPU-only
```

**Do not skip the CPU-only build.** It is the configuration nobody compiles, and it has
hidden two separate defects in two days:

- **v0.15.32** — it did not *compile at all*, and hadn't since v0.15.28. A helper added
  for the GPU-engagement guard read an `Options` member that lives inside
  `#ifdef GZSTD_GPU` (`HAVE_NVCOMP` through v0.18.75). Four versions shipped broken in that config.
- **v0.15.34** — GPU flags were handled backwards: `--gpu-only` was silently swallowed
  (so a script asking for the GPU got CPU compression and **exit 0**, and two conflict
  checks could never fire), while `--pinned` died as an unknown option. Separated-value
  args like `--gpu-batch 8` also left `8` behind as a positional.

The portable release carries the GPU backend, so CPU-only is not what ships — but driver-less
hosts are real and the configuration is supported.

## 2. Test suites

Two runs, one per build configuration:

```bash
./gzstd-test.sh -e ./build/gzstd   # extensive, GPU build (superset of the default run)
./gzstd-test.sh ./build-cpu/gzstd  # CPU-only build
```

Both must be **0 failures**, and **neither** must show a drift note. As of v0.17.32 that is
a uniform rule: the suite adjusts its expected count for what the host could not run, so a
note now means a test was genuinely added or removed rather than "this machine differs from
the pre-tag box".

**The total legitimately varies by host**, because `TOTAL_RAN` counts pass + fail and a skip
is neither:

| host | extensive | default | reachable today? |
|---|---|---|---|
| GPU + GPUDirect Storage usable (the baseline) | 815 | 521 | **yes, this server** |
| GPU, GDS unavailable | 798 | 506 | yes, the workstation |  <!-- extensive MEASURED 743 at v0.18.0 (2026-10-06): EXPECTED_TESTS - EXPECTED_NOGDS_DELTA (761 - 18), because the trivial-park cell RUNS there; v0.18.1 adds two GPU cells (763 - 18 = 745, MEASURED 745 2026-10-06); v0.18.2 adds two no-GPU cells (765 - 18 = 747); v0.18.3 one more (766 - 18 = 748); v0.18.4 six more (772 - 18 = 754); v0.18.5 one more (773 - 18 = 755); v0.18.6 two GPU cells (775 - 18 = 757); v0.18.7 two more (777 - 18 = 759); plus one cell any build runs (778 - 18 = 760); default derived as 519 - 16 after v0.18.7 moved 100 stable default tests to -e; v0.18.8 three GPU cells, two of them default (781 - 18 = 763; 521 - 16 = 505), then the zstd directories section, +1 default and +14 extensive, none GPU (795 - 18 = 777; 522 - 16 = 506); then --long, +4 extensive (799 - 18 = 781); then --no-check, +4 extensive (803 - 18 = 785); --rsyncable +1 (804 - 18 = 786); --zstd= +3 (807 - 18 = 789); review round 2, +2 (809 - 18 = 791); review round 3, +2 (811 - 18 = 793); review round 4, +4 (815 - 18 = 797); review round 5, +1 (816 - 18 = 798), derived, not measured -->
| no GPU (the CPU-only build) | not a release gate | 381 | yes |

These are the v0.18.8 expectations (the suite's own constants are the authority, and it prints the
expectation it used). The baseline row counts what RAN,
so it is the `EXPECTED_TESTS` constant (816 / 522) minus the one
cell this server cannot provoke — the trivial-park cell needs a trivially-compressed batch to reach
a GPU, and the CPU pool here drains the fixture first. Since v0.17.64 that skip goes through
`skip_host`, which subtracts itself from the expectation, so the run says "as expected on this host"
instead of raising a drift note; a note again means only what this section says it means.

**GDS was unusable on both machines for part of 2026-09-04 and is working again on this server since
that afternoon.** It broke when the server moved to kernel 6.8.0-139: `nvidia-fs` still loaded, but
every BAR1 map failed, because nvidia-fs 2.24.3 marks its shadow-buffer VMA `VM_IO` and the kernel's
`check_vma_flags()` returns `-EFAULT` for that. NVIDIA removed the flag in **nvidia-fs 2.26.6**, and
installing that (`nvidia-fs-dkms 2.26.6-1`, from NVIDIA's CUDA repo, on the same 570.x driver)
restored peer-to-peer: `Bar1-map` went from `ok=0 err=517` to `ok=21 err=0`.

So the baseline row is produced by **this server only**. The workstation's `nvidia-fs` was removed
deliberately and it cannot do peer-to-peer regardless (256 MiB BAR1), so it lands on the
GDS-unavailable row and always will. If the GDS cells ever start skipping here again, suspect the
kernel module before the test: `cat /sys/module/nvidia_fs/version` (2.26.6 or newer) and
`grep Bar1-map /proc/driver/nvidia-fs/stats` (`ok` must be non-zero after a `--gds-only` run).

The GDS row is the six `--gds-only` cells that assert a successful run; they skip when the
host cannot do peer-to-peer, which since v0.17.32 includes a host with no `nvidia-fs` module
at all. The no-GPU row skips the whole GPU section as a group, and the GDS cells live inside
it, so those two deltas must never both be applied — the script's drift check uses `elif` for
exactly that reason. Both deltas live beside `EXPECTED_TESTS` at the top of the script with
their provenance; when adding or removing tests, update the **baseline**.

**The default `./gzstd-test.sh ./build/gzstd` was dropped from this checklist (2026-08-06)
because it is a strict subset of `-e`.** Every extensive gate in the script is
`if $EXTENSIVE; then … fi`; none exclude, so `-e` runs the default set plus the compat
sections. Re-measured on the 256-thread box 2026-09-18: **default 7.0 min, extensive 8.4 min,
CPU-only 1.6 min** — the 2026-08-06 figures (9.5 / 14 / 1.4) are superseded, and the arc that
removed fixed costs is why (teardown sleeps in v0.17.55, GPU ordering in v0.17.63). The extensive
run was timed while another tenant held six of eight GPUs at 100%: this suite is dominated by
kernel I/O, not GPU time (2m25s user against 8m10s sys), so GPU contention barely moves it. **The CPU-only run stays**: it is a different binary (~50 `GZSTD_GPU`
conditional regions compile the other way), so `-e` cannot substitute for it at any test
count, and it is the cheapest of the three.

**Pre-tag is the one place `-e` always runs.** Day to day the default run is the normal one
and `-e` is opt-in for substantial changes — see `CLAUDE.md`. A tag is deployment, so the
wider net is warranted here regardless of how small the change looked.

Never rebuild the binary while a suite is running against it.

## 3. Round-trip / byte-identity on real data

Suites use small fixtures. Before a tag, round-trip at least one large archive per shape
that has its own code path:

- a few huge files (bandwidth-bound writers)
- many small files (metadata-bound writers)
- one compression-heavy archive (exercises the decode pool rather than inline)

For anything touching the GPU path, include a run where the GPU **actually engages** —
a short job may skip it entirely and prove nothing. `-T 1` on a large input is a reliable
way to force engagement.

## 4. A second machine

The single hardest gap to close and the easiest to rationalise away. Varying
`CUDA_VISIBLE_DEVICES` on one box exercises GPU *count* (and is worth doing — 0/1/2/8 all
have distinct paths), but it does not vary PCIe generation, VRAM size, core count, kernel,
or filesystem. The `--direct` and GPU-verify defaults take a different branch below PCIe Gen4
that a Gen5 box never executes.

Any second host helps, including a GPU-less one.

**When GPU code changed, one of them must have a Pascal card (GTX 10xx, compute capability
6.1), and it must run the workflow's binary (4b).** v0.19.12 passed every suite, both Codex
reviews and 21 round trips on H100s, and on a GTX 1080 Ti wrote corrupt frames at every level
from -4 to -22, at exit 0. Pascal relies on warp reconvergence at `__syncwarp()`.
The release build screens its Pascal PTX for divergent collectives in gzstd's kernels.
Copy the workflow artifact and the script over. On a mixed-GPU host, set
`CUDA_VISIBLE_DEVICES` to the Pascal card's UUID so the round-trips exercise that card.
Use an O_DIRECT-capable work directory for the `--direct-stage` row.

```bash
scripts/release-check.sh ./gzstd /path/to/workdir     # ends "37 ok, 0 failed"
```

**When a kernel was rewritten for speed, time it on an older card too, BEFORE the commit:** `--gpu-only` at
its level with `--gpu-devices=1`, against the last release's binary. v0.19.23's new -3 was 14% faster on
H100s and 41% slower on a GTX 1080 Ti, whose cache is a twentieth of an H100's; every check was of its
bytes, and it was committed and pushed before anyone timed it there.

## 4b. The released binary is not the one the suites test

The suites run the dev builds, linked against conda's shared zstd. The release is built by
`scripts/build-portable.sh` in an Ubuntu 20.04 container and links zstd statically. For months
that was Ubuntu's `libzstd.a` -- zstd 1.4.4, single-threaded -- and `--sliding-window` failed
in every release while every suite passed. Since v0.17.93 the script builds a pinned, checksummed
zstd (`ZSTD_VERSION`/`ZSTD_SHA256`) as `libzstd.a-mt`, and both the script and the workflow fail
unless the binary reports `[zstd <ZSTD_VERSION>, multithreaded]` and round-trips
`--sliding-window`. Since v0.18.3 the script also refuses a binary whose library search path
(RUNPATH/RPATH) has an empty or relative element: the loader reads an empty one as the current
directory, and every release through v0.18.2 shipped one, because the workflow ships the build-tree
binary and CMake's build-tree RPATH ended in it. Since v0.18.22 the workflow also STARTS the binary in a `rockylinux/rockylinux:8.10` container
(glibc 2.28, the floor the script checks statically) and round-trips a file, `-t`, `--sliding-window`,
a pipe and `--tar` there; the Rocky 8 machine that caught the 2.29 break has moved to Rocky 9.
Since v0.19.0 both the script and the workflow also fail unless CMake enabled the GPU
backend and the binary reports `(MT-CPU + GPU + Hybrid)`: the runners have no GPU, so every
other check passes on a CPU-only binary. The release's GPU kernels (`gzenc.cu`, `gzdec.cu`) are
compiled by the container's nvcc (12.6, with Ubuntu 20.04's gcc 9), not the dev build's.
Before a tag that changes the build, run the workflow by hand (Actions ->
"Build portable release binary" -> Run workflow) and try the artifact on a real host -- one with
a GPU when the GPU code changed: a `--gpu-only` compress and decompress, compared byte for byte. When
bumping zstd in the dev environment, bump `ZSTD_VERSION` and `ZSTD_SHA256` to match.

## 4c. Older zstd releases

gzstd supports every zstd from 1.4.4, and a user's build links whatever their distribution
ships, but the two configurations in step 1 and the release all use one zstd (1.6.0), and the
suite only tests the library built in. Building against older releases found five defects in
v0.18.72 that no suite run on 1.6.0 could see, among them a SIGFPE on every library before 1.6.0
and `-B#` ignored on 1.4.4. When a change touches the libzstd API, the zstd-compat flags or the
one-frame writer (`--sliding-window`, `--patch-from`, `--max`), run the matrix before tagging:

```bash
scripts/zstd-matrix.sh                 # default suite, 8 releases, each beside its own zstd CLI
scripts/zstd-matrix.sh -e 1.4.4 1.5.5  # -e on chosen releases
scripts/zstd-matrix.sh --build-only    # builds and --version checks only, a few minutes
```

Where nvcc is found it compiles the GPU build against each release too, without running it. A change
to `gzlv.cu` or `gzdeep.h` that calls libzstd needs at least `--build-only`: from v0.19.9 to v0.19.14
the GPU build did not compile against 1.5.0 or 1.5.1, and the CPU-only suites could not show it.

The default versions are the distributions' own (RHEL 8 1.4.4, built without worker threads, as
`1.4.4-st`; Ubuntu 22.04 1.4.8; RHEL 9 1.5.1; Debian 12 1.5.4; Ubuntu 24.04 1.5.5; Debian 13
1.5.7) plus 1.4.4 with threads and 1.5.0. It builds from pinned, checksummed release tarballs
(kept in `~/.cache/gzstd/zstd-matrix`), runs from a snapshot of the tracked files so the repo
can be edited meanwhile, and refuses a build whose `--version` does not name the library it was
built against. It is a suite run per version: ask first. The suites must show 0 failures. Only
1.4.4 shows an expected-count note, 3 short: three cells that compare with its CLI skip, two
because it has no `--patch-from` (1.4.5) and one because its `-B` does not change its bytes; from
1.4.8 the count matches. The first run
(v0.18.72) found a sixth defect, 1.4.4's shortcut in the frame-mode paths too, and four suite
assumptions, fixed in v0.18.73.

## 5. Housekeeping

- Bump `GZSTD_VERSION` — every executable build gets its own version.
- CHANGELOG entry, including what was *measured*, not just what changed.
- **Check the commit message describes what the commit actually contains.** `1a17942`
  shipped with a message advertising work that landed afterwards; the message promised a
  feature the tree did not have. Cheap to verify, confusing forever if wrong.
- `--adapt` writes `${XDG_CACHE_HOME:-~/.cache}/gzstd/profile.json`. Benchmarks and tests
  that write to `/dev/null` or tmpfs can teach it a sink rate for a device that does not
  exist. If a host behaves oddly after a release, clearing that file is the first thing
  to try.

## 6. Periodically: a full code review

Not every tag. But the last stretch of work found several defects only at the tail end,
which is the signal that incremental review has drifted. Do it one angle at a time,
risk-ordered, banking each verdict before starting the next — a single sweeping pass over
~23 000 lines produces noise rather than findings.
