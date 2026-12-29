# gzstd v1.0 Roadmap & Battle Plan

**Current version:** see `GZSTD_VERSION` at the top of `gzstd.cpp`, or the newest
heading in `CHANGELOG.md`. *A literal number lived here and went stale three times
in two days (v0.17.14 while the tree was at v0.17.39, then v0.17.40 twice) — nothing
updates it, so it is now a pointer rather than a claim.*
**Target:** v1.0  production-ready hybrid CPU+GPU Zstd with intelligent scheduling

---

## Guiding goal: a faithful drop-in replacement for the zstd CLI

**gzstd strives to be a drop-in replacement for the `zstd` CLI. This is a standing,
ongoing commitment, not a finished state** — where gzstd and zstd disagree, gzstd is
the one that is wrong, and closing the gap is legitimate work at any time.

What that commits us to, in priority order:

1. **Read anything zstd writes.** A file zstd produces must decompress correctly, or fail
   loudly. This is the one rule with no acceptable exceptions.
2. **Accept zstd's spelling.** Every option form — short, long, bundled, `=`-attached,
   space-separated — should parse the way zstd parses it.
3. **Mean the same thing.** An option that is accepted must either do what zstd does or
   say plainly that it did not. Silent divergence is the worst outcome and is treated as a
   defect, not a wart.
4. **Match the observable contract.** Exit codes, stdout/stderr split, and `-q` behaviour
   should be indistinguishable in scripts.

Where full fidelity is not yet implemented, the help must say so — see the
COMPATIBILITY OPTIONS section of `--help`, which classifies every accepted option as
mapped, partially mapped, silently ignored, or warn-and-ignored. **An unqualified
"drop-in-compatible replacement" claim in the help was itself a defect** (v0.15.69): it
was true of the common path and false of roughly thirty options.

### Measured state (2026-08-06, against zstd 1.5.7; the 1.6.0 changes re-measured 2026-12-10)

- **Parser:** of zstd's 35 advertised long options, 5 are rejected in their bare form and
  all 5 work as `--opt=VALUE`. 143 option spellings accepted overall. Bundled short flags,
  gzip aliases, `-0`, `--single-thread` and `-M` all work.
- **Decompression fidelity:** verified byte-identical round-trips of zstd-produced output
  for `-19`, `--long=27`, `--no-check` and `--rsyncable`.
- **Dictionaries — READ (v0.17.70), WRITTEN (v0.17.71) and TRAINED (v0.17.72), CPU-only.**
  `-D` compresses and decodes in every mode (`-t`, `--tar`, stdin, `-dD`, `-D=`, `--no-dictID`);
  `--sliding-window -D` is byte-identical to zstd's with the same libzstd since v0.18.21
  for named files and pipes of at least 4 MiB without `--stream-size=`. Frame mode's
  `-D` keeps gzstd's own route; its bytes can differ even for small files at levels 5
  and 7, and above about 128 KB at most levels (the gap table). `-d --patch-from=OLD`
  decodes zstd's patches (OLD as raw content, up to 2 GiB, window limit lifted). `--train`,
  `--train-cover/-fastcover/-legacy`, `--maxdict`, `--dictID`, `-r` and `-B#` build dictionaries
  byte-identical to `zstd --train`'s (20 of 20 option sets measured). `--no-dictID` is MAPPED
  since v0.17.71 (it leaves the ID out of frames gzstd writes); it used to be on the silent list
  below. CREATING patches is real since v0.18.20 (`--patch-from` on compress, byte-identical to zstd's).
- **Real since v0.18.8** (each was ignored, `--no-check` silently; checked against zstd 1.5.7 on
  the same input): `-r`, `--output-dir-flat`, `--output-dir-mirror`, `--exclude-compressed`,
  `--long[=N]` (both ways; a `zstd --long=28` archive could not be decoded here before), `--no-check`
  (both ways), `--rsyncable` (with `--sliding-window`),
  `--zstd=...`, `--train -c -o` order, and a bare `-M N` as bytes. The `--sliding-window` forms are
  byte-identical to zstd's. A directory without `-r`, and an existing output among several inputs,
  are skipped and the run goes on, as in zstd.
- **Since v0.18.9:** a symbolic link named as an input is skipped unless `-f`, for every operation,
  as zstd does (it was only under `-r`). A missing input is skipped and the rest run (it stopped the
  run). 36 command lines against zstd 1.5.7: the same files in all 36. Two differences remain, both
  deliberate: a skipped input exits 3 where zstd says 1, and when every command-line name is a link,
  gzstd still runs `--filelist`.
- **zstd 1.6.0 (v0.18.72; gzstd links it, and the release build pins it):** 68 command lines run
  through zstd 1.5.7, zstd 1.6.0 and gzstd, comparing the files left, the output bytes where they
  must match, and the messages.  51 match 1.6.0 outright; 16 differ only in the exit code (gzstd's
  3 for an existing output or a skipped input, 2 for usage, where zstd says 1) or a message's wording;
  one is the `--stream-size=` divergence below.  New spellings, each real: `--patch-apply=OLD`
  (`-d --patch-from=OLD`), `--jobsize=#` / `--split=#` / `--block-size=#` (`-B#`),
  `--memlimit-decompress=#` (`-M`), and the G, GB and GiB size suffixes.  Changed as 1.6.0 changed
  them: `ZSTD_NBTHREADS=0` is `-T0`; a DANGLING symlink at an output name is an existing output
  (refused without `-f`, replaced with it, never followed), and a link through `/proc/self/fd`
  (`-o /dev/stdout` onto a file) is written through with `-f`; `--output-dir-flat` refuses the whole
  run before any work when two inputs share an output name, with or without `-f`; `--train` skips a
  sample it cannot stat or that is not a regular file.  Two older gaps closed on the way:
  `--single-thread` under `--sliding-window` is zstd's frame with no worker threads (it was `-T1`'s,
  a different frame), and with `--rsyncable` it is refused, as zstd refuses it.
- **Refused since v0.18.20:** `--format=gzip|xz|lzma|lz4` when compressing (it emitted zstd with a
  warning; Phase 8 decided against implementing it).
- **Accepted but divergent** (each warns): `--rsyncable` without
  `--sliding-window` (fixed frame offsets).
- **Accepted silently, no effect:** `--[no-]asyncio`, `--check` (the default), `--[no-]mmap-dict`,
  `--auto-threads=`.  Real for zstd's one frame -- creating a patch since v0.18.20, every
  `--sliding-window` run since v0.18.21 (zstd sets them on every context) -- and no-ops on gzstd's
  own frames: `--[no-]compress-literals`, `--[no-]row-match-finder`, `--size-hint=`,
  `--target-compressed-block-size=`, and `-B#` as the job size (it warns there).  `--stream-size=`
  is real only for a patch (zstd also pledges it as stdin's size; gzstd does not).

### Ordered gap list

| Gap | Size | Note |
|---|---|---|
| ~~Creating patches (`--patch-from` on compress)~~ | DONE v0.18.20 | one frame through the `--sliding-window` writer with OLD as its prefix and zstd 1.5.7's window/LDM rule (`FIO_adjustParamsForPatchFromMode`): byte-identical to `zstd --patch-from` at every level measured |
| ~~`-r` / `--output-dir-flat` / `--output-dir-mirror`~~ | DONE v0.18.8 | plus `--exclude-compressed`; the per-file loop stays fail-fast, skips are decided before it |
| ~~`--long`, `--no-check`~~ | DONE v0.18.8 | `--no-check` reaches the GPUs' frames since v0.19.5 |
| `--rsyncable` in frame mode | Medium | Real with `--sliding-window` since v0.18.8.  Frame mode needs CONTENT-DEFINED frame boundaries (a rolling hash in the reader), which would also keep parallel decompress and the seek table -- a feature, not a wrapper |
| ~~Bare `-M N` = bytes~~ | DONE v0.18.8 | the owner's ruling: zstd's meaning wins; a bare value under 1 MiB prints a note for old gzstd spellings |
| ~~`--format=gzip\|xz\|lzma\|lz4`~~ | DECIDED AGAINST | refused when compressing since v0.18.20; a foreign input's error names its tool; see Phase 8 |
| `-b#`/`-e#`/`-i#` benchmark mode | Medium | Overlaps `--calibrate`; decide whether to map or keep separate |
| ~~`--max` (zstd 1.5.7+)~~ | DONE v0.18.72 | zstd's setMaxCompression at its position; implies `--sliding-window` (and so `--cpu-only`); byte-identical to `zstd --max` from a file; `--tar` and GPU backends refused; the one-frame pool is capped by memory (its LDM table alone is 8 GiB).  **Since v0.19.15 that is `--max --cpu-only`; `--max` alone is gzstd's own parse, on the GPUs and CPUs, and smaller** |
| ~~Frame-mode `-D` is not zstd's bytes~~ | DECIDED: kept (v0.18.21) | The frame workers share one CDict per level, built from the level alone; zstd loads the dictionary into its context.  A one-frame file can differ from zstd's bytes at levels 5 and 7, and past about 128 KB at most levels -- but each route wins at some levels (60 KB JSON, level 7: 2,520 bytes against zstd's 2,917; 200 KB, level 9: 9,381 against 8,544; level 16: 8,092 against 11,073), and zstd's bytes would need a CDict per worker (up to 80 MiB each at level 19).  The owner kept gzstd's route; CHANGELOG v0.18.21 has the table.  `--sliding-window -D` matches zstd on named files and pipes of at least 4 MiB without `--stream-size=` since v0.18.21 |
| ~~`--sliding-window` from stdin records the size~~ | DECIDED: kept (v0.18.21) | stdin redirected from a file, and a pipe under 4 MiB, give a frame with its content size and a window fitted to it, which zstd never writes for stdin.  The owner kept it as a feature; the help says so |

**Re-measure this table before each tag** — it is the only part of the roadmap that
describes a moving target we do not control.

---

## OPEN after the v0.17.87-89 reviews

The sixteen decisions left by the v0.17.87 and v0.17.88 reviews were ruled on and carried out in
v0.17.89 (CHANGELOG has the table), along with the `-M` decompression limit found on the way. Closed
without a change: checking sparse maps on an indexed `-l --tar` (measured: 10 ms today, 0.1 to 2 s
with the check; `-t --tar` checks them). The "13 futex calls per frame" was investigated in v0.17.90:
mostly strace's own doing, and the real part, a wake-everyone on the frame throttle, is fixed.
v0.17.92 closed the four items v0.17.91 left: a huge or sizeless frame after smaller ones on stdin now
streams, the single-frame decoder leaves holes, a GPU build's death no longer drops the end of an
O_DIRECT stdout, and a pipe's trailing seek table is warned about by default and checked by --verify
and -t.
"zstd beats --sliding-window" was investigated in v0.17.91: from files gzstd was already faster;
the gap was PIPES (a single-frame archive on stdin was read whole before decoding; the compressor
read and wrote on one thread), now faster than zstd both ways. What is still open:

1. ~~**`>>` stays on the buffered writer**~~, 3.5x slower than O_DIRECT on a redirected file. DECIDED
   v0.18.27 (owner): an explicit `--direct` adopts it at the file's end (a 20 GB append 20.3-23.2 s ->
   6.84-7.11 s); the default and `--no-direct` keep appending through the descriptor, because the
   O_DIRECT writer's positional writes overwrite what another appender adds during the run.
2. ~~**`--gds-only` peer-to-peer output declines a descriptor that already holds output**, so the second
   archive of `{ gzstd --gds-only -c a; gzstd --gds-only -c b; } > f` is written device-to-host.~~ **FIXED
   v0.18.66**: it starts where the file ends, the block below read back and rewritten unchanged (as
   DirectWriter::adopt_fd_detached does); `-c a b` and --no-direct too.  A file that goes on past that point
   still declines, and so does an append (`>>`), which only an explicit --direct adopts.
3. ~~**The `--tar` GPU decode pool has no stall guard.**~~ CLOSED v0.18.0: a watchdog hands a stuck
   batch back to the CPU decoders and retires the device, as GPU decompression does; the extraction
   finishes. cuInit and device ranking are still unwatched, as on every GPU path.
4. **`--tar` onto a `1<>` file with more than one link** is refused unless `-f` is given: the name
   the descriptor reports cannot say where the other links are.
5. ~~**zstd spellings**~~ CLOSED v0.18.8: `--zstd=...`, the `--train -c -o` order, and a bare `-M`
   number counting bytes as zstd's does.
6. **After a failed run the caller's stdout position is best effort** (documented in `--help`).
7. ~~**`-o` or `--stats-json` naming the `--adapt` profile** lets the profile save replace that output.
    The caller's doing; left.~~ **FIXED v0.18.63**: it was a data loss at exit 0, and with `--rm` the source
    went too (`gzstd --adapt --rm f -o ~/.cache/gzstd/profile.json`: f removed, its archive renamed over by
    the profile).  The save now replaces only a profile (a numeric gzstd_profile, any epoch, or a damaged
    file that opens with that key), an empty file or a non-regular entry; any other file is left in place and
    the save is skipped, with a warning.
8. ~~**Move to zstd 1.6.0 once it is tagged.**~~ **DONE v0.18.72**: tagged, signed (the key that signed 1.5.7)
   and pinned in `scripts/build-portable.sh`; the dev environment's zstd moved with it.  MEASURED: no speed change
   either way on x86-64 (compress -1/-3/-9/-19 and decode, mixed data and base64 of random, every range
   overlapping), and the measured fixtures' archives are byte-identical to 1.5.7's.  Its CLI changes are mapped
   (the drop-in section above); its fixes that reach gzstd are #5012 (a patch made on zstd's threads could encode
   wrong data), #4931 (gzstd's own pledge checks already refused growth; an empty patch NEW that grows was measured
   valid) and the streaming decoder fix #5023, in CHANGELOG; #4848 is not on gzstd's path.  The plan, as written before the tag: Checked 2026-10-06: 1.5.7 (February 2025) is still the
   newest release; zstd's development branch calls itself 1.6.0, with a CHANGELOG entry dated December
   2025, but is untagged, 419 commits ahead. Stay on 1.5.7 until the tag: an untagged commit has no
   release tarball, published checksum or signature, and moving only the release build would reopen
   the tested-versus-shipped gap v0.17.93 closed. Little in it helps gzstd on x86-64: zstd measured
   its decoding change (#4771) at -0.3% to +6.4%, against a 4% code-layout noise floor, and one
   compression stage at +1% (#4772). The rest is ARM and RISC-V, the CLI, and fixes to paths gzstd
   never calls. When it lands:
   - bump `ZSTD_VERSION` and `ZSTD_SHA256` in `scripts/build-portable.sh` and the dev environment's
     zstd TOGETHER (`--version` shows which one a binary has);
   - the one default 1.6.0 changes (pre-1.0, 2016-era formats no longer decode) does not touch
     anything gzstd writes, and a FILE in those formats is already refused by gzstd's own magic
     check before the library sees it. Only stdin skips that check, so a pre-1.0 frame piped in may
     decode under 1.5.7 and not under 1.6.0; untested (no such frame to hand), and not worth a
     `ZSTD_LEGACY_SUPPORT` build;
   - rerun the byte-identity cells (`--train`, `-D`, `--sliding-window`) against a zstd CLI of the
     same version, and re-measure the drop-in table above;
   - measure decoding on entropy-coded data (base64 of random) before claiming a speedup.
9. ~~**Concurrent gzstd processes can lose the GPU at bringup.**~~ CLOSED v0.18.8. The error this
   item named never came back: 0 `cudaErrorDevicesUnavailable` in 60 simultaneous compress and
   decompress starts and 36 `--tar` decode-pool starts, six processes at a time on one card (595
   driver), so no retry was added for it. The loss that DID reproduce was VRAM. Both GPU paths sized
   their buffers for the tuner's 256-frame headroom whatever the input held (one 16-frame decompress
   peaked at 25.4 GiB of an H100, one 16-frame compress at 36.5 GiB), and simultaneous jobs on one card
   lost the race for it: 15 of 40 compress jobs in rounds of 8, 3 of 60 decompress jobs in rounds of 6.
   The batch is now capped at the input's frame count (2.1 and 4.8 GiB; 0 of 40 and 0 of 60 lost), and
   a decompress that loses VRAM while shrinking its batch halves again instead of dropping the card.
10. ~~**`--sliding-window` placement: the fuller measurement is done (v0.18.7); the policy is still open.**~~
   SHIPPED v0.18.18 (CHANGELOG has the tables): the count and the placement are separate effects and
   both are large -- 4 workers in one cache 0.27-0.40 s at level 3 against 0.82-0.94 spread one per
   cache, and inside one cache 4 workers beat 8 (0.27 vs 0.43 s, high-ratio) -- and a small count
   WITHOUT the placement is slower than the default.  The rule: the count follows zstd's strategy
   and window, as a share of one cache's physical cores (1/2 for fast..greedy, levels 1-5; 3/2 for
   lazy and for lazy2 on a window of 2 MiB or less, levels 6-8; 4 caches for lazy2 on a larger one,
   9-12; btlazy2 and slower unchanged), placed on the fewest caches that hold it, choosing the
   least loaded feasible cache first; simultaneous runs claim their caches (the GPU claims mechanism,
   a second file).  Whole 19.5 GiB files, 30 cells: 102 s against 157 for the default and 90 for the best of each cell, none slower
   than the default.  A rule fitted to 2 GiB slices first was 1.5x slower than the default at level
   12 on whole files; a per-worker rate probe was rejected (a 4 MiB sample's rate varied 5x within a
   file).  **The workstation's check (v0.18.23, one 12-core L3, whole files, warm, /dev/null, 6 runs an
   arm, min-max): the count is DATA-dependent there, not a uniform win or loss.**  Levels 1-5 take 6
   workers by the rule against 12 with `GZSTD_DEBUG_SW_PLACE=off` (levels 6+ are 12 either way):

   | 19.5 GiB corpus | level | rule (6) | off (12) | `-T24` |
   |---|---|---|---|---|
   | high-ratio | 1 / 3 / 5 | **6.00-6.23 / 5.16-5.28 / 3.74-3.90** | 6.90-7.06 / 5.83-5.90 / 5.51-5.55 | 7.24-7.32 / 6.09-6.16 / 5.99-6.07 |
   | medium | 1 / 3 / 5 | **5.91-6.16** / 5.85-6.19 / 5.99-6.28 | 6.65-6.75 / 5.65-5.79 / 5.74-5.89 | 6.73-6.79 / **4.79-4.93 / 4.42-4.57** |
   | low-ratio | 1 / 3 / 5 | **5.31-5.46 / 5.36-5.49** / 5.68-5.77 | 6.40-6.52 / 5.54-5.71 / 5.49-5.67 | 6.77-6.86 / 5.84-5.96 / 5.35-5.66 |

   Summed: rule 49.7 s, off 54.3, `-T24` 53.7.  But base64 of random (the release round-trip corpus,
   1.33:1) is the rule's worst case: 8 GiB, levels 1-5, 2.48-3.57 s against 2.04-2.53 (20-38% slower),
   and 32 GiB at levels 1 and 3, 9.81-11.69 against 8.27-8.54; a -T sweep there is monotone to 18-24
   workers.  Medium levels 3-5 want every hardware thread (15-25% over 12), as v0.18.8 found at
   12-19.  To a file on NVMe (1.85 GiB/s) the rule is level with off (5.41-6.13 against 5.66-6.00):
   the device sets the pace.  A 2 GiB medium file reproduces v0.18.8 (0.64-0.68 against 0.70-0.76).
   No default changed: one table helps two corpora and hurts one, so this is the data dependence that
   candidate (b) below would learn, not a rule to refit.  **Still open:** caches of more than 12 cores (held to caps, unmeasured); `--long`
   (moves a level onto the larger-window row, unmeasured with long-distance matching); high-ratio
   data at levels 6-12, up to 2x slower than its own best (never slower than before); the
   single-frame decoder's threads; claims across users.  An `--adapt` action that learns the count
   per (strategy, size) bucket across runs (candidate b below) would answer the data dependence.
   The text as found:
   MEASURED 2026-10-09 on the 8-GPU server (2 x 64-core EPYC 9554, 16 L3 caches of 8 cores), warm,
   to /dev/null, `taskset` to 1/2/4/8/16 caches (8/16/32/64/128 workers), medians of 3, 2 GiB slices
   of the three corpora:

   | level | high-ratio best (1 L3 / default) | medium best | low-ratio best |
   |---|---|---|---|
   | 1 | 1 L3 0.36 s / 0.60 | 1 L3 0.40 / 0.70 | 1 L3 0.40 / 0.69 |
   | 3 | 1 L3 0.45 / 0.83 | 1 L3 0.45 / 0.86 | 1 L3 0.44 / 0.92 |
   | 6 | 1 L3 0.33 / 0.83 | 1 L3 0.49 / 0.89 | 2 L3 0.47 / 0.93 |
   | 9 | 1 L3 0.43 / 1.10 | 4 L3 0.61 / 1.16 | 2 L3 0.64 / 1.19 |
   | 12 | 1 L3 0.48 / 1.11 | 4 L3 0.76 / 1.17 | 2 L3 0.83 / 1.30 |
   | 15 | default 2.64 (1 L3: 9.30) | default 2.35 | 8 L3 2.00 / 2.32 |
   | 19 | 4 L3 0.89 / 1.13 | 8 L3 10.46 / 11.81 | default 13.98 |

   and on the full 19.5 GiB medium file: level 1, 1 L3 2.58 s against 4.68 default; level 3 3.24
   against 5.54; level 6, 4 L3 3.33 against 6.10; level 9, 4 L3 2.74 against 6.21.  So for levels
   1-12 (zstd's fast..lazy2 strategies, the default level 3 among them) the default spread is 1.5-2.6x
   slower than packing the stream onto one to four caches; from level 15 (bt* strategies) the work is
   compute-bound and wants most of the machine.  What is NOT settled is a rule: the obvious model --
   enough workers to keep up with the one producer, packed into as few caches as hold them -- predicts
   2-4 caches at level 3, where 1 wins; a level table would be a machine-tuned constant.  Candidates:
   (a) key on zstd's own strategy (`ZSTD_getCParams(level, size).strategy`): fast..lazy2 -> the fewest
   caches whose cores cover a single-thread rate measured on the first chunk, bt* -> all; (b) an
   `--adapt` action that tries placements across runs per (strategy, size) bucket.  Worker threads
   inherit the creating thread's affinity, so a placement is a `sched_setaffinity` before the context
   is created (and for the reader).  Today the win is available by hand: `taskset -c 0-7,128-135 gzstd
   --sliding-window ...` at levels up to 12 on this box.

   **The one-L3 check (2026-10-12, v0.18.8): the effect is NOT specific to many-cache parts.** The
   2-GPU workstation: one socket, 12 cores / 24 threads (Intel, CPUs 0-11 distinct cores, siblings
   12-23), one 19.3 MiB L3.  Same method (warm, /dev/null, 2 GiB slices, medians of 3; level 15 n=2,
   level 19 n=1); `taskset -c 0-1/0-3/0-5/0-11` (2/4/6/12 workers), the default (0-23, 12 workers:
   one per physical core), and `-T0` (24):

   | level | high-ratio best / default | medium | low-ratio |
   |---|---|---|---|
   | 1 | 6 cores 0.36 s / 0.75 | 6 cores 0.47 / 0.72 | 4 cores 0.55 / 0.72 |
   | 3 | 6 cores 0.38 / 0.68 | 6 cores 0.54 / 0.67 | 6 cores 0.59 / 0.67 |
   | 6 | 12 cores 0.43 / 0.51 | 12 cores 0.53 / 0.58 | 6 cores 0.62 / 0.67 |
   | 9 | 12 cores 0.46 / 0.48 | -T0 0.71 / 0.78 | 12 cores 0.93 / 0.99 |
   | 12 | default 0.50 | -T0 1.01 / 1.39 | -T0 1.39 / 1.58 |
   | 15 | default 9.82 | default 8.74 (-T0 9.30) | -T0 5.79 / 6.52 |
   | 19 | default 0.63 | -T0 33.90 / 50.83 | -T0 41.15 / 53.89 |

   With one cache there is nothing to pack into, yet 4-6 workers beat 12 by 1.13-2.10x at levels 1-3:
   so at least part of the server's effect is worker COUNT against one producer, not cache crossing.
   And a second, separate question this box opens: the physical-core default (measured on the
   2-socket server, idle and shared) loses to SMT at high levels here, 1.14-1.50x.  Where the boxes
   differ: levels 6-12 still wanted 1-4 caches on the server, but the whole socket here; only the
   fast/dfast levels (1-4) want few workers on both.  Still to check: a single-socket AMD part with
   several L3s (CCDs).  The original text: Exploratory sweep (v0.18.4, 2-socket
   128-core server whose L3 is 16 separate caches, 19.5 GiB warm to /dev/null): at level 3, 8 workers
   pinned inside one L3 cache took 2.05 s (high-ratio data) and 3.2-3.4 s (medium), against 4.6-4.9 s
   and 4.9-5.6 s for the default 128 workers spread over the machine; one socket (64 workers) took
   4.05-4.17 s on medium. At level 9 one socket was best (4.3-4.4 s), and one cache ran out of compute
   (6.0 s). The same 8 workers spread one per cache took 7.7-8.7 s, which is consistent with a cost
   of moving zstd's input between caches (inferred, not proven; no cache counters are readable on that
   host). v0.18.4 sized the read-ahead to this and stopped there; choosing WHERE to run (a
   level- and data-dependent placement, or an `--adapt` action) is open. Check a one-L3 desktop and
   a single-socket Intel box first: the effect may be specific to many-cache parts.
11. ~~**`--adapt` never picks O_DIRECT for `--sliding-window`.**~~ CLOSED v0.18.7, without `--adapt`: this path
   is one sequential reader, so there is no in-run comparison to make; residency decides up front, by
   the line the `--adapt` classes and the frame probe already use (below 95% resident = cold).  MEASURED,
   19.5 GiB, 3 rounds: cold 5.29-5.34 s O_DIRECT against 8.55-8.91 buffered; half-cached 5.28-5.38
   against 6.77-6.92; warm 5.24-5.50 buffered (kept).  The original text: v0.18.4 honours an explicit
   `--direct-read` there (cold, medians of 3: 5.1-5.3 s against 8.2-9.3 s buffered), but not the `--adapt`
   read-path prior, which was measured on the frame-parallel reader, and the frame path's automatic
   cold-input probe does not run on this path either. A cold sliding-window run would gain from both;
   it needs this path to record its own read rate first.
12. ~~**A huge sized frame on a redirected stdin is held whole.**~~ CLOSED v0.18.5: a seekable stdin
   that starts with a zstd or skippable magic gets the first-frame peek named files get, so a huge
   or sizeless first frame streams. MEASURED, 19.5 GiB in one frame, median of three: 17.01 s and
   10.3 GiB peak before, 7.43 s and 52 MiB after -- the same as the file named, and ahead of
   `zstd -d <` (8.12 s, 4 MiB).
13. ~~**Any piped input costs a GPU build about 2 s.**~~ CLOSED v0.18.5: an input of unknown size is held
   to the same one-batch gate as a named one, on the evidence as it arrives -- engage once a batch's
   worth of work has come in, skip if it ends first, engage at the guard if it is still coming. 1 MiB
   piped: 2.13-2.16 s -> 0.02-0.03 s. A big piped job starts CUDA ~130 ms later than before (read from
   -vv). Its end-to-end cost, measured on a quiet box (v0.18.10), is nothing: 19.5 GiB piped compress
   21.23 s against 21.14 with the old engage-at-once start; piped -d 6.43 against 6.68 s.
14. ~~**Piped compress stops on a GPU fault under VRAM pressure.**~~ CLOSED v0.18.7: the "fault" was a
   card too full to create a CUDA context ("cudaSetDevice: out of memory"), caught by the compress
   worker's fault handler.  Reproduced with one card filled to 6 MiB free beside a healthy one: a
   piped 19.5 GiB compress exited 5.  A worker that fails before it takes its first batch has produced
   nothing, so it is now a bringup failure -- the card is skipped and the run continues (exit 0, right
   bytes).  The original text: OBSERVED (v0.18.5 and v0.18.3 alike,
   8-GPU server, another user's jobs holding four cards at 75-94 GiB): compressing 19.5 GiB through a
   pipe, 2 of 3 runs of each version exited with "a GPU faulted during compression and the input is a
   pipe/stream", after "insufficient VRAM for even 1 stream" on the busy cards. A pipe cannot be rebuilt
   on the CPU, so the refusal itself is correct; what is not known is whether a CONTENDED card should
   count as a fault at all, rather than be skipped like one that is merely full. Not investigated.
15. ~~**The GPU decompress verify costs a third of a `--gpu-only` decode.**~~ CLOSED v0.18.10: the kernel was
   memory-latency bound (~180 cycles per stripe against an 8.7 ms no-load floor for a 16 MiB frame). One
   block per frame streaming tiles into shared memory: 54 -> 12 ms per batch, bit-identical; 4 GiB
   end to end, the check's cost fell from +35% to +8%. Left: the batch tuner on SHORT runs (starts at 8,
   tries 4) costs ~0.45 s on a 4 GiB decode against a fixed --gpu-batch=32, check or no check.
   The original text: **The GPU decompress verify costs a third of a `--gpu-only` decode.** MEASURED v0.18.8, 4 GiB
   entropy-coded on one H100: 3.26-3.37 s with the device XXH64 verify, 2.19-2.27 s with `--no-check`.
   XXH64's four lanes are serial within a frame, and `gzx_xxh64_kernel` gives each frame four threads
   (gpuverify.cu) -- a batch of N frames runs 4N threads, far too few to fill an H100.  Idle host
   cores (hybrid already finishes in ~0.5 s) might take most of it back.  Measure the kernel's own
   time at -vvv before designing anything.
16. ~~**Piped compress is about 1.6x slower than zstd.**~~ FIXED v0.18.11 + v0.18.12, now about twice as
   fast as zstd.  v0.18.11: a 64 KiB pipe paced the one stdin reader, and a copy followed every read;
   pipes are grown to 1 MiB both ways and the readers read in place (`--cpu-only` 19.8 -> 11.0 s).
   v0.18.12: the kernel's copy out of the pipe, done under the pipe's lock, ran at the speed of the
   block it wrote into (fresh pages, or lines a worker had just read).  The readers now reuse blocks
   from a pool and fill them through a 256 KiB buffer with streaming stores: 19.5 GiB through `cat`,
   `--cpu-only` 13.5-15.3 -> 6.0-6.2 s, hybrid with 8 GPUs 12.9-15.9 -> 7.6-8.0, `zstd -T0` 12.2-16.5.
   What is left is hybrid's ~1.5 s over `--cpu-only` on a pipe the CPU pool keeps up with: CUDA's exit
   cost and the queue floor left to GPUs that cannot shorten the run -- the gate question in 17.
   The v0.18.11 text: STILL OPEN: hybrid compress from a pipe with many GPUs,
   14.5-14.8 s against 9.6-9.9 s with ONE GPU and 11.0 s CPU-only.  The reader stays ~96% in read() and
   is never blocked downstream, and it is not page faults (1 GPU took more), not startup (the rate sags
   all run) and not pageable staging (--pinned=on: 44 s).  Something in how hybrid combines the CPU pool
   with many GPUs on a reader-bound input.  The original text: MEASURED v0.18.10, quiet 8-GPU server, 19.5 GiB
   warm, three interleaved runs: `cat f | gzstd -c` 21.61 s (hybrid), 19.81 s (`--cpu-only`), against
   `cat f | zstd -T0 -c` 12.46 s. The pipe alone (`cat | cat`) moves it in 6.8-8.1 s and the named file
   compresses in 1.28 s, so neither tool is pipe-bound. Not triaged: measure what the reader does per
   read (sizes, syscalls, the pipe's buffer, `F_SETPIPE_SZ`) before guessing.
17. **Piped hybrid decompress pays ~1 s for GPUs it never uses.** PARTLY FIXED v0.18.12; DECIDED v0.18.13
   **v0.18.40:** the count, not the decision -- a pipe starts two GPUs, not every card (piped hybrid -d of
   a 12 GiB archive 5.56-6.01 s on eight, 4.55-4.81 on two, `--cpu-only` 4.44-5.10), and the pipe reader
   no longer copies every frame (the same decode 9.15-10.39 s before; `--cpu-only` 7.41-11.46 -> 4.02-4.44).
   (owner, 2026-10-15): it is an --adapt behaviour.  Under --adapt a pipe starts its GPUs only when
   the CPU pool falls behind -- a GPU batch's worth of frames waiting (or a full queue), held for the
   0.15 s sample window -- and the 4 s fallback is gone, so a pipe the CPUs keep up with never starts
   CUDA.  --cpu-batch N raises the threshold by N (CPU workers normally wait for N frames, with
   end-of-input and full-queue escapes); an
   explicit --cpu-share is a fixed split and unchanged.  Without --adapt the default stays hybrid as
   v0.18.5 made it; --cpu-only is the user's choice.  See the v0.18.13 CHANGELOG for the measurements.  The v0.18.12 text: PARTLY FIXED v0.18.12, and
   the rest is a POLICY QUESTION FOR THE OWNER.  After v0.18.11's faster pipe the gap was 2.4 s (hybrid 5.68-5.83 s,
   `--cpu-only` 3.30-3.42): CUDA came up at ~3.2 s, the CPU pool finished at ~3.7 s, and the run then
   waited while eight workers each reserved VRAM and page-locked memory for a 256-frame batch, one
   after another.  A decompress GPU worker now leaves before its setup when the queue is drained:
   hybrid 3.69-5.76 -> 3.74-6.16 s (medians 5.68 -> 4.42), still timing-dependent -- how many devices
   start their setup before the drain varies (0: 3.9 s; all 8: 5.8 s, and their setups slow the CPU
   pool).  With CUDA started, exit costs ~0.4 s more (contexts on 8 devices: ~1.0 s); `_Exit` does not
   help, the cost is in the kernel.  So the remainder is WHETHER TO START CUDA.  The pipe gate (v0.18.5)
   starts it once one batch's worth of work has ARRIVED, ~0.1 s in, whether or not the CPU pool keeps
   up, and at the 4 s guard if input is still arriving.  MEASURED with the early start switched off
   (GZSTD_DEBUG_GPU_MIN_BYTES huge): piped -d 3.42-3.72 s (= `--cpu-only`), but piped compress of
   19.5 GiB unchanged at 7.7 s -- the guard starts CUDA at 4 s and the run, done at ~6.1 s, waits for
   it.  A candidate rule: start early only when a batch's worth is WAITING (the CPU pool has fallen
   behind, so a GPU would have work at once); at the guard, the same test instead of "still
   arriving".  That would leave a source-bound pipe on the CPU for its whole run -- same wall time,
   none of CUDA's cost, but no GPU offload either -- and it reverses part of v0.18.5's design, so it is
   not done without the owner.  The compress GPU worker has no such exit yet (its workers took
   batches in every piped run measured; its test-only all-devices rendezvous would need the case).
   The v0.18.10 text: MEASURED v0.18.10, same box: the
   1,250-frame archive piped to `-d`, 0 GPU batches, 6.70 s against 5.68 for `--cpu-only` (zstd -d
   6.64). A named file predicts from its size that "CPU pool will finish before GPU init could" and
   skips GPU startup (hybrid = cpu-only, ~1.0 s). A pipe has no size, so the evidence gate starts CUDA
   after one batch and the run then waits out an init (~6 s for 8 GPUs on this static-BAR1 host) it
   no longer needs. Candidates: predict from the observed CPU rate, or let a run that finishes first
   stop waiting on a GPU bringup it never used.
18. **On some small hyperthreaded CPUs, the compression default runs too many workers.** MEASURED
   v0.18.12 on a 2-core, 4-thread machine (cold and warm, alternating, four runs per arm): the
   default's 3 workers against `-T2` compressed a 3.5 GiB directory with `--tar` no faster cold
   and 9% slower warm, and used 33-37% more CPU. Decompression went the other way (3 workers 7%
   faster). The same comparison on 2-core and 12-core slices of the server's CPU did NOT reproduce
   it: the default was as fast or faster everywhere. Unverified guess: cache per core (zstd's
   level-3 tables are ~768 KiB per worker). Workaround since v0.18.12: `ZSTD_NBTHREADS=2` sets the
   compression count on such a machine. A rule would need measurements from more CPUs first.
   v0.18.19 adds a data point from the other side: on the server's slices (`taskset`, `-T` per arm,
   base64-of-random, warm) one worker per allowed CPU beat the I/O reserve's count -- 4 cores + SMT,
   8 workers 4.66-4.68 s against 6's 5.04-5.10 (compress), 3.37-3.38 against 3.67-3.68 (decompress);
   2 cores + SMT, 4 against 3, 9.02 against 9.85 and 6.62 against 7.26.  So the reserve itself is
   in question here too, and still CPU-dependent.
   **The workstation (v0.18.23, 12-core/24-thread Intel, one L3; `taskset` slices, `-T` per arm, 8 GiB
   base64-of-random, warm, /dev/null, rotated x4): one worker per CPU is fastest again, by less.**
   2 cores + SMT: compress 4.59-4.62 s (4) against 4.75-4.90 (3, the reserve) and 5.07-5.09 (2, physical);
   decompress 3.20-3.22 / 3.24-3.32 / 3.39-3.44.  4 cores + SMT: 2.49-2.52 / 2.55-2.57 / 2.68-2.70 and
   1.68 / 1.70-1.72 / 1.78-1.79.  6 cores + SMT: 1.79-1.82 / 1.82-1.86 / 1.89-1.92 and 1.18-1.19 /
   1.18-1.20 / 1.25-1.26 (ranges touch).  The all-CPU arm burns 20-30% more user CPU than the reserve.
   Three CPUs now: the server (+8-10% without the reserve), this one (+1-6%), the NUC (the reserve
   faster).  No default changed.
19. **The GPU device-count model only serves `--gpu-only` compress.** `--calibrate` (and ordinary
   --adapt runs) record, per device count, a fixed overhead and a busy rate, and --adapt then runs a
   single-file `--gpu-only` compress on the count predicted to finish soonest.  Hybrid, decompress,
   `-t` and `--tar` never consult it: they start every visible GPU unless --gpu-devices says
   otherwise.  The case that showed it (v0.18.12, 19.5 GiB through `cat`): hybrid with ONE GPU took
   6.4-7.3 s against 7.6-8.0 with all eight -- each device adds start-up and exit cost, and past a
   few the host sets the rate.  Hybrid needs its own model (the CPU pool carries part of the input,
   so the --gpu-only rates do not transfer), and decompress its own measurements.
   **MEASURED 2026-10-19 on the 8-GPU server: nothing to build here.**  Default (hybrid) runs, warm,
   to /dev/null, on 1, 2, 3 or 5 idle cards named by CUDA_VISIBLE_DEVICES, against `--cpu-only`:
   19.5 GiB FILES take ~1.1 s (compress) and ~1.0 s (decompress) at every count, because the bringup
   predictor sees the CPU pool finish first and starts no GPU -- also on 16 and 8 logical CPUs, and
   on base64-of-random.  Through `cat` the CPUs keep up with the pipe, so every GPU is pure cost:
   compress `--cpu-only` 5.70-5.99 s, 1 GPU 6.55-7.24, 2 6.28-6.56, 3 6.41-6.67, 5 6.93-7.17;
   decompress 3.12-3.53 against 3.27-3.98 (1) to 3.71-5.36 (5).  The best count is ZERO, and
   `--adapt`'s pipe gate (item 17) already chooses it: 8 runs from a fresh profile, no GPU started,
   compress 5.76-6.21 s, decompress 2.71-3.48.  A count model matters only where GPUs carry real
   work (few cores, slow levels), which this host never reaches at the default level.  Revisit on
   such a host.  **v0.18.39: `--gpu-only` without --adapt starts one device per 4 GiB of regular-file
   input** (compress, decompress and `-t`): every visible device costs ~0.5 s at cuInit and bringup
   whether it gets a frame or not, and on the server all eight lost to one or two at every size up to
   16 GiB (64 MiB 5.5 -> 1.5 s; 16 GiB 7.10 -> 5.5).  A per-host model would place the count better
   (the best there was about one per 8 GiB; a slower card wants more); --adapt's is still compress-only.
   **v0.18.40: a pipe starts two devices** (every GPU backend, compress, -d and -t, without --adapt or
   --gpu-devices): eight were never the fastest of 29 piped cells, two beat them by 0.7-1.9 s (CHANGELOG
   has the table).  **And a cold --gpu-only input two at most**: the drive sets the rate, and two H100s
   outrun one NVMe (cold 32 GiB 11.7-12.0 s on the rule's eight, 8.6-8.8 on two).  Still open: cached
   inputs keep one per 4 GiB though one per 8 GiB measured better here (32 GiB compress: four 7.1-7.6 s,
   the rule's eight 8.0-8.9; a 24 GiB archive's decode: four 4.7-4.9, the rule's six 6.1-6.2); a slower
   card on a faster drive would want more than two cold.  Both want a per-host rate, which only --adapt
   measures.  **v0.18.41: cached inputs one per 8 GiB** (measured on 2-6 idle H100s: compress 16 GiB
   best at 2-3 cards, 32 GiB at 4 (8: 8.0-8.9 s, 4: 6.45-7.05), 48 GiB flat from 4 to 6; decode of a
   24 GiB archive best at 3-4, a 36 GiB one at 4-5, six cards losing on both).  Cards past the
   host's rate only start and exit; a slower card than an H100 would want more.
20. **Nothing ranks the cards by measured speed.**  Which GPUs a run uses is CUDA's order (a static
   fastest-first heuristic from device properties), or with `--gpu-order=ranked` the current load
   (utilization, then free memory, from the driver probe); a `--gpu-devices N` subset takes the N
   least loaded.  No per-card throughput is recorded anywhere, and --calibrate's count pass varies
   only HOW MANY cards, in CUDA's order.  Cards differ in practice: the 8-GPU server mixes H100 NVL
   and PCIe H100s, one card runs hot (it threw corrected memory errors near 90 C), and slot
   generation and PCIe/NUMA placement change the transfer rate.  Candidates: record a per-card
   settled rate from the per-device batch tuners (each already measures its own device) into the
   profile, keyed by UUID; add a single-card pass per device to --calibrate; then rank by measured
   rate, with load as the tie-breaker or the override for a busy card.
   **MEASURED 2026-10-19 on the 8-GPU server: not worth building there.**  `--gpu-only`, one card
   each (the five idle ones), warm 19.5 GiB, batch pinned, x4: compress 5.41-6.50 (PCIe, 200 W cap),
   5.72-6.41 and 5.89-6.34 (PCIe), 5.59-5.74 (NVL), 6.09-6.70 s (PCIe held to 1200 MHz); decompress
   4.49-4.99, 5.08-5.48, 4.49-5.13, 4.98-5.13, 5.26-5.54.  No card reaches its power limit (at most
   ~178 W, 70-90% busy): the host sets the pace, so the NVL card is no faster and a 200 W cap costs
   nothing.  The clock-capped card is ~5-10% slower, about one card's own run-to-run spread, so a
   ranking learned from run rates would mostly rank noise.  Where the host's threads run did not
   matter either (`numactl` to the card's socket or the other one: same times; item 9.1 below).
   Measurement trap found on the way: polling `nvidia-smi` every 0.5 s during a run made it ~1 s
   slower.  Revisit on a host that mixes GPU generations.
21. ~~**--adapt does not consider `--gds-only`.**~~ SHIPPED v0.18.33, as the STAGED path and by
   DEFAULT on a small CPU budget (CHANGELOG v0.18.33 has the matrix).  Measured on the quiet 8-GPU
   server, 64.84 GiB on NVMe, one H100, CPUs by taskset and by cgroup quota, cold and warm, three
   runs a cell: the staged path (`--direct-stage`'s) is flat in CPUs at a fifth of the host CPU and
   wins from 2 to 4 CPUs both ways and to 6 decoding a cold archive (16.7 s against hybrid's 19.3-19.8
   compressing at 4; 13.6-13.8 against 22.7-24.7 decoding, before the reader fix -- decode keeps
   the ordinary backend, item 33); from 8 CPUs, or from a warm page cache
   sooner, hybrid ties or wins; on a real output file on the same drive everything is drive-bound
   from 8.  `--gds-only` as shipped lost every cell (one stream: 34 s, 22 with two) except -d to a
   file, and was not added as an arm; `--gpu-only` never beat the staged path.  So: the default
   stages a COMPRESS on a small budget (gz_auto_stage_decline; decode was staged too until the
   built binary was measured -- item 33), --adapt measures cpu-only, hybrid and staged per budget
   class and residency (adapt_budget_choose), a cold archive's decode readers were fixed (O_DIRECT
   on 8 CPUs or fewer, at most three above), and --direct-stage left EXPERIMENTAL after a production
   review (items 31-34 hold what is left).  The original text:
   **--adapt does not consider `--gds-only` (owner's note, 2026-10-15).**  The idea: when GPUDirect
   Storage is usable on this host (the same checks `--gds-only` already refuses on: nvidia-fs loaded
   and matching the driver, P2PDMA, a supported filesystem, a card the drive can reach), have --adapt
   try it as a fourth backend beside --cpu-only, --hybrid and --gpu-only, on EACH of the GPUs (GDS is
   peer-to-peer from the drive, so which card sits closest to the NVMe matters more than for any
   other mode), record the end-to-end results in the profile under the backend prior's rules
   (explore once, 5% margin, re-measure the staler side every 20 runs), and favour it under --adapt
   when it wins.  Measure the input size where it starts to pay: setup is not free
   (cuFileBufRegister measured ~950 ms for a 4 GiB slab per stream, and the static BAR1 mapping
   costs per process), so the profile should keep overhead + rate per backend and per card, as the
   device-count model does, and predict the winner for THIS input's size.  What earlier work says
   to expect, so the measurement is designed around it: on real media ~95% of --gds-only's win was
   plain O_DIRECT into the staging slab, which `--direct-stage` gives without GDS's platform gates;
   GDS measured as contention resilience (host CPU and page cache left alone) more than raw
   throughput; and its rate depends on residency -- a warm, cached input favours the ordinary
   readers, which GDS bypasses.  So key it by input residency, as the backend prior already does
   for decompress, include `--direct-stage` as the fifth arm, and score CPU time as well as wall
   time if the ranking is meant to reflect contention.  Pipes cannot use it (GDS reads a file).
22. ~~**--calibrate and --adapt should show their work (owner, 2026-10-15).**~~ SHIPPED v0.18.14
   (CHANGELOG has the audit table): --calibrate announces each step, shows progress on a terminal
   (the device-count children report theirs over their pipe), ends with its findings and what
   --adapt does with them, and colours through vlog's painter; every [ADAPT] line follows the
   -v / -vv / -vvv tiering, and six decisions that printed nothing now say so at -v.  Owner's
   rulings (2026-10-15), both for a later version: the governor's reader scale-up request (M4
   action 3) has had no consumer since v0.15.46 -- leave it for now, remove it in its own small
   reviewed change (DONE v0.18.17); NO_COLOR -- honour it everywhere at once (vlog, --calibrate AND the progress
   bar, which colours unconditionally), not for vlog alone (DONE v0.18.16, with `--no-color`).  The original text:  --calibrate prints each
   result when a step finishes, but never announces a step before it starts: during each GPU
   device-count child (up to 4 GiB of compression apiece) the screen is silent, and the findings
   arrive as unstructured rows.  It should say what it is measuring as it starts each step (the
   corpus, each direction, each device count, the sink), show progress through the long ones, and
   end with a summary of what it found and what --adapt will do with it (the backend, the device
   count at a few input sizes).  Colour it: vlog() already colours "[TAG]" lines (a colour per
   subsystem, numbers highlighted) when stderr is a colour terminal (g_color_stderr), but
   --calibrate writes with raw fprintf and bypasses it, so most of this is routing its lines
   through the same path, which also keeps a redirected log plain.  And --adapt's
   ~40 [ADAPT] sites should follow one tiering, as the v0.18.13 pipe gate now does: -v each
   decision and the evidence that settled it (backend, regime, reader/writer pool sizes, batch
   latch, GPU start), -vv each time an input crosses a threshold or a state changes, -vvv every
   tick or sample.  Today their levels are ad hoc (most at -v, a few at -vv), and some decisions
   say nothing at any level.  Audit every site against that table before changing any of them.
23. ~~**The cold read probe times its arms on a cold buffer pool (found v0.18.15).**~~ SHIPPED v0.18.16
   on the 8-GPU server: a timed pass faults a fresh buffer in outside its read and the rates are over
   reading time; the CPU producer's probe pool is plain pages on 6.4+.  Cold 48 GiB, plain defaults:
   hybrid 14.37-14.82 -> 12.25-12.43 s, `--gpu-only` 16.87-16.98 -> 15.38-15.55, `--cpu-only`
   11.62-11.96 -> 10.70-10.93 (CHANGELOG v0.18.16).  **The Gen3 workstation agrees (measured v0.18.23,
   kernel 6.8, cold 32 GiB from its Gen3 x4 NVMe, read-bound at ~2.4 GiB/s, 3 rounds):** `--cpu-only`
   14.33-14.49 s (v0.18.15) -> 13.78-13.81 (v0.18.16), 13.64-14.26 (v0.18.23); hybrid 13.88-14.74 ->
   13.82-14.20, 13.91-14.08; `--gpu-only` 20.43-20.54 -> 20.39-21.37, 20.26-20.50 (no change).  v0.18.15's
   O_DIRECT arm read 1.9-2.1 GiB/s and picked buffered on the GPU producers; from v0.18.16 both arms read
   ~2.4.  Plain against huge pages for the CPU producer's pool (12 pinned readers): forced O_DIRECT
   14.00-14.11 against 14.73-14.80, forced buffered 13.70-13.72 against 14.66-14.71 -- plain wins 5-7%.
   On `--cpu-only` the probe picks O_DIRECT (2.4 vs 2.2 GiB/s) where forced buffered at 12 readers is
   ~2% faster, inside the probe's 5% margin on a read-bound run: recorded, not reopened.  Still owed:
   a pre-6.4 kernel, where the CPU probe pool keeps huge pages unmeasured.  The text as found:  Each arm gets a
   200 ms window, and whichever pool pages are fresh pay their first-touch faults inside it.  The
   GPU/hybrid producer's pool is plain and unfaulted, so its single O_DIRECT reader reads 3.56-3.58
   GiB/s against 4.56-4.63 on a prefaulted pool (cold 48 GiB, 8-GPU server); it picks buffered, and
   forced O_DIRECT finishes the hybrid compress in 12.52-13.18 s against 13.78-14.10 s.  The CPU
   producer avoids this by prefaulting huge pages for O_DIRECT before the timer, but then its
   buffered arm and remainder read into huge pages (2-3% slower than plain) and the prefault itself
   costs wall time, which is why it is not the fix for the GPU producer either (hybrid on a prefaulted
   pool: 13.66-13.70 s).  The measured cold default hybrid path pays on its first run; without
   `--adapt`, comparable runs keep taking that path.  In the measured three-run `--adapt` sequence,
   the read-path prior probes `--direct-read` on run 2 and keeps it on the measured rates on run 3
   (14.47 s -> 11.60 -> 11.52 s, CHANGELOG v0.18.15).  The shape of a fix: both producers on plain
   pages, and each arm timed on warm buffers -- prefault in parallel only the buffers the probe can draw,
   or leave a fresh buffer's first touch out of the window's time.  It can change the read path of an
   eligible cold compress, so measure it on both boxes (the Gen3 workstation's ranking has differed
   before) before shipping it.
   `GZSTD_DEBUG_POOL_THP` and `GZSTD_DEBUG_READ_PROBE_PICK` are the controls.  `--gpu-only` is not
   affected in practice: its arms read 1.7-2.2 vs 3.8-4.2 GiB/s (pipeline rates, as v0.15.43 noted),
   and either pick finishes in 16.7-16.9 s.  (Corrected in v0.18.16: that was measured at load
   14-17; on a quiet box forced O_DIRECT is about 10% faster on `--gpu-only` too.)
24. ~~**The default worker count ignored the CPU mask and any CPU quota (found 2026-10-19).**~~
   FIXED v0.18.19: every default pool was sized from the machine's online CPUs, so a job under
   `taskset`, a cpuset or a cgroup quota ran 94-96 workers -- 4-17% slower under a mask, ~1.9x
   under a 4-CPU quota.  Pools now size from `gz_cpu_allowance()`: the mask, then the quota rounded
   up.  CHANGELOG v0.18.19 has the tables.  The I/O reserve's own value is item 18's question.
25. **Left by the v0.18.22 pre-tag review (deferred, none a defect).**  The reviewer's operation
   ledgers for six command lines (CHANGELOG v0.18.22) found these, each measured or bounded, none
   worth taking before a tag:
   - **Decode reader overlap.**  The prefetch reader asks for a 17 MiB overlap on 16 MiB frames, so a
     warm 24 GiB archive copies ~6.4 GiB twice from the page cache.  A tighter overlap derived from
     the validated frame geometry could remove most of it; it overlaps decode and the pipe, so the
     wall gain is unproven.  Measure on a sink-bound and a CPU-bound decode before building.
     **MEASURED v0.18.26 (server, a measurement-only build), a warm 65 GiB tar archive of mixed data,
     `-d -c > /dev/null`, 3 interleaved rounds:** 17 MiB (today) `--cpu-only` 2.66-2.86 s, hybrid
     2.52-2.76; 9 MiB 2.69-3.12 / 2.86-2.99; none 3.74-4.15 / 3.47-4.16.  The overlap is worth ~30%,
     and a smaller one LOSES on a mixed archive, whose poorly compressing frames then carry; a
     table-derived overlap would be ~17 MiB there anyway.  Still unmeasured: a large, uniformly
     high-ratio archive (2.4:1 text frames are ~7 MiB), where up to 11% of the readers' copying could
     go -- the consumer waited 1.7 s of 2.7 for blocks, so the readers do bind warm.  A fair test
     needs a ~130 GiB corpus; a 2 GiB one ran 0.45 s and was all noise.
     **MEASURED v0.18.38, CLOSED -- nothing to build.**  130 GiB of uniform text (hex-dump lines
     interleaved with word lines: 2.35:1, 8,320 frames of 6.64-7.22 MiB, a 55.3 GiB archive), warm,
     `-d -c > /dev/null` on the server with six H100s visible, a measurement build setting the
     overlap: 17 MiB (today) against 8 MiB (the table-derived value: the largest frame, rounded up),
     nine interleaved runs each -- `--cpu-only` 2.85-3.46 s (median 3.32) against 2.62-3.57 (3.33),
     hybrid 2.99-3.59 (3.36) against 2.90-3.51 (3.32).  No overlap at all was no different either
     (three runs: 2.83-3.48 / 3.31-3.59): with 7 MiB frames in 64 MiB blocks only 885 of 8,320
     frames reach the overlap, and the readers sat 21-34% busy, so their copying is not what binds
     at full width.  A mixed archive (v0.18.26) is where the overlap pays, and there 17 MiB is right.
   - **The O_DIRECT output staging copy** (`--sliding-window` and the frame writer to a file): every
     compressed byte is copied into an aligned 16 MiB buffer.  Handing the aligned buffers to the
     positional writes would remove the copy; it overlaps the NVMe writes, so the gain is unproven.
   - **Checksum threads per GPU compress batch** are created and joined for every batch of more than
     one frame; a persistent pool would save `min(b,8)` thread lifecycles per batch.  Bounded by the
     GPU share of a run; measure on a hybrid compress where the GPU takes most frames.
     **MEASURED v0.18.26, NOT WORTH A POOL:** 3.75 GiB `--gpu-only` compress on the server, 39 batches,
     282 threads started in the whole run; 8 threads started and joined cost 0.30 ms on this box
     (1,000 empty batches), so ~12 ms of a ~5.7 s run (0.2%).
   - **Tightness, listed not done:** the three-pass read-probe orchestration still exists once per
     producer (CPU, GPU/hybrid) -- sharing it needs adapters for the GPU path's abort handling and
     the descriptor/pool lifetimes; and the physical-core, L3-count and placement topology readers
     overlap (512 sysfs reads for the core count alone on the 256-thread server) but keep different
     fallbacks and affinity scopes.

26. **Left by the v0.18.23 small-file work -- FIXED v0.18.24, except as noted.**
   - **`-d` on a small file started 4 threads -- now none.**  They were the ordered writer, its
     `AsyncWritePool` thread, one worker, and the progress thread, which `-d` started even with no
     bar to draw.  The progress thread now starts only when `progress_loop_needed` says it will draw,
     as compress already did.  For one data frame that the worker decodes in one call (declared size
     <= 64 MiB), the three existing stages run in turn on the main thread: reader, `cpu_decomp_worker`,
     `writer_run` with an inline `AsyncWritePool`.  It is the same code, so the same seek-table
     checks, `--keep-going` reports and sparse output.  The streaming-decoder route proposed here was
     NOT taken, because it would have changed exactly those three.  The queue is unbounded while the
     reader runs alone.  If the reader finds more than the counted frame (a file that grew;
     `GZSTD_DEBUG_SMALL_CLAIM_ONE`), the threads start after all: without that, 40 frames hung on
     the 33rd throttle permit (mutant, timeout).  Server, 1,000 x 7 KiB, ABBA, sync in the timing:
     `-d -r` 0.40-0.41 -> 0.24-0.25 s on the CPU-only build and 0.51-0.53 -> 0.32-0.34 on the GPU
     build (zstd 0.10); 1,000 one-file processes 3.52-3.54 -> 3.12-3.19 s and 7.12-7.25 -> 6.70-6.75.
   - **`-r` RSS growth was oversized pools, not glibc's arena limit.**  On the server, 96 x 40 MiB at
     level 3 peaked at 1.33 GB and 192 at 1.81 GB (one input: 76 MB).  A 40 MiB input is 3 frames,
     yet each input started 96 workers; capping the pool at the frames removes the growth (likely,
     not traced: busy workers' freed buffers spread over a new set of arenas every input).
     Compress now caps an auto-sized pool at ceil(size / chunk) frames, and
     decompress at the seek table's frame count (a claim, not evidence: an understated table costs
     throughput, never a frame).  96 inputs: 1.32-1.33 GB -> 143-151 MB and 7.24-7.43 -> 4.18-4.38 s;
     192: 1.81 GB -> 142 MB (flat); `-d -r` over 96: 879 -> 160 MB, 7.13 -> 6.39 s.  Not taken,
     measured: `malloc_trim(0)` between inputs (no effect on large inputs, whose peak is the mapped
     input plus in-flight frames: 2.4 GB for one 1.5 GiB input; -45 MB on the capped 96 x 40 MiB, for
     +0.1 s wall); `M_ARENA_MAX` (1 arena: +15% user CPU on one 3.75 GiB input, no RSS gain there).
   - **v0.18.25: the GPU build too.**  v0.18.24's caps were measured on the CPU-only build and the
     release (the GPU build) did not get them for this shape: the startup size gate asks of the whole
     run, so `-r` over 96 x 40 MiB ran every input through the hybrid pipeline (96-thread CPU pool,
     then the bringup skipped the GPU): 1.09 GB, 6.6 s.  Now each input is asked too, and a hybrid
     CPU pool is capped at the input's frames: 154 MB, 3.0 s; `-d -r` 1.06-1.26 GB -> 0.19 GB.
     Measure the build that ships.
   - **`--stats-json` over several inputs is the run's record**, with `files`, summed bytes, per-device
     GPU shares, the largest pool, and elapsed time from the first input (owner's decision, 2026-10-21:
     run totals, not a per-file list).
   - **Found on the way, FIXED v0.18.24: the default `--direct` cost a small output a thread.**  On a
     Gen4+ host the GPU build defaults output to O_DIRECT, and `DirectWriter` started its write
     thread at open, for a 7 KiB output too: `-d -r` over 1,000 x 7 KiB 0.33-0.34 s against 0.26
     with `--no-direct`.  The thread now starts at the first queued op; `finalize()` writes a
     sub-buffer output itself.  0.26-0.27 s now; the 10-20 us a file left is the O_DIRECT
     descriptor and the buffer pool (lazy buffers would turn an allocation failure mid-stream into
     a write error, so not taken).
   - **Measured v0.18.26, not changed: the decode gates' estimate undercounts a mid-ratio archive**
     whose first frame exceeds the estimator's 1 MiB window (170 MiB of 2.4:1 text reads as 169.5 MiB
     of work, really 400) -- and it does not matter here: `--hybrid` takes the same time and its GPU
     does no batch.  The seek table gives exact sizes; take it only when an archive this misjudges is
     measured to want the GPU (a few-core box, several GiB of work under a 256 MiB archive).
   - ~~**`output_bytes` (and `-t`'s `input_bytes`) leave out the seek-table trailer**~~ -- 5,014
     reported for a 5,039-byte archive.  FIXED v0.18.27 (owner: count it): both count every byte of
     the archive, and `skippable_bytes` says how many are skippable frames.

27. **`--tar` extraction and `-t --tar` write no `--stats-json`** (found v0.18.27).  `gzstd -d --tar
    --stats-json s.json a.tzst -C d` and `-t --tar` exit 0 and leave no file; `--tar` create writes
    one.  `--help` promises a run summary for any run.  Either write the record from the extraction
    path (it has its own meter and byte counts: archive bytes in, member bytes out) or refuse the
    combination at parse time as a usage error.  Owner's call; not a data defect.
    Also found then, pre-existing (v0.18.26 the same): when a GPU decompress batch fails after
    delivering frames, the batch-end `read_bytes` credit is skipped.  Catch requeues only the
    undelivered tail, which CPU rescue credits; the already delivered prefix is never counted
    (12.6 MB short of a 203 MB archive under `GZSTD_DEBUG_FAIL_GPU_DECOMP_LAST`, on `-d`,
    `--gpu-only`, `--direct-stage`, `-t`).  Fix the GPU delivery accounting with a cell on the hook,
    not in passing.
    FIXED v0.18.28 (owner: write the record).  Both write plain `-d`'s record after each archive:
    what the run read (a whole archive on every full route, the decoded frames plus the trailing
    index and seek table on a seek), `output_bytes` the tar bytes handed to the extractor.  The
    name an extraction writes is never overwritten (exit 3); naming an archive, or `-O`'s stdout, is
    refused.  The GPU worker credits each frame in the commit that delivers it.  Left out: an entry
    count, which each extract route counts its own way.
28. **Decode `--stats-json` records say `"cpu": { "threads": 1 }`** (pre-existing; raised in the
    v0.18.28 review).  Every decode route passes a literal 1 -- plain `-d -T 8`, a 16-partition
    `-d --tar`, a hybrid run's CPU pool -- where compress has reported its actual pool since
    v0.18.19.  v0.18.24 kept it "as before".  Either report the largest CPU decode pool started
    (the review sketched a Meter high-water mark at each pool's spawn: the CPU pool, the hybrid
    pool, the seek feeder, the partition workers and the decode pool, 1 for the streaming and
    inline decoders, 0 under `--gpu-only`) or drop the field from decode records.  Owner's call;
    no data is wrong but this one number.
    FIXED v0.18.28 (owner: report the real pool): the largest CPU decode pool that frames reached.
29. **`zstd -T0` beat gzstd on `-r` over mid-size files, both ways** (found 2026-10-23 on the
    12-core workstation: 96 x 40 MiB base64, `-r` 3.39-3.51 s against ~5.5, `-d -r` 3.63-3.86 against
    ~5.5, zstd decoding on one thread).  A 40 MiB input is 3 frames, so 3 workers ran.  Two causes,
    two changes in v0.18.29 (CHANGELOG):
    - **Compress: zstd's own workers inside each frame** when an input has fewer frames than CPUs.
      Not smaller frames: they cost ratio, most at high levels (C headers at level 19: +13% at
      8 MiB frames, +19% at 4 MiB), where 4 MiB jobs inside a 16 MiB frame cost at most +0.5%.
    - **Both ways: a small pool runs inside one L3 cache.**  On the 16-cache server a 3-frame pool,
      its reader and its writer were spread over caches, and each frame crossed between them.
    **Still open, owner's call: the one-L3 workstation's decode.**  Placement does nothing there
    (one cache), and its gap was measured as short decode bursts on cold cores plus whole-frame
    hand-offs (pinned to ONE core, 96 files 5.1 s against zstd's 3.5).  Matching zstd needs a
    cache-sized streaming route for small multi-frame inputs -- the route v0.18.24 did not take, as
    it bypasses the seek-table checks, `--keep-going` reports and sparse output -- and beating it,
    several inputs in flight at once (the per-input loop in gzstd_main is a redesign).
    v0.18.30: the frame workers take only the memory there is (cgroup limits included), and the
    GPU build sends an input of fewer frames than CPU workers to the CPU path, where they run.
    The "zstd 5-12% ahead at 256-384 MiB" seen in the v0.18.29 sweep was the GPU build's hybrid
    route, not zstd: the CPU-only build was ahead there.
30. **CLOSED v0.18.32 (fixed v0.18.30-32): every RAM budget reads a container's limit, and a run
    that will not fit takes fewer workers** (found 2026-10-26).  Every budget read the host's MemAvailable (1.4
    TiB inside a 512 MB group on the server); past `memory.max` the kernel killed the run, exit
    137 and no message.  On v0.18.29 a 2 GiB text file was killed at 768 MB, 2 GiB of random
    data and its decode at 2 GB, `--tar` create and extract at 1 GB.  The owner's call: fewer
    workers, never smaller frames.  `get_available_ram_bytes` is now the container's figure;
    `check_ram_budget` counts one worker (the frame shrinks only when one cannot fit); the
    compress, decode and hybrid CPU pools fit their share (`gz_mem_fit_pool`); the throttle
    takes a quarter (was half) and its 32-frame floor yields to the memory; the decode readers'
    ring and the input queues an eighth; a deferred hybrid bringup starts its throttle at the
    CPU pool's budget, declines a GPU whose batches would not fit before any CUDA call, and
    grows the throttle for the GPUs it keeps; `--tar` fits its readers, extract writers, queue
    and partitions, and its frame sink and decode throttle split a quarter.  Found on the way:
    a hybrid compress marked its throttle done before joining the CPU pool (since v0.13.2), so
    a run whose GPUs were declined compressed the whole input into memory for a slow sink.
    Left open then: `-d --tar` below ~768 MB (four 64 MiB part windows); `--cpu-share` and the
    other synchronous bringups kept the GPU batch floor in the throttle from the start;
    `--verify`, `--direct-stage` and GDS had not been run under a limit.
    v0.18.31, the leftovers: a GPU's batches shrink to the memory before the GPU is declined
    (`gz_mem_fit_gpu_batch`; it also fixed v0.18.30 declining every GPU of the default hybrid
    in a 16 GB container), and `--cpu-share`/`--gpu-only` fit theirs from the start;
    `--gds-only` reads the host's figure again (v0.18.30 shrank its registrations under a
    limit, 4-7x slower, for no memory); the decode reader's block, `-d --tar`'s part window,
    `--direct-stage`'s read-ahead and lanes and `--adapt`'s extract pool fit the memory.
    Still open: decode below ~192 MB (one decoder's two 16 MiB frames, the throttle's two, the
    reader's blocks, its carry buffer and the queue are ~140 MiB, and it peaked at 172-181 MiB
    under 192); `-d --tar` below ~384 MB (CPU-only build): a part job
    pins its whole decoded frames, so throttle, sink, queue, writers and the decoder's
    recycling pool each hold a couple (~190 MiB), and a window smaller than a frame does not
    help -- going lower means counting pinned frames, not window bytes; `--gpu-only` below
    ~256 MB (the pooled reader's 8-buffer floor, whose lowering risks a GPU waiting on a full
    batch with every buffer held); `-M` still does not bind the GPU batch floor (unchanged
    semantics); and whether `gds_register_budget`'s /17 RSS policy bounds real memory on any
    driver stack (on this one it does not).
    v0.18.32 closed them, each taken apart first with a profiler of large live allocations: the
    decode reader copies a carried frame out of a kept carry and makes no views once the memory
    shrank its block (a 2 GiB decode under 128 MB on the CPU-only build, 144 on the GPU build);
    `-d --tar`'s frames carry their throttle permit until their last part job is written when the
    memory sized the throttle, a part job holding the whole budget copied out before the parser
    waits (192 MB, both builds); a pooled reader takes its buffer before it claims a chunk -- a hang
    under a limit since v0.18.30 -- and its 8-buffer floor yields (`--gpu-only` 192 MB); `-M` caps the
    frames in flight on compress, GPU batches fit to it first (the owner's call); and `--gds-only`'s
    registration budget counts what a registration measurably costs this host (the owner's call;
    here 0.015 bytes a byte, so the ceiling).  What remains at each route's floor -- one decoder's
    two frames, the throttle's minimum, a CUDA context, the heap's high-water -- is the working
    set, not a budget: going lower would take smaller frames, which the owner's rule excludes.
31. **CLOSED v0.18.34: `--gds-only` proves every extent in VRAM and compresses on two streams.**
    Found open in v0.18.33: (a) a seek-table entry merging two frames whose contents are IDENTICAL
    decoded to one copy at exit 0 (v0.18.33: 2 of 3 MiB written, `-t` OK), because the producer walked
    only checksumless frames and the swallowed frame's trailer equals the first's; (b) one GPU stream
    by design (per-stream cuFile registration, and a peer-to-peer output packer per stream).  (a): a
    kernel (`gzx_launch_extent`, gpuverify.cu) walks each frame's block headers in VRAM, where the read
    already put it, and the batch is checked before any of it is written -- a dishonest entry exits 4,
    `--keep-going` decodes every byte; 48.87 GiB cold `-t` 13.58 -> 13.43 s, i.e. free.  With every
    staged extent proven where the worker holds the frame (`--direct-stage` on its host copy since
    v0.18.33), the producer's host walk of checksumless frames is gone outside `--keep-going`: an 8 GiB
    checksumless archive's `-t` 8.84 -> 4.05 s (66,048 preads in 5.41 s before the first batch -> 512 in
    0.05).  (b): a device's streams share stream 0's pack buffer, driven on its own CUDA stream (a
    device's batches drain in submit order, so the file stays in order); `--gds-only` compress defaults
    to two streams and keeps peer-to-peer output, byte-identical to one stream and to the ordinary
    writer.  64.84 GiB cold: to /dev/null 34.4 -> 22.4 s; to a file on the same NVMe 45.4-49.9 ->
    38.0-38.5 s.  Several GPUs still use the ordinary writer; `-d`/`-t` keep one stream.
    And the pack is double-buffered with a write-behind thread (owner's request, kept because it
    measured faster): the drain fills one pack while a thread writes the other.  To a file on the same
    NVMe, three runs: synchronous 39.16-39.25 s, write-behind 35.80-35.91, the ordinary writer
    35.81-36.80 -- level with it at a third of its user CPU (5 s against 13).
32. **CLOSED v0.18.34: hybrid decode on a small budget takes one CPU decoder for a cached
    archive while the GPU runs.**  On 4 CPUs the hybrid pool is three decoders beside three
    buffered readers, the GPU worker and the writer; the decoders took the CPU the readers'
    page-cache copies need.  MEASURED (48.87 GiB, one H100, 4 CPUs, warm, eight interleaved runs
    each -- two identical arms differ by up to 8% at this budget): three decoders 13.1-16.6 s,
    median 15.8, 50-55 CPU-s; one 12.0-15.0, median 13.85, 38-42; two median 14.0.  Cold it is
    the reverse (v0.18.33's O_DIRECT readers need little CPU): three 12.95-14.36 s, one
    13.77-14.53, so a cold archive keeps them all.  The design question recorded here -- a pool
    sized before the GPU answers, which nothing grew on GPU loss -- is answered by WHERE the cap
    lives: the producer sets it when it keeps buffered readers for a cached archive on 4 CPUs or
    fewer (g_hyb_decomp_cpu_cap), and the hybrid decoders' take predicate applies it only while a
    GPU stream is active; unregister_gpu_stream already wakes them, so a GPU that fails or never
    comes up leaves every decoder working.  -T names the decoders and turns it off.
33. **CLOSED v0.18.34: several inputs and --tar stage by default; the dormant decode code is gone.**
    Measured at 4 CPUs, 64.84 GiB cold, one H100: two inputs 31.8-32.0 s staged against hybrid's
    39.5-43.2 (29-30 CPU-s against 138-154; the fixed start is paid once per process), a --tar of
    one such member 17.6-17.8 against 24.3-25.5.  So the default stages a compress of several
    named inputs when EVERY one is a regular file of 16 GiB or more, and a --tar when its sources
    reach 16 GiB within the first 4,096 entries of a bounded walk (gz_auto_stage_tar_reaches: -C
    and --exclude applied, symlinks not followed; a bigger tree of small files keeps the default
    after a few milliseconds of lstat).  --adapt's budget prior stays single-input (its buckets
    are keyed by one input's residency); several inputs and --tar take the static rule.  The
    rebuild contract is the existing one per pass, --tar from its sources.  The unreachable
    automatic-decode recovery code (GzAutoStageDecodeRetry, the table retry, the CPU tail, the
    decode-only direct_stage_auto branches) is removed, with the suspected checksum-offset P1 in
    it: decode is not staged by default (v0.18.33), and if it ever is, it starts from v0.18.33's
    measurements and needs the confirmation overlapped with the first reads.
    STILL OPEN, not measurable here: a Gen4 consumer card (the floor admits it) and the Gen3
    workstation (excluded: its staged compress measured 1.04 GiB/s, before compress had two
    streams) -- the workstation check.  Each staged input re-pinned its 512 MiB staging pool (~280
    ms) and unpinned it at the end; a finished input's pool now waits for the next of the same size
    (owner's request, kept because it measured faster): four staged 8 GiB inputs at 4 CPUs
    11.57-12.87 s re-pinned, 10.30-10.95 reused.
34. **CLOSED v0.18.34: a cold compress reads O_DIRECT through three readers, and a probe tie goes
    to O_DIRECT.**  Found: cold compress of 64.84 GiB on all 256 CPUs, 13.6 s and 257 CPU-seconds
    (139 user, 118 system) against 13.8 s and 90 on 16 CPUs.  NOT the worker count: the system time
    was bimodal (11-13 s or 115-210 s, the same binary and flags) because the cold-input read probe
    (O_DIRECT against buffered over ~0.2 s each) gave a tie to buffered -- O_DIRECT had to win by 5%
    -- and the two measured within 3% (4.77-4.80 against 3.86-4.91 GiB/s).  Buffered input cost
    115-210 s of kernel CPU, left the whole input in the page cache, and its wall swung 13.7-18.1 s.
    O_DIRECT read through ONE reader (a v0.13.46 rule from INDEPENDENT partitioned streams), which
    left the drive idle between reads: 14.1-14.4 s.  Now (MEASURED, three interleaved runs):
    O_DIRECT through three interleaved readers 13.20-13.27 s (hybrid 13.39-13.45) at 160-166
    CPU-s, faster than buffered's best (13.73, 13.87-13.95) at 260-355; the probe's O_DIRECT pass
    reads 5.3-5.7 GiB/s through them against buffered's 3.8; buffered must beat O_DIRECT by more
    than 10% to be taken; `--read-threads` sets the O_DIRECT count; spinning media keep one.
    Found on the way: an explicit `--direct-read` still asked for huge pages and prefaulted its whole
    pool on one thread, which stalled where memory is mostly page cache (14.4, 15.0, 23.5 s; hybrid
    16.0, 28.1, 29.4 with a 23.5 GiB pool); plain pages 14.08-14.61, as the probe has used since
    v0.18.16.  Decode's cold-archive readers (v0.18.33) are unchanged.

35. **Follow-ups found while closing 31-34 (v0.18.34), none a defect.**
    - **The workstation check of 34's read path.**  Three interleaved O_DIRECT readers and the 10%
      buffered margin were measured on one drive (the server's Gen5 NVMe, 256 CPUs).  The Gen3
      workstation (24 CPUs, its own NVMe) should confirm the cold-compress choice and the reader
      count there; its last O_DIRECT measurement predates both (1.42x over buffered, one reader).
      Also seen: --cpu-only at 8 CPUs (compute-bound) 17.33-18.36 s against 17.14-17.93 -- within
      noise, possibly 1% for the extra reader threads.
    - ~~**--gds-only decode could read each frame's trailer on the device.**~~  **Measured in
      v0.18.35, not kept.**  Built (the extent walk returned the trailer; --direct-stage read it from
      its pinned copy), and as a ceiling a build that skipped every producer header read as well.
      48.87 GiB, 4,150 frames, cold, 4 interleaved runs: `-t --gds-only` 13.41-13.59 s, trailer on
      the device 13.39-13.67, no header reads 13.43-13.52; `-t --direct-stage` 12.11-12.23 /
      12.09-12.22 / 12.10-12.15; `-d --gds-only` to a file 32.65-35.72 / 32.90-34.00 / 32.73-35.78.
      A trailer shares its 4 KiB page with the next frame's header, so dropping its pread saved a
      syscall, never a disk read (8,300 -> 4,150 preads, 0.40 -> 0.39 s); and the producer's reads run
      while each GPU worker registers VRAM (0.62 s), so no worker waits on them.  The "1.2 s of a
      -d" note was the loop's own time, not a wait.  **The code is on the branch
      `roadmap35-device-checks`** (on v0.18.34; it rebases onto v0.18.35 cleanly), worth revisiting
      only where the metadata loop would outlast the workers' start-up -- QD1 reads in milliseconds,
      e.g. GDS on a network filesystem.  Moving the header checks too needs more than the branch
      has: the device would check the declared size and window, and a frame declaring no size, which
      the producer demotes quietly today, would need the decoded-size check instead.  A wrong table
      exits 4 either way (`gds_table_defect`), so only where it is caught would change.  A switch or
      an `--adapt` tunable was considered and not built: nothing measurable to choose between on this
      host, and the unchosen path would go untested.  Where it ever matters, keeping several header
      reads in flight is the smaller change.
    - **-d --gds-only reads every frame header twice, and the first pass is serial.**  The check that
      arms peer-to-peer output (decompress_gpu: 4 KiB alignment, magic, declared size against the
      table) preads each header on the main thread after the cuFile driver opens (~1.6 s) and before
      any worker starts (placed there by strace timestamps): 0.34-0.39 s cold on 4,150 frames,
      replayed without strace.  The producer's second pass then hits the page cache, 0.01 s.  The device cannot take it: it must decide
      before the workers freeze the output topology.  Running it beside the driver open would hide
      it -- about 1% of a -d run, below -d's 3 s run-to-run spread on this host, so not yet built.
    - **A pre-6.4 kernel's explicit --direct-read keeps huge pages.**  v0.18.34 moved it to plain
      pages on 6.4+ after measuring the stall here; nothing has measured a pre-6.4 host either way.
36. **Follow-ups from the second workstation (v0.18.36: one RTX 5090, PCIe Gen5, 16 cores).**
    - ~~**Several GPUs keep two streams.**~~  **MEASURED on the server (v0.18.37), kept at two.**
      68 GiB base64-of-random, cold, every arm gated on a 1 GiB O_DIRECT read, three interleaved
      rounds.  `--gpu-only` on six idle H100s: two streams 17.37-17.84 s, six 17.79-17.90, with
      2-5 GiB more resident memory at six -- one NVMe (~4.3 GiB/s) feeds six cards either way, so
      the extra streams only pin more.  On ONE H100 the six-stream default holds up on this host
      too: `--gpu-only` 17.19-17.43 s against 23.10-23.71 at two (and half the resident memory,
      8.4-9.4 GiB against 19.8-20.7); staged at 4 CPUs 16.39-16.94 against
      `--direct-stage --gpu-streams 2` 17.20-17.27 (drive-bound, ~3%).  Small-budget hybrid from
      a pipe (16 GiB through `head`, 4 CPUs): 14.46-15.87 at two, 14.00-15.59 at six -- noise, the
      pipe binds.  A bare `--gpu-streams N` implies `--hybrid`, so it does not stage: pair it with
      `--direct-stage` to compare staged stream counts.  Still owed: the guard (a stream past the
      second must fit a batch of 8) on an 11 GiB card, and several devices from a source faster
      than one NVMe.
    - ~~**Staging leaves the CPUs idle.**~~  **SHIPPED v0.18.38 (the default's staging only).**  The
      default's staging keeps a CPU pool under the hybrid scheduler; a worker compresses a frame
      straight out of its pinned slot and returns the slot after.  The queue's depth is the pool
      less the workers, so a GPU stream's capacity escape fires with every worker holding a slot;
      the pool is joined before the staging slots are freed; a GPU fault still rebuilds on the CPU.
      Measured first that it was worth it: on the server the staged path is GPU-BOUND, not
      drive-bound -- one H100 compresses ~4.2 GiB/s, and staging from tmpfs (which takes O_DIRECT)
      ran no faster than from the NVMe (64 GiB 15.7-16.1 s).  4 CPUs, one H100, to /dev/null:
      68 GiB cold on the NVMe 16.0-16.6 s against 16.8-16.9 staged alone and 18.8-19.4 hybrid;
      64 GiB on tmpfs 12.7-14.7 against 15.7-16.1 and 16.3-16.5.  One, two or three workers ran
      the same from the NVMe, as did 32, 48 or 64 slots and two or three readers: the staged
      reader tops out near 4.3 GiB/s there although three parallel `dd` reach 5.1.  **CLOSED
      v0.18.39, a misreading:** that was 68 GiB / wall time; the steady rate is 4.82 GiB/s against
      `dd` with two 16 MiB O_DIRECT streams over the same file at 5.10 (94%) -- the gap is ~1.6 s of
      startup (the GPU coming up while only the CPU workers consume, 265 ms pinning) and the tail.
      Still owed: workstation 2 (5.9 GiB/s drive, where hybrid beat staging alone by 7-9%) --
      this is the case it was written for -- and an explicit `--direct-stage`, which stays the
      GPU alone by contract.
    - ~~**A warm decode under 128 MB is still killed**~~ **FIXED v0.18.38.**  Cold too, and on the server
      the GPU build died under 160 MB as well.  Every pool was at its floor (1 decoder, 1 reader of
      4 MiB blocks, a 2-frame throttle); two things sat outside every share.  An `LD_PRELOAD`
      tracer of the live heap found the first: under a limit every 16 MiB frame is carried across the
      shrunk blocks, and the carry -- reserved before any frame was seen -- doubled 4 -> 8 -> 16 ->
      32 MiB on the first frame and was kept for the run (live peak 140 MiB, CPU-only).  Now a carry
      is reserved once at its frame's compress bound and the appends stop there; a stored frame's
      carry is its size and is handed over, others are copied out of it.  glibc's per-arena
      `malloc_stats` found the second: copies of slightly different sizes (a base64 archive's
      12.05-12.07 MiB) left holes nothing reused, the parsing thread's arena 112.8 MiB for a ~64 MiB
      live set.  A copy now takes a size class (an eighth of its power of two).  2 GiB archives under
      a real 128 MB scope, warm and cold, x3, both builds: random 109 / 98-104 MiB anonymous, base64
      121 / 114, all byte-identical (before: killed).  Not taken, measured: one malloc arena (no
      effect on the holes, 169.6 MiB), a 1 MiB mmap threshold (fits, but each frame faults its
      buffers in: +40-60% wall on the GPU build).  Under 96 MB both archives are still killed:
      the floors themselves (two 16 MiB decoded frames, three compressed in flight, the ring) are
      ~100 MiB, so going lower means smaller frames in flight, not better counting.  **v0.18.39:**
      below seven frames of memory the throttle keeps one decoded frame, not two: 88-112 MB decode
      in 0.34-0.65 s (128 MB keeps two; 80 MB still dies).
      **A BUFFERED output was still killed** (found the next morning: the GPU build's "buffered"
      arms were O_DIRECT, its Gen4+ default, and the CPU-only build's passes were luck).  512 MiB
      to a file under 128 MB, buffered: killed 9 of 12 across both builds.  Fixed in the same
      release: the throttle no longer overdrafts while the writer holds frames (a slow sink kept
      3 + 3 frames alive against a 2-frame budget), and under a memory limit with < 1 GiB left a
      NAMED output defaults to O_DIRECT (default 9/9, 0.45-0.94 s; a redirected stdout keeps
      --direct's rule: it may be shared).  **v0.18.39:** a buffered output (`--no-direct`, `-c >
      file`) under < 512 MiB left drops its pages behind it (~1 s for 512 MiB at 128 MB, 2 GiB
      3.3-8.5 s against 158-258 plain), and base64-like carries are handed over (68 -> 48 MiB of
      compressed frames).  **OWED:** the Gen3 workstation, where O_DIRECT output regressed unlimited --
      check that a limited run is not slower with it (2 GiB decodes under 256 MB-1 GB, default
      against `--no-direct`).
    - **The cached-archive probe was measured on one drive.**  The server's (~4 GiB/s) and the first
      workstation's (Gen3, ~2 GB/s) should both fall under its 3.5 GiB/s-per-GPU bar; confirm with
      `-v` (`[READER] the archive is cached on a drive that reads ...`).  **Server CONFIRMED
      (v0.18.37):** a resident 6 GiB archive at 4 CPUs prints `reads 4.93 GiB/s O_DIRECT, under 28.0
      for 8 GPUs: buffered readers`, unchanged from before the probe.  The Gen3 workstation is still
      owed.  The 192 MB cold decode to a file (default `--direct`) passes there too: 3/3, 125-158 MB.
      **And the warm-decode loss behind the probe does not show on the server (v0.18.38, measured, nothing
      built).**  24.12 GiB base64 archive, 4 CPUs, one H100, to /dev/null, six interleaved rounds: warm
      default (buffered) 6.66-7.62 s, median 7.13; warm `--direct-read` 6.75-7.34, 7.21; cold 6.73-8.28,
      6.78.  Within noise -- warm's best beats cold's.  The H100 carries a cached archive's decode beside
      the one CPU decoder v0.18.34 leaves it (user 10 CPU-s warm against 20 cold), so the three
      buffered readers' ~9 s of copying out of the page cache costs no wall here, where workstation 2's
      24-27% came from its four Zen4 CPUs carrying more of the work.  A cheaper cached read (handing
      frames out of the page cache without the copy) stays the lever if a host shows the loss
      beside the probe; this one does not.
37. ~~**A piped input under 128 MB is killed**~~ **FIXED v0.18.41.**  Under a limit a pipe's copies are
    reserved at their frame's compress bound and counted at that, as the named route's carries (the exact
    12.06 MiB copies let two into the queue's 16 MiB cap and fragmented the heap: 129 MiB anonymous
    against 109).  2 GiB piped decodes pass at 128 and 112 MB on every sink, base64 down to 88 MB; random
    stored frames pass at 104 MB and crawl at 96 MB on a redirected stdout, as a named file does there.
38. ~~**A pipe's reader fills 4 MiB at a time**~~ **FIXED v0.18.41.**  Bytes that stop being zstd after
    valid frames were read to the end of the input -- any `ZSTD_findFrameCompressedSize` error taken for an
    incomplete frame -- so a writer holding the pipe open kept the run waiting and one that kept writing
    grew the buffer without bound; only `srcSize_wrong` waits now.  And both pipe readers (the frame
    splitter, the streaming decoder it hands sizeless or huge frames to) read with `read(2)` for what the
    pipe holds instead of `fread`'s whole 4 MiB: the splitter waits only for what its parse stopped for
    (`gz_frame_need` walks the block headers, resumed at each read), the decoder's read-ahead takes what
    is waiting.  Whole frames decode and bad bytes or a damaged block are judged while the writer holds the
    pipe open; v0.18.40's four-byte probe and 4 MiB read alignment are gone.  Still so: to a pipe, stdio
    holds the last part of a 4 KiB output buffer until more output or the end.
39. ~~**A first frame that does not parse is held until the end of a pipe**~~ **FIXED v0.18.42.**  Before
    the first data frame the reader still waited for the end of the input on any parse error, holding all
    of it (a 1.6 GB archive with its first block damaged peaked at 3.2 GB resident; a writer holding the
    pipe open kept the run waiting).  A definite error there now hands the stream to the streaming decoder
    at once, which stops at the damage (12 MB, 0.01 s; 7 under `--keep-going`).  Still so: a legacy
    (pre-1.0) first frame, which cannot be sized, is read whole before streaming -- untested, no fixture.

40. **A hybrid decode just behind its reader engages GPUs that cost more than they capture.**  v0.18.43
    stopped a decode from starting GPUs while its CPU pool keeps up with the reader (on two RTX 2080 Ti
    with 24 CPUs they decoded zero frames, 2-3% slower than `--cpu-only`), but "behind" is necessary,
    not sufficient.  MEASURED there, a cached 72 GiB archive: at 12 CPUs the pool is behind (26-35
    frames waiting for 10 workers), the cards take ~25% of the frames, and the run is ~7% SLOWER (8.84-8.90
    s against 8.24-8.26), because the reader caps it at ~7.9 s whatever decodes it; at 8 CPUs the same
    rule wins 11-15%.  The gain a GPU can capture is the deficit -- the reader's rate less the pool's --
    so the test wants a deficit large enough to pay for the GPUs' start and their feeding, e.g. the
    queue's growth per window against what the pool consumed in it (in bytes, so the frame size drops
    out; a queue at its depth cap counts as far behind).  Needs the overhead side measured, and a second
    host, before a constant goes in.
    **v0.18.44 put a first constant in, from ONE host** (1x RTX 5090, 16 cores): the sample engages only
    when the backlog has grown by three workers' share of what the pool took since its first window
    (3 / pool, at most half), and a declined GPU now lowers the queue ceiling to the CPU pool's.  There,
    10 CPUs went 8.6-9.6 -> 7.9 s and 8 CPUs 9.0-10.9 -> 9.3 (`--cpu-only` 7.85 and 9.05-9.62); 6 and 4
    CPUs still engage and win.  **The 2080 Ti box (v0.18.45 checks): PASS** -- 12 CPUs now skip (G/T
    0.20-0.26 against 0.30) at 8.61-8.65 s against `--cpu-only` 8.46-8.47, where it had engaged and lost
    7%; 8 CPUs engage (0.94-1.19) and win 17-19%; 6 and 4 win 32-34%.
    **The 8-H100 server (v0.18.46 checks, five idle cards): the bar engages and wins at 8 and 4 CPUs
    (9% and 45% with every card, more with two), skips and ties `--cpu-only` at 256, 64 and 32, and
    still ENGAGES AND LOSES at 16 CPUs** (G/T 0.60-0.71 against 0.21; 4.3-4.6 s remaining against the
    4.0 s guard): 4.9-5.4 s against 4.6 with two cards, 6.3-6.4 with five (v0.18.46 fixed the count, not
    this).  See 42.  STILL OWED: the bar at 4 CPUs is thin on the 5090 box (0.56-0.68 against 0.5); the
    2% a skip still costs at 12 CPUs there (24 costs nothing); and a reader held by its own block memory
    stops the backlog growing, which the test reads as keeping up.

41. **The GPU decode tuner's halving window costs a short run more than it learns.**  PARTLY FIXED v0.18.60:
    the server's text case (below).  A decompress start now takes 2^(the archive's ratio class), and a steep
    halving doubles at once, admitted when one batch fits what is left (decompress with growable buffers only):
    one H100, --gpu-only -d, text 1.4 / 5.5 / 22 GiB 4.56-4.64 / 7.56-7.78 / 10.58-10.68 s -> 2.15-2.19 /
    2.92-2.95 / 7.29-7.35; base64 unchanged (CHANGELOG v0.18.60).  STILL OPEN: the two-2080 Ti short base64 run
    (class 0, its halving not steep, so the walk is v0.18.45's), the four-card 2,050-frame start at 64 (~5%),
    and the halving probe's missing affordability check.  v0.18.45 starts a
    two-card decode at the right batch, but a 4 GiB archive on two RTX 2080 Ti that starts AND settles at
    32 runs 1.80-2.06 s against 1.58-1.62 pinned there, and a 24 GiB one settled at 64 runs 6.85-7.07
    against 6.51-6.54.  The walk always halves first, and its window (four batches plus a warm-up at the
    new size) is most of a short input.  Gating the halving the way an unproven doubling is gated (a
    tenth of what is left) was tried and rejected: it removes the steep-curve evidence that lets
    compressible data climb (22 GiB of text on one card 13.1 -> 18.0 s), and no window-cost ratio
    separates the cases.  Wants a design that keeps the evidence without paying a full window for it --
    e.g. a shorter probe, or reading the slope from the warm-up batches the start already runs.  A
    "probe: 64 -> 48" after settling was also seen on that text row.  Measure on the server first: its
    cuInit and card count change what a short run is.
    **Server (v0.18.46 checks, H100):** on base64 the walk costs 0.1-0.3 s (auto 0.98-1.06x the best
    pinned batch at 1-5 cards), but on text the START and the climb are the loss: auto 1.2-2.3x the best
    pinned batch (96-frame archive, one card: 6.82-6.99 s against 3.03 at batch 128).  The walk measures
    16 -> 8 -> 16 before it may propose 32, three batches each after a warm-up, ~120 frames on one
    stream, and the upward gate budgets five batches at 32 (160 frames) against what is left: a 96-frame
    run cannot climb, and TUNE_STEEP relaxes a gate, not the measurements it needs.  A second point: at
    four cards a 2,050-frame archive starts at 64 since v0.18.45 and runs 5.21-5.29 s against 4.89-5.06
    when it started at 32 (pinned 32 4.74-4.88), ~5%.  The halving probe has no affordability check
    at all, and TUNE_STEEP lets an unproven doubling cost up to 1 / devices of what is left.

42. **Hybrid runs and their GPUs: what is left after v0.18.46-48 (and v0.18.57-58's prices).**  v0.18.46 capped a regular-file hybrid
    `-d` and `-t` at two cards (the pipe rule, extended); v0.18.47 engages only when the most a GPU could
    save clears the guard; v0.18.48-49 closed the rest of this item's list except (a) and (b)'s cold mmap.
    (a) **COMPRESS DONE v0.18.57, for a host that runs --calibrate FILE: the guard is this machine's measured
    price.**  The legacy 4.0 s was wrong on both sides (8-H100 server, mmap, break-even R ~2.5-3.1 s at 4-8 CPUs,
    ~13 at 24, where a 97 GiB compress engaged and lost 16%); the saving is linear in R at each CPU count, with a
    slope a/(c+a) that falls as the pool's rate c grows, so the price is the host's.  --calibrate FILE now fits it
    per reader class (FILE as named, --no-mmap, --tar) from child processes that decline or engage at two
    decision points, paired per round, every wall time to waitpid; a default hybrid compress whose key (reader,
    workers, CPU allowance, device bound, frame size, level, --read-threads, the caller's mask) matches uses it --
    to /dev/null as measured, elsewhere only when above 4.0 s.  24 CPUs / 97 GiB: 6.10-6.22 s -> 5.43-5.45
    (--cpu-only 5.40-5.43); 6 CPUs / 14.5 GiB: 4.14-4.16 -> 3.54-4.16.  The design departs from Codex's earlier
    spec in one place, by rtcheek's call: a fit may EXTRAPOLATE (at 24 CPUs the break-even sits at ~230 GiB of
    input), and the record says when it does.  **STILL OPEN:** (1) an uncalibrated host keeps 4.0 s -- no
    built-in rule fits both ends, and only this server has been calibrated; run --calibrate FILE on the 2080 Ti
    and 5090 hosts and compare their prices with this one's; (2) a -d --tar extract and its decode pool keep
    4.0 s (decompress is DONE, v0.18.58: below; -d --tar measured, item 45); (3) at the default allowance of a
    large host (96 workers here) no FILE a calibration can hold reaches R of a few seconds, so that key stays
    unpriced; (4) what engaging costs at 24 CPUs is the exit's freeing of ~5-6 GiB of frame memory held behind
    the writer (0.70-0.88 s): trimming FrameMem at the last frame and skipping the GPU frees did not move it,
    and fewer frames held during GPU batches is the untried lever; (5) a file sink inherits only the upward half
    of a /dev/null price -- a sink-keyed calibration (-o TARGET) would give it the rest.
    **DECOMPRESS DONE v0.18.58, for a host that runs --calibrate ARCHIVE.**  The legacy guard was right in
    most cells and wrong where its model was (8-H100 server, cached base64 archives, two cards): -d passed up
    9% at 6 CPUs (the bound test, 2.6-3.5 s against 4.0); -t passed up 20% at 4 CPUs and 9% at 8 CPUs on
    97 GiB, both by the growth test, and at 8 CPUs the bound said a GPU could save 0.7-1.0 s where it saved
    1.3 (-t verifies on the cards; the reader the model holds fixed speeds up once cards take frames).
    --calibrate ARCHIVE now prices -d to /dev/null and -t, with a PREFIX of the archive (a seek-table frame
    end) as the smaller point: a decode's bound holds still while its reader runs, so a later decision moved
    only the cards' start.  The key adds d|t, the reader's threads, the one-decoder cap, the archive's
    residency (a calibration caches an archive that fits, so a cold one keeps the legacy rules) and its ratio class
    (powers of two, from its seek table).  A run that takes a price as measured (-t, -d to
    /dev/null) decides as compress does, the waiting test then R > price, with the growth and bound tests
    off; any other sink keeps them, at max(price, 4.0).  6 CPUs, 24 GiB, archive local to the CPUs: -d
    --cpu-only 5.13 s, legacy 4.04-5.19 (engaged in two of four), priced 4.05-4.15; -t 5.12-5.14, legacy
    5.15-5.16, priced 3.47-3.68.  **STILL OPEN:** (6) WHERE THE PAGE CACHE SITS moves the price and the
    win: on this two-socket host, node 0's memory is full of page cache, so new pages land on node 1; a
    6-CPU -t on node-0 CPUs read first-window R 15-26 s (local: 5.2-6.3) and its cards saved little where
    on local pages they saved 1.0-1.5 s.  Nothing keys locality, but the 6-CPU record measured local still
    paid remote (-d 4.71-4.86 s against --cpu-only 5.21-5.24, -t 4.36-4.44 against 5.23-5.39): smaller wins,
    no loss.  (7) ~~a -d --tar decode has no price~~ MEASURED v0.18.59, NOT PRICED: starting GPUs lost on
    both extract routes at every CPU count tried, so a price would only learn never; see 45.
    (b) ~~**hybrid compress of a named file started every card**~~ **FIXED v0.18.48**: it takes two at most,
    as a pipe's compress (v0.18.40) and a named file's decode (v0.18.46) already did (8 CPUs, a cached
    24 GiB file: every card 7.31-7.37 s, two 4.53-4.58, `--cpu-only` 5.03-5.04).  Codex dissented: no
    measured hybrid model on another host says two.  ~~**A cold compress whose CPU pool keeps up with the
    drive**~~ **FIXED v0.18.49**: compress asks decode's waiting test of its live reader (a cold input's pread
    readers left 0 frames waiting at 8-16 CPUs, and two cards took 0-1 frames); 24 GiB cold at 8-16 CPUs
    5.24-5.45 -> 4.91-5.04 s, `--cpu-only`'s time.  Not decode's growth share or bound: at 6 CPUs cold the
    queue grew (s ~0.2, a bound of 1.3-1.5 s) and two cards still won 10-12%, so what a compressed frame is
    worth to the pool is (a)'s question.  The workers' CPU busy share was measured and is no signal (0.80
    cached and cold at 8 CPUs).  Still open: a COLD input read by mmap (--mmap, --cold, below the read-probe
    floor) queues views of every frame at once, so its backlog cannot show the drive starving the pool.
    (c) ~~**a redirected stdin started every card**~~ **FIXED v0.18.48**: `gzstd -d < f.zst` is a regular file,
    sized as the whole file (v0.18.49; a seekable stdin not at its start is refused), and takes the named
    file's rule.
    (d) ~~**the provisional eight**~~ **FIXED v0.18.48**: a deferred bringup sizes its throttle floor and
    scheduler by a mask's or --gpu-devices' bound (not /proc: a mask may name MIG devices), and a hybrid
    decode that engages lowers its queue to the cards it starts.  The sample keeps v0.18.47's depth: a
    queue sized for two can fill before the first window and censor every reader-rate observation (Codex
    review).  A cached 72 GiB archive, two cards, 4-8 CPUs: peak RSS 27.0-29.6 GiB -> 11.8-13.3 at the
    same wall time, and the sample's decisions at 4-16 CPUs unchanged.  A positive `--throttle-frames` keeps its shape.
    (e) ~~**the keeps-up declines sample to the budget**~~ **CLOSED v0.18.48, measured, kept**: sampling on
    showed no measurable penalty for a pool that keeps up (a 32 GiB archive cold at 64 CPUs: 6.44 s against `--cpu-only`
    6.64; s 0.000 and a bound of 0.20 s in every window), and declining at the settled window misses a pool
    that falls behind later in the budget (a cold head and a cached tail; Codex review).
    (f) ~~**the exit after an engaged run**~~ **CLOSED v0.18.48, measured**: CUDA's atexit costs 1-2 ms; the
    0.15 s (one card) to 0.34 s (two) is the kernel's teardown after `exit_group`.  Explicit resets measured
    worse (two cards: 0.34-0.39 s serial or 0.26-0.33 parallel, plus 0.16-0.23 still at exit, against 0.36
    left to the kernel).  It is part of (a)'s price.
    (g) ~~**the last GPU batch's D2H**~~ **FIXED v0.18.48**: fresh output buffers faulted in because nothing
    woke the writer for a GPU frame once the CPU pool had finished; push_to_slot now wakes it for the frame
    it waits on.  --gpu-only decode, whose writer had only batch ends to wake it, gained 12-20%.

43. **The staged compress default against hybrid on two cards: MEASURED v0.18.49, default kept.**
    AUTO_STAGE_MAX_CPUS_COMPRESS (4) was measured against a hybrid that started every card.  The grid with
    one or two cards, 24 GiB on the 8-H100 server: staging wins at 2 CPUs cached and cold (7.6-7.9 s against
    7.7-12.4) and cold at 3 (7.5 against 8.5-9.3); the better of one or two cards wins cached at 3-4 CPUs
    (6.1-6.8 against 7.3, 7-17%: the staged path reads O_DIRECT and forgoes the page cache); cold at 4, one
    card ties staging (7.28-7.51 against 7.34-7.39) and two lose (7.81-8.09).  Neither residency alone (it
    loses at 2 CPUs) nor a moved CPU threshold (fitted to this server) is a general rule, and the staging
    rule already hands the crossover to `--adapt`'s budget prior, which measures both arms per machine
    (Codex agreed).  Open only for a sensed rule; a one-card host is the case staging was built for.

44. **A hybrid --tar compress loses to --cpu-only at 8 CPUs, on both card counts tried.**  MOSTLY FIXED v0.18.51-53; two cards through --no-mmap at 8 CPUs left (42a)
    (three defects, below); the engaged 8-CPU loss that is left belongs to 42a.  Found in v0.18.50's
    pre-tag round trips: the device rule leaves --tar alone (`!opt.tar_mode`), so every card starts, but the count
    is not the sole cause -- two cards improve on eight and still lose.  Two 13 GB base64 files as one --tar archive, 8 CPUs, cached, wall s, two rounds: `--cpu-only`
    5.89-6.07, two cards 7.86-8.57, every card (8) 8.57-9.44, the cards taking ~480-500 of ~1,600 frames; v0.18.42
    the same (8.70-9.28).  A plain hybrid compress of a 24 GiB base64 file at 8 CPUs wins (4.5-4.6 against
    5.0 s), so the --tar producer or sink is the first suspect (a hypothesis, not measured).  Then decide whether --tar takes the device rule's two-card ceiling.
    **The Gen3 workstation (two 2080 Ti, 24 CPUs), 2026-11-13, v0.18.50, the same two files, cached, to /dev/null, x3:**
    at 8 CPUs the hybrid engages (2 workers online) and TIES `--cpu-only` (8.49-8.81 against 8.83-8.85; v0.18.42
    8.50-8.94) -- this host's CPU path is slower, so the loss does not reproduce.  At 24 CPUs the bringup sample
    DECLINES ("CPU pool will finish before GPU init could") and the run is still 11-12% slower: 4.73-4.78 against
    4.21-4.27, peak RSS 5.8-6.7 GiB against 2.1-2.2 (v0.18.42 4.49-4.73, the same shape).  Two controls narrow it:
    the SAME default --tar run with `CUDA_VISIBLE_DEVICES=` (hybrid path, same sample, same decline, the -vv logs
    identical but for timings) ties `--cpu-only` (4.22-4.25) at its RSS; and a PLAIN compress of a cached 32 GiB file
    at 24 CPUs, declined at the same point (~405 ms, 3.2-3.8 s remaining), ties too (4.19-4.22 against 4.19-4.26).  So
    a declined --tar compress pays for the background CUDA bringup that a plain one does not.  The extra memory is
    anonymous (VmPin 0), grows through the run, +9 threads.  Mechanism NOT found -- the next step is to find what in the
    --tar producer or sink grows while CUDA is initializing, not to change the device rule.
    **v0.18.51, 8-H100 server (four of the eight cards another user's), MECHANISM FOUND -- three defects, all fixed:**
    (1) The compress input queue's byte cap counted the PROVISIONAL card count's streams at the tuner's 256-frame
    ceiling from the first frame (two cards: 4,120 half-frame slots, 32 GiB).  A reader that copies into owned frames
    -- the --tar assembler always, --no-mmap's and the cold pread readers, a pipe -- filled it beside a CPU pool whose
    GPUs the sample then declined; an mmap reader queues zero-byte views, so a plain file never showed it.  The empty
    mask above is a provisional count of 0, which is why that control tied.  A 12 GiB file as an archive, 8 CPUs,
    declining: 2.88-3.42 s and 4.6-6.3 GiB against --cpu-only's 2.56-2.60 and 0.7-0.8; now 2.56-2.58 and 0.76.  The
    cap starts at compress_cpu_mt's and grows with the throttle when a GPU joins (v0.18.30's rule for the throttle,
    v0.18.44's for decode's queue).  (2) The --tar assembler, bounded by that cap, never declared itself a bounded
    producer, so the AUTO queue floor locked the CPU pool out once the cards came online (cpu_taken=0 at a floor of
    256); it now declares the cap before any GPU registers.  (3) --tar took no device rule; a hybrid --tar compress now
    takes the two-card ceiling (no size needed), and no longer ranks the cards on the main thread at startup (~80 ms
    on every run, GPU or not): that list was for the -d/-t decode pool.  Two 12 GiB files, cached, x3: 6 CPUs
    --cpu-only 6.99-7.01, v0.18.51 6.25-6.31 (wins), v0.18.42 9.10-9.47; 8 CPUs 5.06-5.07 / 5.27-5.70 / 8.29-8.65;
    12-24 CPUs declined, at --cpu-only's time and memory.
    **Left, for 42a: the engaged run at 8 CPUs still loses 4-12%.**  Not the queue: an engaged queue of 70, 134, 268
    or 2,060 frames gave 5.4-6.1 s and 10-12 s of kernel time each, against --cpu-only's 4 s.  The same plain file
    through --no-mmap's reader loses the same way (5.65-5.68 against 5.08) where the mmap reader wins (4.46-4.70): the
    GPU path's host copies beside a reader that copies cost more CPU than 8 CPUs have spare (each card's stream ran
    1.2-1.5 GiB/s), and the 4.0 s guard (the sample engaged at 4.7 s remaining) does not price that.  A measured
    hybrid price (42a) should be keyed by reader path -- copying or mmap -- as well as the CPU allowance.
    **v0.18.52: that explanation was wrong -- it was page faults** (CHANGELOG v0.18.52).  glibc deleted each thread
    arena's 64 MiB heap as it emptied, so frames freed on another thread were faulted in afresh: --tar engaged 2.0M
    faults and 11.5 s of kernel time against --cpu-only's 0.65M and 6.7.  MALLOC_ARENA_MAX=1 with glibc's huge pages
    turned the loss into a win on every reader path (--tar 4.61-4.64 s against 4.79-4.84; mmap 3.83-3.92 against
    4.80-4.84), which is why the queue depth above changed nothing: every frame was fresh at any depth.  Fixed with a
    recycler (FrameMem, plain pages: huge pages stall on compaction here when memory is mostly page cache) and a GPU
    drain whose buffers no longer double: --tar 1.10M faults, 3.8 GiB (6.5 on v0.18.51).  The pooled reader (--no-mmap,
    a cold input) also stopped reading ahead into a GPU window that was never opened.  **Left:** (1) DONE, the wall clock on
    a near-quiet server (CHANGELOG v0.18.52): engaged --tar is within 1% of --cpu-only, 4.94-5.01 s against 4.91-4.94
    (v0.18.51 5.13-5.27); engaged --no-mmap still trails it, 5.17-5.25 against 5.04-5.13 (v0.18.51 5.34-5.62); (2) MEASURED,
    NOT A LEVER (v0.18.53): the ENGAGED pooled reader's window.  The v0.18.52 numbers for a 134-buffer window were
    taken under another user's 256-CPU job; on a quiet server the readers touched ~353 of the 1,126 buffers, and
    held to 300-640 they touched 300-358 with no wall difference outside the noise -- at 8 CPUs they never get that
    far ahead; (3) huge pages for FrameMem only behind a test that predicts compaction stalls (none known: free 2 MiB
    blocks did not).
    **v0.18.53: why --no-mmap still trailed** (CHANGELOG v0.18.53): ahead by its own clock (4.92 s against 5.17), it
    lost it after the last frame, to serial work -- the pooled reader's buffers freed in one munmap (0.58-0.60 s
    against --cpu-only's 0.34-0.38), FrameMem's cache (~0.2 s) and CUDA's teardown (~0.3 s) at exit.  Freeing does
    not parallelize (~0.09 s a GiB on one node, any thread count), so a reclaimer thread now frees while the workers
    finish: --no-mmap --cpu-only 5.12 -> 4.85 s, two cards 5.33 -> 5.07.  **Left (42a): two cards through --no-mmap
    at 8 CPUs, 4.5% behind**, the cards taking a quarter of the frames from ~2.9 s of a 5 s run and paying CUDA's
    start, ~1M first-touch faults and its exit.  The guard cannot price it from what it measures today: --no-mmap
    engaged wins 18% at 6 CPUs (sampled 6.2-7.4 s remaining) and loses 4.5% at 8 (4.2-5.8 s), and mmap wins 10% at
    8 (4.16-4.52 s), so neither a uniform nor a copying-reader increase is safe without a measured hybrid price.
    **v0.18.54: on a long input the engaged loss was the batch tuner** (CHANGELOG v0.18.54).  A 97 GiB --no-mmap
    run at 8 CPUs swung 13.9-15.8 s on page faults: runs whose tuner doubled to 128 (2 GiB, 1.1-2.3 s a batch on
    shared cards) held 859-1,156 frames behind the in-order writer, 23-26 GiB.  Compress now pays decompress's cost
    gate for a size never run (15.11 -> 14.11 s; --tar 16.03 -> 14.97).  Still open: the frames held scale with the
    whole frame rate times the batch latency, which the tuner does not price -- a long enough input still pays one
    trial -- and FrameMem's plain pages (huge pages need a compaction-stall predictor; none known).
    **v0.18.55: Left (2) above reversed, measured** (CHANGELOG v0.18.55): with the tuner steady, the engaged pooled
    reader's flat 1,024-buffer GPU window cost 2-4% (24 GiB at 8 CPUs 4.85 -> 4.70 s, now ahead of --cpu-only; 97 GiB
    13.77 -> 13.49).  An engaged hybrid now opens its workers and readers plus a batch per stream and one more;
    --gpu-only keeps the whole pool (held to a hybrid's lead, two cards lost 42%).  Not done: a window that follows the
    tuner's live proposals (sized here from the start; a run whose cards grow to 128 is the case to measure).
    **v0.18.56: the --tar tie at 24 GiB was mostly the fixture, then the zero fill** (CHANGELOG v0.18.56): the two-file
    tree's files cost 1.5-2.2x plain.b64's kernel time to read from CPU 0 (one of them cached on the other socket; why
    the local one costs more is not measured); on a hard link of plain.b64 engaged --tar wins ~5% like --no-mmap.
    Then every tar chunk was zero-filled before its preads overwrote it (user time 30.1 -> 28.3 s per 24 GiB without
    it, the same binary); a chunk of one member's data is now read into an unfilled block: 24 GiB at 8 CPUs
    --cpu-only 4.96 -> 4.82 s, two cards 4.72 -> 4.51; 97 GiB two cards 14.66 -> 13.66.  Compare reader paths on one
    inode (a hard link), not on two fixtures.
45. **A default -d --tar extract of few members decoded on few threads.**  FIXED v0.18.59 for the parallel
    extract, v0.18.60 for one large member (c), and v0.18.61 for a thread limit (e); the GPU half of the question is measured and open.  Asked as "price the -d --tar decode" (42a(7)):
    8-H100 server, cached base64 archives of 16 MiB frames, node-1 CPUs, two idle cards, x3 rotated.
    **GPUs lose on both extract routes.**  The parallel extract (an indexed archive of two or more members)
    starts GPUs only under --adapt: to /dev/shm, forced engagement was the slowest arm at 4-12 CPUs (two 12 GiB
    members: 12.2-12.6 s at 4 CPUs against --adapt --cpu-only 10.6-11.1, 9.0-10.1 against 6.6-6.9 at 12), and
    --adapt's lazy 4.0 s test engaged 11 of 12 runs, losing up to 1.5 s (the 64-frame GPU batches block the
    partitions' in-order reads: the head-of-line item in the table below).  Every other -d --tar (one member, -O,
    --keep-going, a foreign archive) runs the ordinary hybrid decode into the serial tar parser, which caps it at
    ~2.2 GiB/s whatever the CPUs (a 24 GiB member: 10.3-11.7 s at 4-12 CPUs): engaging lost 0.9-1.7 s at every
    count, and the default engaged at 4-8 CPUs, because the decoders block on the parser, the reader's backlog
    grows, and the sampler reads that as a slow pool.  (a) ~~a sink-paced decline -- the sampler should see
    its decoders wait on the FrameSink, on any host, rather than a calibrated price that says never~~ **DONE
    v0.18.68**: the sampler caps what a GPU could save by the OUTPUT's pace (gpu_sink_headroom: rem / P - rem /
    C, the CPU pool's output per second of its CPU time against the writer's or the parser's), decode and
    compress, and a pipe declines on the ratio alone; (b) ~~retire or fix --adapt's lazy GPU decoders in the
    extract pool~~ **DONE v0.18.68**: they start only while the extract runs at 80% or more of what its CPU
    decoders could make, then keep-or-revert measures the extract with them against before, retires them under
    1.10x, and files the verdict per CPU allowance and output in the --adapt profile (20 runs before a "no gain"
    is measured again).  At 97 GiB the extract is writer-bound on this host and the cards' path costs the
    writers CPU, so they lose at 8 and tie at 4 CPUs; a host whose cards out-decode its CPUs keeps them.  Left:
    the pool's GPU path itself (pageable copies, a fresh buffer a frame) is costlier than the plain decode's.
    **The fix: the decode pool by default where the partitions cannot spread the decode.**  Inline, each
    partition decodes its own frames, and partitions end on member boundaries, so two 12 GiB members extracted
    in 11.4-11.8 s at 4-64 CPUs and one 24 GiB member among 47 small ones in 21.9-22.2 s.  --adapt's pool
    (v0.15.20, opt-in) had the answer: GZSTD_FORCE_POOL took 8.1-8.5 s and 8.2-9.4 at 4-64 CPUs to NVMe.  The pool
    goes on when the threads inline decodes on (whole-frame work over the largest partition's, boundary frames
    counted twice as they are decoded) are fewer by a quarter than the pool could run after its frame and memory
    limits, fully provisioned (the contraction controller was slower in every cell).  The automatic allowance
    takes at most 8 decoders, because 62 finished no sooner than 8 and held 7.9 GiB against 4.2; an explicit -T N
    or -T0 takes its own allowance (review).  Kept inline, measured: 48 x 512 MiB and /usr (817K entries), where
    inline already has 10-16 even partitions and the pool tied at 4-24 CPUs and lost 1-10% at 64; random bytes
    (the pool lost 6-12%; --adapt's trivial-decode rule).  Its frames take their own quarter of the memory left,
    as --adapt's pool has since v0.18.31, a slot counting the largest compressed frame (a stored frame is larger
    than its decoded one); under real cgroup limits the pool ran 7.44 s at 1 GiB and 11.42 at 512 MiB against
    inline's 23.50 and 27.17, where sharing the partitions' quarter (the review's first proposal) gave 12.56 and
    27.97.  A pool thread that cannot start (a PID limit, no memory) leaves the extract inline.
    **Still open:** (c) ~~a ONE-member archive never reaches the parallel extract~~ **DONE v0.18.60** (below);
    (d) ~~the partitioner gives a leading directory entry a partition of its own~~ **DONE v0.18.60**: each cut is
    the candidate nearest its target, not the last one below it;
    (e) ~~under a tight task limit a default -d --tar ABORTS~~ **DONE v0.18.61**: every thread the extractor itself
    starts now has a fallback (the plain decoder feeding a serial walk is 46's).  The writers that start are the pool, and with none the parse threads write their own
    files; the parse threads that start take the partitions in archive order (a continuation of the cut member
    waits only on an earlier head), and with none the calling thread parses them all; --adapt's and the forced
    decode pool fall back to inline decode as the default one did, and their controller is optional;
    seek-extract's decoders likewise, and the thread that parses its stream exits 1 cleanly where even it cannot
    start.  The parse threads claim the allowance first (gated until the writers and the pool are up): with the
    writers first, TasksMax=18 started 16 writers and one parse thread, 22.6 s against 7.2 unlimited on 8 x 3 GiB;
    parse threads first, 8.6 s at 18, 7.3 at 12, 8.4 at 6.  Before: abort at 18, 12, 8, 6 and 3 on the full
    extract, and on seek-extract.  GZSTD_DEBUG_EXTRACT_THREADS=N fails every start after the first N, for the
    suite.  Under --adapt its pool, started before the parse threads, still takes the allowance first; (f) the automatic 8 is this host's (NVMe and
    tmpfs sinks, July's soak too): a slow-core, fast-sink host could want more.  The review's sketch of a measured
    alternative: the committed-write counters, decoder timing, and one bounded concurrency probe when the writers
    lack decoded input, kept only when end-to-end throughput improves and tried only while enough work remains
    -- never reading backlog behind a blocked parser as a slow pool; not free (settling, thread startup), so
    measure before replacing the constant; the 1.25 margin and 0.90 ratio are heuristics, not guarantees; (g) ~~an
    explicit --gpu-only or --hybrid never reaches the extract pool's GPU decoders~~ **DONE v0.18.66** (CHANGELOG
    has the table): --gpu-only and --cpu-share X under 1 route the eligible frames of the parallel extract AND of
    a seek through the pool's GPU streams (tarx::TarDecodePool, the pool lifted out of run_parallel), with the
    failure, memory, device-count and tuning rules of the design settled with Codex first; --cpu-share 1 starts
    no GPU on any route.  The default and --hybrid stay on the CPUs here, said at -v for a typed --hybrid: a
    measured engagement for them is (a)'s sink-paced decline, still open, as is (b).  Left by its review, neither
    a defect: a deterministic harness for a GPU worker returning late after its pool is gone (Codex's design:
    a retained gate after the Init hook, the pool destroyed in an inner scope, the park acknowledged, under
    ASan; the ownership boundary itself was reviewed and fixed), and the peak memory of several workers'
    reclaims at once (the fit reserves one batch's copy).
    **v0.18.60: a member over half the stream is cut across partitions (c).**  The premise was wrong: the serial
    parser was not what held one member (dispatch-blocked 96% at 64 CPUs, the writers 97% busy).  Measured on the
    8-H100 server, cached 26 GB of base64 in 16 MiB frames to NVMe: the serial walk 9.8-10.1 s at 4 CPUs and
    8.2-8.5 at 64; one partition fed by the decode pool 8.5-9.1 and 7.5-8.4; cut into 3 or 16 partitions 8.1-8.2
    and 7.9-8.0, at a peak RSS of 1-5 GB against 17-19 (the serial walk maps the archive).  The cut is on the
    writers' part grid, so each part is the job one partition would queue.  The partition holding the header
    checks it against the index, creates the file in archive order and publishes it; the partitions continuing
    the member wait for that before they read a frame, so that partition parses at most one part window before
    the header (else a cut moves to the header).  Two designs measured and dropped on the way: the head met the
    header at the end of a long slice and the partitions ran nearly in turn (48 x 512 MiB 7.8 -> 21.7 s); the
    file created before any partition started replaced an existing file before its header was read (Codex).
    Only a member over half the stream is cut (two 12 GiB halves cut lost up to 3%; 48 x 512 MiB and /usr tied),
    and never in a trivial-decode archive (8 GiB of random bytes cut: 2.89-3.15 s against 2.54-2.81 at 64 CPUs);
    one member among 47 small ones runs 9.18-9.38 -> 8.45-8.77 s at 4 CPUs but 8.00-8.08 -> 8.16-8.26 at 64.
    (j) ~~PRE-EXISTING, raised by the review: the parallel extract may create a file before another partition
    processes its parent's directory entry, so a destination directory that already exists without owner write
    (which make_dir would widen) can refuse the file; v0.18.59's partitions of a [d/] [d/big] archive race the
    same way.~~ **FIXED v0.18.63**, and wider than found: a file or symlink where the archive has a directory
    raced too (5 of 6 runs failed), and re-extracting an archive that stores a read-only directory failed 4
    of 4.  The plan's directories are readied before the partitions start, reversibly (Extractor::prepare_dirs).  **What binds one large file now is its writes**: 16 threads writing 24 GiB into
    /dev/shm ran 2.55 GiB/s into one file and 29 into sixteen (the kernel serialises buffered writes to one
    inode), and O_DIRECT to this NVMe ~3.1 GiB/s either way (the drive).  So a fast buffered sink holds one big
    member to ~2.5 GiB/s whatever the extractor does: 24 GiB to /dev/shm took 9.6-10.7 s as one file and 3.0 as
    eight.  Open: (h) writing one file faster than its inode lock allows on a buffered sink -- mmap'd writes
    avoid the lock but turn ENOSPC into SIGBUS, so not that; nothing else found.  (i) ~~--xattrs restores no
    user.* attribute on a READ-ONLY regular file for a non-root extractor~~ **DONE v0.18.61**, and wider than
    found: a 0555 directory lost its attributes too, and so did sparse files; and a ROOT extract restored every
    setuid file without its bit, because the chown came after the chmod and the kernel clears S_ISUID on any
    chown, even to the ids the file has.  set_meta_fd now restores the owner, then the xattrs (a mode without
    owner write lifted by 0200 for them), then the mode, the times, and the access ACL last.

46. ~~**A thread that cannot start, outside -d --tar (found v0.18.61).**~~ **FIXED v0.18.62** (below the
    record of what was found).  Under a PID or task limit (systemd
    TasksMax, a container's pids.max) a thread start fails with EAGAIN.  v0.18.61 gave the -d --tar extract a
    fallback for each of its threads (45e); elsewhere, measured with systemd-run --user -p TasksMax=N on a
    305 MiB archive of 8 members at 64 CPUs:
    - **Aborts** ("terminate called without an active exception", exit 134): --tar compress at 12 and 6;
      a plain compress at 6.
    - **A wrong error**: a plain compress at 12 exits 4 (a data error) with "ZSTD error: Allocation error : not
      enough memory": libzstd could not start its own workers inside a frame.
    - **Clean errors, no fallback** (exit 1, "Resource temporarily unavailable" or "cannot start parallel
      decompress reader threads"): plain -d and -t at 12 and 6; -d --tar of a piped archive at 12, 6 and 3,
      and at -T 1 (the serial walk's decompress feed) at 6 and 3.  The decoders and readers that did start could carry
      the run, as the extract's now do.
    The pattern that fixed 45e applies: a vector of threads that started is joined, never unwound; an optional
    thread is skipped; an essential one runs on the calling thread or ends in a clean error.
    **v0.18.62:** every thread start outside the extractor that had no handling goes through gz_try_thread /
    gz_try_pool (never a throw; DirectWriter's drain, the reclaimer, the CPU rescue pool and a GPU worker's
    drain already had theirs).  The writer starts first (essential: a clean exit 1), the pools run on the workers that start, the
    progress bar, the scheduler's tick, the stall guards, the supervisors, the --adapt governor, the NVML pump
    and the GPU monitor are optional, and what has no thread runs inline: the write pool, the read-ahead, both
    verifiers, the decode readers (the caller's single reader), the --tar assembler (this thread pushes, or reads
    and pushes every chunk in order), refused GDS issue and checksum stripes.  A GPU worker that cannot start is a
    device whose bringup failed (skipped); a deferred bringup that cannot start leaves the GPUs out.  zstd's own
    workers that cannot start are retried without them (frames, the single-stream path, --sliding-window, a
    --patch-from prefix referenced again).  Measured, 64 CPUs, systemd TasksMax: every operation completes from 6
    (GPU build) / 5 (CPU-only) up, and at less ends in a clean error naming the refused thread; a compress at 40
    exited 4 and every --tar create aborted at every limit tried.  Test hook GZSTD_DEBUG_THREADS=N.

47. ~~**FIFOs and device nodes come back with the umask applied, and as root keep the extractor's owner (found
    v0.18.61).**~~ **FIXED v0.18.62**: make_special restores the owner (root), then the exact mode, through an
    O_PATH handle on the node (fchownat AT_EMPTY_PATH, chmod via /proc/self/fd).  make_special passes the stored mode to mknodat, which the umask filters, and nothing chmods or
    chowns it afterwards (a regular file's mode is set exactly by fchmod): a FIFO stored 0666 extracts as 0664
    under umask 002.  GNU tar restores both.  A FIFO or device node cannot be opened for an fd (a FIFO would
    block), so it wants fchmodat and fchownat through the parent fd, as symlinks' owner already is -- owner
    first, as for regular files.

48. ~~**--adapt explores the same GPU count again when the run is too short to rate it (found v0.18.67).**~~ **FIXED
    v0.18.68**: a run whose cards were busy under 2 s files its bytes per busy second as the count's FLOOR
    (gpu_devices_N_gibs_floor), the count counts as measured and predicts from it (pessimistically), a rate replaces
    it, and an input that would keep the count busy 4 s at its floor explores it again; a run under the 3 s save
    floor that explored a count saves that much too.  Measured, two H100s, 12 GiB --adapt --gpu-only on a fresh
    profile: 2 cards busy 1.79 s (floor 6.72 GiB/s), then 1 card explored (4.06, rated), then 2 chosen from the
    floor (3.62 s against 4.13); a 24 GiB run then rated 2 cards at 8.0-8.25 GiB/s, so the floor read 84-86% of
    the rate.  A --gpu-only
    run of 8 GiB or more that explores a count saves no rate if it ends under the 3 s save floor, or its GPUs are
    busy for under 2 s (GPUC_RATE_MIN_S), so the next run explores that count again: 12 GiB on four H100s did, five
    runs of five.  Healthy hosts too; it starts with every listed card, so it keeps paying for all of them.
    Skipping a count whose run was too short is NOT the fix: it would leave the slower counts, which can be
    rated, and choose them over a faster one that cannot.  Needs measurements with every card working: whether a
    short run's wall time can stand in for its rate, or the 8 GiB floor should rise.

49. **Found while measuring v0.18.68 (8-H100 server, 4 node-1 CPUs, two idle cards).  (b) MEASURED and (d)
    FIXED in v0.18.69; (a) FIXED in v0.18.70; (c) characterized.**
    (a) **FIXED (v0.18.70): the cost was the --tar sink's depth, not the sample's read-ahead.**  49(a) had a
    declined 4-CPU -d --tar -O of one member into a /dev/shm file at 12.44-12.54 s and 8.3-9.1 GB peak RSS
    against --cpu-only's 12.02-12.03 s and 1.8 GB, and charged it to the sample's queue (eight cards' batches,
    2,051 frames, v0.18.48).  Declining at once, with nothing read ahead, cost the same: the FrameSink before the
    tar parser held a GPU's 4 GiB for every run not --cpu-only, and behind a parser slower than the pool it
    stays full all run, every frame pinning a decoder's buffer (1.4-1.5M minor faults against 0.5M).  Every sink
    now starts at --cpu-only's 256 MiB and deepens when GPU decoders come online: a declined default 10.37-10.50 s
    against --cpu-only's 10.42-10.47 (the CPU-only build: 10.79-10.88 -> 10.41-10.43); engaged runs unchanged.
    The read-ahead itself is kept: bounded by the queue's byte cap (RAM / 8), released at the decline, it costs
    transient RSS (4-5 GiB peak against 1.5-1.8) and no time (a plain decode 9.57-9.75 s against 9.63-9.68).
    Found beside it and fixed too: the output bound timed the parser in busy wall time against the pool's CPU
    time, so its waits for a CPU read as work -- 11 of 40 -O /dev/null extracts at 4 CPUs declined (7.1 s
    against 4.5-4.8 engaged); the busy time now leaves them out (40 of 40 engage).
    (b) **MEASURED (v0.18.69): the copies were never the cost.**  The extract pool's GPU path at steady state
    runs at the writer-bound rate of the CPU pool (2.3-2.4 GiB/s against 2.5, 24 GiB into /dev/shm), and its
    host cost is ~0.3 CPU-s a GiB against ~0.85 for a CPU decoder.  A four-slot pinned ring each way changed
    neither the run nor the streams' CPU, and pinning it slowed each card's start (481-597 -> 560-819 ms):
    built and dropped.  Kept: the content checksum hashed on the device (as the streaming decompressor does),
    stream-ordered metadata copies and parked waits (6.65-6.94 ms a frame against 7.38-7.45; the streams'
    CPU 0.5-0.9 s less; the run the same).  What the eager streams lose (13.4-14.2 s against 9.7-10.4) is the
    eager start's synchronous wait for CUDA and ranking (~3 s; --adapt's lazy start does not wait), the frame
    budget's growth from 6 to 134 (the CPU pool alone at 134: 11.0-11.7 s, minor faults 0.55M -> 1.25M), and
    writers whose kernel time rises ~2 s each while GPU frames flow (not the copies, bursts, spinning, DMA from
    another process, NUMA, one file's lock, cache temperature, a CUDA context or a memory cgroup; no kernel
    profiler on the host).  --adapt's keep-or-revert (45b) retires such streams per host.
    (c) **CHARACTERIZED: the driver, now and then.**  24 engaged 4-CPU compresses to /dev/null: 22 ended
    0.20-0.28 s after their last GPU batch and exited 0.28-0.52 s after their last line; two took 1.15 and
    1.68 s to free their buffers (one also 2.2 s to exit), one of them after a 2.6 s context creation per
    card against 0.3.  The steady ~0.35 s exit is the kernel's context teardown: leaving by _Exit did not
    shorten it.  Skipping the buffer release before exit removed the slow tails in 12 runs of 12, but a run
    of several inputs frees and reallocates between them, so it would need a last-input signal on every GPU
    path; not taken for a stall the host's driver makes about one run in twelve (the host was also running
    an unattended upgrade with a DKMS hook throughout).
    (d) **FIXED (v0.18.69): an O_DIRECT output's pace is its drain thread's.**  DirectWriter's write() copies
    into one of four buffers that a thread of its own drains, so until they fill the bringup sample timed the
    writer at memcpy speed: a compress into one /dev/shm file at 4 CPUs read 3.6-17 GiB/s at 0.25-0.41 s while
    the drain wrote 2.1, and engaged cards that lost 1.0-1.3 s (11.5-11.8 s against --cpu-only's 10.5).  The
    drain now counts its bytes beside its time (both under one lock, read together) and the sample takes the
    slowest of the three paces; a sparse output, whose holes the drain never writes, leaves the drain's out: 6 runs of 6
    decline at 10.43-10.58 s; to /dev/null the cards still engage (5.8-6.2 s); into an NVMe file they still
    engage and win (8.66-8.72 against 10.12-10.18).  No keep-or-revert was needed: the decision was right
    once its input was.
    **v0.19.2, our own decoder: the extract pool's GPU path still loses, by a near-constant ~7 s** (8-H100
    server, node-0 CPUs, idle cards, the cached 97 GiB four-member archive into /dev/shm, three rotated rounds,
    wall s): 8 CPUs --cpu-only 20.0-20.1, --gpu-only 27.3-28.4, the eager GZSTD_POOL_GPU start 27.0-29.4,
    --adapt 20.5-21.3 (declined: no GPU frame, right); 16 CPUs 14.0-14.2 / 21.6-21.7 / 20.9-21.6 / 14.4-15.0.
    The same loss at both CPU counts points at fixed costs, not the decoder (which v0.18.75 made 1.8-2.6x
    faster): the pool starts all eight cards, by the same one-per-8-GiB rule the plain --gpu-only decode
    takes, and its GPU decoder (PoolGpuDecoder) already writes into registered output slots but has no
    copy-back pipeline.  Next: the card count, then the output path; measure each.
    **v0.19.3: the card count was one cause, the output path not the other.**  Two cards at most (the
    --gpu-only rule's new ceiling), counted before CUDA starts, took the 8-CPU extract from 27.0-28.4 to
    21.5-23.0.  The rest of the gap was the partitions' greedy prefetch (each took every free permit, so
    the files drifted up to 6 GiB apart and the last two finished alone), which cost the CPU pool too:
    with each partition held to its share, --cpu-only 13.6-14.1 -> 11.2-11.7 at 32 CPUs.  Two streams a
    card, the cards' NUMA node and the GPU batch each measured no difference.  Open: --gpu-only at 32
    CPUs (14.5-17.1 on a quiet box, against the default's 10.5-12.8), whose 2-3 s spread is its own --
    it holds on the same cards, on cards beside the CPUs and across the sockets alike; and its ~1.65 s
    start (first bytes at 1.85 s against 0.21), which --gpu-only cannot overlap with CPU decoding.
    The fixture is base64, cheap for the CPU to decode: try one that is not before calling it a loss.

50. **The CPU compress pool past 96 workers: what v0.18.71 left.**  v0.18.71 lets --adapt open an automatic CPU
    compress pool past its 96 workers a step at a time, each kept on a 10% capacity gain timed on the same frames
    (level 19 on 128 cores: 120 s -> 72 s from the second run).  Open:
    (a) ~~**A hybrid compress's CPU pool is not gated.**~~  DONE v0.18.72, by the other route: measured, a bigger
    hybrid pool is WORSE at -19 (-T254 15.7-17.1 s against 11.7-14.3 at 96, 8 GiB of /usr, 8 H100s): more workers
    take more slow frames, and the CPU had taken 132 before the first GPU batch.  The GPUs' frames are about -3's
    (the GPU encoder's one fixed level: nvCOMP's, and from v0.18.74 gzstd's own at the same level), so hybrid gives a level above 3 neither its ratio nor GPU speed.  The owner chose:
    a level named above 3 with no backend is --cpu-only (option A of three; B, a GPU backup copy of the CPU's
    in-flight frames with cancellation, was not taken).  What would change this: a GPU encoder at zstd's levels
    (the GPU-encoder idea), which no library offers.  **That landed in v0.19.4 (ROADMAP 51):** the GPUs now
    compress -4 to -22 at the level named, and win -16 to -19 by 1.5-2.5 times at a ratio within 0.5% (a
    cached 4 GiB tar on 8 H100s).  **DECIDED 2026-12-17 (the owner): -4 to -19 are hybrid by default again
    (v0.19.4)**, and the same day, once the GPU parse took --ultra's own window (52(a)), **--ultra -20 to -22
    too** -- with the regular-data gap (52(g)) known and accepted.  Only a libzstd older than 1.5.0, where the
    GPUs write -3's frames, keeps a named level on the CPUs.  At 4-15 hybrid's
    own bringup sample decides, -3's rules; from -16 the size rule of a default compress asks the gate's
    question of the whole job (gz_lv_size_call), and a pipe waits for its first frame before it starts a card.
    (v0.19.11: the gate from -13, and below it the sampler weighs the level's own price; 52(c), (d).)
    (b) **A first run learns slowly at high levels.**  A step's timings take about three frames' time (eight
    copies before, then each again and a new worker's), ~15 s a step at level 19, so a 90 s first run ended with
    its last step still timing, and the next run finished the climb.  Shorter copies (a slice of a frame) would
    time faster but measure a different working set.
    (c) **Level 12 swings 20% run to run at any count** (16.7-20.0 s at 96 workers) on a quiet host; the cause was
    not found.  The same-bytes timing sees through it; wall-clock comparisons at that level need many runs.
    (d) **The decompression cap stays at 96** (its kernel-time collapse above it was the reason for the cap); not
    revisited.

51. **EVERY ZSTD LEVEL ON THE GPUs, SLOWER OR NOT -- THEN MAKE THEM FAST (the owner's goal, 2026-12-16).**  Today
    the GPU encoder (gzenc.cu, v0.18.74) has one fixed policy, within 0.2-1.6% of zstd -3's ratio, so 50(a) sends
    any level above 3 to the CPUs and a forced --hybrid or --gpu-only fills the archive with -3's frames.  The
    goal is the whole range on the cards: --fast=N, -1 to -19, and --ultra -20 to -22, each at its own level's
    ratio, built first even where the CPUs beat it, so that each can then be optimized against a working
    baseline rather than argued about in advance.  What zstd 1.6.0 itself runs for a 16 MiB frame (its
    parameters, from ZSTD_getCParams; wlog = window, slog = search depth, tlen = target length):
    | levels | strategy | wlog | search | on the GPUs (v0.19.4) |
    |---|---|---|---|---|
    | --fast=N, 1, 2 | fast | 19-20 | 1 | gzenc's one policy: -3's ratio, at least as small as asked |
    | 3 | dfast | 21 | 1 | gzenc |
    | 4 | dfast | 21 | 1 | gzlv lazy family |
    | 5 | greedy | 21 | slog 3, tlen 2 | gzlv lazy family |
    | 6, 7 | lazy | 21 | slog 3-4, tlen 4-8 | gzlv lazy family |
    | 8-12 | lazy2 | 21-22 | slog 4-6, tlen 16-32 | gzlv lazy family |
    | 13-15 | btlazy2 | 22 | slog 4-6 | gzlv lazy family |
    | 16, 17 | btopt | 22-23 | tlen 48-64 | gzlv optimal family (k_parse since v0.19.16) |
    | 18 | btultra | 23 | tlen 64 | gzlv optimal family |
    | 19-22 | btultra2 | 23-24 | slog 7-9, tlen 256-999 | gzlv optimal family; 20-22 in 16 MiB frames |
    **DONE v0.19.4 (gzlv.cu), -4 to -22.**  The cards find the matches and parse each frame; the host writes
    it with ZSTD_compressSequences at the level named, so libzstd's own entropy stage and block splitting make
    the frame and every frame decodes with stock zstd.  Two families: the lazy (4-15; E3/E4's candidate walk
    and segment parse) and the optimal (16-22; E9's k=8/k=4/k=3 match finders and a two-pass price DP, which v0.19.16 replaced with k_parse).
    MEASURED, 8-H100 server, a cached 4 GiB tar, size against --cpu-only at the same level: -4 to -12 smaller
    (-6 6.8%, -12 2.8%), -16 0.5% smaller, -19 0.26% larger; time, --cpu-only / --gpu-only / --hybrid: -6
    1.3-1.4 / 3.3-3.4 / 1.1-1.3 s, -12 3.0-3.5 / 3.5-3.6 / 2.9-3.0, -16 7.8-8.1 / 5.4 / 5.2, -19 15.2-15.9 /
    6.1-6.3 / 6.1-6.3.  --ultra -22 on 768 MiB: 3.4-3.8 s against 66.8, 5% larger (its window is the 16 MiB
    frame).  Byte-exact through zstd and gzstd at every level; the bytes do not depend on the card, stream or
    batch.  A card parses ~3 GB/s at -6 (and delivers it, with six streams), 0.5 at -16, 0.38 at -19, 0.29
    at -22: from -16 the cards' kernels are the limit (per 100 MB, -19: match finding 105 ms, DP passes 38 and
    111).  Levels 1, 2 and --fast=N: a search of their own since v0.19.5, and v0.19.20's in shared memory, 11-25 GB/s a card.
    **The cards write the frames too since v0.19.11** (gzlv_encode.h): the host's 4-5 core-seconds a GB of
    entropy coding are gone at every level, for at most 0.05% in size (CHANGELOG).  **Frames of
    regular records too since v0.19.12** (gzlv_rows.h since v0.19.19): the card writes such a frame again from its
    rows and keeps the smaller.  Left: frames under 64 KiB; and ~1% on regular data, libzstd's reuse of a block's
    tables in the next (repeat FSE modes, treeless literals), which the cards do not write.
    **What is left:** (i) ~~the default~~ DONE v0.19.4: -4 to -19 hybrid, 50(a) above; its priors (one core's
    rate a level, a card's, a card's start) are this server's H100s -- per-host pricing, as --adapt's, is
    open, and a slower card (the fleet's 2080 Ti and 1080 Ti) makes the size rule start cards a small input
    does not repay.  **v0.19.22:** --gpu-only's COUNT has figures for cards behind PCIe 3 (gz_slow_card: 1080 Ti
    and V100 measured, 2080 Ti taken for a V100).  Still the H100's there: the default's and --hybrid's counts
    from -4, the size rule and the sampler's price (gz_lv_size_call, gz_lv_engage_price).  Also seen: at -9 a
    third and fourth V100 made 2 to 4 GiB slower (4 GiB 3.21 s on two, 3.57, 4.33), where four 1080 Ti scale;
    not explained (the VRAM each maps, or the six streams a card beside 64 CPUs).  And a pipe takes two cards at
    every level, though from -13 (from -4 on a 1080 Ti) two parse less than most pipes bring; (ii) the optimal family's kernels (before v0.19.16, DP pass 2 was 45% of -16's card
    time, the three radix sorts most of the match finding's 38%; the parse takes more since); (iii) ~~--ultra in its own 32-128 MiB
    frames~~ DONE v0.19.4 (52(a)): -22 4 GiB on four cards 6.3 s at +0.29% against 78 on 128 cores; (iv) CUDA's start-up, ~0.9 s of cuInit (two driver ioctls, measured) plus ~0.15-0.3 s a card,
    serialized in the driver -- the planner starts only the cards an input repays, and --hybrid hides it
    behind the CPUs; (v) ~~**the owner's directive (2026-12-17): the rest of the range, on the cards and
    in hybrid, in every mode**~~ **DONE v0.19.5** (gzenc, Codex Astra: every level within 3% of --cpu-only on
    both 4 GiB tars, each no slower on the card than -3; the CPUs write zstd's negative levels) -- -1 and -2 at their own levels (zstd's fast and dfast strategies), and the
    negative levels, --fast=N (fast with zstd's acceleration), each at its own level's ratio, through
    --gpu-only, --hybrid, --gds-only, --direct-stage and --tar.  Not to be argued away by this server's
    numbers: here a GPU run at -1 to -3 is bound by the host (gzenc -3, one card 7.4 GB/s, eight 9.5), so
    a lighter policy buys no time on THIS box, but a host with slow CPUs and fast cards is the case these
    levels exist for, and an unforeseen one may be too -- build it, then measure.  First the CPUs must have
    the negative levels at all: gzstd clamps --fast=N to level 1 (a warning past 1), and a bare --fast is
    level 1 where zstd's is -1, without a word.  libzstd has had them since 1.3.4, so every library gzstd
    builds against takes them.
    **What exists.**  E9, outside this tree (December 11-14), parses -16 to -19 on the cards: ratio within
    -0.37 to +0.58% of libzstd's at each, and hybrid -19 on eight H100s at 3.85 GB/s, 5.4-5.7 times the CPUs
    alone; its sequence packing is 24-bit and its -19 context 81 MiB a frame in flight.  E10 became gzenc.
    Nothing exists for levels 5-15 (the hash-chain and binary-tree searches, greedy through btlazy2).
    **The bar for each level.**  Every frame decodes with stock zstd (from 1.4.4, as gzenc's do); its ratio is
    within a stated tolerance of the CPU's at that level (byte-identical output is not the goal: a parallel
    parse need not choose zstd's sequences); the bytes do not depend on the card, the stream or the batch;
    and the CPU-rescue path still produces the level asked for.  The default kept 50(a) per level until that
    level was measured faster than the CPUs; v0.19.4 made every level hybrid (above), whose run decides
    whether the cards start; --gpu-only and --hybrid use the GPU's level from the day it lands.
    **--ultra is the hard end.**  Measured (CHANGELOG v0.19.2): in 16 MiB frames --ultra -22 adds 0.5-0.7%
    over -19 (zstd caps the window at the frame, wlog 24 above), and in its own 128 MiB frames 4-9%.  The first
    is cheap on the cards (btultra2 with deeper search); the second needs 32-128 MiB frames, which the
    24-bit packing, the 16 MiB GPU frame limit (GPU_SUBCHUNK_MAX) and the VRAM a frame takes all forbade.
    **Both done in v0.19.4** (52(a)): the window as the frame, -22 +0.44% against the CPUs' 128 MiB frames.
    **Order (proposed):** bring E9 in (-16 to -19, the measured win), make gzenc take --fast=N, 1, 2 and 4
    (perhaps parameters on its policy; not tried), then greedy/lazy/lazy2 (5-12), then btlazy2 (13-15), then --ultra in
    16 MiB frames, then the 128 MiB question.  Each level lands with its ratio and speed against the CPUs in
    the CHANGELOG, slower or not.
    **After --max (v0.19.15, gzdeep.h), open:** (i) ~~several states a position in the cards' own optimal
    parser, -16 to -22~~ DONE v0.19.16 (k_parse: 1 to 8 states, two starts for its prices): 1.2-3.4% smaller on
    system files, below the CPUs' at -16, -19 and -22, in 17-42% more time on one card; (ii) --long on the GPUs at -3 and below, and in separate frames;
    (iii) the last tile's worth of --max: one 4 MiB tile is one thread for 20-30 s, so a run ends on few
    cores.  MEASURED and not worth it: a deeper search (0.004%), short repeats from past 128 MiB (0.004%),
    a 2 GiB window on system files (0.03%, zstd's --max with and without).
    **After v0.19.21** (`--max --gpu-only`, parse_max): the cards' parse is 0.2 to 0.6% larger than --max's on the
    CPUs, and up to half on rows of counters, where gzdeep.h starts a parse from the rows themselves (turns) and the cards
    only replace what gzlv_rows.h finds, after the parse.  Open: the parse to know the rows' price before it keeps one.
    **After v0.19.16, open:** (i) ~~-13 to -15 on the cards (the lazy family) against zstd's btlazy2~~ DONE v0.19.19:
    k_parse at one state, smaller than the CPUs' on all measured; and the whole frame as the window to -19;
    (ii) ~~the pieces of one frame after the first, in what the host writes (--max, --long), with one distance or two~~
    DONE v0.19.18 (oneframe::opening gives such a piece its three); (iii) ~~a CSV with two counters a row on the cards:
    1.3 to 2.1 times zstd's size from -17, and 16-byte structs, 43% at -22~~ DONE v0.19.19, at --max (gzdeep.h, turns)
    and on the cards (gzlv_rows.h): a cell of 16 KiB at a time takes the rows' copies or the parse's, so a frame of mixed
    kinds gains where it has rows.  845 KB to 226 at -19, zstd 430.  Of 40 kinds the worst against zstd is now a log,
    3.1% larger at -16 and 1.5% at -19, then lists of random words, 1.6% at -19.
    Not measured, ruled out: a learned
    dictionary (one frame has its own history, and no decoder without the dictionary could read the file).

52. **AUDIT THE nvCOMP-ERA RULES (the owner, 2026-12-17).**  "The nvCOMP usage may become a curse because we've
    written so many rules around it, it's defined our culture, and suddenly we've been liberated, and now have to
    question all of those choices we made in the nvCOMP constraint era."  nvCOMP was a closed library with one
    fixed level (about -3), a 16 MiB chunk cap and a slow decoder, and gzstd's rules priced the GPUs as nvCOMP
    made them.  Since v0.19.0 the GPU code is gzstd's own (gzenc, gzdec, gzlv), so for each rule whose reason is
    a limit, ask whose limit it is -- physics (PCIe, cuInit) or nvCOMP's -- and measure again.  Inventory,
    2026-12-17 (sites in gzstd.cpp):
    (a) **The 16 MiB GPU frame (GPU_SUBCHUNK_MAX, 21 sites)**: nvCOMP's per-chunk cap (v0.9.21, under
    HAVE_NVCOMP), kept by gzenc, gzdec and gzlv.  It caps --ultra's window at the frame (-22: 5% larger than the
    CPUs' 128 MiB frames, 768 MiB of a /usr tar) and sends frames above 16 MiB to the CPU decoder.  gzlv's own
    limits are real but modest: its DP packs offsets in 24 bits (a window below 16 MiB; a 24-byte entry cost E9
    2-3%), and its VRAM is 64-80 bytes a position: from -16 a 16 MiB frame takes 1.16 GiB (-16, -17) or 1.28
    (-18 up) of its own, beside 1.77 GiB the batch shares (gzlv_device_bytes, MEASURED; at 4-15 0.2 and 0.5).
    Of a frame's: 1 GiB is its match lists, up to 8 candidates a position at 8 bytes each, which the cards find
    for every position at once where libzstd finds them as its parse reaches each; 128 MiB HC3's 3-byte
    matches, 128 MiB the sequences' worst case.  Shared: 1 GiB the k=8 walk's frontier (the same shape), 384
    MiB sort keys and positions and 128 MiB prefixes (the radix sort that stands in for hash chains and binary
    trees), 256 MiB block-split fingerprints, 128 MiB sort scratch.  All of it scales with the frame, so a 128
    MiB frame needs ~24.4 GiB -- an H100's, not a 2080 Ti's -- unless the lists are made a tile at a time, the
    window's source and sort kept whole.  **DONE v0.19.4 for compress (with Codex Astra):** the DP node keeps
    20 bytes with a distance past 2^24 (stored as the repcode it becomes), plan_for takes 128 MiB at 20-22, the
    per-position cost fell 77 bytes (24.4 -> 14.8 GiB at -22, 128 MiB), and a tiled parse makes the lists a tile
    at a time (5.2 GiB in 16 MiB tiles, byte-identical, 1.4-1.7x the parse).  gz_gpu_frame_cap is the one
    question every compress site asks; the frame is --ultra's window on every GPU path.  Still 16 MiB:
    -20..-22 in --chunk-size frames below the window, -1..-19's frames (a larger frame would raise their ratio
    too: measured on the CPUs, -19 in 128 MiB frames with a 16 MiB window 271,283,682 bytes against 16 MiB
    frames' ~276.4M on 768 MiB of a tar -- untried on the cards).  The GPU decoder and the GPU verify take 128 MiB
    since v0.19.11 (f).
    Open: a 2080 Ti / 1080 Ti run of the tiled path (only simulated here, with 9.3 GiB of an H100 free: -22 one
    stream, 7.4 s for 768 MiB); intermediate tiles (24, 48 MiB); a slot sized to a smaller input (a 40 MiB
    input at -22 still sizes 128 MiB slots).
    (b) **The fixed level (GZ_GPU_LEVEL_EQUIV, "the encoder's one policy", 10 sites)**: 50(a) was its child,
    reversed in v0.19.4.
    (c) ~~**The start-up price (GPU_INIT_GUARD_SEC, the legacy 4.0 s, 17 sites)**~~ **DONE v0.19.11**: from -4 to
    -12 the sampler asks gz_lv_engage_price, and counts frames; from -13 the CPU gate, armed only from -16 before.
    **-3 and below since v0.19.20**: 1.8-2.3 s beside 4-8 CPUs, out of reach from ~15 GB/s of CPU pool.  Open: data that packs to almost nothing pays the cards' start from -13 up (~1.5 s for 0.2), since
    the gate starts them before a frame has been compressed.  The original: priced on -3, where a frame is
    cheap for a core; at -12 on 8 CPUs it keeps hybrid on the CPUs for 3.8 s where --gpu-only takes 1.74.  A
    calibrated price exists (--calibrate, 42a); a per-level one does not.
    (d) ~~**One GPU batch, 128 MiB (gpu_min_useful_bytes, 22 sites) and one CPU wave (gz_input_one_cpu_wave)**~~
    **DONE v0.19.11**: -3's break-evens; every level above it now asks the gate's question (gz_lv_size_call) below
    one batch, and from -13 at any size.
    (e) **Trivially compressed frames to the CPU (17 sites)**: a PCIe copy-back argument from nvCOMP's output
    path.  **MEASURED AND KEPT, v0.19.11**: without it a mixed archive decodes 15-25% slower to a file.  The cost
    is PCIe's.
    (f) ~~**Decode takes frames of 16 MiB or less to the GPUs (5 sites)**~~ **DONE v0.19.11**: nvCOMP's decode cap;
    gzdec needed only a longer page directory and more rounds.  128 MiB (GPU_DECODE_FRAME_MAX) with a seek table,
    16 without one, where a run cannot know its frames' sizes (an archive joined from several, `cat a.zst b.zst`,
    still streams its large frames one at a time under --gpu-only).
    (g) ~~**Highly regular data from -16 (found 2026-12-17; the owner wants the WHY found)**~~ **FIXED
    v0.19.5**: the parse lost its repeat offsets at every 4 KiB segment, and a local price cannot prefer a
    long run of small repeated matches; the record warps now recover alternating pairs and repeated field
    layouts per segment and the writer joins them across segments.  Nine regular inputs now come out under
    libzstd at -9 to -22 (CHANGELOG v0.19.5).  (The same before libzstd 1.5.4 since
    v0.19.12, whose cards write the frames themselves.)  The
    original finding: the GPU parse's match walk stops at 256
    candidates, and its local price cannot see a block's literals collapsing to one symbol, so on regular data
    the cards wrote 2-3 times the CPUs' size (seq's output at -19, 40 MiB: 1,223,837 bytes against 566,074).
    v0.19.4 added a record matcher (fixed-width records of 4-8 bytes, one changing column; Codex Astra) that
    beats libzstd there by 2-3 times, but every 7th integer, one per line (records of varying width), was still
    33-45% larger on the cards at -9 to -22 (v0.19.12: now 55-75% smaller; a CSV of timestamps is still 15-50% larger).  Next (Astra's diagnosis): a deeper walk (2,048 took -20 from
    1,347,818 to 1,188,570 bytes in its simulation) and a price that sees run-wide literal savings.  Before
    libzstd 1.5.4 the record matcher was off until v0.19.12 (that libzstd refuses its block splits), so the gap there is
    the old one: against 1.5.1, seq at -19 is 1,245,133 bytes from the cards, 994,836 from the CPUs.

## FIXED v0.17.85: the GPU intake deadlocked behind the throttle when one read stalled

Found by Codex while reviewing v0.17.84, reproduced in v0.17.85 with a stall hook
(`GZSTD_DEBUG_POOLED_STALL_CHUNK`), at the DEFAULT throttle as well as a small one. The GPU intake took a
batch's permits with a plain `acquire(n)`: no head-of-line case, and it slept holding a partial batch. It now
reserves a whole batch or, when the writer's frame is at the queue front, whatever is free down to a
one-frame overdraft (`FrameThrottle::acquire_batch_or_head`). Details and measurements: CHANGELOG v0.17.85.

## Future security enhancement: content-identity `--rm` (deferred, not a defect)

`--rm` and `--tar --rm` refuse to remove a source whose **size or mtime** changed after its
bytes were compressed. That is a *stat-visible* stability guarantee, and it has a known blind
spot: a same-size rewrite that leaves the reported mtime unchanged — a deliberate restore, or a
filesystem whose timestamp granularity is too coarse to notice — passes the check, so bytes the
archive does not contain can be deleted at exit 0.

**This is deferred rather than fixed, because it is GNU tar's contract for this flag and we measured it.**
Against tar 1.35, a 1.5 GB source modified in place during the read:

| case | GNU tar 1.35 | gzstd |
|---|---|---|
| modified mid-read, mtime advances | `file changed as we read it`, exit 1, source kept | refused, exit 3, source kept, entry named |
| same-size rewrite, mtime restored | **exit 0, source removed, no warning** | same |

tar uses the same size+mtime test and has the same blind spot. Closing it in gzstd alone would
make `--rm` *diverge* from the reference behaviour GNU tar defines for this flag, and an ordinary concurrent writer
advances mtime and is already caught — the residual needs a write that deliberately hides.

**If it is ever taken, the shape is known** (proposed by the independent reviewer, round 24, and
worth recording because it is the right design):

1. **One `ArchivedSnapshot` abstraction** consumed by all four consumers — layout, sparse
   probing, reader/descriptor reuse, and removal. The recurring defect in this area has been one
   representation omitted from a rule the others share (ordinary, empty, PAX sparse, **wholly
   sparse OLDGNU**, hardlink). A single abstraction makes omission a compile-time question
   instead of a review-time one.
2. **A fingerprint of the exact archived bytes**, taken during the compress read (which already
   touches every byte, so it is one hash pass, not an extra read), and re-verified at removal.
   **Cost: a full re-read of every source at removal time** — this is the real price, and it
   roughly doubles read I/O for `--tar --rm` over a large tree. It should therefore be **opt-in**
   (`--rm-verify` or similar), not the default, precisely because the default must stay tar's.
3. **Mutation-tested per representation through deterministic gates**, not through races — every
   one of the five representations above, each proven to fail when its own check is removed.

Until then the bound is documented in `--help` and in the code, and the promise is stated as
stat-visible stability rather than content identity.

---

## SETTLED (v0.19.20): GPU compress was worth another round — the staging history

**The fourth staging design won, and answers the question this section was written to force.**  One H100, --gpu-only
at -3, 48 GiB cached: 8.2-8.4 s to 4.6-4.7; at -1, 8.4-8.9 to 3.2-3.4, where all 256 CPU threads take 2.8-3.0.
The table below is right about what it measured.  Page-locking memory costs about what the copy does, and it did not pay.
What was different:

- **Huge pages.**  Registering 2 MiB pages costs about a tenth of registering 4 KiB ones.
- **Time nobody waits for.**  Helper threads fault the memory in while cuInit runs, a second every run pays, and the drain
  thread registers it while it has nothing to drain.  Nothing waits for it: until it is ready the old path carries the frames.
- **Few slots, used many times**, not the frame buffers of the whole run: 1.7 GB of memory at 16 GiB, where it was 13.5.
- **Both directions.**  The readers write into registered memory too, so the driver copies nothing on the way in.

Left: on four CPUs the default is 1 to 2 s behind --gpu-only, because its CPU workers take the CPUs that feed the
card (a nice of 10 for them gained 4-9% there and nothing elsewhere; holding them back lost); two cards are hardly fed faster than one, so the
next limit is the readers' copy out of the page cache; and the per-card sizes, prices and rates were measured on H100s only.

The rest of this section is the history, kept for its numbers and its measurement rules.

### The headline that framed this chapter was an artefact, and is withdrawn

v0.16.0 opened with "the GPU hardware is ~3.7× the CPU and the pipeline delivers 4.2% of it"
(3.00 GiB/s against 71.8 of kernel capability). **That was measured on a ~20 GiB file, which on
this box measures the ramp and not the pipeline** — the batch tuner climbs 8 → 256 over a run and
1.4 s of CUDA init is a 23% tax on a 6 s one. Throughput rises with input size all the way out:

| input | 19.53 GiB | 59.60 GiB | 195.3 GiB |
|---|---|---|---|
| `--gpu-only` | 3.25 GiB/s | 6.55 | **10.7** |

**At steady state, order-balanced reps at 195.3 GiB in tmpfs:**

| `--cpu-only` | `--hybrid` (default) | `--gpu-only` |
|---|---|---|
| 7.66–7.69 s = **25.5 GiB/s** | 7.74–7.76 s = 25.2 | 17.26–18.79 s = **10.7** |

So the honest statement is the opposite of the old one: **on this hardware the GPU compress path
is about 2.4× SLOWER than the 256 CPU cores**, not 3.7× faster and starved. Nothing below 60 GiB
on this box measures any of this.

### Three staging redesigns have been built and measured. All three lost or drew.

Each is recorded with its qualifier, because each was re-proposed at least once after being ruled
out:

| attempt | result | why |
|---|---|---|
| Pinned D2H staging slab (v0.16.2) | **26% slower**, 3.25 → 2.40 GiB/s, reverted | turns one transfer into a transfer plus a ~160 MiB host memcpy per batch |
| `cudaHostRegister` over the frame buffers — no extra copy (v0.16.2) | **monotonically slower the more memory is page-locked**; still lost at 195 GiB (18.33–19.61 s vs 15.89–17.80) | registration costs ~0.21 ms/MiB, is serialised driver-wide, and is charged per byte; the D2H it accelerates was already hidden behind the drain thread |
| One drain thread per stream instead of per device | **neutral**, reverted | ranges overlap (16.11–17.07 vs 16.42–17.29); two drains on one device contend for the same PCIe link, and per-batch D2H got *worse* (2.74 → 2.01 GiB/s) |

Both patches are kept out of tree at `tool_gpu_d2h_hostregister.patch` and
`tool_gpu_per_stream_drain.patch`. **The `cudaHostRegister` one is correct, complete and
mutation-tested** — its `PinnedOutBuf` solves the ownership problem structurally, which is the part
worth reusing if the conditions below ever change.

**The rule those three yield:** page-locking costs about as much per byte as the copy it
accelerates, and on this path the copy was never the expensive part. A design only pays here if
D2H is *genuinely* on the critical path and the buffers are reused enough to amortise the
registration — which on this box, at any slot count tried, they are not.

### What v0.16.2 did fix, and it was real

The drain read every frame back with a **blocking, null-stream** `cudaMemcpy` — and gzstd creates
blocking streams, so each one is a device-wide barrier: up to 258 per batch at batch=256. That is
why the three stages measured as strictly serial and why `--gpu-streams=2` had never bought
anything. Fixed by issuing every readback async on the batch's own stream, closed by one
synchronize. It also split the stream default, because the directions measure opposite ways:
compress 2, decompress 1 (decompression *expands*, so its D2H dominates and more streams only
split one PCIe link).

### What is genuinely open

- **Which stage dominates depends on the batch size, so no single-batch-size conclusion
  transfers.** At batch≈14 the kernel dominated (40 ms/batch); at the settled batch=256, D2H was
  40% of a 1232 ms batch and the kernel 27%; after the v0.16.2 fix another record put the kernel
  at 68% and D2H at 10%. Any future claim here must state the batch size it was measured at.
- **The post-batch tail — RE-MEASURED 2026-09-24 (v0.17.72): GONE**, 0.18 s where it was 6.5 s.
  What replaced it as the largest cost is `cuInit` (next item).
- **`cuInit` on the 8-GPU server: ~0.75 s + ~0.75 s per visible GPU (6.7 s for 8), up from
  ~0.95 s + 0.25 s in August.** A bare `cudaGetDeviceCount` program shows it, so it is the host's.
  Per GPU, two driver calls take ~0.63 s each (`UVM_REGISTER_GPU` and one RM control); only the
  FIRST process to open a GPU pays (6.97 s alone, 0.44 s while another process held all 8);
  persistence mode does not keep it away. **HMM RULED OUT 2026-09-24** (`uvm_disable_hmm=1`: 6.93 s
  against 6.91). **The cause is GPUDirect Storage's static BAR1** (`RMForceStaticBar1=1`, set
  2026-08-19/20, after the August measurement): 570.207's `nvidia-uvm/uvm_pmm_gpu.c` adds each GPU's
  128 GiB BAR1 to the kernel P2PDMA pool at every GPU registration and never removes it. MEASURED: +4
  MiB kernel memory per GPU per process start (20.4 GiB after 18 days); a resident CUDA holder stops
  both the cost (0.44 s) and the leak. **A/B DONE 2026-09-24 (kernel 6.8.0-142):** without static BAR1,
  CUDA startup for 8 GPUs 6.34-6.41 -> 1.90-1.96 s and no leak, but every GDS read goes through POSIX in
  either cuFile mode (`nvidia-fs` alone does not do it here); with it, `posix=0`. A straight trade on
  this driver: GDS peer-to-peer, or fast startup and no leak (the host's setting is the owner's call).
  The A/B also exposed two gzstd GDS defects, fixed in v0.17.76: a preflight that passed in compat mode,
  and a cuFile-statistics exit crash. Documented in TUNING.md and GDS.md. v0.17.73 made gzstd pay
  it less (next item), which helps whatever the host does.
- **v0.17.73 shipped the two cheap levers:** `--gpu-only` compress reads through the reader pool
  (a pageable upload that takes its own page faults runs at 40% speed), and `--adapt` /
  `--calibrate FILE` learn the device count from `overhead + size / rate`. 195 GiB: 20.2–21.4 s →
  13.2–14.7 s on 2 GPUs. Still ~2× the 256 CPU cores' 6.3–6.8 s, so the decision below is unchanged
  for this box. On the workstation the model has now been tested (2026-10-06, v0.18.0, 24 GiB of
  base64, `--adapt --gpu-only`, fresh profile), and it answers 1 vs 2 correctly:
  - Run 1 measured 2 cards.
  - Run 2 explored 1 card (32.9 s) and recorded 0.78 GiB/s with 2.06 s of overhead, against
    1.43 GiB/s and 2.52 s for two.
  - Run 3 predicted 21.5 s on 2 cards, chose 2, and ran 17.7 s.

  One caveat: run 1's rate was depressed by the source latch fixed in v0.18.1.
- The kernel was nvCOMP's, so chunk size and batch shape were the only levers we owned.  Since
  v0.18.74 the compress kernel is gzstd's own (gzenc.cu), and since v0.18.75 the decode kernel (gzdec.cu).

### The decision this section existed to force (settled in v0.19.20, above)

The cheap work is done and the expensive work has lost three times. Before another round, answer:
**is a GPU compress path that runs at 42% of the CPU pool's throughput worth more engineering on
this hardware?** (v0.17.73: now ~48%, 13.2–14.7 s against 6.3–6.8, by paying less startup.) Three
honest options — (a) keep it as-is for CPU-poor hosts, where the ratio
inverts and the flag earns its place; (b) re-measure the tail at HEAD and decide with that number
in hand (DONE 2026-09-24: the tail is gone; startup is the cost); (c) close the chapter and say so in the help, so users stop reaching for `--gpu-only` on
boxes like this one. **Do not open (d), another staging redesign, without a new measurement that
contradicts the table above.**

### Measurement discipline for anything in this section

- **≥ 60 GiB, or it is ramp.** Four interleaved reps minimum; run-to-run spread here is ~10%.
- **RAM source and sink.** This host's NVMe reads at 4.56 GiB/s and `--cpu-only` already hits 98.5%
  of that, so a storage-to-storage run cannot measure a GPU win — a property of the box, not the
  design.
- **Entropy-coded input** (base64-of-random). The standard corpora decode as memcpy/memset and
  never engage the GPU.
- **Record the tenant state with every number.** On a shared box six of eight cards at 100% made
  `--gpu-only` decompress 20× slower than CPU; a number without that context is unreadable later.
- **Never size a pipelining win from `GPU batch total`** — it is `h2d + comp + d2h`, a SUM, which by
  construction cannot show overlap. That error produced a "2.2× on the table" estimate that was
  simply wrong.

Also still unbound: `--acls/--xattrs` metadata gathering reopens the path, and the H2D content
checksum is now parallelised but still host-side (a GPU-side XXH64 is awkward — the algorithm is
sequential across stripes, so only ~4 lanes × chunks of parallelism).

## SHIPPED v0.17.9–v0.17.10: `--direct-stage` — and what is left of the GDS chapter

**Two independent review rounds closed this arc.** Round one found a defect that would have made
the flag fail outright on every host it exists for — it was calling `cuFileBufRegister`, which
succeeds here because this machine has all four GDS gates open and fails everywhere else. Round two,
scoped deliberately to *the class rather than the diff*, found one low-severity issue in a debug hook
and confirmed no further host-property leak. **Falling severity across rounds is what this project
treats as ready; a single clean round on new code is not the same thing.**

**The lesson worth carrying: when a feature's entire claim is "works without X", no test on a machine
that has X can check it.** Assert on the loaded-library set instead — the suite now fails if
`libcufile` appears in `/proc/<pid>/maps` during a `--direct-stage` run.

The portable 95% of `--gds-only` now exists as its own flag, so a host with a GPU and an NVMe no
longer needs a resizable-BAR card, nvidia-fs, a cuFile-approved filesystem and an un-regressed
kernel to get most of the benefit. That reframes the remaining GDS work: peer-to-peer DMA is worth
roughly 5%, the four gates buy only that, and effort spent opening them on new hosts is
correspondingly hard to justify.

**Open, in rough order of value:**

1. ~~**`--direct-stage` for `--tar` create.**~~ **SHIPPED v0.17.82 -- see the end of this item.** The tar assembler composes each frame from many member
   extents rather than reading one contiguous region. This is the case that would actually help
   archives of large media, and unlike `--tar --gds-only` it would not be defeated by the 512-byte
   header knocking every member off the 4 KiB grid — a host read has no alignment requirement
   beyond the block size.

   **SMALLER THAN THIS ITEM USED TO CLAIM (checked 2026-09-08).** It said the work "needs the
   aligned-window read v0.17.7 added on the cuFile side". That read already exists and is already
   the arm a non-registered member takes: `read_seg`'s bounce path (gzstd.cpp:17818) does the
   aligned-window pread and copies the interior, and `select_src` (gzstd.cpp:17542) already opens
   members `O_DIRECT` gated on the staging pool being live, with cuFile registration as a separate
   step after the identity check. What is actually left is: allow the flag with `--tar`, skip the
   cuFile registration, make the per-thread transit buffer PINNED (`cudaHostAlloc`) rather than
   `posix_memalign`, and point the `[DSTAGE]` counters at tar extents.

   One caveat to state up front so it is not cited against the work later: the v0.16.2 "any design
   that adds a host-side copy loses here" verdict does NOT bind. That ruled out adding a copy where
   a copy-free path existed; a tar frame is *assembled* from disjoint extents at unaligned offsets,
   so there is no copy-free alternative, and `--gds-only --tar` already pays the equivalent. Worth
   measuring per-extent-H2D against assemble-in-pinned-then-one-H2D-per-frame rather than assuming.

   **SHIPPED v0.17.82, as assemble-in-pinned-then-one-DMA-per-frame.** The per-extent shape was
   measured first, and it already existed: `--tar --gds-only` with `GZSTD_DEBUG_GDS_FORCE_BOUNCE`
   is exactly per-extent H2D. It ran 16 GiB cold at 10.9 s against the ordinary path's 6.9 s. Its
   12 readers sat at 51% I/O, and each one did a synchronous cudaMemset, a default-stream sync and a
   cudaMemcpy per extent. So the frame is now composed in page-locked HOST slots with plain writes
   and O_DIRECT reads, and the worker moves it with one DMA. The result is 6.2-6.6 s wall and 9.4-10.1 s
   host CPU, against the ordinary path's 6.5-7.0 s and 21-50 s (CHANGELOG v0.17.82). What decided the
   design was the POOL SIZE, not the copy: at 16 MiB frames, 32 slots ran 6.2 s and 144 ran 8.7 s,
   because pinning, pipeline fill and the last batch's drain all grow with the pool.
   - **SHIPPED v0.17.84: plain-file `--direct-stage` onto the same producer.** Two O_DIRECT readers fill the
     pinned pool ahead of the workers, one whole frame per read into its slot. 16 GiB cold, one H100:
     5.92-5.93 s and 5.1-5.4 s host CPU, against 8.38-8.41 s before and the ordinary reader's
     6.67-7.10 s. The pool also stopped scaling with the device count, which had made eight GPUs pin
     4 GiB before the first read and run slower than the ordinary path (`--tar` too); see CHANGELOG
     v0.17.84.
2. **The 64-frame batch floor is still a machine-tuned constant** — it comes from this box's
   0.28 GiB/s-per-frame device checksum against a 4.9 GiB/s drive. Unchanged
   `feedback_code_to_general_goals` violation; derive it from the measured checksum rate and device
   rate instead. **Narrowed in v0.17.82 to `--gds-only`.** `--direct-stage` no longer takes the floor or
   the 64-frame cap. It starts at the tuner's byte target and takes the ordinary allocation, because
   the cap existed for cuFile registration cost, which it never pays. At 1 MiB frames the cap had held
   it at 64 against the ordinary path's 256: 14.6 s against 8.9 s on 16 GiB.
3. **Decompress has no equivalent.** `--gds-only` writes VRAM to NVMe through cuFile; there is no
   O_DIRECT write out of VRAM, so the portable path stops at compression. Whether a D2H-into-pinned
   plus O_DIRECT-pwrite arrangement beats the ordinary writer is unmeasured.
   **HALF CLOSED (v0.17.56–59): the READ side shipped.** `-d` and `-t --direct-stage` now read the
   compressed frames through the staged path (see "SHIPPED v0.17.56" below). The WRITE side — the
   decompressed output out of VRAM — is still the ordinary writer, and the question above is still
   unmeasured.

4. **Extract each frame's trailer checksum ON THE DEVICE** (deferred from the v0.17.40 review,
   deliberately not bundled with it). The staged producer preads 4 bytes per frame from the end of
   the claimed extent to fill `stg_expect_ck` — and the GPU then reads those same bytes into VRAM
   anyway as part of the frame's `cuFileRead`. MEASURED: 2 preads/frame is 16,686 queue-depth-1
   reads costing **1.23 s of a ~21 s `-d` run** on the 65 GiB archive; the trailer is about half of
   it. A `posix_fadvise(WILLNEED)` prefetch was BUILT AND REVERTED — 0.62 → 0.62 s on `-t`,
   1.23 → 1.24 s on `-d`, no effect for 16,686 extra syscalls, because the reads are already near
   this drive's QD1 latency. The honest fix extracts the last 4 bytes of each compressed frame from
   the device slab, where they already are: a small kernel in `gpuverify.cu` plus a per-batch 4-byte
   D2H, replacing 8,343 host preads with ~33 tiny copies. **It sits on the integrity path**, which
   is why it wants its own change and its own review rather than riding along with six others.
4. ~~**Second-machine validation.**~~ **CLOSED 2026-09-04 (v0.17.30).** Run on the 24-core /
   2x consumer-GPU host, which refuses `--gds-only` outright (256 MiB BAR1, compat mode) — the
   configuration the flag exists for. **The claim survives falsification and is larger there:**
   3 interleaved cold runs, 8 GiB, one device on every arm — host CPU **12.55-12.69 s -> 4.78-4.92**
   (2.6x, against the 44% measured here) and peak RSS **9.5 GB -> 1.0 GB**, all ranges
   non-overlapping. Correctness fully checked: the exact-byte instrument reports the whole input,
   `GZSTD_DEBUG_DSTAGE_FAIL_FRAME` is caught by it, the CPU rebuild after a forced read failure
   round-trips, and `gzstd -d`, `-d --cpu-only` and stock `zstd -d` all reproduce the source.
   **The cost that host exposed is item 5 below.**

5. ~~**The staged reader serializes read and compute, per batch.**~~ **CLOSED 2026-09-04
   (v0.17.33).** `RdJoin` joins a batch's reads before that batch is launched, so `--direct-stage`
   paid **read + compute** where the ordinary path pays **max(read, compute)** — ~29% of wall clock
   on the Gen3 host, and visible here too (1.93 GiB/s of a 4.9 GiB/s drive, stream-wait 32%).

   **The fix needed no new machinery, and the proposed one would have been wasted work.** This item
   used to call for double-buffered staging slots. A second `StreamCtx` already IS that double
   buffer: it owns its own device slab and its own pinned staging slots, and the worker acquires an
   idle stream, stages into it, launches asynchronously and moves on while the drain thread returns
   the previous one. The only thing preventing it was a line forcing every staged path to one
   stream — justified entirely by costs belonging to `--gds-only` (per-stream BAR1 registration) plus
   a "disk-bound at ~4.9 GiB/s" clause that is the same one-box generalisation corrected twice
   already. `--direct-stage` now takes the ordinary compress default of two streams.

   Measured, 16 GiB cold, interleaved, ranges non-overlapping: wall **8.79-8.92 -> 7.43-7.48**
   (16%), which puts it at or below the ordinary reader's 7.56-7.72 instead of behind it, at the
   cost of some of the CPU win (host CPU 4.89-5.86 -> 7.69-7.84, against the ordinary reader's
   13.70-13.92). `--gpu-streams 1` restores the old trade.

   **NOT re-measured on the Gen3 host**, which is where the 29% was found. Its VRAM should admit the
   second stream (the budget is `gpu_mem_fraction / stream_count`, ~4.3 GiB per stream on an 11 GiB
   card against a ~3 GiB need at batch 64), and bringup auto-decrements if it does not — but that is
   reasoning, not a measurement.

## SETTLED: `--gds-only` REFUSES where it used to demote

**Decided 2026-09-04. Option 1 — keep refusing. No further work; this section records why so it
is not reopened.**

**What changed.** Until v0.17.28 a host that could not do peer-to-peer DEMOTED — ordinary reader,
right answer, exit 0. Since v0.17.29-30 it REFUSES with exit 2 and points at `--direct-stage`. The
refusal is well-founded: `cuFileBufRegister` returns success in compat mode, so the old probe proved
nothing, and the preflight now requires the nvidia-fs BAR1 counter to actually move. **Silently
bouncing every byte through host memory while reporting peer-to-peer is the failure mode this whole
arc exists to kill** — see `project_gds_only_mode`'s two false instruments.

**Why refusing is right.** `--gds-only` is not a default and cannot be reached by accident: the user
typed it, and what they typed names one specific hardware and software path. A flag whose whole
meaning is "use peer-to-peer and nothing else" has no honest silent fallback — demoting is doing the
opposite of what was asked, quietly. When it refuses, the host does not meet the requirements, and
that is information the caller needs rather than something to paper over. Exit 2 (bad usage) is
where a request the system cannot satisfy belongs.

**The mixed-fleet objection is answered by the refusal itself.** It names `--direct-stage`, which
needs none of GPUDirect Storage's four gates and captures the 95% of the win that was never
peer-to-peer to begin with. A script that wants to run everywhere should use the flag that runs
everywhere; a script that specifically wants peer-to-peer should fail where it is not available.

**Rejected alternatives**, for the record:

- **Demote with a loud warning.** Restores exit 0 without restoring the old lie, but a warning in a
  long log is exactly how the original problem went unnoticed for the entire arc. It also puts the
  decision back where the caller cannot see it.
- **`--gds-only --or-direct-stage`.** A second spelling for what `--direct-stage` already does,
  paid for with a permanent flag and a second contract to test.

**Knock-on, settled.** Six cells encoded the old exit-0 contract and failed on every non-GDS host.
v0.17.31 made the suite probe the host once (`engaged` / `demoted` / `refused` / `nogds`) and skip
rather than fail; v0.17.32 added the sixth and made the expected COUNT host-aware, since skips are
not counted in `TOTAL_RAN` and a single constant cannot describe every machine. The suite subtracts
documented deltas (−5 GDS cells, −81 the whole GPU section) so a drift note means a test was added
or removed on **any** host — see the table in `RELEASING.md`. The `demoted` probe verdict stays: it
costs nothing, and it keeps the cells meaningful on a host still running a pre-v0.17.29 contract.

## SETTLED: a dishonest seek table is an ERROR, not a quiet demote

**Decided 2026-09-08 (rtcheek), shipped v0.17.40. Recorded here so it is not reopened.**

Until v0.17.40, a seek table that disagreed with the frames it describes — bad magic, a wrong
declared size, an entry that swallows the next frame — made `--gds-only` demote to the ordinary
producer and exit 0. So `-t` printed **OK** on an archive whose index is wrong, which is the one
thing `-t` exists to report. All three shapes now report what is wrong and **exit 4**, on `-t` and
`-d` alike. `--keep-going` ignores the table and decodes the stream directly, which recovers such an
archive completely; the error message names the flag.

**Why an error.** The table lying is a defect in the archive in its own right. The data may well be
intact — that is exactly why the message says so — but an index that misplaces or drops frames is
not something to paper over, and a caller asking `-t` is asking about the archive, not only its
payload.

**Benign declines still demote silently**, and the split is deliberate: no usable seek table, frames
that are not 4 KiB multiples, a frame that declares no decompressed size. Those are limits of the
archive or of the peer-to-peer path, not evidence that the table is lying.

**Changed in v0.19.10 (rtcheek, 2026-12-22):** these modes exist to put the work on the GPUs and off
the CPUs, so `--gds-only` no longer decodes through host memory an input it cannot READ peer-to-peer
(no usable table, one long frame, a frame with no declared size, a pipe): it exits 2 and names
`--gpu-only`. `--direct-stage` warns and still decodes it on a GPU. `--keep-going` stands down as
before, an archive with no data in it is accepted, and frames off the 4 KiB grid still only move the
OUTPUT to the ordinary writer.

**`--keep-going` walks every frame, and that is not a contradiction.** Recovery means IGNORING the
table, which only the ordinary producer can do, and the demote that reaches it exists at producer
time only — the workers freeze their topology at spawn (see the v0.17.29 ordering trap), so a
checksummed frame's proof, which arrives mid-batch, is already too late to demote on. So when the
user has asked to survive a bad archive, the defect is found while standing down is still possible.
The cost is paid only by a run that asked to tolerate damage.

**Knock-on:** `--keep-going` no longer turns `--gds-only`/`--direct-stage` into a usage error (it
forced `--cpu-only`, which they refuse) — the exit-4 message recommends the flag, so rejecting the
combination would recommend something gzstd then refuses. It prints what it does not cover there:
recovering past a CORRUPT FRAME still needs the CPU decoder.

## The pre-tag checklist never says COLD, and that is how a 5x-wrong cost figure survived

**Open, found 2026-09-08.** `RELEASING.md` §3 asks for a large-archive round-trip per shape. It
never says to drop the page cache first, and every item in it can be satisfied warm.

That is not hypothetical. v0.17.30's block-header walk was measured — on the right archive, at the
right scale — as `-t` 22.34 → 23.38 s and `-d` 60.10 → 67.25 s, and recorded without the word
*warm*. Cold, the same walk took `-t` from 28.57 s to **111.57 s**: +4.7% became +290%, and it
shipped and stood through a Codex round. The measurement was real and taken in the one residency
state that hides the defect.

Two rules this project already holds and did not apply here:

- **Read-path conclusions INVERT with residency** (`project_reader_paths`, `project_residency_reader_lever`).
  A cost figure without a residency label is not reusable, and this one was reused.
- **Counting bytes is not counting syscalls.** "3 bytes per block", "~150 KB on a 65 GiB archive"
  and "skips every payload by offset" are all true as byte counts and all irrelevant: the cost was
  1.7M `pread`s at queue depth 1, each faulting a distinct 4 KiB page. A seek is free in a buffer
  and is the entire cost on cold storage. A per-item I/O cost stated in bytes must also state the
  call count.

Wants: a cold arm in `RELEASING.md` §3 (`scripts/drop_cache` exists and is rootless), and a
convention that any cost figure entering CHANGELOG or memory states its residency.

## SHIPPED v0.17.64: a restored symlink carried the extraction time, not its own

**Found 2026-09-18** doing the pre-tag §3 round-trip for the many-small-files shape: of 20,285 entries, exactly one
field came back wrong — a symlink's own mtime. GNU tar 1.35 restores it from the SAME gzstd archive, so the value was
stored and only the extractor dropped it.

**Two corrections to this item as first written.** There was no `utimensat` call to blame: `make_symlink()` set no time
at all, so nothing was ever retiming the link's target, and ownership already used `fchownat(..., AT_SYMLINK_NOFOLLOW)`.
And the gap was not symlinks alone — the sibling `make_special()` (FIFOs, device nodes) had it too.

Both now stamp through the parent descriptor with `AT_SYMLINK_NOFOLLOW`. gzstd's extraction of a tree with distinct
timestamps per type now matches the source and GNU tar exactly, and the link's target keeps its own time. One new cell
covers all three assertions; it is `--cpu-only`, so both build configurations run it. Details in CHANGELOG v0.17.64.

## SHIPPED v0.17.63: all-device GPU ordering is ranked after CUDA, once bringup is selected

**Found 2026-09-16** validating v0.17.55 on the 8-GPU server: `order_all_gpus_before_cuda()` ranked every GPU through
NVML on the main thread before any work began, because CUDA freezes `CUDA_VISIBLE_DEVICES` at initialization. That
cost ~380 ms, nearly all of it `nvmlInit_v2` (306–324 ms). A one-frame explicit `--hybrid` decompress took 408 ms
against 25 ms with the variable set. The item first called the waste narrow. **It was not:** a DEFAULT 512 MiB
compress took 0.617 s ranked against 0.224 s unranked, because the default backend is hybrid, ranked all eight cards,
and then skipped GPU bringup because the CPU pool finishes first.

**Why "overlap the ranking with cuInit" would have saved nothing:** NVML and CUDA initialization serialize in the
driver. Started together on two threads, the pair took 1101–1104 ms against 1088–1090 ms back to back. The only
saving is not ranking when no GPU will be brought up.

**What shipped (option 2 of three):** for the all-devices case, the ranking is deferred to `select_best_gpus()` at GPU
bringup. It runs after `cudaGetDeviceCount`, only once bringup has decided to use the GPUs, and reorders the CUDA
ordinals by PCI-to-UUID correlation, with no `setenv`. Deferred detection performs it on the background bringup
thread; synchronous paths perform it inline. The `--tar` GPU decode pool takes the same ranked list, up front on the
extraction thread when forced and on its controller thread under `--adapt`.
Kept as before: a user-set `CUDA_VISIBLE_DEVICES`; `--gpu-devices N`, which still ranks before CUDA because restricting
visibility saves far more init than the ranking costs; and GPU `--verify`, whose capability probe is the first CUDA call
on its path. Rejected: overwriting the variable in place from the bringup thread, which relies on a glibc detail POSIX
does not promise.

**MEASURED (8× H100, interleaved):**
- **Skipped-GPU runs:** default compress 0.608 → 0.241 s at 512 MiB and 1.143 → 0.673 s at 2 GiB (n=5); one-frame
  explicit `--hybrid` 410.9 → 23.8 ms (n=8).
- **GPU-using runs measured:** `-d --gpu-only` at 2 GiB and `-d --hybrid -T8` at 36 GiB were unchanged within their
  run-to-run spread.
- **Card choice:** the same card as before.

Details and regression checks are in CHANGELOG v0.17.63.

**Coverage:** two new cells clear the device mask for themselves, since the suite's own mask keeps every other cell on
the pre-CUDA path. A build with only the deferral reverted fails the first of them.

**MEASURED UNDER REAL CONTENTION (2026-09-18), which changes what the ranking is worth.** The server was carrying
other tenants' work: six of eight GPUs pinned at 100% utilization, two idle but nearly full on VRAM, against a CPU
load of ~14 of 256 cores. Same 2 GiB archive, n=5 interleaved: `--gpu-only` **4.35 s** (3.47-5.31), `--cpu-only`
**0.22 s**, default backend **0.14 s** — GPU decompress is ~20x SLOWER than CPU when the cards belong to someone else,
and the residency rule sent the default to the CPU without being told. Per-batch logs show the cost directly: 8-258 ms
of compute for one 12 MiB batch, and the auto-tuner cutting the batch from 16 to 8.

The ranking itself behaved correctly: every run produced a non-identity order (the natural permutation an idle host
never makes), it put the VRAM-starved cards last, and those were exactly the cards that then had to shrink their
batches (57, 84, 128 frames against 256 for the top five).

**But its fixed cost is not repaid in that regime, and this is NOT specific to v0.17.63.** The `[GPU] device selection`
line reads **310-323 ms** on a ranked run and **0.0 ms** when a mask is set. Rotated arms, n=5: v0.17.63 ranked
**3.78 s** (3.48-3.83), v0.17.62 ranked **3.73 s** (3.45-3.89), v0.17.63 with a user mask **3.48 s** (3.42-4.06). The
two versions are identical within noise -- the deferral neither costs nor saves a GPU-using run, as measured on the
quiet box -- and the ~0.3 s gap is the ranking, in BOTH versions. On a 3.5 s run where every card is busy there is no
placement win to repay it; v0.17.37's "ranked is 11-15% faster" was a QUIET box at 4 GiB. The load moved during the
measurement (one card's free VRAM went 12 -> 40 GiB), so these are rotated medians with the instrument, not wall clock
alone.

**ANSWERED v0.17.74: the all-device ranking is now opt-in (`--gpu-order=ranked`).** Re-measured at v0.17.73, it
lost in every regime, including a burner-loaded card and a VRAM-starved card at 512 MiB to 20 GiB (details in CHANGELOG
v0.17.74); its 0.25-0.40 s cannot be hidden (NVML attach serializes with CUDA in the driver). Subset choice still ranks.
The original question, kept for the record: the ranking is a snapshot whose cost is fixed and whose benefit scales with run
length and with how much the cards actually differ. Worth considering whether it should be skipped when no card is a
good choice (every device busy), or gated on the input size the way GPU bringup already is. Operationally at v0.17.63:
`--gpu-devices N` or an explicit `CUDA_VISIBLE_DEVICES` skips that all-device ranking, and a warm input avoids the GPU entirely.

**OPEN (rtcheek, 2026-09-24): choose the GPU COUNT from the input size beyond `--gpu-only` compress.**
Bigger inputs benefit from more GPUs, and every visible GPU costs startup (0.75 s each on the 8-GPU host with
static BAR1; ~0.25 s without). v0.17.73's `--adapt` model already does this for a single-file `--gpu-only`
compress (1 GPU at 19.5 GiB, 2 at 195 GiB, 8 at ~2 TB on that host). Not covered: decompress (the archive
size is known; the decompressed size is in the frame headers), hybrid runs that bring GPUs up (all cards
visible, the full startup), and runs without `--adapt`. Next step: measure device count x size for
decompress and hybrid on the 195 GiB corpus. Prefer per-machine learning over a fixed size rule: the
startup cost differs by a factor of ~3 between the static-BAR1 host and a normal one.

**OPEN, >=1.0 territory: use DCGM when it is already there.** NVIDIA's `nv-hostengine` keeps NVML attached
and samples every card; a client reads the table without attaching a GPU. gzstd could dlopen `libdcgm` and,
when a host engine answers, rank from it at no cost (subset choice, `--gpu-order=ranked`), falling back
to today's behaviour when not. Installing a service is out of scope before 1.0 (rtcheek); using one that is
present is not. Not on the 8-GPU server and not in the Lambda repository (checked after `apt update`,
2026-09-24); it comes from NVIDIA's CUDA repository. Query cost unmeasured; license unchecked. It holds no
CUDA contexts, so it does nothing for cuInit or the static-BAR1 leak.

**DONE v0.17.79: the rest of the "same file in two roles" list** (see CHANGELOG). Both suspected losses
were real: `--stats-json b a b` lost b at exit 2, and `--tar --stats-json root/file root` put JSON in an
archived source at exit 0. The `--exclude`d dictionary is archived around, and output symlinks are no
longer refused where `-f`/`--overwrite` replace them. A new corruption was found and fixed on the way:
`-o dangling-link --stats-json its-target` exited 0 with JSON over the archive. Still conservative: a
hard link to the dictionary as `-o` (the dictionary's own name would survive), and `--one-file-system`
modelled by `st_dev` only.

**DONE v0.17.79: `--stats-json` on a GPU compress.** It was never written on the nvCOMP compress path
(exit 0, no file) from v0.9.21 on. It is now written on every route, with a `gpu.devices` list (ordinal,
UUID, batches, frames, bytes) whenever the nvCOMP pipeline ran. Not covered: decompress still reports no
per-device split (`decompress_gpu` has no sink); add one if the question comes up.

**OPEN, >=1.0 territory: `gzstd-turbo-daemon` (name chosen by rtcheek, 2026-09-25).** An opt-in resident
service that keeps every GPU registered with `nvidia-uvm`, so no gzstd run (or other CUDA program) pays the
registration and, on a static-BAR1 host, none adds to the P2PDMA leak. Could also keep NVML attached and
publish live per-card stats for subset choice and ranking. Measured on the 8-GPU host (driver 570.207):
`cuInit` alone issues `UVM_REGISTER_GPU` and holds it until exit, and a `cuInit`-and-sleep process owns no
VRAM and is not listed by nvidia-smi (a context would be 448 MiB, or 220 MiB with the stack, printf and heap
limits at 0); with all 8 cards held, startup was 0.44 s against 6.4 s. `nvidia-persistenced` does not do
this: it never uses CUDA, and the pools grew 126 times since boot with it running. Unverified: that the
leak stops (needs an idle card: `p2pmem/size` should grow once, then stay flat), and what device-wide UVM
state it keeps allocated. Other drivers may register at context creation instead, so check `p2pmem/size`
and fall back to a context. It blocks driver unloads and GPU resets while it runs. **Less needed on newer
drivers:** from the 595 branch on, NVIDIA's open kernel module registers each GPU's BAR1 once and reuses it
until the driver unloads (source read 2026-09-25; not in 570, 575, 580 or 590 through 570.211.01 and
580.178.04). Unmeasured whether 595+ also drops the rest of the per-registration startup cost.

**Follow-ups, not done:**
- **The `--gpu-devices N` path still pays the ~380 ms before CUDA** on every run, including runs that then skip bringup.
  Restricting visibility is worth it when GPUs are used. For a small explicit `--gpu-devices N --hybrid` job it is the
  old waste. MEASURED 2026-09-24: 20 GiB hybrid that skips the GPU, 1.01-1.17 s default vs 1.40-1.44 s with
  `--gpu-devices=2`. **SHIPPED v0.17.75: now 1.02-1.24 s vs 1.04-1.18 s** (CHANGELOG v0.17.75). The plan as built: in hybrid, place a guessed mask with `putenv` before any thread
  exists, rank through NVML on a background thread whose result a hybrid run awaits at CUDA bringup, and overwrite the mask in place on the bringup
  thread just before `cuInit` (POSIX: altering a putenv'd string changes the environment). Normal exit may still wait
  up to 500 ms for the sampler to stop. Modes that need the GPU at
  once (`--gpu-only` subsets, `--gds-only`, `--direct-stage`) keep ranking first: CUDA freezes the visible set at
  `cuInit`, so there is nothing to switch to later, and a busy single card costs far more than 0.4 s.
- **Multi-file runs re-rank per file.** The sampler keeps running, so later files avoid another sampler startup and
  first-sweep wait, but may start on a different card. That is harmless for an all-device set; recorded in case a
  per-process order is ever wanted.
- **The workstation (2 GPUs, one carrying the desktop greeter) has not run this.** That box ranks to a non-identity
  order in ordinary runs, which an idle host of identical cards rarely does, so it is where the permutation is most
  exercised; it also still owes the Gen3 read-ahead A/B from v0.17.59.
- **`GpuMonitor::Row::pci` is declared and never filled.** The correlation therefore goes through
  `nvmlDeviceGetHandleByPciBusId_v2` and `nvmlDeviceGetUUID`. Both are bounded wrappers, the same route the subset path
  already takes.

## SHIPPED v0.17.62: pre-tag review of v0.17.44–61 — four CRITICALs that exited 0

Independent review (Codex, four rounds, ending `SAFE TO TAG`) of everything since the v0.17.43 tag. Reproduced and
fixed: readers re-opening the input by NAME after it was pinned, so `--rm` removed a different archive than the one
written (101 of 400 runs under a rename stress); a short read accepted as the end of the input (a truncated archive at
exit 0); and `--sliding-window` writing a corrupt archive at exit 0 when the pledged size came from the name or the
input simply grew. Also fixed: stuck-GPU reclaim ownership and `--direct-stage` rescue, a SIGBUS with no cleanup, runtime
staged failures exiting 2, and resource-failure paths into `std::terminate` (CHANGELOG v0.17.62).

**Follow-ups recorded by the review, deliberately not done:**
- ~~No hook stalls `cuFileWrite`, so the reclaim/GDS-write ownership fix is inspection-only; experimental
  `GZSTD_DEBUG_GDS_WRITE_BEHIND` is not covered by stuck-write reclaim.~~ **FIXED v0.18.64**: the -d write-behind
  is removed (it never paid, and its join was a driver call nothing could give up on), and compress
  `--gds-only`'s last output write is timed (`GZSTD_DEBUG_GPU_HANG=write` stalls it; a cell holds it to exit 5).
- ~~The reclaimer covers only the published, post-launch interval; a CUDA call that never returns during bringup or
  pre-publication H2D still hangs the run.~~ **FIXED v0.18.64**: a -d batch is published from the moment it is
  taken (a 60 s PREP limit before its launch), and bringup, a worker's context, setup and release are watched
  calls teardown gives up on (GzGpuCallWatch; the 2026-11-24 driver-wedge hang).
- The resource-failure hardening (allocation and thread-creation failures) has no rlimit/cgroup test.
- A compress input that grows under the chunked (mmap/pread) readers yields a valid archive of the captured snapshot,
  not an error; only `--sliding-window`, which pledges a size, refuses it.

## SHIPPED v0.17.61: the GPU-only CPU rescue said "all GPUs failed" when one card of eight had

Found validating v0.17.53 on the 8-GPU server: a reclaim retired one card while seven finished, and the rescue warning
blamed all of them. It now names how many were lost. The same pass measured v0.17.53–55 on 8 GPUs (CHANGELOG
v0.17.61). The v0.17.54 tail yield over-parks when the GPUs are much faster, but a capped rule measured no different,
so the rule stays. The ~380 ms GPU-ordering cost is the OPEN item above.

## SHIPPED v0.17.60: `--gds-only` stops leaving an empty `cufile.log` wherever it runs

Found and fixed 2026-09-16. `cuFileDriverOpen` created `cufile.log` in the working directory, empty on a healthy run.
gzstd now points `CUFILE_LOGFILE_PATH` at a per-run file in its cache directory. It deletes the file at a clean exit when
empty, keeps and names it when not, and leaves an explicit `CUFILE_LOGFILE_PATH` or a config `logging.dir` alone. Only a
clean exit deletes; the next `--gds-only` start sweeps empty logs whose process is gone. The measurements behind each rule
are in CHANGELOG v0.17.60, among them that the environment variable overrides `logging.dir`, which is why the config has
to be read.

## SHIPPED v0.17.59: `-d --direct-stage` spent its first batch page-locking the read-ahead cache

Server validation of v0.17.56–58. On a PCIe Gen5 H100 host, the default `-d --direct-stage` took twice as long as the
ordinary reader (12 GiB cold: 11.94–12.50 s against 5.70–5.86 s): v0.17.57's cache page-locked its 16 MiB buffers
lazily, 49.4 s summed across 8 readers, all inside the first batch. The buffers are now pageable, and the cache starts
at the batch the workers will pop: 6.15–6.24 s, and 36 GiB 17.1 → 11.5 s (CHANGELOG v0.17.59).
`GZSTD_DEBUG_DSTAGE_AHEAD_PINNED=1` is the in-tool control.

**CLOSED (2026-09-17, workstation): the Gen3 A/B of pageable versus pinned read-ahead — pageable wins there too.**
v0.17.56 pinned these reads because Gen3 pageable uploads were 35% of GPU batch time there. Measured with the switch on the
PCIe Gen3 2x RTX 2080 Ti host, two independently rotated batches (n=6 per arm, 7.19 GiB cold, output byte-identical):
- The pinned cache cost a median **24.4 s summed across readers** (22.6-26.4) against pageable's 0.05 s. This is the same
  lazy page-locking defect v0.17.59 fixed on the server, reproduced on Gen3.
- Wall clock: pageable 22.57 s against pinned 23.70 s median. The ranges overlap, but every pinned run was slower than
  pageable's median.
- Read-ahead effectiveness was identical in both arms, so pinning bought nothing to trade against its cost.
- The v0.17.59 default stands on every fabric: no fabric-dependent rule and no revert.

## SHIPPED v0.17.58: the staged producer's timing line blamed the wrong cost

v0.17.57's ROADMAP opened an item on the staged producer's metadata reads from its `-v` line, which reported queue
backpressure as time "before any batch ran". Measured with the two separated, the metadata reads cost 0.29 s on a
3072-frame archive; the item is closed with no optimization, and the line now reports metadata reads and queue handoff
separately (CHANGELOG v0.17.58).

## SHIPPED v0.17.57: `-d --direct-stage` reads ahead; `-t --direct-stage` takes one stream

Closes v0.17.56's open item. A read-ahead cache preads frames still in the queue into portable page-locked buffers
while the GPU works on the batch before them; nothing is popped early, so permits, the reclaim registry and the CPU
rescue are untouched. `-d` wall 8.79–9.06 → 7.13–7.30 s on 16 GiB cold, for ~1.4 GiB of page-locked memory; `-d` only,
because `-t` downloads nothing and gained no wall time. The same work found `-t --direct-stage` defaulting to two GPU
streams, which starved the second of VRAM and ran 20.5 s against 6.1 s at one — a defect in v0.17.56 as released, now
defaulting to one (CHANGELOG v0.17.57).

**CLOSED (v0.17.58) — staged producer metadata reads were not a cost.** Opened on the producer's `-v` line, "4.48 s
before any batch ran". That number was taken after every frame had been pushed, and `push()` blocks on the bounded
queue while workers drain it, so batches ran during most of it. Split, on a 3072-frame archive verified 0% cached: the
6,144 metadata preads take **0.29 s**, then 5.8–6.0 s is queue backpressure. Parallel or coalesced reads would save
~0.2 s on a 20–50 s run — not worth touching the table-validation path for. The report now prints both numbers.
**Reversed on a hard drive (v0.19.8):** from a 5400 rpm laptop drive the same pass was 15,922 preads in 50.36 s, every
one before the first frame was queued, with the meter at 0 B. The producer now reads frame 0 only, and each worker checks
the headers of the frames it reads whole (`--keep-going` and `--gds-only` keep the pass). The 0.29 s above was on NVMe.

**CLOSED (2026-09-16, server) — ordinary buffered decompress stalls on the Gen3 workstation: hardware.** They did not
reproduce on the server: 40 cold interleaved runs on a 12 GiB entropy-coded archive, every one within 5% of its arm, 20 of
them with the reader threads 97% busy (the stall regime), 240 GiB read without a stall where the workstation's rate
predicts ~5. Original record follows. Cold `-d --gpu-only` wall ran 6.3–7.0 s in the
morning and ~12 s that afternoon, with four runs stalling at 30–61 s, all with reader threads saturated in buffered
reads. Present in v0.17.56 as released; not the GPU card; not page-cache pressure. O_DIRECT reads on the same file were
unaffected. Cause unknown. Context from the maintainer: the workstation is about six years old and has shown
inconsistent timings across months of testing, so a hardware or platform cause is the leading suspect.

## SHIPPED v0.17.56: `--direct-stage` reads the compressed frames for -d and -t

The last deferred item from the decompress-versus-compress review. Measured first: on a Gen3 host the compressed input
is not the small side — uploading it from pageable memory was 35% of GPU batch time, and a cold run spent ~5.6 s of
kernel CPU on the page cache. v0.17.56 reuses decompress `--gds-only`'s staged read side with an O_DIRECT pread into
pinned host lanes in place of cuFile (CHANGELOG v0.17.56). `-t`: wall −7%, host CPU −69%, memory −95%. `-d`: host CPU
−52%, memory −76%, but wall ~35% slower on that host.

**Read-ahead for `-d --direct-stage` — done in v0.17.57.**

## SHIPPED v0.17.55: every run slept up to 200 ms after its work was done

The v0.17.54 lead — hybrid decompress 0.1–0.4 s behind `--cpu-only` at `-T12` with zero GPU batches — was not a
hybrid cost. Bringup, the in-flight budget, a reader copy and queue depth were each measured and ruled out; the walls
fell on a 200 ms grid. The progress bar (200 ms), the hybrid scheduler tick (100 ms) and the GPU-compress stall watchdog
slept first and checked their stop flag after, so every run sat out the rest of the sleep at teardown: a one-frame
decompress took 213 ms with the bar on against 25 ms off, and 163 ms under `--hybrid`, per file. The loops now wait on a
condition variable their stop sites notify (CHANGELOG v0.17.55): 24 ms, and 71–85 ms under `--hybrid`. The remaining
~60 ms is GPU discovery before the first CUDA call, paid once per process and never for inputs under one GPU batch;
moving it needs device selection by UUID rather than `setenv`, which is not worth it for that cost. (On the 8-GPU server
it measured ~380 ms; see the OPEN item on GPU ordering.)

## SHIPPED v0.17.54: a slower GPU held the end of a hybrid decompress

Compress has declined GPU intake at the tail since v0.13.57; decompress never ran the check, and could not have: it
waited for producer-done, which decompress never set and which arrives ~0.2 s before the end behind a bounded reader.
Measured at `-T8` on 48 GiB of entropy-coded frames (24-core Gen3 host, two 11 GiB cards), the last GPU batches held
the run 0.6–1.2 s with the CPU pool idle. v0.17.54 arms the check from an estimate of the frames the reader has not
reached, compares payload-unit rates, and uses the makespan inequality: the stall fell to ~0 ms and the worst run from
5.79 to 5.22 s, with a median gain inside the noise (CHANGELOG v0.17.54). Hybrid still trails `--cpu-only` by ~0.1 s
there, and at `-T12` it ran 0.1–0.4 s slower **with zero GPU batches** — a bringup cost paid when the GPU never works,
and the next thing worth measuring. Still deferred: `--direct-stage` for decompress.

## SHIPPED v0.17.53: a wedged GPU decompress batch hung the run

A GPU decompress batch runs inline on its worker, so a CUDA call that never returned blocked the only thread that
could react and the writer waited forever for that batch's sequence numbers — compress has had the `--adapt`
deadline governor since v0.15.x, decompress had nothing under any flag. Measured with a stall injected before the
batch sync on a Gen3 host with two 11 GiB cards: a 120 s wedge left `-t --gpu-only` stuck at exit 124/121.2 s.
v0.17.53 adds an always-on watchdog that stops the device's intake at max(4x its batch EMA, 2 s), takes the batch
away at max(2x that, 6 s) by copying the undelivered tail back to the CPU, retires and detaches the wedged worker,
and exits fast once the output is complete: the same wedge now finishes at exit 0 in 13.2 s, byte-identical
(CHANGELOG v0.17.53). Deferred from the same review: decompress tail-aware GPU intake, and `--direct-stage` for
decompress.

## SHIPPED v0.17.52: PCIe Gen3 decompress takes the same default as every other fabric

From v0.13.0 through v0.17.51 a Gen<4 host decompressed `--cpu-only` whatever the input. On the Gen3 workstation
those v0.11.20 measurements no longer held: flagless CPU-only against `--hybrid` on 20 GiB real-file outputs,
hybrid was never slower (17.3 vs 19.4–20.4 s medium cold, 16.6–16.9 vs 20.0–20.3 s incompressible warm) — though
the wins were in-flight buffering, not GPU work, and faded at 60 GiB. v0.17.52 applies the Gen4+ residency rule on
every generation: warm input → `--cpu-only` (kept deliberately, for CPU time, VRAM and shared cards), cold or
unknown → `--hybrid` (CHANGELOG v0.17.52). **v0.17.86 removed the warm-input rule too:** decompress and `-t`
default to hybrid at any residency, and hybrid's own bringup check decides whether the GPUs start.

**Open from that work:**
- **Run the default suite on the Gen4+ GDS host:** the rewritten asymmetric-mode cell now evicts its archive to
  exercise the cold path; confirm eviction works there (a tmpfs `/tmp` would make those cells skip).

## SHIPPED v0.17.51: a trivially-compressed skip retired a GPU for the rest of the run

In hybrid decompress a GPU stream skips an all-trivial batch (every frame under 2%) and hands it back to the CPU.
Through v0.17.50 each skip counted toward a per-device streak, and a device that reached streams × 4 exited for
the rest of the run. `re_enqueue` returns skipped frames to the FRONT, so the device's other stream re-popped the
same frames within microseconds; with the CPU busy, one 4–8 frame batch crossed the streak. Found while checking
v0.17.50 on the 2-GPU workstation, where the exit fired in 8/8 `-t --hybrid -T1` runs of a 20 GiB medium-ratio
archive. v0.17.51 parks the stream until the front is not trivial: −21% on that shape, the all-zero-tail case the
exit was written for not regressed, inert at default threads (CHANGELOG v0.17.51). A new suite cell reproduces
the exit on a generated 1 GiB fixture and was mutation-tested both ways.

**Open from that work:**
- **The 8-GPU server may not exercise the new cell:** slower GPU bringup can let the single CPU thread drain the
  1 GiB fixture before a GPU pops a trivial batch, and the cell then SKIPs. Read that cell's line in the next
  default run there.
- **The CPU-only sink floor was not shipped.** On 20 GiB real-file outputs `--hybrid` won without doing GPU work —
  its larger in-flight budget buffered nearly the whole output. A 1,024-frame CPU-only sink floor matched that at
  20 GiB but bought nothing at 60 GiB (+3.6%, not significant) for 5× the RAM. The Gen3 decompress default itself
  was then unified with Gen4+ in v0.17.52.

## SHIPPED v0.17.50: the hybrid decompress queue floor reserved four times its own ceiling

On a cold 261 GiB archive the default backend lost to `--cpu-only` and held ten times the memory (written to a
real file: 120.78–135.93 s at 202.9–203.6 GiB peak RSS against 100.01–100.61 s at 20.5–20.8; v0.17.50 lands
at 106.03–109.45 s and 78.4–81.7 GiB). The cause was not GPU
throughput: `decompress_gpu` never told `HybridSched` its producer's depth ceiling, so the bounded-producer
rule that releases the queue floor — added in v0.13.66, for this exact latch — could not fire on any hybrid
decompress, and the AUTO factor drove the floor to 16,226 frames against a queue ceiling of 4,192. The 96-thread
CPU pool took nothing for ~14 s of a 40 s run. v0.17.50 declares the ceiling and, second, sizes the in-flight
budget of a decompress that ends at a writer by the sink rather than by consumer appetite (CHANGELOG v0.17.50).

**Open from that work:**
- **DONE: the workstation check passed.** v0.17.50 was no slower than v0.17.49 in every shape measured (cold
  `-t` at default threads and `-T1`, `-d` to `/dev/null`) and held 2–4× less memory. The premise above was wrong:
  the "11x" was two cards with the utilization scaler off against stock, not GPU against CPU — there two cards
  decompress ~4.5 GiB/s against ~20 GiB/s for 22 CPU threads. The check surfaced the one-way trivial exit, fixed
  in v0.17.51.
- **The trivial-batch exit is one-way.** A device that meets `streams * 4` consecutive all-trivial batches
  leaves for the rest of the run. On the benchmark archive all 8 exit within seconds and never return, whatever
  the remaining content looks like. Backing off and re-probing is the shape the rest of the scheduler is moving
  toward; exiting is not.
- **The AUTO factor's input is in two units on decompress.** `compute_auto_factor_` compares `cpu_rate_ema_`
  (COMPRESSED bytes/s on this path) against `gpu_rate_ema_` (decompressed), understating the CPU share by the
  compression ratio and biasing the factor toward the lockout. Now mostly moot — a bounded producer zeroes that
  floor — but still live wherever the producer is unbounded (`--throttle-frames 0`). `cpu_payload_ema_` already
  holds the right number and is only updated under `--adapt`.
- **What the GPUs contribute is still not measured in-run.** The scheduler's per-engine EMAs cannot answer it
  (duty-cycle bias — see the backend prior's comment), and the floor defect masked the question: with it gone,
  hybrid on this host is cpu-only plus a bringup. An in-run end-to-end probe (engaged window vs quiesced window,
  compared on overall rate) is the shape that would; state table first.

## SHIPPED v0.17.49: the GPU bringup decision stops sampling before the work starts

Default-mode decompress to stdout on the 8-GPU host ran at 25–26 GiB/s against 58–63 for `--cpu-only`: the
hybrid bringup sampler decided on one 0.15 s window that closed before the parallel reader's workers had
finished a frame, so it always engaged, and the run waited for a bringup it never used. v0.17.49 repeats the
window (CHANGELOG v0.17.49): 8 GPUs 28.25 to 60.25 GiB/s median, one GPU 28.94 to 55.12.

**Open from that work:**
- **NEXT: a device-count-aware guard.** `GPU_INIT_GUARD_SEC` is 4.0 s, but bringup measured 2.07–2.23 s for one
  GPU, 2.93–3.14 for two, 4.84–5.39 for four and 9.15–9.56 for eight. The decision runs before the first CUDA
  call, so the device count has to come from somewhere that does not initialise CUDA. The constants must hold on
  the 2-GPU workstation too, not only here.
  **v0.19.2 data point (no nvCOMP since v0.19.0):** one card's bring-up is now ~1.4 s, and the default
  hybrid decode of a 22 GiB archive at 8 CPUs flips about one run in three: the bound read 3.8 s against
  the 4.0 s price (skip, 5.05 s) or 5.7-6.0 (engage, 3.8-4.1 s), the reader's rate over the first 0.4 s
  deciding it (1,532 against 1,746 frames/s).
  **And the two-card ceilings hold with our own kernels** (97 GiB cached, 8 and 16 node-0 CPUs, engagement
  forced, --gpu-devices 2/4/8, three rotated rounds, wall s): decode at 8 CPUs 8.7-9.1 / 9.0-9.4 /
  10.4-11.2, compress 9.7-9.8 / 10.3-11.3 / 12.9-13.5, and the same order at 16.  Two cards now win
  where nvCOMP's tied: --cpu-only took 13.6 s to decode at 8 CPUs (nvCOMP's engaged 13.7-14.1) and 18.6-18.8
  to compress, so the default (two cards) is 1.5x and 1.8x; at 16 CPUs the decode ties (and the default
  declines) and the compress is 1.15x.
- **Bringup costs about a second per device.** Find where: if gzstd brings devices up one after another and the
  driver does not force that, doing them in parallel helps every GPU run. The bringup thread spent 7.5 s of
  system time in the NVIDIA driver on 8 GPUs (`os_acquire_rwlock_write`).
- **An engaged GPU slows a warm decompress on this host** (one GPU: 38.8–47.3 against 58.4–63.0 GiB/s). That is
  a hybrid scheduler policy question: state table first.
- **`--cpu-only` reader count, measured:** 48 readers 66.27–71.40 GiB/s against 61.07–64.83 for the default
  12 (+10%, non-overlapping) at +7 GiB RSS; the consumer then blocks on the queue 30–45% of its run.
- **More than 96 decompress threads collapses.** `-T 128` ran 40.86–51.55 GiB/s with 358–601 s of system time;
  `-T 192` was bimodal, 28.36–66.52 with up to 1,355 s. The automatic cap of 96 holds it off; `-T 0` would not.
  Unattributed.

## SHIPPED v0.17.48: the reader's last serial copy, and the memory a faster reader exposed

v0.17.47's frames that cross a 64 MiB block boundary were still copied on the ordered consumer. v0.17.48
removes that copy with a block overlap, then fixes the two costs it exposed: huge-page view blocks and a GPU
decompress queue one batch deep (CHANGELOG v0.17.48). `--cpu-only` 39.55 to 64.69 GiB/s median (1.64x),
8 GPUs 15.20 to 18.58 (1.22x).

**Open from that work:**
- **MEASURED, see SHIPPED v0.17.49 (+10% at 48 readers).** `--cpu-only`: the 12 reader threads bind, at 55–68%
  io each, while the consumer waits 1.0–1.9 s of a ~4 s run for blocks. The reader count is a static 12 by default; `--adapt` can scale it. Measure the reader
  count on this path before touching the default, which was left alone on compress for good reasons.
- **8 GPUs: the GPUs bind.** No stage is saturated and D2H (pageable output) is the largest share of batch
  time. The GPU worker threads' ~1M faults each are identified but not fixed: the output-buffer pool growing
  into new glibc arena heaps. `out_pool_waits` counts overdrafts past that pool and nothing reports it; report
  it before tuning the pool.
- **In-flight memory.** With the reader no longer the bottleneck, default-mode 8-GPU runs peak at 90–120 GiB
  (66–76 in v0.17.47), bounded by the frame throttle (8,192 frames, capped at half of RAM) and the view-pool cap
  (an eighth of RAM). Neither bound has been exercised on a small-RAM host.
- **Huge pages on a fragmented host.** `defrag=madvise` makes an advised allocation compact synchronously; only
  measured on a host with most of its memory free.
- **`--adapt`'s reader-pool controller** still has the per-reader normalisation blind spot (carried from
  v0.17.47): state table first.

## SHIPPED v0.17.47: the decompress reader stops copying every frame — and what binds next

The near-12 GiB/s 8-GPU decompress ceiling, and the near-15 GiB/s `--cpu-only` one, was the parallel prefetch
reader's single ordered consumer copying every frame out of its 64 MiB block. v0.17.47 hands those frames out
as views into the block (CHANGELOG v0.17.47): `--cpu-only` 14.66 to 40.08 GiB/s (2.73x), 8 GPUs 12.03 to 17.09
(1.42x).

**Open from that work:**
- **RESOLVED v0.17.48 (block overlap; profiled first: memcpy, not faults).** `--cpu-only`: the consumer binds
  again, at 73–78% of its thread, on the 12.5% of frames that cross a 64 MiB block boundary. Each is still copied piecemeal into a freshly reserved carry buffer, which may cost
  first-touch page faults as much as memcpy (not yet profiled). Candidates: a recycled carry buffer; sizing
  the frame by walking zstd block headers across the boundary so it is copied once; blocks aligned to frames
  using the seek table, subject to its trust rules.
- **IDENTIFIED v0.17.48, not fixed (output-buffer pool growth into new glibc arena heaps).** 8 GPUs: the GPU
  worker threads take about a million minor page faults each per 261 GiB run and wait in `munmap`, both
  present before v0.17.47. The source is not identified: output buffers are already pooled and
  gzstd already sets `M_MMAP_THRESHOLD` and `M_TRIM_THRESHOLD`.
- **`--adapt`'s reader-pool controller** classifies SOURCE_BOUND from the same reader counters normalised per
  reader thread, so it has the blind spot the `[READER]` line had. Changing it is an `--adapt` policy change:
  state table first.
- **Memory.** Views raise 8-GPU peak RSS by about 16 GiB (51–58 against 34–41 GiB). The cap bounds them at an
  eighth of available RAM, but no small-RAM host has exercised it yet.

## CLOSED v0.17.86: the tail-yield run that "decided a GPU intake and never yielded" was a correct decline

Observed once in v0.17.82's suite run; the decision's direction was not captured. Reproduced in v0.17.86 with
`GZSTD_DEBUG_TAIL_PARK_DELAY_MS`: the worker's unlocked check logs the decision, the yield line is logged only
when it parks under the queue lock, and if the CPU drains the queue in between it never parks. 6 of 6 hooked
runs: `-> decline`, 0 GPU batches, output identical, no yield line. Not a product defect; the suite cell read
a correct run as a failure. The cells now assert the decision's direction, and a third cell holds the window
open (CHANGELOG v0.17.86).

## FIXED v0.17.80: the decompress tuner's shared VRAM ceiling never matched what a device ran

Replaced by per-device tuners that measure only what ran (see CHANGELOG v0.17.80). The original
report follows.

**Follow-ups, 2026-09-29.**
- **CLOSED v0.17.81:** the 16 MiB decompress loss without `--adapt`. The tuner now drops each
  stream's first batch at a new size (it pays for buffer growth), closes long windows at two
  batches, and starts from bytes per batch by frame size. The result: 10.3 s became 9.1 s, the
  best pinned batch.
- **CLOSED v0.17.81:** a real mixed-card run, an H100 PCIe with an H100 NVL. Each card found the
  same batch on its own.
- **CLOSED v0.18.1: compress starts by the card.** Measured on the 11 GiB cards at v0.18.0
  (the CHANGELOG's v0.18.0 entry has the table): the compress kernel runs best at 32–64 MiB a
  batch there, not the H100's 512 MiB, and the walk down from 32 x 16 MiB left auto 6–12% behind
  the best pinned batch. The start now scales by the card's L2 cache against a 48 MiB reference:
  the 2080 Ti starts at 2 x 16 MiB and 32 x 1 MiB, while the H100 is unchanged (checked at
  v0.18.2: L2 reads 50 MiB on the PCIe cards and 60 MiB on the NVL cards, and both start at
  32 x 16 MiB and 256 x 1 MiB with nothing lowered). Auto now trails
  the best pinned batch by ~3.5% at 16 MiB frames (16.85–16.94 s against 16.29–16.37) and ~1% at
  1 MiB (14.62–14.69 against 14.45–14.49).
  - **Still OPEN:** the L2 proxy is fitted to two architectures (Turing; Hopper PCIe and NVL). An
    Ampere or Ada card is the next data point: big-L2 Ada cards are capped at the H100 target and
    unmeasured.
  - ~~**Still OPEN:** decompress auto trails by 3–5% at 48 GiB (2–15% at 24 GiB).~~ **FIXED v0.18.41
    for several devices.**  Re-measured on 2-6 H100s (a 36 GiB archive, cached, --gpu-only -d) it
    trailed the best pinned batch by 15-25%, for two reasons: the 2 GiB start was one H100's, so
    across four or six cards the run ended before the tuner measured anything else (start now an
    eighth of a device's share: 64 on four cards, 32 on six); and its doubling into a size never run
    paid ~1 s setting up that size's host buffers on a run too short to pay it back (now under the
    same cost gate as exploring past the allocation, for a known input size).  Auto 6.94-7.27 ->
    5.68-5.96 s on 2 cards (pinned best 5.86-6.04), 6.01-6.31 -> 5.35-5.59 on 4 (5.01-5.28), 6.62-7.20
    -> 5.69-6.29 on 6 (5.45-6.09).  One card unchanged (its start was measured).
- **CLOSED v0.18.1: a source-bound reading no longer freezes the tuner.** It was a latch
  (`SETTLED` at the current batch, never released, nothing recorded). A 0.6 s reading at the end
  of warm-up froze every fresh-profile `--adapt` GPU compress at its start on the two-card Gen3
  host (20.84–20.89 s, against 18.4 without `--adapt`). It is now a hold: a window that closes
  while the run reads source-bound timed the reader, so it is discarded, along with the first
  window after the reading ends. Fresh `--adapt` now runs 16.82–17.10 s, the same as plain auto,
  and leaves a batch for the next run.
  - **Still OPEN:** the classifier itself. Its first post-ramp sample transitions WARMUP at once
    (no hysteresis, by design), and on that host the first sample reads source-bound: the reader
    pool starts at 3 threads where the profile's runs start at 4. The hold makes the blip cost
    nothing measurable; nothing else acts on it in compress.
- **CLOSED v0.18.1 (doc):** the `--gpu-batch` help described the defaults from before v0.17.81.
- **CLOSED v0.18.2: a CPU rebuild into `/dev/null` exited 3** (since v0.15.72). The rebuild probe
  asked only whether the output seeks; the null device seeks and cannot be truncated. It now asks
  what discarding means: truncate a file, nothing for the null device, and refuse anything else
  that keeps what was written (a block device, a tape), like a pipe.
- **OPEN:** a pair of cards that genuinely want different batches (an H100 with a 2080 Ti) is not
  available on one host, so only the synthetic two-peak cell covers it.

Found by an independent round on v0.17.68, pre-existing and NOT introduced by it. Decompress leaves
`SharedTuneState::vram_ceiling` at its default 1024 while real intake clamps locally,
`pop_n = min(tuner_batch, per_stream_cap)`. So the tuner can propose — and `g_adapt_settled_batch`
can persist to the per-machine profile — a batch size no device ever ran, and a throughput sample
taken at the clamped size gets labelled with the unclamped one. Every mid-run shrink widens the
gap, and v0.17.68's regrow narrows it again, so the error is not even stable within a run.

Not a patch: `per_stream_cap` is per device and `vram_ceiling` is shared across devices, so lowering
the shared one to match the weakest card would penalise healthy cards and needs reversible state of
its own. The decision is whether the tuner should carry a per-device ceiling or whether its samples
should be tagged with the batch actually executed. **Whichever way it goes, `--adapt`'s persisted
verdict is the thing at risk** — a profile that records an unattainable batch is worse than one
that records nothing.

## After the v0.17.40–44 review arc: 1 and 2 CLOSED; 2b's two-card question and 3 still OPEN

Three residuals from seven review rounds on `--gds-only -d`. None is a defect in
shipped behaviour; each is a measurement or a decision that has not been made.

### 1. `--direct-read` on a cold decompress — DECIDED: warn, and the fix is now costed

**RE-MEASURED 2026-09-18** on the 8-GPU server, 12 GiB entropy-coded archive, `--cpu-only -t`, cache dropped before
every run, n=3, ranges non-overlapping:

| arm | wall | host CPU (user + sys) |
|---|---|---|
| default | **3.33 / 3.44 / 3.44 s** | ~70 s (41 s of it SYSTEM) |
| `--direct-read` | **7.46 / 7.86 / 8.05 s** | ~38 s (3.2 s system) |

The gap WIDENED from the 31% first recorded here to **2.3x**, because v0.17.47's zero-copy reader made the fast path
faster while this one stayed single-threaded. The mechanism is one line: `probe_preadable_input()` returns -1 for
`opt.direct_read`, so the parallel prefetch reader never engages.

**Shipped: a warning.** An explicitly-set `--direct-read` on a decompress large enough to have used the parallel
reader now says so, names the reader count it gave up, and states the trade in both directions (2.3x slower, about
half the host CPU). `--adapt` is deliberately exempt: its read-path priors are direction-keyed
(`priors.dir[compress?0:1]`), so a decompress compares decompress-measured rates and its explore-once probe stops
choosing this path by itself — checked, not assumed. The help no longer claims concurrent O_DIRECT contends, and one
cell covers the warning (mutation-proven against a build without it).

**SHIPPED v0.17.66: the parallel reader takes O_DIRECT.** The blocking rule was a COMPRESS result. MEASURED on this
device, 3 GiB per arm: 1 reader O_DIRECT 4.17 GiB/s, 4 readers 4.92, 12 readers 4.41, against buffered 2.31 and 3.70.
Cold 12 GiB `-t`, n=3: the flag went from 7.32-7.58 s to 3.68-3.69 s against a 3.43-3.47 s buffered default, at half
the host CPU (~35 CPU-seconds against ~70). Alignment is handled by rounding each tail-reaching block's request up into the
allocator's 2 MiB-rounded capacity; a refusal at read time degrades to the held descriptor and says so once at -v
(`GZSTD_DEBUG_MT_DIRECT_EINVAL=1` forces it, because no local filesystem here refuses). `GZSTD_DEBUG_MT_DIRECT=0`
keeps the old single-stream shape for an A/B. See CHANGELOG v0.17.66.

**CLOSED 2026-09-21: the Gen3 workstation A/B confirmed it.** 4.1 GiB cold archive, `-t --cpu-only`, median of 5 with
rotated arm order:
- O_DIRECT MT **1.64 s** (1.63-1.66, 0.70 s sys);
- buffered MT 2.30 s (4.44 s sys);
- the old single stream 2.71 s.

That is 1.40x over buffered and 1.65x over the single stream. The device ceiling is `dd iflag=direct` at 1.34 s, and even
raw `dd` prefers O_DIRECT on that fabric.

The shape INVERTS against the server, where buffered led (3.45 against 3.69 s). But both boxes agree on what the flag
controls: parallel O_DIRECT beats the single stream. The "concurrent O_DIRECT contends" rule stands only where it was
measured, the 12-way COMPRESS reader. No rule and no revert.

### 2. v0.17.42–43 small-VRAM validation — DONE, and it found a defect (fixed v0.17.45)

Run on the workstation's two 11 GiB cards. The new geometry held: on a 1 MiB-frame archive
`GZSTD_DEBUG_ENSURE=1` showed one allocation per stream with `comp 1052672` / `decomp 1048576`,
and the halving loop and reserve retry fired for real (256 -> 177 -> 88), not just under fault
injection. But GPU decompress of a default-geometry archive was lost entirely — 0 of 193 frames on
the GPU at exit 0 — because a correctly handled allocation failure left CUDA's per-thread last error
armed for the verify launch to read. See CHANGELOG v0.17.45; `GZSTD_DEBUG_REAL_BRINGUP_OOM` and
`GZSTD_DEBUG_REAL_PINNED_OOM` now reproduce it on any card.

**CLOSED 2026-09-21: the suite totals for the GDS-unavailable host were MEASURED.** On the workstation
(v0.17.68), the `-e` run was green at 596 ran / 0 failed / 11 skipped of 607. The GDS delta of 11 was
taken from the skip-list diff, and it holds in `--extensive` as well as the default run. (The 555 / 424
derived here earlier described an older baseline.)

**Follow-ups from that work:**
- DONE: suite cells for the two REAL-OOM hooks, mutation-proven against a build with the 13
  consumes removed (stock passes 3 of 3, the mutant fails 3 of 3, hooks disabled report NOT
  TESTED). Adding them exposed a DEFAULT baseline 9 behind since v0.17.31 — a GPU+GDS host ran 428
  against 419 — so `EXPECTED_TESTS` is now 430 / 561 with a no-GPU delta of 94, and `AGENTS.md`
  matches.
- Latent instances of the same rule: handled CUDA failures that do not consume their error on the
  compress worker (stream allocation, reserve), the seek-frame decode and the XXH64 self-test. No
  last-error read happens on those threads today, so nothing is broken — but the rule is only
  robust if every site follows it.
- DONE: the v0.17.15 multi-GPU wedge cell runs on two real cards (the two with the most free VRAM, by
  UUID) and asserts both engaged. Under the suite's one-GPU mask its `--gpu-devices=2` had got one
  device — the configuration its own comment says cannot fail — so it never discriminated in a default
  run. Mutation-proven: a build restoring the pre-v0.17.15 failure-keyed rescue fails 5 of 5 ("exit 1:
  writer wedged"), the fixed build passes 5 of 5.

### 2b. The GPU utilization batch scaler — REMOVED in v0.17.46

`util_scale` shrank each GPU intake by NVML utilization — the fraction of TIME any kernel ran, read
right after gzstd's own batch, so it measured gzstd. It began as v0.11.3's pause-when-busy backoff for
a shared server, became proportional in v0.11.4 (recorded positive without a measurement), and its
code comment later justified it as keeping multi-GPU completions in order for the writer.

Measured before removal (CHANGELOG v0.17.45 and v0.17.46), scaler off against on, interleaved reps:
two 11 GiB cards were **11.0x** faster without it, two H100s **1.60x**, eight H100s not measurably
different — an upstream cap near 12 GiB/s binds first — though stock still burned 26% more CPU there
and ran about 3x noisier. The writer's head-of-line time was lower without it in every multi-card
arm (eight H100s: 17.3–24.2% against 31.9–45.0%), so it did not serve its stated purpose either. The
launch-style dependency (it only ran when device ordering had initialised NVML) went with it.

**Open from that work:**
- RESOLVED v0.17.47: the cap near 12 GiB/s on the 8-GPU host was the parallel reader's single ordered
  consumer copying every frame. See "SHIPPED v0.17.47" above.
- **Two-card linearity cannot be read from the device-count curve.** One H100 ran 3.68 GiB/s and two
  ran 10.45 (2.84x), because other resources (throttle budget, reader fan-out) follow the device
  count. The ~9% two-card residual seen on the 11 GiB cards needs per-card arms with those held.
- If unequal devices ever need balancing for the in-order writer, balance on measured per-device
  throughput, not utilization.

### 3. The comparison that would actually settle GDS's case is a LOADED box

Cold and quiet on this server, `--cpu-only -t` at its default read path beats
`--gds-only` on wall clock by ~9% (19.49 vs 21.35 s median) while burning
**~305 s of host CPU against ~24 s — 15.8 cores against 1.2.**

Every GDS number in this file is from a machine doing nothing else, which is the
condition least able to show what the flag is for. `project_adapt_contention_curve`
already says the crossover is CORES AVAILABLE, not "the box is busy". The missing
experiment is both arms under concurrent load: at what point does 15.8 cores versus
1.2 stop being an efficiency footnote and start deciding the wall clock? Until that
is run, "GDS is a contention-resilience win" remains a reasoned claim rather than a
measured one on this hardware.

## libcufile statistics when loaded with dlopen

The underlying libcufile 1.13 defect remains: setting `cufile_stats`
to any non-zero value in cufile.json makes the process die of SIGSEGV inside libcufile's ELF
destructor at `_dl_fini`, **after `main` has returned 0 and with the archive byte-identical on
disk**. Reproduced in 17 lines of C that dlopen libcufile, call `cuFileDriverOpen` and return —
no CUDA, no I/O, no gzstd. The same probe *linked* against libcufile exits 0.

| libcufile loaded via | `cufile_stats=0` | `cufile_stats != 0` |
|---|---|---|
| linked | exit 0 | exit 0 |
| dlopened | exit 0 | **SIGSEGV** |

gzstd cannot switch to linking: a `DT_NEEDED` entry resolves before `main`, so the portable binary
would refuse to *start* on every host without GDS installed. Neither `cuFileDriverClose` nor
`dlclose` prevents it, and it is **not** a libstdc++ ABI mismatch (`LD_PRELOAD`ing the system
libstdc++ changes nothing). Since v0.17.76, a `--gds-only` run with statistics enabled re-executes
once with libcufile preloaded before it consumes any input, so its counters can be read without
the exit crash. The table above describes the underlying library behavior without that workaround.

**Why it matters anyway:** that setting is the only way to read cuFile's per-process `posix=`
counter, which is the only trustworthy proof `--gds-only` really used peer-to-peer DMA — the
`[GDS] N aligned transfers, 0 unaligned` line counts alignment *eligibility* and was
mutation-disproven as routing evidence at v0.17.8. The preload workaround makes the counter
usable; revisit it if a future libcufile fixes the destructor.

## Tooling gap: `gzstd-benchmark.sh` has NO `--tar` coverage -- MOSTLY CLOSED v0.18.63

**v0.18.63:** `--tar` adds create, extract and one-member seek-extract rows on two corpora (the test files
as a few large members; many small files sampled across one of them), beside GNU tar + zstd, for the
baseline rows at every `--cpus` allowance.  Extract times include a sync of the destination.  Covered:
items 1, 3 and 4 below, and item 2's parallel path.  **Left:** the serial extract (a piped archive,
`--keep-going`).  (A decode's GPU share needed gzstd's `--stats-json` to record decode devices, which it
did for compress only; fixed in v0.18.63.)  The section as written:

The benchmark sweeps plain compress/decompress across batch sizes, streams, threads and levels.
It does not invoke `--tar` **at all** — zero occurrences in the script. So the entire tar path is
unbenchmarked: archive creation, the assembly reader, the parallel extract path, and seek-extract.

**Why this matters more than it looks.** Most of the correctness work in v0.14.x–v0.15.x landed in
exactly that path, including per-member identity validation added to the assembly reader's hot
loop in v0.15.95–97. When performance was finally checked after that arc, the benchmark could not
answer the question — it exercises none of the changed code — and the check had to be done with a
hand-built A/B against a `git worktree` of the previous release. That is not repeatable and it is
not recorded anywhere the next person will look.

What it should cover, in rough priority:

1. **`--tar` create** on two corpora, because they stress different things and the first one
   hides regressions in the second: a few large members (throughput-bound, ~12 GiB) and *many
   small* members (per-member-bound, ~40k files). The v0.15.97 check found no regression on
   either, but only the second could have detected a per-member cost at all.
2. **`-d --tar` extract**, both the parallel and the serial fallback paths.
3. **Seek-extract** (`-d --tar ARCHIVE MEMBER...`) against an indexed archive — the one path with
   a completely different cost model, since it preads only the frames a selection touches.
4. Compare against `tar --zstd` for the same reason the `-l` output is compared against
   `tar -tvf`: parity claims need a measured baseline, not an assertion.

Until this exists, **any statement about tar performance is unmeasured** — the suite proves
correctness there and nothing proves speed.

---

## Phase 1: Scheduling Overhaul

### 1.1 Remove 2-GPU Decompress Cap
**Priority: High | Complexity: Low | Status: DONE (v0.11.x)**

Previously decompress defaulted to 2 GPUs based on early PCIe bandwidth assumptions. Now uses all available GPUs.

- Removed hardcoded `device_count = std::min(device_count, 2)` for decompress
- `select_best_gpus()` returns all viable GPUs
- (Utilization-scaled dispatch for partially busy GPUs was removed in v0.17.46 — see 1.2.)

### 1.2 Utilization-Scaled GPU Batch Sizing
**Priority: High | Complexity: Medium | Status: REMOVED (v0.17.46; was DONE v0.11.4)**

Scaled each GPU intake by `max(0.05, (100 - gpu_util%) / 100)`, queried after every batch. NVML
utilization is the fraction of time any kernel ran, so reading it right after gzstd's own batch
measured gzstd itself: the scaler cut its own batches (11.0x slower on two 11 GiB cards, 1.60x on two
H100s) and never reduced the writer's head-of-line time. See section 2b and CHANGELOG v0.17.46.

### 1.3 Rate-Matched Dispatch (CPU/GPU Throughput Calibration)
**Priority: Medium | Complexity: Medium | Status: SUBSUMED by v0.15.4 ranked-engine overflow dispatch** — every engine (CPU pool + each GPU device) is ranked by live per-device EMA and the generalized tail-yield inequality dispatches; the vestigial RateMatchState was deleted (its allowance was read by nothing).

RateMatchState struct exists with EMA-smoothed throughput tracking and CPU frame allowance calculation. CPU throttle (`cpu_may_take()`) is implemented but **disabled for debugging** since v0.11.9.

Needs re-evaluation on a quiet dedicated machine. The throughput measurement was unreliable on shared machines (the workstation) where background load skews the calibration.

### 1.4 Sequential Frame Assignment
**Priority: Medium | Complexity: Low | Status: TRIED, REVERTED (v0.11.1)**

Round-robin ticket system forcing GPUs to pop in order. Serialized the pop operation  GPU 1 couldn't pop until GPU 0 finished popping. With `pop_batch_greedy` blocking for enough frames, 7 GPUs sat idle while 1 waited.

**Verdict:** The per-GPU result slots (v0.11.11) solved the writer ordering problem without serializing the pop. This item is cancelled.

### 1.5 I/O Thread Pinning
**Priority: Low | Complexity: Low | Status: TRIED, DISABLED (v0.11.5)**

Pinned reader to core 0, writer to core 1. Hurts on shared machines where all cores are loaded by other users  the OS scheduler is better at finding idle moments across all cores than a fixed pin on a busy core.

**Verdict:** Keep disabled by default. Consider adding `--pin-io` flag for users on dedicated machines. Low priority.

### 1.6 CV-Based CPU Worker Scheduling
**Priority: High | Complexity: Medium | Status: DONE (v0.11.21)**

Replaced 9 × `sleep_for(1ms)` poll loops with condition variable waits. CPU workers block on a dedicated `cpu_cv_` and wake in microseconds when conditions change (new task pushed, GPU releases semaphore, producer done).

- Eliminates wasted CPU cycles from poll loops
- Critical for long-running jobs (TB+ files) where sleep overhead compounds
- No measurable throughput change on 8 GiB files; wins on large workloads

### 1.7 Early Memory Release
**Priority: Medium | Complexity: Low | Status: DONE (v0.11.22)**

Release input data buffers immediately after consumption (compression, H2D upload) instead of holding until end of processing cycle.

- +7% on mixed.bin (high frame churn data)
- Reduces peak memory footprint for large files
- GPU compress: guarded by `!rescue` to preserve rescue path in hybrid mode

### 1.8 Writer Backpressure → FrameThrottle (Compress + Decompress)
**Priority: HIGH | Complexity: Medium | Status: DONE (v0.11.24→v0.12.0)**

Prevents workers from producing data faster than the NVMe can write. Evolved through three designs:

1. **v0.11.24–v0.11.42:** `WriterBackpressure` with byte-based hysteresis (4 GiB high / 2 GiB low water marks). Required `writer_stalled_` escape hatch to avoid deadlock from out-of-order frames inflating the backlog.
2. **v0.12.0:** `FrameThrottle` counting semaphore (512 max in-flight frames). Workers acquire permits before popping; writer releases permits after writing. Deadlock-free by construction (FIFO queue guarantees the writer's next frame is always in-flight). Removed ~60 lines of complexity.

> **⚠️ That parenthesis was false for four years, and this is the sentence that hid it.**
> "FIFO queue guarantees the writer's next frame is always in-flight" was true only while a
> *single* reader existed to make it true for free — it was asserted here, in
> `TaskQueue::re_enqueue`, and at two output pools, and enforced nowhere. The multi-reader
> pooled reader broke it three separate ways, all of which wedged permanently
> (v0.15.66–v0.15.67; see CHANGELOG). It now holds because it is *enforced*: `TaskQueue::push`
> inserts sorted by seq, the four per-worker output pools overdraft instead of blocking, and
> `FrameThrottle::acquire_or_overdraft` lets the writer's next-needed frame past an exhausted
> budget — because a reader can claim a chunk index before the frame reaches the queue at all,
> which no amount of queue ordering can fix. **Do not restate the guarantee without saying
> which mechanism enforces it.**

- Decompress (v0.11.24): sys time 19m → 6m, throughput +56% on 432 GiB hybrid
- Compress (v0.11.29): wired for `compress_cpu_mt`, `compress_gpu`, and rescue workers
- GPU throttle (v0.11.31): GPUs now wait before `pop_batch_greedy`  fixed 28% write drain issue where 8 H100s overwhelmed the NVMe
- `--cpu-batch` now ignored in `--cpu-only` mode (caused 10m26s sys time stop-and-go)

### 1.9 Graceful GPU VRAM Handling
**Priority: HIGH | Complexity: Medium | Status: DONE (v0.11.26v0.11.29), EXTENDED v0.17.31**

Survive VRAM exhaustion on shared GPU machines without hanging or producing truncated output.

- Graceful GPU skip with frame re-enqueue to other GPUs/CPU
- Reader never aborts on single GPU failure
- Writer deadlock detection (5s timeout → hard error + cleanup)
- `die()` reports cleanup of incomplete output files

**v0.17.31 — the original DONE was true of its own guarantee and still left the feature dead.**
Nothing hung and nothing was truncated, but on an 11 GiB consumer card *every* GPU decompress
silently finished on the CPU at exit 0, because the fit test only reacts to a `cudaMalloc` that
FAILS and 256 x (16+16) MiB genuinely fits in 11 GiB. What did not fit was everything allocated
after it. **Surviving exhaustion and remaining usable are different properties, and only the first
was being checked.** Now: a `cudaMemGetInfo` headroom cap at bringup (mirroring compress, with the
reserve in the per-slot cost), and surrender-then-shrink at both mid-run allocation sites plus a
launch-retry on compress — see the v0.17.31 CHANGELOG entry.

- ~~Retry limit (10 attempts) prevents infinite allocation loop~~ **REMOVED v0.17.31 from the
  reserve path.** A counter bounding a loop that already halves can only stop it EARLY: 10 is
  invisible at batch 176 (8 halvings to reach 1) and wrong at 1621, where it takes 11 — it would
  have given up at batch 2 on exactly the large-VRAM hardware it was meant to protect. Termination
  comes from the batch-of-1 floor, not from counting.

### 1.10 Event-Driven GPU Completion (replace the completion-poll yield)
**Priority: Medium | Complexity: High | Status: DONE (v0.14.70)**

The compress GPU worker's poll loop (intake → submit → `cudaStreamQuery` spin → sync
drain) is replaced by a per-device **drain thread**: the worker submits and records a
per-stream `ev_done` (`cudaEventBlockingSync`), pushes the stream onto a FIFO; the drain
thread pops the FIFO in submit order, parks in `cudaEventSynchronize` (an OS block, not a
spin), and does readback + delivery in the single `gpu_drain_batch` path.

Design decisions (see CHANGELOG v0.14.70 for the full rationale):
- Chose the "`cudaEvent_t` + completion thread" variant over `cudaLaunchHostFunc`: host
  functions are documented to NOT run when the batch faults, which would turn every GPU
  fault into a hang; the event-sync thread sees the error and routes it to the abort path.
- FIFO (submit-order) drain is writer-optimal: submit order = pop order = seq order, so
  the in-order writer's head-of-line frame is always at the front of some device's FIFO —
  this strengthens the deadlock-freedom argument rather than weakening it.
  **⚠️ "pop order = seq order" is another statement of the premise annotated at the
  `FrameThrottle` entry above, and it needs the same caveat**: it holds only *within* one
  device's FIFO. The writer needs the global minimum unwritten seq, which may sit in another
  stream, in a per-worker pool, or — as v0.15.67 found — not yet in the queue at all.
- `[[project_throttle_hybrid_deadlock]]` invariant preserved (wait without permits →
  acquire → non-blocking pop); the v0.14.60 self-busy special case is structurally
  obsolete and deleted.  Aligns with `[[feedback_no_fixed_waits]]` — no spin remains.
- The drain thread runs the abort protocol itself on failure so a blocked worker always
  wakes; `wait_for_gpu_yield` and `acquire_out_buf` gained `g_gpu_aborted` escapes.

Decompress is out of scope: its GPU worker synchronizes inline per batch (required by
`GetTempSizeSync`) and has no poll loop.  See 1.11 for what decompress could still gain.

### 1.11 Decompress GPU Pipelining
**Priority: Low (Gen4+ only) | Complexity: High | Status: EVALUATE — premise narrowed by v0.15.2** — the Gen4+ decompress default is now residency-informed (warm inputs run cpu-only, where the GPU path isn't used at all), so this optimization only matters for cold/hybrid decompress; profile there before investing. (v0.17.86: warm inputs default to hybrid as well; the GPU path is still unused there whenever hybrid's bringup check skips it.)

**v0.18.75 MEASURED (8-H100 server, 64 GiB from tmpfs, `-d --gpu-only` to /dev/null): THIS IS NOW
THE LEVER.**  With gzstd's own decoder (gzdec.cu) and registered output buffers, one card's 2 GiB
batch is H2D 38 ms + kernel ~47 ms + D2H 52 ms, all in series: 11-12 GB/s a card.  Overlapped, the
batch would cost about its longest stage, ~55 ms, roughly 2.5× a card.  `--gpu-streams 2` and `3`
measured no gain (8.6-9.3 GB/s either way before the registered buffers): one thread per card runs
each stream's body to completion, so S0 and S1 alternate.  **The blocker is the reclaim registry**:
`GzDecompInflight` holds ONE in-flight batch per device, so two batches in flight on one card (two
streams, or one thread submitting while it delivers) need it per stream, with the reclaimer,
demotion and exit accounting to match.  Item 2 below is DONE in v0.18.75: the decoder's workspace
is host arithmetic, so there is no query and no sync.

**v0.19.1: ITEM 1 DONE ACROSS BATCHES, on one or two cards.**  The worker leaves each batch
launched, with its statuses, sizes and checksums queued behind the decode into pinned memory, and
completes it after the next batch is uploaded and launched: batch n copies back while n+1
decodes.  `GzDecompInflight` holds two batches per device; a reclaim takes both, in sequence
order (suite: `GZSTD_DEBUG_DECOMP_STALL=-1:60:sync:2`).  Before any intake wait that can block,
the worker lands what it launched.  MEASURED, 64 GiB to /dev/null, `--gpu-only`: one card 5.7 ->
3.65 s, two 4.1 -> 3.2; the default hybrid on one card at 4 CPUs 5.6-5.8 -> 4.3; `-t` one card
4.5-4.8 -> 3.6, three 3.1-3.2 -> 2.8.  Left:
- **Three cards and more take one stream for `-d`.**  Their copy-backs overlap, frames wait for
  the writer's order in registered output slots (~190-250 against ~30), and each slot is paid to
  register and again at exit (200: +0.5 s from exit_group to reaped).
  **v0.19.2: huge-page slots (a fifth the cost to pin and to unpin) did NOT lift it.**  Three
  cards, first batch to last byte: one stream 1.65-1.75 s, two 1.46-1.70, two with every slot
  pre-registered 1.14-1.32 -- the pipeline is worth ~0.5 s, and the slots take it back: pipelined,
  ~cards x 2 batches of frames wait ahead of the writer (466 slots, 7.3 GiB, ~1.8 ms each with three
  cards faulting at once, then unpinned at exit), against 71 at one stream.  A lower slot cap
  (128-384) changed nothing.  What would lift it is a copy-back that needs no slot per frame ahead of
  the writer: decoded frames left in VRAM until the writer's order reaches them, say, or copy-backs
  ordered across cards (which serialises them onto one card's link rate unless bounded).
- **DONE v0.19.2: the upload overlaps.**  Each stream's batch goes up through a registered 256 MiB
  ring, copied by the worker and up to three helpers while the card takes the chunk before: one
  card's batch 75.8 -> ~60 ms, wall 10% faster on one card, neutral on two (bimodal), ~4% on three.
  **Open: the two-card bimodality looks like NUMA.**  Two node-0 cards, GPU span, 3 rounds: the
  whole process bound to node 0 (numactl --cpunodebind=0 --membind=0) staging 1.52-1.54 s against
  1.54-1.66 without; unbound 1.60-1.69 against 1.52-1.64.  Pinning only the GPU decode workers to
  their card's node (sysfs numa_node; tried, reverted) was mixed: two cards mostly better
  (1.47-1.51, one 1.79, against 1.57-1.78), three bimodal and twice worse (2.00-2.06 against
  1.73-1.83).  The reader's blocks, the output slots and the page cache all have a node too.  --gpu-only only: in a
  hybrid run the helpers cost the CPU pool more than the copy saves (8 CPUs +5%, 12 CPUs +7%).
- **Left on one card: the worker thread now bounds the cycle** -- copy ~15 ms + 128 per-frame D2Hs,
  each synced, ~40 ms.  An async bulk D2H of the batch into slots taken up front would free it, and
  the XXH64 pass (~12 ms on the card) could move off the chain.
- **Slicing one batch into K launches does not work** (v0.19.1 attempt, reverted): gzdec has a
  per-launch floor of ~10 ms + 0.4 ms a frame, so K=2/4 broke even and K=8/16 lost.

The decompress GPU worker is deliberately simple, not optimal: each batch runs
H2D → `GetTempSizeSync` (forced mid-submission sync) → kernel → sync → per-frame D2H,
fully inline.  Three known inefficiencies:

1. **No intra-device overlap.**  Multiple `--gpu-streams` only rotate buffers; H2D,
   kernel, and D2H serialize per device.  A compress-style drain thread (1.10) would
   pipeline H2D(n+1) ∥ kernel(n) ∥ D2H(n−1).
2. **Per-batch `GetTempSizeSync` stall**, even when the temp buffer didn't grow.
   Cheapest first step: query a conservative bound once and re-query only when the
   batch's max frame shape grows (compress already sizes temp once at init).
3. **Reader-side copy** on the GPU path (refcounted slot release is a long-open
   follow-up — see reader-path notes).

Why it has NOT mattered yet: pipelining only helps where GPU decompress wins at all.
On PCIe Gen3 the D2H of the decompressed output (2–4× the input bytes) is the structural
ceiling and cpu-only is both the default and the fastest.  `--tar` extract is
write-bound (~4 GiB/s converged across backends).  So the observable win is confined to
Gen4+ machines on non-tar decompress — and there the higher-leverage fix is that the
**default backend choice is wrong on Gen4+** (picks cpu-only where GPU wins; the
unblocked first slice of `--adapt`).  Fix the default first, then profile: if the GPU
path becomes the chosen backend and profiling shows kernel/H2D idle during D2H, port the
1.10 drain-thread design.  Item 2 is safe to do independently any time.

---

## Phase 2: Persistent Auto-Tuning (`~/.gzstd/`)

### 2.1 Per-Machine Performance Profile
**Priority: Medium | Complexity: Medium | Status: SUBSUMED by v0.15.1** — `${XDG_CACHE_HOME:-~/.cache}/gzstd/profile.json`, hardware-fingerprint-keyed, EMA-merged, driver-mismatch quarantine.

Create `~/.gzstd/` directory on first run. Store tuning data:

```
~/.gzstd/
  profile.json          # machine fingerprint + tuning results
  tuning_history.csv    # raw measurements for analysis
```

**Machine fingerprint:**
- CPU: model, core count, cache sizes, NUMA topology
- GPU: model(s), VRAM, PCIe gen/width, driver version
- Storage: detected NVMe model, measured sequential write speed
- Kernel: version, io_uring support (tested, not assumed)

**Stored tuning data:**
- Optimal compress batch size per GPU model
- Optimal decompress batch size per GPU model
- CPU throughput per core (GiB/s for compress and decompress)
- GPU throughput per device (GiB/s for compress and decompress)
- NVMe write throughput (GiB/s, for writer thread sizing)
- CPU/GPU ratio for rate-matched dispatch

**Why it matters:** On 8 GiB files where total runtime is 3-6 seconds, the auto-tuner spends 2-3 seconds rediscovering optimal batch sizes every run. On the workstation where the answer is always "batch=8 for compress," this is pure waste. *(Historical, from the v0.11.x era. Measured 2026-10-06: 4 x 16 MiB is that box's best compress batch, and v0.18.1 starts there. `--adapt` has kept per-device batch priors since v0.17.80.)* A cached profile would eliminate the exploration phase.

### 2.2 Calibration Run
**Priority: Medium | Complexity: Medium | Status: SUBSUMED by v0.15.1 `--calibrate`** — memfd corpus through the real readers, warmup passes off the clock, seeds the profile.

`gzstd --calibrate` runs a quick benchmark suite (30-60 seconds):
1. Small compress/decompress on CPU (measures per-core throughput)
2. Small compress/decompress on each GPU (measures per-device throughput)
3. Sequential write benchmark (measures NVMe speed)
4. Stores results in `~/.gzstd/profile.json`

Subsequent runs read the profile and start with known-optimal settings. The runtime auto-tuner still runs but converges instantly since it starts at the right point.

### 2.3 Automatic Profile Updates
**Priority: Low | Complexity: Low | Status: SUBSUMED by v0.15.1/v0.15.7/v0.15.8** — every clean ≥3 s --adapt run EMA-merges its measurements; read-path and writer-probe verdicts persist latest-wins so hardware changes re-flip.

### 2.4 Chunk-Size and GPU-Stream Priors (`--adapt` levers to explore)
**Priority: Medium | Complexity: Medium | Status: NOT STARTED (proposed 2026-07-17)**

The two most consequential knobs the v0.15.x governor does NOT touch:

- **Chunk size** (`--chunk-size`, static 16 MiB): feeds the throttle math,
  per-frame overhead, GPU batch geometry, and the parallelism/latency
  trade — the right value plausibly differs between a 24-core Gen3 box and
  a 256-core Gen4+ one. Candidate design: measure per-chunk overhead vs
  throughput in `--calibrate` (compress a fixed corpus at 2-3 chunk sizes),
  persist a `chunk_mib` prior per direction, seed the default from it
  (user-set `--chunk-size` always wins). Caveat to design around: chunk
  size changes the OUTPUT frame geometry, so unlike pure scheduling levers
  it is observable in the artifact — the prior must never override
  compatibility expectations (e.g. keep the default for piped/unknown-size
  runs, document that archives from the same box may differ across
  calibrations).
- **GPU streams** (`--gpu-streams`, static per-device): the natural
  companion to the persisted batch (since v0.17.80 a per-device, per-frame-class
  `gpu_batch` record, not one `settled_batch`) — same pattern: let a probe
  (or `--calibrate`) measure 1 vs 2 streams per device, persist
  `settled_streams` (per device, beside `gpu_batch`), seed with tuner freedom. Interacts with the
  v0.14.58 permit-hoarding fix and per-stream VRAM footprint (the
  `--verify` VRAM doubling), so the probe must respect the existing
  batch-floor deadlock guardrail.

Both slot into the existing profile grammar (EMA or latest-wins discrete,
driver-quarantine only for the GPU one) and the established review gates.

### 2.5 `--adapt` × `--tar` Integration (proposed 2026-07-17)
**Priority: Medium | Complexity: Medium | Status: IN PROGRESS — #1 signal DONE v0.15.11, #1 ACTUATOR DONE v0.15.12; the rest are the governor's remaining blind spots**

**Architecture note — UPDATED v0.15.24 (the decouple changed this).** The
original finding was that only the writer POOL was a clean in-run probe target and
`run_parallel`'s decode/read were fused and fixed-at-start. That is no longer true:
v0.15.20–22 made decode a live-growable pool (the shared decode queue), and v0.15.24
split reading from decoding into two independently-scalable stages (reader pool →
`ddq` → decoders + GPU). So the extract now has THREE in-run levers — reader `R`,
decoder `D`, writer `W` — all shared job queues with spawn/reap. `run_sink` still
rides the streaming `decompress_cpu_mt` pipeline (already read/decode-decoupled) and
its parse is serial by design; the FrameSink budget stays tar-exempt.

**Bottleneck-aware unified controller (Phase 3, part 2 — DONE v0.15.25; regression found + fixed v0.15.26).**
Landed as START-HIGH / CONTRACT rather than grow-from-zero: reader + decoder pools come
up fully provisioned at t=0 and the controller RETIRES workers of any stage whose input
queue sits empty (over-provisioned), converging to just enough per stage. Rationale:
grow can't adapt in time for short jobs, and the reader (first in the pipe) starves
everything downstream if slow to ramp; idle pool workers block on their input queue
(≈ free), so over-provisioning is cheap. Asymmetric by physics — R/D start high
(no contention cliff), W stays moderate + grow-probe (fs journal/dentry contention past
~16), GPU stays lazy (fixed cuInit/VRAM). No explicit `N+R+D+W ≤ cores` math: each stage
blocks on its input queue so only the bottleneck stage is CPU-runnable — the budget is
EMERGENT. Also structurally removed the bootstrap deadlock a reactive grow had (a
decoupled pipe needs ≥1 reader AND ≥1 decoder to flow). Validated byte-identical + suite
346 (sink-bound: started 96+96 → settled 1+1). **v0.15.26 found the gap the hard way:**
the "keep the bottleneck stage high" case IS reachable here — an incompressible archive
extracted across two NVMes is write-limited, and v0.15.25's queue-depth contraction
collapsed R+D to 1+1 and starved the writers (a 28% regression vs inline). Fixed by (1)
routing trivial-decode archives to fused inline (the decouple only adds handoff cost when
decode is free), and (2) making the pool's contraction keep-or-revert on measured
end-to-end RATE (the writer-starved ratio is blind to R/D — it pins high whenever writers
outnumber a fast sink; and rate must be integrated over ~0.8 s because the sink drains in
bursts). **STILL OWED:** a genuinely CPU-poor box for the few-huge-file incompressible
case (Np≈2), where a reader-count lever would beat inline — the one scenario the ratio
gate leaves on the table.

The v0.15.x governor runs on `--tar` operations but several of its senses
and levers don't reach the tar-specific machinery (each was an explicit,
documented deferral during M4):

- **Extract sink is invisible (the big one): DONE v0.15.11 — signal only.**
  `-d --tar`'s parallel file-writer pool now feeds the governor its busy/
  starved time via separate Meter fields (`extract_busy_ns`/`extract_starved_ns`
  /`writer_pool_threads`), flushed live in coarse ~50 ms deltas (the pool's own
  atomics still flush once-at-exit for the `-v` line), so `SINK_BOUND` finally
  classifies on extract. Two subtleties the original framing missed: the
  counters were `-v`-gated (now `verbose || adapt`) and flushed once-at-exit
  (wrong shape for a 100 ms delta tick). The classifier takes
  `max(disk-term, extract-term/writer_pool_threads)`. The writer-probe (action
  5b) had to be **gated off extract** (`is_extract_`): its actuator is the plain
  DirectWriter's second drain thread, absent on extract, so it would misreport a
  phantom action and persist a bogus verdict.
  **ACTUATOR — DONE v0.15.12 (action 5c).** SINK_BOUND extract now GROWS the
  writer pool: a supervisor thread (armed only under `--adapt`) spawns/reaps
  extra writers on the shared job queue as the governor moves
  `g_adapt_ewgrow_target` (woken via a global CV — the only governor→pool
  channel, no pointer). Steps by half the base pool, EMA-baselined keep/revert,
  caps at 2 rounds / doubled pool, persists `tar_write_threads` (+ `converged`
  latch) to seed the next run. `--write-threads` (user pin) always wins. Found a
  real +26% (16→24) optimum live on the 256-core box.
  **BIDIRECTIONAL + SHAPE-KEYED — DONE v0.15.27/v0.15.28.** Grow-only turned out
  to be half a controller: a prior learned on one archive shape mis-sized the
  other (60 writers = 92.8% busy on 390 K small files, 11.2% busy / 84.0%
  starved and ~9% slower on 13 huge ones), and it could not be walked back
  because the prior was baked into the base pool, which has no retire path — so
  `--adapt` extract ran ~7% SLOWER than the plain default on trivial-decode
  archives. Now: the prior seeds as retirable EXTRAS above the auto base; 5c
  contracts on the writers' own busy/starved split (NOT gated on `SINK_BOUND` —
  an over-provisioned extract classifies `COMPUTE_BOUND`, because the surplus
  drags the per-thread busy average under the sink threshold); every step is
  keep-or-revert on rate integrated over ~0.8 s; and the settled size persists
  per (machine, archive SHAPE), bucketed by mean bytes per entry, so alternating
  shapes no longer re-teach one shared number. The converged latch was already
  removed in v0.15.24, so the earlier "periodic re-probe" follow-up is moot.
  `--write-threads` now suppresses the sizing supervisor entirely (it previously
  won only for the base pool, letting the probe override the pin).
  Follow-up: positive-perf validation on the Gen<4 workstation; the 3-bucket
  shape split (64 KiB / 4 MiB) is measured only at its extremes.
- **DONE v0.15.31 — the lazy-engagement guard on COMPRESS.** `compress_gpu`
  called `cudaGetDeviceCount` first thing, charging ~5.4 s of cuInit before any
  work: 512 MB compress took 5.51 s against 0.26 s cpu-only. Detection now runs on
  a background bringup thread that owns detect + select + per-device sizing +
  worker spawn, so the main thread proceeds to the reader. Adaptive hybrid only —
  `--cpu-share` keeps the synchronous bringup (v0.13.11) and `--gpu-only` keeps a
  clean no-device error. **512 MB 5.51 -> 0.25 s, 5.3 GB 5.79 -> 1.52 s.**
  THE TRAP, if this is ever revisited: compress cannot use read progress. With an
  mmap'd input the reader finishes at t~0 ("producer_done fires at t~0 with
  mmap"), so read progress reads ~100% while all the compression is still to do,
  AND the main thread reaches teardown while the pool still has seconds of work —
  so a teardown-tied stop cuts the sample short instantly. The first working build
  skipped the GPU on every compress for exactly this reason. It measures work
  COMPLETED (frames handed to the writer, scaled to input bytes) instead.
- **GPU decoders in the extract decode pool: Phase 1 DONE v0.15.22, Phase 2 DONE
  v0.15.23.** The v0.15.20 decode pool was CPU-only; GPU-stream decoders now
  batch-drain the same shared frame queue and scatter into the same reorder
  buffers alongside the CPU decoders (oversize/failed frames and stream faults
  fall back to `decode_seek_frame`; CPU decoders are the guaranteed backstop, so
  correctness never depends on the GPU). **Phase 1** = the machinery + `GZSTD_POOL_GPU`
  eager spawn (correctness). **Phase 2** = they engage AUTOMATICALLY under `--adapt`:
  the controller spawns them lazily once the CPU pool is maxed AND still
  decode-starved, but only if the estimated remaining extract time outlasts cuInit
  (~4 s) — so a fast/short or CPU-rich run never pays a speculative VRAM grab, with
  no machine-specific threshold. The frame budget also gained a VRAM dimension:
  when GPU engages it grows from the CPU-sized `2·D` to also cover `ndev·gpu_batch`
  frames in flight (still capped by the 4 GiB host ceiling), so the streams get
  real batches on the CPU-poor box. Byte-identical everywhere. **Deferred:** Phase 3
  = D2H-cost-aware routing (keep trivially-compressed/small frames on CPU per the
  existing <2% rule, decode-heavy frames on GPU); and positive-perf validation on a
  genuine CPU-poor/GPU-rich box (a CPU-rich box's pool clears the starvation before
  the GPU is worth engaging, so the win isn't demonstrable there). **The 24-core Gen3
  workstation is not that box either** (2026-10-06, v0.18.0, two 11 GiB cards). On a 9.4 GiB
  decode-bound archive of 300 x 32 MiB base64 members, `-d --tar --adapt -v` extracted warm at
  7.5 GiB/s on 22 CPU decoders and never engaged the GPU decoders, which is correct by design.
  The pool's GPU path did run on Turing in the suite, forced by `GZSTD_DEBUG_POOL_GPU_FIRST`.
  Still owed: a host with roughly 8 cores or fewer and a GPU.
- ~~**Tar-create member-reader scale-up.**~~ DONE v0.15.47: `ReaderPoolCtl` sizes the tar-create
  member readers as it does the compress and decompress readers (step, measure, keep only a gain).
  The v0.15.5 dormant-reader wake this note planned to extend was retired in v0.15.46 and its
  leftover removed in v0.18.17.  The original note: the v0.15.5 dormant-reader
  mechanism covers only the plain-decompress prefetch pool; the tar-create
  member readers (`--read-threads`, device-bound per the v0.14.x
  measurements) are the same shape — dormant threads + the source-bound
  wake — but a separate pool. Same design, second consumer.
- **Read-path priors skip tar entirely:** v0.15.7 deliberately excludes
  tar runs from `path_<p>_gibs` recording (write-bound payload rates
  aren't comparable with plain-decompress reads). Tar could get its own
  profile keys (e.g. `tar_extract_gibs` per path) rather than silence.
- **Throttle grow is tar-exempt by design:** extract keeps its deliberate
  16 GiB in-flight cap and the FrameSink's own v0.14.74 grow — revisit
  only if extract measurements show the cap binding on big-RAM boxes.
- **(General, unblocks tar-create too):** the mmap queue-starvation
  classifier fallback — mmap leaves all four reader counters at zero, so
  SOURCE_BOUND is invisible on mmap-fed runs; needs queue-depth taps.

These are also listed as carried follow-ups in the v0.15.10 CHANGELOG
entry; this item is their tracked home.

After each run, if the auto-tuner found a different optimal than the profile predicted, update the profile. This handles hardware changes (new GPU, driver update, different NVMe) without requiring explicit recalibration.

---

## Phase 3: Piped I/O Optimization

### 3.1 Pipe-Aware Scheduling
**Priority: Medium | Complexity: Medium | Status: SUBSUMED by the v0.15.x governor** — SOURCE_BOUND classification + the source-bound batch latch (v0.15.3) and ranked overflow dispatch (v0.15.4) adapt to a slow/piped source at runtime instead of by input-type special cases.

Piped input (`stdin`) has unique constraints:
- Can't seek → no parallel readers
- Can't know file size → no file-size-based defaults
- May be slow (network pipe, other process) → reader becomes bottleneck

Optimizations for piped input:
- Start with conservative batch sizes (8-16), let auto-tuner grow
- Monitor reader throughput; if reader < GPU throughput, reduce GPU batch size to avoid starving the pipeline
- CPU workers can start immediately (no GPU warm-up delay matters since reader is slow)

Piped output (`stdout`) has different constraints:
- ~~Can't use O_DIRECT → buffered writes only~~ **SOLVED (v0.11.31):** stdout redirected to a regular file now auto-detected and reopened with O_DIRECT
- Can't seek → no sparse file optimization (only when stdout is a true pipe)
- May have backpressure (downstream pipe consumer is slow)

Optimizations for piped output:
- **Stdout O_DIRECT (v0.11.31):** Detects `stdout > file` via `fstat` + `/proc/self/fd/N`, reopens with O_DIRECT. Falls back silently on O_APPEND, unsupported fs, /dev/*, etc. Result: `tar | gzstd > file.zst` gets full NVMe speed (2.05 GiB/s vs 0.83 GiB/s page cache  **2.5× faster**)
- Writer backpressure already implemented (v0.11.24/v0.11.29/v0.11.31)  works for both O_DIRECT and fwrite paths
- Skip sparse detection (can't seek on true pipes)

### 3.2 Streaming Mode for Unknown-Size Input
**Priority: Low | Complexity: Low | Status: SUBSUMED by v0.15.3** — the source-bound tuner latch replaces the "don't set tune_hi too high" heuristic with a measured stop (the conservative unknown-size start already shipped earlier).

When input size is unknown (pipe), the frame count is unknown. The auto-tuner must be more conservative:
- Don't set tune_hi too high (we might run out of frames before exploring)
- Shorter probe interval (adapt faster)
- Skip the "file size > 75 GiB" logic (we don't know)

---

## Phase 4: Parallel I/O (Research)

### 4.1 Multi-Reader for NVMe
**Priority: Low | Complexity: High | Status: DONE (v0.13.44–v0.13.51) — multi-reader is NEGATIVE on real NVMe; the win is a single O_DIRECT stream + zero-copy, shipped as `--direct-read`. See RESULT below.**

**The idea:** Open the input file N times, each reader seeks to offset `i * filesize / N`, reads its chunk in parallel. NVMe drives have deep internal queues and can serve multiple read streams simultaneously.

**Why it might work:**
- NVMe SSDs have 64-128 internal command queues
- A single `read()` thread can only keep 1 queue busy (queue depth 1)
- Multiple threads doing `pread()` at different offsets can saturate the device
- Measured NVMe sequential read: ~3-5 GiB/s single-thread, ~6-7 GiB/s theoretical max

**Why it might NOT work:**
- Linux readahead is already very good for sequential access
- Multiple readers cause random-ish access patterns from the NVMe's perspective (seeking between N positions)
- Page cache thrashing with N large read streams
- For compression: frames must still be processed in order (reader produces frames sequentially for the compressor)
- For decompression: the zstd frame boundaries must be found before parallel reading is possible (frames are variable-length in the compressed file)

**Decompression-specific challenge:** The compressed file has variable-length frames. You can't just split at byte offsets  you need to find frame headers. A pre-scan of the frame index (skippable frames or magic number search) could identify split points, but adds latency.

**Verdict (pre-research hypothesis):** Likely small gain for compression (reader is rarely the bottleneck  3+ GiB/s single-thread is usually enough). For decompression, the complexity of frame boundary detection likely outweighs the benefit. Worth benchmarking with a simple 2-reader prototype before committing.

**RESULT (v0.13.44–v0.13.51): researched and resolved — multi-reader is the WRONG approach on real NVMe; the win is a *single* O_DIRECT stream that does nothing but read.** Built as the `--direct-read` flag (O_DIRECT input — bypasses the page cache, so it's honest-cold every run with no eviction). Findings on the 256-core Gen4 box against a real 432 GiB file:

- **Concurrent readers CONTEND, they do not scale.** `dd` O_DIRECT: 1 stream = 4.5 GB/s; **4 independent streams = ~3.0 GB/s *aggregate*** (0.77 each) — slower combined than one. The "N parallel preads saturate the deep queue" premise is false here, so the v0.13.46/47 multi-threaded readers were reverted to a single stream (v0.13.49).
- **A single stream already saturates the drive (4.5 GB/s); the only job is to not stall it.** Levers that mattered, in order:
  1. **Zero-copy** (v0.13.49) — `pread` straight into a pooled aligned buffer handed to the worker as a `Task` view, eliminating the per-chunk 16 MiB `memcpy` that competed with the compressors for memory bandwidth.
  2. **mallopt mmap threshold** (v0.13.48) — frame buffers above glibc's 32 MiB ceiling were `munmap`'d per free, firing a TLB-shootdown IPI to every core (dominated sys time on 256 cores).
  3. **One large contiguous pool region** (v0.13.50) — many small `posix_memalign`s came from the fragmented heap, so O_DIRECT hit `max_segments=127` and shattered each 16 MiB read into ~340 KiB device requests; one big `mmap` faults as contiguous runs → ~1230 KiB requests (the device max). Net: stall → **4.08 GiB/s read-isolated**.
- **Read/write contention is physical, not a code bug.** Reads + writes on one drive share the NAND/controller (~1.9 R + 0.8 W = 2.7 GB/s mixed); the page cache only hides this for reads (RAM-resident), never for a sustained write. Go fast by reading and writing on **separate drives** (3.8 GiB/s) — confirms Phase 4.2's NVMe-write-ceiling verdict.
- **The decompression frame-boundary concern above was a non-issue:** O_DIRECT reads aligned blocks into a bounce buffer and the existing frame parser consumes from it unchanged (`stream_frames_to_queue`, v0.13.51) — works for both decompress paths.

**Net:** multi-reader shelved (negative result); the single-stream O_DIRECT zero-copy reader shipped as `--direct-read` for honest-cold benchmarking and one-pass reads that don't pollute the cache. On a big-RAM box the buffered/page-cache path is still the throughput king (reads served from RAM). The benchmark methodology was rebuilt around this: `gzstd-benchmark.sh` now reads cold via `--direct-read` and writes `/dev/null`; `gzstd-gendata.sh` builds a matching `.bin.zst` per profile. See CHANGELOG v0.13.44–v0.13.51.

### 4.2 Multi-Writer with pwrite()
**Priority: Low | Complexity: Medium | Status: RE-OPENED per-machine by v0.15.8** — the --adapt writer-parallelism probe tries +1 positional-pwrite drain thread on SINK_BOUND O_DIRECT runs, keeps on ≥10% measured gain, and persists the per-fingerprint verdict (buffered multi-writer remains negative by design; the probe is O_DIRECT-only).

**Already tested in v0.10.29:** 4 pwrite threads through page cache was 2.5× slower due to page cache thrashing (38 minutes sys time vs 12 minutes with O_DIRECT).

**Untested variant:** Multiple pwrite threads with O_DIRECT. Each thread opens its own fd with O_DIRECT, writes to non-overlapping aligned regions. This avoids page cache entirely. Requires knowing output frame sizes in advance (possible for decompression, not for compression).

**Risk:** O_DIRECT pwrite per-frame was catastrophic in v0.9.72 (27k individual pwrite calls). But with larger writes (batch of frames concatenated into one pwrite per thread), the overhead might be acceptable.

**Verdict:** Low priority. The NVMe write ceiling (~2-3 GiB/s) is the physical limit. Multiple O_DIRECT writers might get 10-20% more by keeping the NVMe queue deeper, but the complexity is high.

---

## Phase 5: Smart Defaults & Asymmetric Mode

### 5.1 Asymmetric Mode (GPU Compress + CPU Decompress)
**Priority: HIGH | Complexity: Low | Status: DONE (v0.13.0)**

Benchmark data from the workstation (v0.11.20) conclusively shows:
- **Compress:** GPU/Hybrid wins on 4/5 data types (up to 2.14 GiB/s vs 1.50 CPU)
- **Decompress:** CPU wins on ALL 5 data types (up to 4.88 GiB/s vs 3.50 hybrid)

On consumer GPUs with PCIe Gen3, the D2H transfer cost makes GPU decompression slower than CPU for every data type tested. The optimal strategy is:
- **Compress:** Use hybrid (GPU + CPU)
- **Decompress:** Use CPU-only

Implemented in v0.13.0: PCIe generation queried via NVML (with sysfs fallback). On Gen<4, decompress and `-t` default to `--cpu-only`. On Gen4+, default to `--hybrid`. User can override with `--gpu-only` or `--hybrid`.

**Superseded in v0.17.52:** the Gen<4 decompress rule was retired once its measurements stopped holding on the Gen3 workstation; every generation now uses the residency rule (warm input → `--cpu-only`, cold or unknown → `--hybrid`). See CHANGELOG v0.17.52. **v0.17.86 removed that rule as well: hybrid is the default at any residency.**

Visible at `-v` as `[ASYMMETRIC] PCIe Gen3 detected; defaulting decompress to --cpu-only`.

### 5.2 PCIe Generation Detection
**Priority: High | Complexity: Low | Status: DONE (v0.13.0)**

Implemented as part of 5.1. Uses `nvmlDeviceGetMaxPcieLinkGeneration()` (Max, not Curr — idle GPUs drop their link to Gen1 for power management, which would mislead the heuristic). Fallback parses `/sys/bus/pci/devices/*/max_link_speed` when NVML isn't built in.

Map to decompress default:
- Gen<4: CPU-only decompress
- Gen4+: Hybrid decompress
- Detection unavailable: Hybrid (degrades gracefully)

### 5.3 Auto `--direct` (O_DIRECT output) for Gen4+ Compress & Decompress
**Priority: HIGH | Complexity: Low | Status: DONE (decompress v0.13.25, compress v0.13.26)**

O_DIRECT output is a large win on fast-fabric / high-core (PCIe Gen4+) boxes
where frame production outruns buffered writeback, scaling with output volume,
and a regression on Gen<4 (which stay buffered). It applies to both modes:
- **Decompress** is ~95% write-bound on disk — Gen4 compute ceiling ~14 GiB/s
  cpu-only (`-c >/dev/null`) vs ~0.68 GiB/s buffered (see Phase 7). O_DIRECT
  takes mixed `-d` ~0.68 → ~2.0 GiB/s (up to +130–230%).
- **Compress** benefits the same way (Gen4 server `--direct` data): cpu-only
  low +103% / mixed +50% / medium +15%, gpu-only +71% / +29% / +12%, hybrid
  +70% / +24% / +21%; tiny-output (high, zeros) neutral. No Gen4 regression.

`apply_backend_defaults()` auto-enables `--direct` on Gen4+ for **both** compress
and decompress (same `detect_min_pcie_gen()` probe, lifted above the compress
branch), unless the user passed `--direct`/`--no-direct`. Backend-independent
(the win is the output write path), so it covers cpu-only/hybrid/gpu-only alike.
Test mode writes nothing, so it's skipped. Visible at `-v` as
`[ASYMMETRIC] PCIe Gen4 detected; defaulting output to --direct`.

**Caveats:** compress output size is unknown, so the O_DIRECT path preallocates
`input_size` as an upper bound and `ftruncate`s down at finalize (handled;
`--no-preallocate` opts out). O_DIRECT can raise tail-latency variance (NVMe GC /
journal commits); medians favor it on Gen4.

**Note for benchmarking:** a Gen4 standard sweep now uses O_DIRECT for both
compress and decompress by default — pass `--no-direct` for the buffered
comparison. Tracks the read/writeback asymmetry recorded in the CHANGELOG and
memory.

**Input-side counterpart — `--direct-read` (O_DIRECT *input*, opt-in):** the read
analog of `--direct`, added v0.13.44–v0.13.51 (see Phase 4.1). Bypasses the page
cache on input → honest-cold every run + one-pass reads that don't pollute/evict the
cache. NOT auto-enabled (the buffered/page-cache read path wins on big-RAM boxes
where the input is resident); it's opt-in for cold benchmarking and the
`gzstd-benchmark.sh` methodology. Works for compress and decompress.

**Gen4+ regressions fixed (v0.13.31):** the default `--direct` exposed two issues
that only manifest where it auto-engages. (1) DirectWriter preallocate
(`fallocate`) defeated sparse output — fixed with a **punch-hole hybrid**
(`seek_forward` punches skipped zero runs back to holes; `write_sparse` coalesces
runs so it's one punch per run). Keeps preallocate's dense-write perf AND
sparseness. (2) The `--direct` auto-default log reused the `[ASYMMETRIC]` tag and
ran before the backend-user-set return, tripping the asymmetric tests under
explicit backends — retagged `[O_DIRECT]`.

---

## Phase 6: Testing & Hardening (v0.11.26v0.11.30, ongoing)

### 6.1 Comprehensive Test Suite
**Priority: HIGH | Complexity: Medium | Status: DONE (v0.11.26v0.11.30)**

`gzstd-test.sh`: ~170+ tests, live progress bar, per-test timing, auto GPU detection. Covers all CLI options, error handling, edge cases, VRAM pressure, and data integrity.

### 6.2 Structured Exit Codes
**Priority: Medium | Complexity: Low | Status: DONE (v0.11.26)**

0=OK, 1=runtime, 2=usage, 3=I/O, 4=data, 5=GPU_FAIL. Enables scripting and CI integration.

### 6.3 RAM Budget Check
**Priority: Medium | Complexity: Low | Status: DONE (v0.11.29)**

Auto-reduces chunk size to fit 75% of available RAM. Prevents OOM on memory-constrained machines.

### 6.4 Argument Hardening
**Priority: Medium | Complexity: Low | Status: DONE (v0.11.26v0.11.30)**

Unknown flags rejected, `--` end-of-options, `--threads=N` form, argument order independence, `.zst` double-compression warning, `--cpu-batch` ignored in `--cpu-only`.

---

## Phase 7: Code Review Findings (v0.13.23+)

Deep-read review of the full CPU/shared pipeline (TaskQueue, FrameThrottle,
writer thread + AsyncWritePool, HybridSched, both CPU workers, the frame
splitter, `main`, arg parsing, backend defaults, DirectWriter) plus a sampling
pass over the nvCOMP compress/decompress bodies. Each item below is
independently testable. **Validate every item on both a low-core PCIe Gen3 box
and a high-core PCIe Gen4 box** — the read/writeback balance differs enough
between them that a win on one can be a wash or regression on the other (same
asymmetry that governs `--mmap`/`--direct` defaults).

### 7.1 `AsyncWritePool::flush()` returned before the final write completed
**Priority: HIGH | Complexity: Low | Status: DONE (v0.13.23)**

`flush()` waited only on `pending_.empty()`, but the worker empties `pending_`
by *moving* the batch out before it writes it. So `flush()` could return while
the last batch was still being written; a write failure there (disk full, EIO,
broken O_DIRECT tail) set `error_` only after the single `had_error()` check in
`writer_thread`, so the run reported success (exit 0) and the atomic `rename`
proceeded over truncated/corrupt output. Mid-stream errors were caught one batch
late by the `had_error()` check inside `submit()`; only the *final* batch was
exposed — i.e. exactly the disk-full-at-the-end case.

**Fix:** added a `writing_` flag (guarded by the pool mutex) set true when the
worker dequeues a batch and cleared after the batch is physically written (and
on the error-return path, with a notify). `flush()` now blocks on
`pending_.empty() && !writing_`, making the post-`flush()` `had_error()` check
reliable.

**Test:** point output at a tiny tmpfs / quota'd directory sized so the *last*
batch write is the one that fails; confirm a non-zero `EXIT_IO` (3) and that no
successful `rename` occurs. Round-trip integrity across all five data profiles
must be unchanged; compress/decompress throughput should be unaffected (no
hot-path change).

### 7.2 GPU result buffers allocate fresh per frame (no recycled pool)
**Priority: HIGH | Complexity: Medium | Status: DONE (decompress v0.13.24, compress v0.13.33)**

The CPU workers recycle a bounded `FrameBuf` pool (the v0.13.7/v0.13.8 fix for
the per-iteration alloc + page-fault storm). The GPU completion paths do not —
each finished frame does a fresh `make_shared<std::vector<char>>(size)`
(`compress_gpu` async-poll + sync-drain paths; `decompress_gpu` D2H push).
On the **Gen4 hybrid-decompress path** `size` is the full decompressed frame
(~16 MiB), so every frame is a fresh ~16 MiB allocation + fault — the same storm
the CPU pools were built to eliminate, never ported to the GPU side. This is the
highest-value perf lead and it sits on the fast-fabric path that actually runs
hybrid decompress.

**Done (v0.13.24, decompress):** `DecompStreamCtx` now owns a recycled `out_pool`
(`acquire_out_buf()`, `use_count()==1` reclaim, lazy growth to two batches, waits
on the writer's drain signal past the cap). Deadlock-free by the same FIFO
argument as the throttle. Gen3 proxy (`--gpu-only -d`, 2 GiB mixed): minor-faults
636k→538k (−15%), peak RSS 2.57→2.26 GiB (−12%); 253/253 tests pass; round-trip
verified on `--gpu-only`/`--hybrid`.

**Still to test (Gen4):** this is the hybrid-decompress *default* on Gen4+, where
batches are larger and frames cycle faster, so the win should be larger than the
Gen3 proxy. Benchmark `--hybrid -d` on `mixed`/`low` vs v0.13.23 (throughput +
`/usr/bin/time -v` faults/RSS). `perf stat` needs `perf_event_paranoid` lowered;
`/usr/bin/time -v` works unprivileged and is what the Gen3 numbers above used.

**Done (compress, v0.13.33):** `StreamCtx` got the same recycled `out_pool`; both
`gpu_worker` completion paths use it. Lower-value (compressed output is small) but
removes the per-frame alloc churn; round-trips verified, 213/213. 7.2 fully closed.

### 7.3 Throttle budget computed from the unresolved chunk size (compress)
**Priority: Medium | Complexity: Low | Status: DONE (v0.13.28)**

`compress_cpu_mt` now sizes the `FrameThrottle` from the resolved `host_chunk`
(= `chosen_mib`) instead of `opt.chunk_mib`. Verified at `-v`: `--ultra -22 -T4`
reports a 4.00 GiB in-flight cap (32 × 128 MiB) vs the old 512 MiB. GPU compress
already used `chosen_mib`; decompress paths stay heuristic (frame size unknown
until the stream is parsed). 259/259 tests pass.

`compress_cpu_mt` builds the `FrameThrottle` from `opt.chunk_mib * ONE_MIB`, but
the frame size actually used is `host_chunk` (= `chosen_mib`), which can be
auto-bumped for `--ultra` or shrunk by `check_ram_budget`. For the default path
they're equal; on ultra / low-RAM runs the in-flight RAM cap is computed against
a stale 16 MiB and can over- or under-shoot. Pass the resolved `chosen_mib`.
(`decompress_cpu_mt` has the same stale-`opt.chunk_mib` argument, but there the
true frame size isn't known until after streaming, so it stays a heuristic.)

**Test:** `--ultra -22 --chunk-size`-unset compress; verify peak RSS stays within
the intended in-flight cap (watch `[THROTTLE]` at `-v`/`-vv`) and that throughput
is unchanged at default settings.

### 7.4 Redundant memcpy of every compressed frame (CPU compress)
**Priority: Medium | Complexity: Medium | Status: DONE (v0.13.32) — kept; throughput within noise**

Conditional swap: when `csz >= in_size/2`, `cpu_worker` swaps the scratch buffer
into the pooled FrameBuf (zero-copy) instead of memcpy; small output keeps the
memcpy (avoids inflating pool slots to compressBound). **Gen5 benchmark verdict:**
throughput change is within run noise — cpu-only `low` compress (the only profile
that crosses the threshold) +4%, same as the memcpy-path controls and the
untouchable paths (gpu-only compress, all decompress) which also swing ±6%. The
eliminated memcpy (~14 MiB, ~1 ms) is ~1–2% of per-frame compress time at level 3,
below the noise floor. Kept anyway: the old memcpy was pure data-shuffle overhead,
so the swap does strictly less work, is correct, and the RSS overhang is negligible
(only `low` swaps; its csz ≈ 14.4 MiB is near the 16 MiB compressBound, ~1.6 MiB/
slot). Leaner path, no regression.

`cpu_worker` compresses into a per-thread `scratch`, then copies `csz` bytes into
a pooled `FrameBuf`. For low-compressibility data (`mixed`/`low`) `csz ≈ chunk`,
so it's a full-frame memcpy per frame on exactly the profiles where compress is
slowest. Compressing straight into the pooled buffer eliminates the copy **but**
inflates every pool slot to `compressBound` capacity, which on a high-core box
with a deep throttle is a large RAM regression for *compressible* data — so the
current scratch+copy is a deliberate trade. A targeted version (e.g. `swap`
scratch into the slot only when `csz` exceeds a fraction of the chunk) could
capture the incompressible-data win without the memory hit.

**Test:** prototype the conditional swap; benchmark compress on all five profiles
on both box classes, watching both throughput *and* peak RSS. Only land if
`mixed`/`low` improve with no RSS regression on `high`/`zeros`. Do not change
blindly.

### 7.5 `--sync-output` is a no-op under `--direct`
**Priority: Low | Complexity: Low | Status: DONE (v0.13.30)**

`main` now fsyncs the DirectWriter's own fd when `sync_output` is set (the
`FILE* out` is closed/nulled under `--direct`, so the buffered fsync path never
ran). Confirmed via strace: `--direct --sync-output` issues one fsync, `--direct`
alone issues none.

When the O_DIRECT writer owns output, the `FILE* out` was closed and nulled, so
the `if (out) fsync(out)` branch in `main` is skipped. O_DIRECT bypasses the page
cache but does not by itself flush device caches, and the `ftruncate`-set size
metadata isn't fsync'd either. If a user pairs
`--direct --sync-output` expecting durability they don't get the fsync. Add an
`fdatasync(dw->fd())` in `DirectWriter::finalize()` (or before close) when
`sync_output` is set.

**Test:** `--direct --sync-output`, then inspect with `strace`/`fsync` that the
sync actually fires; functional round-trip unchanged.

### 7.6 `is_all_zero` does an unaligned `size_t` load
**Priority: Low | Complexity: Low | Status: DONE (v0.13.30)**

Replaced the unaligned `reinterpret_cast<const size_t*>` with a constant-size
`memcpy` into a `size_t` (same wide load on x86, portable on strict-alignment
targets).

`reinterpret_cast<const size_t*>(p)` where `p` is `vector<char>::data()` — fine
on x86, UB on strict-alignment targets. Cosmetic for current hardware; use
`memcpy` into a `size_t` (compiles to the same load on x86) to keep it portable.

### 7.7 `SequentialDispatcher` appears unused
**Priority: Low | Complexity: Low | Status: DONE (v0.13.30)**

Verified dead (type + methods appeared only in its own definition; superseded by
the per-GPU result slots in v0.11.11) and removed — ~46 lines.

Defined but no caller was found in the reviewed paths (GPU workers use
`pop_batch_greedy(min_n=1)` directly). If a full-file grep confirms it's dead,
delete it (~40 lines of concurrency surface removed). Verify before removing.

### 7.8 Decompress reader has no queue-depth backpressure (slow-consumer RSS blowup)
**Priority: Medium | Complexity: Medium | Status: DONE (v0.13.29); the original hybrid-fault hypothesis was disproven (see Update below)**

Fixed in v0.13.29: `TaskQueue` gained an optional `max_depth_` (0 = unbounded);
`push()` blocks on `space_cv_` when full, woken by the pop paths a bounded queue
uses + `set_done()` (`re_enqueue` bypasses it — and since v0.15.69 it inserts by
seq rather than `push_front`, because pushing a whole batch to the head inverted
sequence order as soon as two GPU workers requeued concurrently). Both decompress paths
cap the queue at `max(THROTTLE_MIN_FRAMES, parallelism * slack)`, so queued RAM is
O(pipeline) not O(input) — skipped under `--no-throttle`. Cap is ≥ the auto-tuner's
batch needs (no throughput risk). Verified: no deadlock across cpu/gpu/hybrid
round-trips; slow-consumer gpu-only `-d` of a 3 GB / ~2861-frame input held
1.79 GiB RSS (capped, not whole-input). Compress queues stay unbounded (mmap input
is zero-copy). 259/259 tests pass.

Surfaced by the v0.13.24 Gen4 validation. On a 256-core Gen4 box decompressing a
9.75 GiB → 19.53 GiB mixed file (buffered output, no `--direct`), the three
backends fault very differently:

| backend | minor-faults | sys time | vol ctx-switches |
|---|---|---|---|
| cpu-only | 5.03M (≈ output pages) | 38.9s | 25k |
| gpu-only | 6.04M (+0.9M) | 46.6s | 38k |
| hybrid   | 8.46M (+3.4M) | 57.0s | 199k |

~5.12M of those faults are just the 19.53 GiB output landing in the page cache —
cpu-only sits right at that floor, confirming the v0.13.8 + 7.2 buffer pools
leave ~zero excess allocation faults. But hybrid carries +3.4M faults and 8× the
voluntary context switches over that floor: excess allocation/blocking specific
to the hybrid path. It's currently masked in throughput (hybrid decompress is
~flat vs baseline), but it's a real efficiency drain that will bite on
larger/faster runs.

Likely suspects (profile to confirm):
- **Unpooled input `Task.data`:** `stream_frames_to_queue` reads each compressed
  frame into a fresh `std::vector<char>` (~9.75 GiB of allocation total), shared
  by all backends but interacting worst with hybrid's two consumer pools.
- **Scheduler / trivial-frame re-enqueue churn** (frames bouncing GPU→CPU).
- The 199k voluntary context switches point at CV/lock blocking (throttle drain,
  `cpu_cv_`, `gpu_got_data` wakeups), not just faults.

Caveat: most of *this* run's faults and sys-time are the buffered-write storm
that `--direct` eliminates (the read/writeback asymmetry tracked in the CHANGELOG
and memory). Isolate hybrid's excess by re-running to `/dev/null` or with
`--direct` so the write path doesn't dominate; pursue only if the isolated
numbers still show a hybrid-specific gap.

**Update — isolated with `-c >/dev/null` (Gen4, write path removed):** the
hybrid-fault hypothesis is **disproven**. Hybrid faults collapse 8.46M → 699k,
essentially identical to cpu-only (686k) — the +3.4M was the buffered-output
page-cache storm, not allocation or scheduling. Headline: **decompress is ~95%
write-bound.** Removing the write took throughput cpu-only 0.68 → 13.94, hybrid
0.67 → 8.13, gpu-only 0.58 → 2.64 GiB/s (compute ceilings). The dominant
decompress lever is the write path / `--direct`, not compute — so 7.2-style
buffer pooling is correct but second-order on disk-backed runs.

The isolation *did* expose a real issue: **gpu-only decompress holds 11.3 GiB
RSS and 4.6M faults** (vs ~1.9 GiB / ~690k for cpu-only and hybrid). The GPU
consumer (2.64 GiB/s, D2H-bound) is far slower than the reader, and
`stream_frames_to_queue` buffers the entire ~9.75 GiB compressed input into
queued `Task.data` vectors. The FrameThrottle bounds *popped-but-unwritten*
frames; nothing bounds queue depth *ahead* of the workers, so a slow consumer
lets the queue grow to the whole input — bounded here (fits RAM) but a latent
OOM on 100s-of-GiB gpu-only decompress.

**Reframed fix:** cap reader/queue depth (block the reader above N queued
frames) so RSS is bounded by pipeline depth, not input size. Compress already
avoids this via zero-copy mmap (`view_ptr`); decompress copies frames into
`Task.data`, so it needs an explicit cap. Low urgency — gpu-only decompress is
opt-in and not the Gen4 default (asymmetric routes Gen4 decompress to hybrid,
which is unaffected) — but worth it before any TB-scale gpu-only decompress.

### 7.9 Support bundled short flags (`-dc`, `-dk`, …) for zstd/gzip compat
**Priority: Medium | Complexity: Medium | Status: DONE (v0.13.27)**

Implemented via a pre-pass in `parse_args` that expands a bundled group into
individual flags before the match loop. Conservative scope: a group expands only
when every char after a single leading `-` is a no-arg operation flag
`{d,t,k,f,c}`; everything else (value flags `-o`/`-T`/`-M`/`-B`/`-D`, numeric
levels, attached-value `-T4`/`-M512`/`-b3`, repeat flags `-vv`/`-vvv`/`-qq`, long
options, `--`/`-`) passes through unchanged. `v`/`q` excluded so repeat semantics
survive — bundle verbosity separately (`-d -vv`). The original analysis below
documents the edge cases this handles.

`parse_args` exact-matches each argv token (`a == "-d"`, `a == "-c"`, …), so a
bundled short-flag group like `-dc` is rejected with `unknown option: -dc`
(exit 2). But `zstd -dc` and `gzip -dc` both accept it, and gzstd advertises
itself as a "drop-in-compatible replacement for the zstd CLI" — so this is a real
compatibility wart. It bites in the common idioms users carry over from
zstd/gzip (e.g. `gzstd -dc archive | tar -xf -`, `-dk`, `-df`).

**Fix:** before the match loop, expand a leading `-<chars>` token (where every
char is a known no-arg short flag) into individual flags. Edge cases to handle —
these are why it's not a one-liner:
- **Value-consuming flags** stop the bundle: `-o FILE`, `-T N`, `-M N`. Pick a
  rule (e.g. stop expanding at the first value-flag, treat the rest of the token
  as its attached value, like `zstd -T4`).
- **Numeric levels** (`-19`, `-1`): already a separate branch; a bundle must not
  swallow digits as flags (`-9` is a level, not flag `9`).
- `-T0` (all threads) and repeat-count flags (`-qq`, `-vv`, `-vvv`) must survive.

Discovered while debugging a `gzstd -dc` invocation (2026-06; the bundled form
silently failed in a test pipeline). Low risk once the value-flag rule is fixed,
high compat value.

### 7.10 Not-yet-audited areas — next deep-dive targets
**Priority: Medium | Complexity: High | Status: DONE — all three targets audited (auto-tuner + failure rescue v0.13.34, HybridSched v0.13.35)**

**Audit results (3 of 3 targets done):**
- **GPU auto-tuner — audited + dead code removed.** The live tuner is the
  cross-GPU `SharedTuneState` (BASELINE→HALVE/DOUBLE→REFINE→SETTLED); no races or
  convergence bugs found in it on this pass.  The per-stream
  EXPLORE/REFINE/SETTLE hill-climb (`TuneState` + `tune_*`/`refine_*` fields in
  both the compress `StreamCtx` and the decompress per-stream struct, plus the
  save/restore across buffer reallocation) was **dead code** — superseded by
  `SharedTuneState`, never read by any decision path — and is now removed (~56
  lines), same class as the 7.7 `SequentialDispatcher` removal.
- **VRAM-exhaustion + GPU-failure rescue — audited, two bugs fixed.**  (1) Both
  catch blocks leaked one FrameThrottle permit per rescued/re-enqueued frame
  (handed frames off without releasing; the receiver re-acquires) — up to
  `streams × per_stream_batch` per device failure, enough to deadlock the
  survivors.  (2) The compress catch guarded on `C.busy`, which isn't set until
  after the throwing H2D/compress-launch calls, so a launch failure stranded the
  just-popped batch and hung the writer.  Both fixed; see CHANGELOG v0.13.34.
  **Superseded (v0.14.43):** the COMPRESS rescue was deleted entirely — a faulting
  GPU's output is untrusted, so the pass now aborts cleanly and the driver rebuilds
  CPU-only (no mid-run salvage to leak permits from).  The DECOMPRESS rescue stays
  (a faulted GPU there is finished on CPU and the output is kept and correct).

- **`HybridSched` corner cases — audited (v0.13.35), clean + one robustness fix.**
  No deadlock (fixed-mode `should_cpu_take`/`should_gpu_take` can't both be
  false), no missed-wakeup (`push` wakes one CPU/task, exit paths `notify_all`),
  floor enforced atomically in `may_take` and correctly skipped in fixed mode,
  `gpus_waiting_` balanced.  Fixed: in fixed `--cpu-share` mode with no active GPU
  (still initializing, or all failed), the share cap stalled the main CPU workers
  for the whole production phase; `should_cpu_take` now short-circuits to `true`
  when `active_gpu_streams_ == 0`.  Remaining cosmetic note: the ±0.02 hysteresis
  leaks ~2% to the opposite engine at `--cpu-share` 0.0/1.0 (not worth fixing).

Background: the Phase 7 review (v0.13.23–v0.13.33) had read the shared/CPU
machinery line-by-line — `TaskQueue`, `FrameThrottle`, `AsyncWritePool`/
`writer_thread`, `ResultStore`, the CPU compress/decompress workers,
`stream_frames_to_queue`, `DirectWriter`, `main`, `parse_args`,
`apply_backend_defaults` — and only **sampled** the ~3,200-line nvCOMP bodies.
The three areas left un-audited then (GPU auto-tuner, VRAM/GPU-failure rescue,
`HybridSched`) are the ones resolved in the audit-results block above.

Thinner ice still worth a second look: punch-hole + O_DIRECT was only validated on the
test boxes' filesystems (ext4-class) — confirm on others (xfs/btrfs/zfs) before
assuming.  **(Still open — no xfs/btrfs host available to test; needs a loopback
image or a CI matrix.)**

~~the 7.8 reader queue-cap is deliberately conservative (`parallelism * slack`)~~
**DONE (v0.13.40):** the 7.8 frame-count cap held RAM proportional to
compressibility (incompressible ~4× compressible).  Added a parallel byte cap to
`TaskQueue` (`max_bytes_`/`queued_bytes_`, centralized in `take_front_locked`):
reader blocks on `frames>=floor OR bytes>=budget`, budget = `floor*8 MiB`, with a
`!q_.empty()` deadlock guard and mmap-view-aware accounting (`data.size()`).
Measured gpu-only decompress RSS −8…−11% (145–225 MiB on 4 GiB), throughput
flat.  Tunable via `--throttle-factor`; flagged for validation on the Gen4
8×H100 server (reduced
big-frame buffering on a faster reader/consumer ratio).  See CHANGELOG v0.13.40.

**Extended to the compress producer (v0.13.41):** compress had the same exposure
on **pipe/stdin** input (fread → heap; the compress queue was uncapped — a
producer outrunning the workers could buffer the whole input → OOM).  Regular
files were always safe (mmap = zero-copy views, no heap, so a 1 TB file streams in
bounded RAM).  Same byte cap now set on both compress queues; no-op for mmap.
Demonstrated −75% peak RSS (2232→568 MiB) on a slow-worker piped incompressible
run, throughput unchanged.  See CHANGELOG v0.13.41.

### GPU compress D2H readback `resize()` zeroing — CHECKED negligible, then fixed cleanly (closed)

v0.13.36 removed the per-frame output-buffer zero-fill on the **CPU** compress
path (`compress_one_cpu_frame`'s `resize(bound)`→`resize(csz)` shrink-regrow
cycle).  The **GPU** compress D2H readback (`gpu_worker`, both the async-poll and
sync-drain completion paths) does the analogous `h_out->resize(csz)` before the
`cudaMemcpy` D2H.  Reasoned negligible — unlike the CPU path it has no forced
shrink-regrow cycle, so the pooled `out_pool` buffers self-stabilize at the
steady compressed size and `resize(csz)` becomes a no-op after warm-up (zeroing
only the upward `csz` *variation*).

**Measured on the Gen4 8×H100 server, `gpu-only`, 8 GiB mixed data (worst case for csz
variation), `perf --call-graph dwarf`:** `__memset` via
`_M_default_append`←`resize`←`gpu_worker` = **0.59%** of host CPU self-time —
below the 1% threshold, and on a path whose host CPU isn't the bottleneck anyway
(dominated by the NVIDIA driver spinlock, `_raw_spin_lock_irqsave` 15.9%, waiting
on the GPU; `gpu_worker` self-time 0.01%).  Throughput-irrelevant, and the
invasive `FrameBuf` default-init-allocator change was NOT justified for it.

**Update (v0.13.37): fixed cleanly anyway, without the allocator.** The pinned
D2H path already stages the bytes through a host slot (`pin_slot`), so
`h_out->assign(pin_slot, pin_slot+csz)` replaces `resize(csz)+memcpy` — same
copy, but `assign` copy-constructs from the source instead of value-initializing
then overwriting, so the zero-fill is gone.  Applied to the CPU memcpy branch and
both GPU pinned completion paths (async-poll + sync-drain).  The GPU **non-pinned**
direct-D2H fallback keeps `resize()` (dst must be pre-sized before `cudaMemcpy`;
`assign` can't source from device memory) — slow fallback.

**Update (v0.13.39): the default-init allocator was adopted after all** — not for
this 0.59% GPU residual, but because the same audit found the **CPU decompress**
resize-zero (`ZSTD_decompressDCtx` writes direct, so `assign` can't help) at **~16%
of instructions** (large buffer pool → most frames grow a fresh full-frame buffer).
`FrameBuf` now uses `default_init_allocator<char>`, which also mops up the remaining
direct-write resize-zeros (CPU decompress, both non-pinned D2H paths).  Note: it's
**throughput-neutral** (the memset was parallel/overlapped, not the wall-clock
bottleneck) — kept as resource-waste elimination (fewer cycles + less memory-write
traffic), not a speedup.  See CHANGELOG v0.13.39.

<details><summary>Reproduction runbook (perf on the Gen4 server)</summary>

```bash
# 1. perf needs paranoid <= 2 for unprivileged sampling; check then (if needed) lower:
cat /proc/sys/kernel/perf_event_paranoid           # if > 2:
sudo sysctl kernel.perf_event_paranoid=1           # (run via `! sudo …` in-session)

# 2. mixed data MAXIMIZES csz frame-to-frame variation = worst case for the resize-grow.
#    Output to /dev/null so disk I/O doesn't dominate the profile.
dd if=gzstd-testdata/mixed.bin of=/tmp/gpin bs=1M count=8192 status=none

# 3. record with DWARF call graphs (needed: hot frames are in libc/libzstd;
#    --call-graph dwarf uses .eh_frame CFI, works on the -O3 release build).
perf record -g --call-graph dwarf -o /tmp/gpu.perf \
    ./build/gzstd --gpu-only -c -f /tmp/gpin > /dev/null

# 4. find __memset_avx2 and WHO calls it:
perf report --stdio -g -i /tmp/gpu.perf | grep -B2 -A25 memset_avx2 | head -60
```
Decision rule: if `__memset` is < ~1% **or** its callers are all nvcomp/cuda/
libzstd (not `std::vector::_M_default_append` / `acquire_out_buf` / `gpu_worker`),
the readback zeroing is confirmed negligible — close this and do nothing.  If
`_M_default_append` under the GPU readback shows meaningful self-time, justify the
`FrameBuf` default-init allocator change (it would also make the CPU path's
one-time first-frame zeroing free).  Optional confirmation: A/B `gpu-only`
throughput (`-c >/dev/null`, best-of-5) before/after the allocator change.

</details>

---

## Phase 8: Multi-Format Codec Compatibility (zstd `--format=` parity)

### 8.1 `--format=zstd|gzip|xz|lzma|lz4` (proposed 2026-07-17)
**Status: DECIDED AGAINST (owner, 2026-10-19).  Not to be built.**

The reasoning: writing gzip through zlib adds nothing over gzip itself, which is on every Linux box,
and pigz already does it in parallel; xz and lz4 have their own tools.  What zstd's version mostly
buys is one tool reading every format (`zstd -d` sniffs .gz/.xz/.lz4 when built with those
libraries), which is convenience, not capability, and would cost three optional libraries, their
static-link and portability burden, and a suite section per codec.  What shipped instead, v0.18.20:
- `--format=gzip|xz|lzma|lz4` is REFUSED when compressing (exit 2, nothing written, the error names
  gzip/pigz, xz or lz4).  It used to warn and write zstd at exit 0, even to a name like `x.gz`.
  With -d/-t/-l it still warns and is ignored, as zstd ignores it there; `--format=zstd` later on the
  line wins.
- An input that is another compressor's (gzip, xz, lz4, bzip2, lzma; first four bytes) still fails as
  not zstd (exit 4), but the error names the tool that reads it, and `tar`'s flag under `--tar`,
  instead of "did you mean to compress?".  All five magic checks (-d/-t, -l, and --tar
  extract/test/list).

The design below is kept for the record.

Implement as much as practical of zstd's multi-format support, in the same
manner zstd does it: `--format=<codec>` selects the compression format for
both directions (zstd's own build does gzip/xz/lzma/lz4 via zlib/liblzma/
liblz4 when compiled in; decompression can also sniff magic bytes).

**The flag collision, and its resolution (decided up front):** gzstd's
existing `--format` selects the TAR archive format (`--format=gnu` vs the
PAX-sparse default). Rather than renaming either flag, `--format` becomes
domain-classified: every value after `=` is classified into its domain —
codec ({zstd, gzip, xz, lzma, lz4}) or tar format ({gnu, ...}) — with BOTH
spellings accepted and equivalent:

    --format=gzip,gnu              # commas within one flag
    --format=gzip --format=gnu     # or repeated flags

Two values landing in the SAME domain is a usage error like any other
invalid syntax (exit 2): `--format=gzip --format=zstd` errors, exactly as
`--format=gnu,pax` would. Unknown values error with the full vocabulary
listed. This keeps zstd-CLI compatibility (their `--format=gzip` works
verbatim) without breaking existing gzstd scripts using `--format=gnu`.

**Implementation landscape (why Complexity: High):**
- gzstd's whole pipeline is frame-parallel on the zstd framing. lz4 has a
  comparable frame format; gzip/xz/lzma do not map 1:1 — parallel COMPRESS
  can emit independent members/blocks (pigz-style concatenated gzip
  members, xz multi-block), but parallel DECOMPRESS of foreign
  single-member files degrades to streaming (same fallback discipline as
  today's unknown-content-size zstd path).
- GPU: nvCOMP ships batched Deflate and LZ4 codecs, so gzip and lz4 could
  keep GPU acceleration on our own frame-parallel output -- but that brings
  back the nvCOMP dependency v0.19.0 dropped (gzstd's zstd kernels are its
  own); xz/lzma are CPU-only.
- Deps: zlib, liblzma, liblz4 (all optional at build time, feature-gated
  like the GPU backend; static-link implications for BUILD_STATIC).
- Suite: each codec needs round-trip + foreign-file interop sections
  (compress with gzstd, decompress with the reference tool, and vice
  versa), added to the extensive `-e` compat runs.
- Interactions to spec before starting: `--tar` (codec wraps the tar
  stream — natural), seek-table/index (zstd-specific; skip for foreign
  codecs), `--adapt` profile keys per codec, exit-code fidelity.

---

## Phase 9: GPUDirect Storage — NVMe-to-VRAM P2P DMA (research, proposed 2026-08-06)

**Priority: Medium | Complexity: High | Status: SHIPPED — `--gds-only` (v0.17.0–7: compress reads
AND decompress writes), then its portable 95%, `--direct-stage` (v0.17.9–10). Opt-in, not a default.**

> **RESOLVED (2026-08-20 to 2026-09-28). It was run, measured, and shipped. The text below the
> resolution is the original proposal, kept for its reasoning; where it disagrees, this wins.**
> - **Peer-to-peer is PROVEN, not assumed.** cuFile's per-process `posix=` counter reads 0 for
>   gzstd's own transfers (`Read n=768 posix=0` and `Write n=8 posix=0` on a 140 GB run that
>   `zstd -t` validated; `n=513 posix=0` again at v0.17.76), as it did for `gdsio`'s 48,784 reads.
>   That counter is the only trustworthy instrument: the `[GDS] N aligned transfers`
>   line counts alignment eligibility and was mutation-disproven as routing evidence (v0.17.8), and
>   throughput cannot tell the arms apart (compat 4.917 vs native 4.924 GiB/s). Reading it needs the
>   v0.17.76 preload workaround — see "libcufile statistics when loaded with dlopen" above.
> - **What it buys is host CPU, not throughput.** Both paths saturate the same drive. A three-way
>   split (2026-08-25) put **95% of the host-CPU saving in O_DIRECT into the GPU staging slab and
>   5% in peer-to-peer DMA**. That 95% shipped as `--direct-stage`, which needs none of GDS's platform
>   gates — see "SHIPPED v0.17.9–v0.17.10" at the top of this file.
> - **The blockers the note below names were the wrong ones.** The IOMMU is not on the static-BAR1
>   path (verified in the driver source), and the ACS and IOMMU boot-option experiments changed
>   nothing. The real gates are four: a BAR1
>   aperture that covers VRAM, the nvidia-fs module, a filesystem cuFile accepts, and a kernel without
>   the shadow-buffer pin regression. A kernel update broke the last one and a newer nvidia-fs
>   (2.26.6) fixed it. Since v0.17.29–30, `--gds-only` REFUSES (exit 2) naming the missing gate, where
>   it used to demote silently — see "SETTLED: `--gds-only` REFUSES".
> - **The "finish the staging work first" premise is withdrawn.** "3.0 of 71.8 GiB/s" was the batch
>   tuner's ramp on a ~20 GiB input, not the pipeline — see "OPEN QUESTION: is GPU compress worth
>   another round?" at the top.
> - **Still open:** the loaded-box comparison ("3. The comparison that would actually settle GDS's
>   case is a LOADED box"), and a
>   portable O_DIRECT write of decompressed output out of VRAM (the `--direct-stage` section).
>   `--direct-stage` for `--tar` create SHIPPED in v0.17.82; plain-file `--direct-stage` onto the
>   pinned-pool producer SHIPPED in v0.17.84.

> **2026-08-13 note (SUPERSEDED — see above).** This was once written off on the arithmetic that the drive (4.56 GiB/s)
> has 5× less bandwidth than the H2D link (25+ GiB/s), so removing the host bounce optimises a
> link with margin. That reasoning is sound *for this host* and is not a verdict on the feature:
> gzstd has to be fast on machines we do not own, and a box with a fast array or NVMe-oF inverts
> the premise. **It has never been measured, only argued about, and it should be tried.**
> The blocker here is environmental, not architectural: `nvidia-fs-dkms` is absent, so `cuFile`
> falls back to compat mode — literally "POSIX read into a host bounce buffer, then cudaMemcpy",
> strictly worse than today — and the IOMMU is in DMA-FQ mode, needing a GRUB change plus a
> reboot of an 8×H100 box. Also note the GPU→SSD *write* direction has never been examined at
> all; the original analysis only covered SSD→GPU.
> **Before spending the reboot, finish the staging work above** — the pipeline currently delivers
> 3.0 GiB/s against 71.8 GiB/s of kernel capability, so the host path, not the storage link, is
> what is throwing performance away.

Read compressed frames from NVMe **directly into GPU memory**, and write decompressed
output **directly from GPU memory to NVMe**, via NVIDIA GPUDirect Storage (the `cuFile`
API).  Today every GPU byte makes a round trip through host DRAM:

    now:  NVMe -> PCIe -> host DRAM -> PCIe -> VRAM     (two traversals + DRAM bandwidth + CPU)
    GDS:  NVMe -> PCIe -> VRAM                          (one traversal, DMA, no CPU)

### Why gzstd is unusually well placed for it
- **The O_DIRECT plumbing already exists.** `cuFile` needs O_DIRECT-style alignment, and
  gzstd already has `--direct-read`, the cold-input read probe, and 4 KiB alignment handling.
- **nvCOMP already operates on device buffers.** The change is narrow at the core: replace
  `pread` into a host pool buffer + `cudaMemcpyAsync` H2D with `cuFileRead` straight into
  the device buffer that nvCOMP was going to consume anyway.
- **Frame-parallel access maps 1:1.** `cuFileRead(fd, devptr, size, file_offset, 0)` is
  exactly the pattern `pooled_read_chunks` already generates.

### THE CASE FOR IT (rtcheek, 2026-08-06) — and why the earlier "it will lose here" was wrong
The first read of this said GDS would lose on this box because the page cache serves warm
reads at ~14 GiB/s and GDS deliberately bypasses it.  **That reasoning only applies to WARM
input, and real workloads here are COLD** — archives far larger than RAM, read once.  Cold
is precisely where the page cache contributes nothing and where the host bounce is pure
overhead.  The standing "cpu-only beats hybrid for compress" verdict was measured largely
warm, so **GDS is a credible route to inverting it** and should be measured, not assumed.

### Hardware reality on this box (measured, do not repeat the 128 GiB/s figure)
- **GPUs: PCIe Gen5 x16** (~63 GB/s per direction).  That is NOT the constraint.
- **NVMe: Gen4 x4, 16.0 GT/s** on all three devices (`0000:22:00.0`, `0000:23:00.0`,
  `0000:82:00.0`, Samsung) — about **7 GB/s per drive**, ~21 GB/s aggregate across three.
  **Storage is the narrow end of the link, not the bus.**
- Cold single-stream O_DIRECT reads measure **3.57 GiB/s** today, roughly half the Gen4 x4
  ceiling — so there IS headroom for a path that removes the host bounce.
- **Topology is favourable**: NVMe `22/23` sit adjacent to GPU1 (`0000:21:00.0`) and NVMe
  `82` next to GPU4 (`0000:81:00.0`), same root complex, matching NUMA node.  P2P is
  topologically possible here without crossing the inter-socket link.
- Filesystems are ext4 on both `/` and `/backup`, which GDS supports.

### PREREQUISITE, AND THE TRAP
**MET 2026-08-20, and the trap was real.** nvidia-fs was installed and the other three gates opened;
the trap is why `posix=` became the verdict. Compat mode and peer-to-peer differ by 0.1% in
throughput, so a benchmark alone would have "confirmed" either one.

`libcufile.so.1.13.1` is present (CUDA 12.8 ships it), but **`nvidia_fs` is NOT loaded and
no GDS packages are installed**.  Without that kernel module `cuFile` silently falls back to
**compatibility mode** — an ordinary POSIX read plus `cudaMemcpy`.  You get the whole API,
none of the DMA, and a benchmark that shows nothing.  **It is entirely possible to "add GDS",
measure neutral, and wrongly conclude the idea does not work.**  Verify the module is loaded
and `cuFileDriverOpen` reports GDS (not compat) mode BEFORE trusting any number.

### What to measure, here, before writing the integration
**DONE — all three, and both directions shipped** (the resolution above has the verdict; the
per-arm numbers are in CHANGELOG v0.17.0–10).

1. Baseline the ceiling: cold `--gpu-only` decompress and compress of a large archive, with
   `-vvv` to attribute Reader / H2D / Kernel / D2H / Writer time.  **If H2D+D2H is not a top
   cost, stop — there is nothing for GDS to win.**
2. Raw-path check with `gdscheck`/a `cuFile` microbenchmark: NVMe -> VRAM against
   NVMe -> DRAM -> VRAM on the same cold file, same device.
3. Only then decide.  Decompress is the better first target: output volume exceeds input, so
   the `cuFileWrite` side moves more bytes than the read side.

### 9.1 Topology-aware GPU selection (stands alone; NOT a prerequisite for GDS after all)

**Priority: Medium | Complexity: Low | Status: NOT STARTED — premise partly stale (2026-09-29)**

> **What changed since this was written.** GDS shipped without it, so "prerequisite for GDS" is
> withdrawn: peer-to-peer was proven (`posix=0`) on the device gzstd picked anyway. Selection is also
> no longer "the first N devices": `select_best_gpus()` ranks by NVML utilization and free VRAM with a
> penalty for a busy neighbour on the same NUMA node, and since v0.17.63 the all-devices case is
> ranked at bringup, after CUDA. **What is still true:** nothing looks at where the INPUT lives. A
> source-proximity rank (NVMe root complex / NUMA node of the input's block device) is still unbuilt
> and still unmeasured for H2D bandwidth.
> **Measured for a WARM file (2026-10-19, item 20):** `--gpu-only` on one card per socket, with the
> process bound by `numactl` to the card's socket or to the other one, the file's cached pages all
> on one node: the same times either way (compress 5.60-5.96 against 5.62-5.80 s).  Unbound was
> ~0.3 s slower than either binding (where the kernel spreads the threads).  Cold reads from a
> particular NVMe are still unmeasured.

Device selection at the time was `min(gpu_devices, device_count)` — the FIRST N
devices, with no awareness of where the data is coming from. On this box that is measurably
the wrong choice:

    NVMe 0000:22:00.0, 0000:23:00.0  ->  adjacent to GPU1 (0000:21:00.0), NUMA 0
    NVMe 0000:82:00.0                ->  adjacent to GPU4 (0000:81:00.0), NUMA 1
    GPU0-3 = NUMA 0 | GPU4-7 = NUMA 1 | `SYS` between halves (crosses the inter-socket link)

So `--gpu-devices 2` takes GPU0+GPU1 regardless of which NVMe holds the input, and reading
from `/backup` (nvme0) to GPUs 0-3 crosses sockets for no reason. Select by PCIe/NUMA
proximity to the *source* instead. Worth measuring on its own for H2D bandwidth, and it
becomes load-bearing under GDS, where true P2P requires the NVMe and GPU to share a root
complex.

### 9.2 NVLink — what it does and does not buy us

Measured here: these are **H100 PCIe cards with 2-way NVLink bridges**, not SXM boards on an
NVSwitch. Bridged pairs are GPU2<->GPU3 and GPU6<->GPU7 (`NV12`); GPU1 reports `NV12` toward
GPU0 while **GPU0 reports all links inactive**, which is an asymmetry worth investigating
before relying on that pair. Everything else is `NODE` or `SYS`.

**NVLink gives peer ACCESS, not a memory POOL.** `cudaDeviceEnablePeerAccess` plus UVA lets
one GPU dereference a pointer into a bridged peer's memory at bridge speed, but a single
`cudaMalloc` still cannot exceed one device's VRAM. There is no 8x95 GiB allocation.
`cudaMallocManaged` can oversubscribe, but that is driver page migration with fault overhead,
not a fast pool.

**And gzstd does not need one.** The GPU work is embarrassingly parallel across frames: each
device does H2D batch -> GPU kernel -> D2H independently and **GPUs never exchange data**. Nothing
approaches 95 GiB — at the default 16 MiB chunk, ONE H100 already holds ~5,900 frames. VRAM
pressure exists only in batch sizing, which the auto-tuner already clamps.

**Specifically, "load a whole large file into pooled VRAM, then compress" would be a
regression, not a win.** It serialises what is currently a pipeline: gzstd overlaps read,
compress and write, so time-to-first-output is one frame, peak memory is bounded by the
throttle, and a 400 GiB input works on a machine with far less RAM. Reading everything before
computing anything gives up all three. The useful version of that instinct is **deeper
in-VRAM prefetch depth** so the GPU never waits on PCIe — a buffering-depth knob on one
device, not a pooling problem.

**Where NVLink could genuinely earn its place** is as a second hop under GDS: DMA
NVMe -> topologically adjacent GPU, then NVLink-forward to its bridged partner, avoiding a
second PCIe traversal for the far GPU. That only helps actually-bridged pairs, and it is an
optimisation layered on an unbuilt feature — sequence it after 9.1 and the Phase 9 baseline
measurement, not before. (2026-09-29: the baseline was measured and GDS shipped; the forwarding hop
is still unbuilt, and with peer-to-peer worth ~5% of the host-CPU saving, it is correspondingly hard
to justify.)

### Known design conflicts to resolve before any integration
**Resolved the way the first bullet proposes:** `--gds-only` implies `--gpu-only` (with no host copy
there is nothing for a CPU worker to compress), so `HybridSched` never sees a VRAM-resident frame.
- **It fights `HybridSched`.** The scheduler picks CPU or GPU *per frame*, after the frame is
  read.  A frame landed straight in VRAM cannot go to a CPU worker without a D2H, so the
  backend decision would have to move BEFORE the read — inverting the current design.
  `--gpu-only` has no such conflict and is the natural first target.
- Trivially-compressed frames are routed to CPU by policy (ratio < 2%, to avoid D2H cost);
  those need host data.
- CPU-side `--verify` needs host data.
- `--tar` create assembles chunks from many small files in host memory; GDS applies to the
  single-large-file paths first.

---

## Remaining Work for v1.0

| Item | Phase | Priority | Status |
|------|-------|----------|--------|
| Streaming decompression output | — | HIGH | DONE (v0.12.24) |
| Asymmetric mode (PCIe Gen3 detection) | 5.1, 5.2 | HIGH | DONE (v0.13.0) |
| Auto --direct for Gen4+ compress & decompress | 5.3 | HIGH | DONE (decompress v0.13.25, compress v0.13.26) |
| Persistent auto-tuning (per-machine profile) | 2.1–2.3 | Medium | DONE (`--adapt`, v0.15.0–40) — `${XDG_CACHE_HOME:-~/.cache}/gzstd/profile.json`, not `~/.gzstd/`; carries a schema epoch that self-resets on a format change (v0.15.40). Opt-in through v0.15.x; default-flip is a v1.0 decision |
| Rate-matched dispatch (re-enable) | 1.3 | Medium | SUBSUMED (v0.15.4) — ranked-engine overflow dispatch ranks every engine by live per-device EMA; the vestigial `RateMatchState` was deleted |
| Pipe-aware scheduling | 3.1 | Medium | SUBSUMED (v0.15.3–4) — the governor's SOURCE_BOUND classification, the source-bound batch latch and ranked overflow dispatch adapt to a slow or piped source at run time |
| Streaming mode for unknown-size input | 3.2 | Low | SUBSUMED (v0.15.3) — the source-bound tuner latch replaces the heuristic; an unknown size keeps the conservative start (re-confirmed v0.17.81: a pipe does not take the byte-target start) |
| Multi-reader NVMe | 4.1 | Low | DONE for decompress (v0.13.71/75, incl. redirected-stdin and block-device pread); compress deliberately stays single-reader — concurrent O_DIRECT contends |
| Multi-writer O_DIRECT pwrite | 4.2 | Low | Buffered: tested negative. O_DIRECT: a per-machine `--adapt` probe since v0.15.8 (+1 positional-pwrite drain thread on SINK_BOUND runs, kept on a >=10% gain, persisted per fingerprint) |
| AsyncWritePool flush() final-batch error | 7.1 | HIGH | DONE (v0.13.23) |
| GPU result buffer pool (compress + decompress) | 7.2 | HIGH | DONE (decompress v0.13.24, compress v0.13.33) |
| Throttle budget uses resolved chunk size | 7.3 | Medium | DONE (v0.13.28) |
| CPU-compress redundant memcpy | 7.4 | Medium | DONE (v0.13.32) — kept; throughput within noise |
| --sync-output under --direct | 7.5 | Low | DONE (v0.13.30) |
| is_all_zero unaligned load | 7.6 | Low | DONE (v0.13.30) |
| Remove dead SequentialDispatcher | 7.7 | Low | DONE (v0.13.30) |
| Decompress reader queue-depth cap (gpu-only RSS blowup) | 7.8 | Medium | DONE (v0.13.29) |
| Bundled short flags (-dc, -dk) for zstd/gzip compat | 7.9 | Medium | DONE (v0.13.27) |
| `--verify` — background decompress-verify on compress (untrusted GPU) | — | Medium | DONE (v0.14.39–40) |
| `--keep-going` — recover a damaged archive on decompress | — | Medium | DONE (v0.14.41–42) |
| Delete compress CPU-rescue → clean GPU-fault abort | — | Medium | DONE (v0.14.43) |
| Checkpoint/resume on fault (resume from last good frame vs. rebuild from zero) | — | Low | Not started |
| `-d --tar` writer pool measures PAGE CACHE, not the device | tar | Medium | RESOLVED 2026-09-18 as a HOST-DEPENDENT limit, plus a way to ask for durability. The premise held only for BUFFERED output. MEASURED on the 8-GPU server, 4 GiB tree: with the Gen4+ O_DIRECT output default the extract returns in 1.40 s with 0 MiB dirty and a following `sync` costs 0.01 s, so the page-cache backlog is absent and the writer pool's busy/starved split is measuring the device. (O_DIRECT alone is not a power-loss durability guarantee; the explicit flag still fsyncs this arm.) With `--no-direct` (which is the default below Gen4, i.e. the workstation where this row was first written) it returns in 1.58 s holding 4096 MiB dirty and the kernel then spends 1.42 s, so the reported time is about half the durable time and the pool's signal is memcpy bandwidth. Shipped v0.17.65: `--sync-output` now covers extraction, fsyncing each restored regular file as it is finished (directory timestamps and directory entries are NOT covered, and the help says so). It is also FASTER end to end on the buffered arm -- durable at 2.26 s against 2.87 s -- because the writers interleave their fsyncs instead of leaving one flush for the kernel after exit. What remains unchanged: `--adapt`'s extract writer verdicts are honest where output is O_DIRECT and measure memcpy where it is buffered; no attempt was made to re-derive sink pressure for that case |
| `--adapt` does nothing for operations shorter than `RAMP_SEC` | — | Medium | Open (found 2026-08-04) — the governor classifies nothing for the first 3.0 s, so any run finishing inside ~4 s never leaves warmup and gets no adaptation at all. Measured: extract from a healthy drive completed its pipeline in 2.59 s and produced no `[ADAPT] regime shares` line whatsoever. **This gets WORSE as hardware gets faster** — more operations finish inside the ramp — so it will bite the 8xH100/256-core box harder than this one. Interacts with the v0.15.55 evidence gate (2 s / 25% classified) which correctly refuses to persist a verdict from such a run, so fast runs also teach the profile nothing. **DECIDED 2026-08-04 (rtcheek): leave the ramp as is.** Recorded as a known, accepted limit rather than a pending fix — short runs get no adaptation, and that is the deliberate trade for not classifying on startup transients. If it is ever revisited, derive the ramp from observed signal stability rather than shrinking the constant, which would trade one arbitrary number for another |
| Reader-pool controller ratcheted to its CEILING when the reader was not the bottleneck | — | Medium | DONE (v0.15.57) — the controller maximises READER throughput, which is only a proxy for run time when the reader is the wall. Warm on a 24-thread Gen3 box (compute-bound, ~6.97 GiB/s) it walked 3→4→6→9, pinned and persisted 9, while a fixed sweep put the optimum at 3 (median-of-7: 5.22 s at 3 vs 5.35 s at 9, **non-overlapping**). A confirm-window was tried first and did NOT help — proof it was not noise but a real gain in the wrong quantity: extra readers do raise reader throughput, by taking CPU from the workers. It now gates on the published regime like every other `--adapt` acting site (it was the only one that did not), stepping only while SOURCE_BOUND and reverting an in-flight probe if the regime leaves it. Verified: warm now holds 3 across 5 runs and persists 3 |
| `--adapt` governor classified clearly I/O-bound runs as COMPUTE_BOUND | — | Medium | DONE (v0.15.58-60) — three separate defects in the ONE signal the governor uses (`reader_io_ns` summed across readers / `reader_threads`): the divisor was written only at teardown so every window used the pool's STARTING count (wrong in both directions — shrink understates, grow overstates); `--tar` create never fed any of the four reader counters, so `rbusy` was identically 0 and it could never classify source-bound; and `-d --tar` extract neither timed its `pread_seek_frame` nor published the decode pool's reader count, leaving the divisor at its default of 1 against ~15-22 live readers. All three now measured. Verified: cold read 3%→91% source-bound, tar create compute→source-bound 47%, extract compute→source-bound 46%, and `[READER]` io went from an impossible 105.7% to 91.5% |
| Converged reader controller paid exploration cost every run | — | Low | DONE (v0.15.61) — the step size was answering only the COLD question. Proportional `max(1, cur/2)` is right when searching (it must cross the range in a bounded budget; `±1` settled at 14 where 24 was 16% better) but wrong when VERIFYING a seeded answer: from a settled 4 it probes 2 and 6, and 2 measured 7.31 s against the optimum's 4.63 s. Now `±1` when seeded, proportional when not — cold-start behaviour on a big box is untouched, and a seeded controller still travels one step per run so a moved workload is still followed. Converged steady state 4.93 s → 4.73 s against a 4.63 s forced optimum, i.e. the tax falls from ~6.5% to ~2.2% |
| `--adapt` reported `GPU driver changed` on a BRAND-NEW profile | — | Low | DONE (v0.15.62) — the guard must also fire on a MISSING key (a stored "" once matched a probe failure and skipped the clear), so the branch is right; only the wording was wrong. Announcement now requires a previous driver to have existed. Verified silent on a virgin profile and still reporting a forced 999.999 -> 570.207 (found v0.15.55)
| `--adapt` summary said `actions: none` while a probe printed | — | Low | DONE (v0.15.62) — not a contradiction: the governor sets a probe REQUEST, the summary reported whether a writer thread ENGAGED, and nothing did. Asked / engaged / kept are now three distinguishable states, so a request that never took effect says so (found v0.15.55)
| Reader-count objective is NOT unimodal — hill-climbing cannot reach the optimum | — | Medium | Open (found 2026-08-04, v0.15.64) — the controller takes a step, measures it, and keeps it only if it pays, which assumes a single hill. Measured cold buffered on a 24-thread Gen3 box, 32 GiB, median-of-3: **1 reader 15.15 s, 2 readers 18.93 s, 3 readers 16.14 s**, then 6 → 16.45, 9 → 16.58, 12 → 16.86. The global optimum (1) sits behind a **valley at 2** that is 17% worse than either neighbour, so a ±1 climb from the default 3 correctly rejects both directions and settles on a true LOCAL optimum 6.1% off the best. Verified with `GZSTD_DEBUG_RD_CTL=1`: it probed 3→4 (2.061→1.999 GiB/s, reverted) and 3→2 (2.061→1.811, reverted) and stopped — the implementation is behaving exactly as designed, and the design is what is wrong. Plausible mechanism (unconfirmed): 2 readers interleaving chunk indices on one fd defeat sequential readahead, while 3 restore enough parallelism to compensate and 1 is purely sequential. Impact here is nil in practice — the default path takes O_DIRECT (11.27 s), far better than any buffered count — so this only bites where buffered is the chosen path. Options: evaluate the FLOOR explicitly on a cold start (one extra window), or coarse-scan 3 points before climbing. **Wants a look on the big box first**: its range is 6–32 starting at 12, where a valley would be more consequential and the cost of a wrong settle is larger **SERVER SAYS IT DOES NOT GENERALISE (2026-08-05):** the same sweep there, including 1 and 2 which the v0.15.44 sweep never tested, is 1→1.28, 2→2.26, 3→2.63, 4→2.76, 6→2.81, 12→2.66, 16→2.70, 24→2.67, 32→2.60 GiB/s — no valley, no optimum at 1, and above ~4 it is FLAT INSIDE THE NOISE. So the valley is a property of that machine, not of the objective, and a general fix cannot be justified from it. STILL OPEN: a ±step search cannot cross a valley where one exists. Candidates unchanged (evaluate the FLOOR explicitly on a cold start, or coarse-scan 3 points before climbing) — but the v0.15.65 noise gate must be re-validated there FIRST, since it may already suppress the steps this row wants taken. |
| O_DIRECT compress read failed on any input whose size is not 4096-aligned | — | **High** | DONE (v0.15.63) — the last block of such a file is partial and an O_DIRECT `pread` returns exactly that; the v0.15.41 short-read retry guard (added against silent mid-file truncation) could not tell that from an unresumable short read and failed the job with exit 3 and no output. Hit `--direct-read` always and the DEFAULT path whenever the cold probe adopted O_DIRECT — i.e. 4095 of every 4096 real inputs. Hidden for four versions because every generated corpus is MiB-sized and therefore aligned; the guard now compares against the input size, and the regression test uses deliberately unaligned sizes |
| `--direct-read` took a memcpy path the probe did not (GPU/hybrid producer) | — | Medium | DONE (v0.15.63) — the flag had its own branch reading at host-chunk granularity into one scratch buffer, copying every subchunk into a Task; the pooled reader had since made that copy unnecessary and `compress_cpu_mt` was converted while this producer — the one a plain `gzstd FILE` uses — was not. Cold 32 GiB: 17.65 s by flag vs 11.77 s for the probe adopting the same physical path, `task-copy` 23.1% → 0.0%. `--adapt` sets `direct_read` from its measured prior, so a machine that learned O_DIRECT wins re-applied it through the slow copy every run. Same mirrored-path class as the four v0.15.35 defects whose fix was already written in the sibling |
| Is the O_DIRECT READ regression a LOW-CORE property? | 4.1 | Medium | ANSWERED NO (2026-08-04) — provenance first: the 20–40% figure cited as the `--direct-read` justification matches the v0.13.22 dataset for `--direct` (O_DIRECT **output**, a different and independent flag); no equivalent `--direct-read` compress dataset for this box is in the log, and the output-side row is NOT affected by anything below (every run wrote to `/dev/null`). The read-side claim was in any case measured on a box whose source NVMe was linked at PCIe **Gen1** (866 MB/s). Refitted to Gen3 x4 (2.9 GB/s) and with the copy above removed, cold 32 GiB median-of-3 gives O_DIRECT **11.27 s** vs buffered 16.06 s vs mmap 18.67 s — O_DIRECT **wins 1.42x** on the one machine that was evidence for the opposite rule. Core count predicts nothing here. The probe stands (it is what caught the rule being wrong) and its verdict is now correct on both machines on record |
| Compress `ThreadGuard` teardown does not signal ABANDONMENT to the writer | — | Low | DONE (v0.15.53–54) — `g_run_abandoned` + `run_abandoned()` generalise what `g_gpu_aborted` already meant to the writer: missing frames are EXPECTED and the output is discarded. Set first in the guard so `workers_done` is never visible without it. Fixing the misreport then exposed a deadlock the old `die()` had masked — the guard's joins had never executed, and workers parked in `acquire_out_buf` waiting for output-pool slots the departed writer could no longer return; those escapes now test `run_abandoned()` too |
| `--tar` input ergonomics (`--exclude-from`/`-X`, `--files-from`, `-P`, `--exclude-vcs`) | tar | Low | DONE (v0.14.90) |
| `--selinux` context storage (third leg of xattrs/ACLs) | tar | Low | DONE (v0.14.91) — spot-check a labeled-host round-trip if one appears |
| Restore xattrs/contexts on symlinks & special files (extract side) | tar | Low | DONE (v0.15.48), UNVERIFIED HERE — `apply_ext_path` uses O_PATH\|O_NOFOLLOW + lsetxattr through /proc/self/fd, so the LINK is labelled, not its target. Cannot be demonstrated on this box: Linux forbids `user.*` xattrs on symlinks/FIFOs entirely, so only `security.*` (SELinux) and `trusted.*` exercise it, both privileged. Wants an SELinux host or a root-capable CI job |
| Hoist the pax record-grammar walk into a shared for_each_pax_record | — | Low | DONE (v0.14.92) — grammar walk single-sourced; per-caller key dispatch deliberately kept local (premature-abstraction verdict) |
| Seek table on PLAIN (non-tar) compress output | — | Low | DONE (v0.14.92) — all compress paths emit it (cpu/gpu/hybrid/serial/stdin verified; --sliding-window and --no-index excluded); self-validating geometry so a wrong table can never be emitted |
| Warm/cold-adaptive `-l` fallback walk (mincore dispatch → buffered pread walk) | — | Low | DONE (v0.14.93) — warm 65 GiB single frame 3.0 s → 1.29 s (zstd-class; faults 560k → 4.4k); cold keeps the mmap+SEQUENTIAL walk (still beats zstd's QD1 strided reads 38.7 s vs 42.4 s); buffered walk is strictly validated, bails to the mmap walk on anything unmodeled |
| Cold `-l` walk: batched posix_fadvise(WILLNEED) header prefetch | — | Low | Open — the remaining half: prefetch upcoming header offsets at deep queue so the cold walk reads ~2 GiB of header pages instead of streaming 65 GiB (should beat both tools cold); build on v0.14.93's buffered_frame_walk; validate with the cold umount methodology and scripts/drop_cache |
| `--adapt`: sub-floor probe records nothing (not even `runs`) | — | Low | DONE (v0.15.48) — a deliberate exploration is admitted under the floor and records its attempt stamp only, no rate |
| `--adapt`: `g_adapt_gpu_engaged` set at worker SPAWN | — | Low | DONE (v0.15.48) — moved to the first DELIVERED frame on both GPU paths; note the shared `writer_thread` is the wrong site (a CPU batch would set it) |
| `--adapt`: a residency bucket mixes durations | — | Medium | DONE (v0.15.48) — runs under the engagement guard no longer contribute to the backend pair (they still contribute runs/regime/read-path/reader count); a gate, not a fourth key dimension, because the sub-guard side can never form a pair |
| `-d --tar` pool controller's rate signal is PARSE progress, not write progress | tar | Medium | DONE (v0.15.48) — parallel extract routes the progress meter elsewhere and counted tar bytes PARSED; the writer pool now steers on a dedicated write-completion counter, so it sizes against the sink rather than against its own supply |
| GPU batch head-of-line blocking in the decode pool (a parse thread can wait a whole H2D+decode+D2H for a frame at the end of a 64-item batch) | tar | Low | Open |
| Extract governor never reads the supervisor's `ewgrow_cap_` | tar | Low | DONE (v0.15.48) — the pool publishes its real ceiling and the governor clamps to it before persisting |
| `q_max_bytes_` sized from the base writer pool, never resized when it grows | tar | Low | DONE (v0.15.48) — resized on every grow round; a grown pool was starving on a queue budget for the base width |
| Decompress size estimator opens + preads 1 MiB PER INPUT | — | Low | DONE (v0.15.48) — samples the first 4 inputs and scales the rest by the ratio they establish; the consumer is a coarse size gate |
| O_DIRECT bounce aggregate only held near 256 MiB while the writer pool stays ≤256 writers; past that the 1 MiB floor wins | tar | Low | Accepted (v0.15.39) — smaller writes would cost more than the memory saves |
| `std::terminate` if an exception escapes the compress reader region | — | Low | DONE (v0.15.48) — RAII guard unblocks (queue done, throttle released, results marked) then joins on unwind, mirroring the success path exactly |
| Reader controller graded NOISE: a fixed 5% keep-margin below the measured window-to-window spread | — | Medium | DONE (v0.15.65) — on the server, consecutive BASELINE windows at an unchanged reader count measured 3.561 then 4.121 GiB/s (**16% apart, nothing changed**), so `KEEP 12 -> 11 rate 3.683 (was 3.248)` recorded a 13% "win" between counts a median-of-5 calls identical; five identical runs settled 12,12,6,12,12 and the same settled 12 produced 3.14 and 2.57 GiB/s. The gate now keeps the last 4 baseline windows and requires `max(5%, observed max/min spread)`. `GZSTD_DEBUG_RD_CTL=1` prints the floor |
| Does the v0.15.65 noise gate OVER-SUPPRESS on a low-core box? | — | Medium | **OPEN, and the server CANNOT answer it** — only the suppression half is verified there (floor 1.16-1.27x, controller correctly holds). The one server regime with a large real effect (copy-bound warm: 3→5.72 vs 16→16.23 GiB/s) never reaches the controller, because the v0.15.61 regime gate holds there correctly (at 12 that run is compute-bound). The low-core box has real differences of 6-17% with TIGHT distributions — if its measured floor exceeds those, the gate suppresses a real win and the margin rule is wrong. See `project_workstation_validation` |
| Compress buffer pool RSS: the `--adapt` reader controller now spawns up to 32 reader threads (parked ones hold no buffers, but the pool is sized for the ceiling) | — | Low | Open (v0.15.44) — pool is RAM-capped since v0.15.43; the thread count itself is unmeasured on a small box |
| Reader controller explores from the static start every run; the settled count is not persisted to the profile | — | Medium | DONE (v0.15.45) — persisted per (machine, direction, residency, sink class); no flat fallback, because seeding from a different regime measurably starts a copy-bound run at the cold bucket's number. A fast regime's runs fall under the save floor and still re-climb |
| `--adapt` reader controller not wired into `--tar` create | tar | Medium | DONE (v0.15.47) — the cause was a MISSING NOTIFY, not the claim/park interaction: the final `fetch_add` satisfies the parked readers' predicate but notifies nobody, and `stop()` runs after the join. Found by in-process watchdog (gdb cannot attach; yama ptrace_scope) |
| Decompress prefetch reader now uses the shared measured controller | — | — | DONE (v0.15.46) — replaced the one-shot 2x latch, which was inert at >=96 threads; ceiling RAM-clamped because its look-ahead ring is 64 MiB per slot |
| CLI ergonomics: `--watchdog SECS` `=`-form only; `-T -5` silently ignored; `-0` a usage error | — | Low | DONE (v0.15.48) — all three; `-0` parity verified against real zstd v1.5.7, and the suite test that asserted the old behaviour was corrected |
| Quiet-box A/B: `--adapt` vs `--cpu-only` vs `--hybrid`, both directions, median of 3 | — | Medium | DONE (v0.15.41, 2026-07-30) — 80 runs, median of 5, per-run GPU contention recorded because the box was NOT quiet. cpu-only wins all four cells; `--adapt` lands within 1–7%. Corrected two `AGENTS.md` claims: the compress margin is ~1.1x not 2.27x, and the warm/cold decompress split is a small-input effect that is gone above ~4.5 GiB |
| Parallelize the `--tar` layout walk | tar | Medium | DONE (v0.14.9) — the lstat storm (Pass B) runs parallel; serial Pass A enumerate is the residual, unmeasured |
| Cache-bypass member reads on `--tar` create (FADV_DONTNEED vs O_DIRECT) | tar | Low | Investigate + measure |
| O_DIRECT extraction writes for large files (Gen4+) | tar | Low | Investigate + measure |
| Punch-hole + O_DIRECT on xfs/btrfs/zfs (validated ext4-class only) | 7.10 | Low | Open — needs loopback image or CI matrix |

### Versioning plan (as of v0.14.95, 2026-07)

- **0.14.x — the `--tar` chapter is CLOSED as of v0.14.91.** Parallel
  create/extract including the parallel-lstat layout walk, member index +
  instant `-l`, seek-based selective extraction, zstd seekable-format interop
  (including header-hop `-l` for foreign archives), parallel-dispatch full
  extraction, sparse files, xattrs/ACLs/SELinux, and the v0.14.90
  input-ergonomics flags. Remaining tar-adjacent work is opportunistic only:
  the two measure-first O_DIRECT/cache probes, the xfs/btrfs/zfs punch-hole
  validation, and an SELinux labeled-host round-trip spot-check.
- **The 0.14.x line itself is closed as of v0.14.95.** v0.14.94 fixed the
  disk-full field report (the `--direct` permit-starvation hang AND the worse
  buffered silent-success data loss); v0.14.95 was the deliberate close-out: a
  three-angle sequential review (concurrency hangs → data correctness →
  help/parse accuracy) that fixed two pooled-reader deadlocks, the
  malformed-tar SIGABRT, extract exit-code fidelity (corrupt archive → exit 4),
  the rename-fallback silent truncation, and a full help/parse audit. See
  CHANGELOG v0.14.94–95.
- **0.15.0** opens the next big change — likely `--adapt` (AI/heuristic runtime
  self-tuning; regime-signal instrumentation already built). The unblocked first
  slice is independent of the full design: **the decompress default backend is
  wrong on Gen4+** (picks cpu-only where GPU wins — see 1.11). Note Phase 2
  (persistent auto-tuning), 1.3 (rate-matched dispatch), and 3.1/3.2 (pipe-aware
  scheduling) are exactly what `--adapt` would subsume — decide there, not
  piecemeal.
- **v1.0** when the chosen 0.15 scope is polished and proven. Whether `--adapt`
  is *in* v1.0 or lands after is deliberately still open.

### Data integrity & recovery (v0.14.39–43)
**Status: DONE (verify, keep-going, rescue removal); checkpoint/resume NOT started**

A faulting GPU is an untrusted producer (see CHANGELOG v0.14.38).  `--verify`
(compress) decompress-verifies every frame in the background and rebuilds CPU-only
on any mismatch; `--keep-going` (decompress) recovers what it can from a damaged
archive and reports the affected files / byte ranges; and the now-pointless
compress rescue machinery was deleted in favor of a clean abort-and-rebuild.  See
CHANGELOG for each.

Remaining: on a fault, gzstd rebuilds the whole archive from frame zero.  A
checkpoint/resume would decompress-verify the written prefix, find the last good
frame, and resume CPU-only from there — a large win for a fault near the end of a
multi-TB archive.  Fixed-size chunking makes the resume offset trivial; `--tar`
re-walks its layout.  Not started.

### Streaming Decompression Output
**Priority: HIGH | Complexity: Medium | Status: DONE (v0.12.24)**

gzstd decompresses frame-at-a-time: each worker allocates a full-frame output buffer, decompresses into it, then hands it to the writer. For oversized single-frame files (from `zstd -T0` or `--sliding-window`), this meant allocating the entire decompressed size (e.g., 125 GiB) as one buffer — no progress, no backpressure, massive memory spike.

**Fix (v0.12.24):** For frames > 64 MiB, `cpu_decomp_worker` uses `ZSTD_decompressStream` with 16 MiB output chunks. Each chunk gets its own ResultStore sequence number (`total_tasks` adjusted upward). The writer starts writing as soon as the first chunk arrives, so progress bar tracks smoothly and memory stays at ~16 MiB working set.

Normal multi-frame files (16 MiB frames from gzstd's default path) are unaffected — they use the existing `ZSTD_decompressDCtx` fast path.

**Note:** The broader proposal of streaming ALL frames (including normal 16 MiB ones) through a small ring buffer remains a potential future optimization for overwrite workloads, but the acute problem (single-frame files) is solved.

---

## FUTURE: Windows support — route undecided, hazards recorded

**Not planned, not scoped, and deliberately vague on method.** Recorded now because the hazard list below
is the durable part and it would otherwise be re-derived from scratch.

**The motivating point (rtcheek): on Windows the ARCHIVER is the product.** A compression tool there is
expected to package multiple files by default, so `--tar` matters MORE on Windows than here, not less —
"plain files only, `--tar` refused" is not a useful first release. Likely wanted eventually: a
**WinZip-style GUI**, which is its own question (see below) and not a CLI port.

### Three routes, an order of magnitude apart, none chosen

| route | effort | what it means |
|---|---|---|
| **WSL** | possibly zero — TEST IT FIRST | WSL2 is a real Linux kernel on ext4; gzstd may already build and run unchanged. Costs nothing to find out. |
| **Cygwin / MSYS2** | days | The emulation layer implements `openat`, `pread`, `mmap`, symlinks and most of the `*at()` family, so the containment design survives and the ~100 POSIX call sites mostly just work. Costs a `cygwin1.dll` dependency and slower I/O; `O_DIRECT` and the GPU paths need verifying. |
| **Native MSVC/clang-cl** | weeks | `pread`/`pwrite` → `OVERLAPPED`, `mmap` → `CreateFileMapping`, `O_DIRECT` → `FILE_FLAG_NO_BUFFERING`, and the `*at()` containment walk re-derived on `NtCreateFile` with `RootDirectory` handles. |

Measured surface in `gzstd.cpp` at v0.17.69: 120 `pread`/`pwrite`, 129 `mmap`/`madvise`, 301 `O_DIRECT`,
~100 `*at()` calls, 35 ACL/xattr, 5 `SEEK_HOLE`. 98 `_WIN32` references and an `MSVC` branch in
`CMakeLists.txt` already exist, so the door is ajar but the POSIX surface is in the hot paths.

**Out of scope on any route:** `--gds-only` (nvidia-fs is Linux-only), ACLs/xattrs, `/proc/self/fd` (the
root-identity keying already fails closed without it).

### 🔴 THE DECISION THAT COMES FIRST: which tar are we matching?

This project settles behaviour by measuring the reference, not by arguing about it — GNU tar 1.35 decided
the `--rm` blind spot (v0.15.97) and last-member-wins (v0.17.69). Windows has THREE references and they
disagree:

- **WSL** → GNU tar, POSIX semantics.
- **Cygwin/MSYS2 tar** → TRANSLATES rather than refuses: illegal characters (`: \ * ? " < > |`) are encoded
  into a Unicode private-use range, reserved device names escaped.
- **Native `tar.exe`** (bsdtar/libarchive, shipped in Windows 10+) → its own rules again.

Pick the reference, build the adversarial archive, run that tar, record what it produces, match it. Until
then "refuse or translate?" is unanswerable, because the answer is whatever the chosen reference does.

### The hazard list, which is the part worth keeping

Extraction is the dangerous direction; CREATING archives (walk a tree, write a stream) has none of these
and could ship far earlier on any route.

- 🔴 **Case-insensitivity, and it is invisible to this code.** `F` and `f` are one file on NTFS and on
  macOS's default APFS. **The v0.17.69 duplicate barrier cannot see it** — the two keys genuinely differ,
  every syscall succeeds, and the archive's two members silently become one at exit 0. Same failure SHAPE
  as the defect that version fixed, different cause, and none of that machinery catches it.
  **Under WSL the hazard RELOCATES rather than disappearing:** the ext4 VHDX is case-sensitive, `/mnt/c` is
  not. Windows 10 1803+ has a per-directory case-sensitivity flag (`fsutil file setCaseSensitiveInfo`) that
  WSL honours, and `/etc/wsl.conf` `[automount] options=case=…` tunes it — **defaults have changed across
  WSL versions; verify rather than assume.**
  Cheap mitigation, testable on macOS TODAY without any Windows work: probe the destination once (create
  `.gzstd-case-probe`, look for `.GZSTD-CASE-PROBE`), then either fold the duplicate keys to match the
  filesystem or refuse the colliding members by name.
- **Reserved device names** — `CON`, `NUL`, `AUX`, `PRN`, `COM1-9`, `LPT1-9`, including with extensions
  (`aux.txt`).
- **Alternate data streams** — a member named `a.txt:hidden` writes a stream most tools never display.
- **Trailing dots and spaces** — Win32 strips them, so `evil.txt.` and `evil.txt` collide.
- **Backslash as a separator** — `a\b` is ONE filename on POSIX and a PATH on Windows.
- **Drive-relative and UNC paths** — `C:foo`, `\\server\share`, `\\?\`.
- **Junctions and reparse points** as the component-swap vector that `O_NOFOLLOW` blocks today.
- **Symlinks need privilege or Developer Mode; hardlinks need the same volume** — both currently assumed
  to succeed.
- **MAX_PATH 260** unless long paths are enabled.

### The GUI is a different project, not a flag

A WinZip-style front end implies a library/API boundary where today there is a CLI with `die()` on the
error path, progress on stderr, and exit codes as the contract. It would need: a callable core (or a
subprocess protocol), structured progress and error reporting instead of formatted stderr, cancellation,
and file associations. **Worth deciding whether the GUI drives a library or shells out to `gzstd.exe`
before any Windows code is written** — that choice constrains the port, not the other way round.

### 🔴 THE GATE: Windows 11 ALREADY DOES THIS NATIVELY, so beat it or do not bother

Confirmed 2026-09-22. **Extraction** landed in 23H2 (libarchive-backed File Explorer support for ~11
formats including `.tar.zst`, `.tzst`, `.tar.xz`, `.7z`, `.rar`). **Creation** landed in 24H2: right-click
→ Compress to → Additional options, pick TAR, and **Zstandard is one of the offered compression methods**.
A stock Windows 11 therefore both makes and opens `.tar.zst` with no third-party tooling.

**rtcheek's call, and it is the right gate: if gzstd cannot materially beat Explorer at create AND
extract, the port is moot.** So the FIRST Windows task is not a line of porting — it is a benchmark:

```
same machine, same corpus, cold cache, n>=5 interleaved, both directions:
  Explorer "Compress to / TAR + Zstandard"   vs  gzstd --tar
  Explorer extract                            vs  gzstd -d --tar
  also: bundled tar.exe (bsdtar), and 7-Zip   — these are what users actually have
```

**Run it on a REPRESENTATIVE consumer box, not a workstation** ([[feedback_code_to_general_goals]]): 8-16
cores and a laptop NVMe, not 256 cores and a Gen5 array. And expect the honest answer to be storage-bound
— this host reads at 4.56 GiB/s and `--cpu-only` already hits 98.5% of it, which is exactly why a
storage-to-storage run here cannot measure a compute win. On a laptop the ceiling is lower still, so the
CPU advantage may compress into the noise.

**Where the durable advantage probably is, if throughput ties:**
- **Selective extraction.** libarchive's tar.zst is SEQUENTIAL: pulling one member from a 50 GiB archive
  reads the whole archive. gzstd's seek plan reads only the frames the selection touches, and `-l` is O(1)
  off the index. That is a capability difference, not a percentage.
- **Integrity.** Per-frame XXH64 content checksums, `--verify`, and `-t` that actually validates. Explorer
  gives you none of that.
- **Round-trip compatibility becomes a REQUIREMENT, not a nicety:** users can now produce `.tar.zst` from
  Explorer, so an Explorer-made archive is an adversarial fixture the suite must read. Add one.

## FUTURE: the default level, -3, closer to zstd's size on the cards (rtcheek, 2026-12-27)

**The goal:** what the cards write at -3 as close as possible in size to zstd's -3 on every kind of data,
since -3 is what a user gets who names no level. **The limit:** not at a major cost in speed; if that is
the price, leave -3 as it is. Levels 1, 2 and --fast stay as they are: whoever names those wants speed.

**Where v0.19.20 stands.** MEASURED, one H100, --gpu-only -3 against zstd 1.6.0's -3, 40 kinds of data of
4 to 16 MiB, a 512 MiB tar of system files and 512 MiB of text:

| data | card / zstd |
|---|---|
| system files, programs, libraries, source, logs, JSON | 0.90 to 1.02 |
| text | 1.01 to 1.04 |
| genes, random-walk samples, sorted keys, one page repeated | 1.06 to 1.10 |
| 24-bit counters | 1.12 |
| CSV | 1.20 to 1.23 |
| 20-byte rows | 1.44 |
| a hex dump | 1.87 |
| 64-bit counters, records with constant fields, 9-digit numbers | 0.08 to 0.74 |

The CPUs' -3 is within 6% of zstd's on all but two of these, so a hybrid run falls between the two.
The other kinds are within 5%. The time to keep: 16 GiB of cached system files in 2.3-2.7 s on an H100 NVL
and 3.0-3.1 on an H100 PCIe, ~1 s of it CUDA's start and end.

**Where to start:**
1. **The rows (CSV, 20-byte rows, hex dump).** The cards' own -4 already writes these at 0.26, 0.26 and 0.05
   of zstd's -3 size: it finds the rows and writes such a frame a second time from them (gzlv_rows.h).
   -3 (gzenc.cu) has only its record runs. Bring the rows' search to -3, on frames that a cheap test calls
   regular, so that ordinary data does not pay for it.
2. **Genes, walks and sorted keys.** Probably short matches that -3's sampled search passes over (not checked). Measure what a denser
   sample costs in kernel time first: a card's -3 is bound by the host on most machines, so there may be room.
3. **Not -4's search as the default's.** Its files are smaller than zstd's -3 on 37 of the 40 kinds and within 0.7%
   on the others, but MEASURED on one H100 PCIe, 16 GiB: 8.6-8.9 s, against 3.0-3.1 at -3.

**The bar:** no kind above 1.05 of zstd's, and 16 GiB on one card no more than ~10% slower. Measure both on
a PCIe 3 card too.

## FUTURE: --tar's frames in the memory registered with the card (found 2026-12-27)

v0.19.20 reads a plain file into huge-page memory registered with the card, which is where most of its speed at
-3 and below came from. A --tar compress still puts its frames together in ordinary memory (tarx::assemble), so it
reaches one card at 8-9 GB/s. MEASURED, 16 GiB at -1, --gpu-only: a plain file 1.8-2.1 s on one H100, the same file
as a --tar 3.3-4.2 on one and 2.7-3.9 on two. Giving assemble the readers' registered block (GzCompWarm) should
bring one card close to the plain file's time; the count rule's 8 GiB a card for --tar (gzstd_main) is then to be
measured again.

## FUTURE: AMD, Intel and older GPUs, through Vulkan beside CUDA (rtcheek, 2026-12-23)

**The goal:** gzstd's GPU kernels on as many cards as possible, of any maker, new and old. The
machines in mind are ordinary desktops: a small discrete AMD card, an Intel integrated GPU, often
both in one machine. They have few CPU cores, which is where a GPU has the best chance of paying.

**The route: Vulkan, beside the CUDA backend, not in place of it.** NVIDIA cards from Pascal up keep
the CUDA kernels, which are tuned to that hardware. Considered and not chosen:
- **HIP (AMD):** closest to the code as it stands, but users need AMD's ROCm, and it covers fewer cards.
- **The CUDA driver API (libcuda) in place of the runtime:** about 40 calls to replace and CUB to
  rewrite, and it stays NVIDIA-only. Its own merit is that one binary could carry kernels built by
  CUDA 12 (Pascal, Volta) and by CUDA 13, which dropped both. Look again when CUDA 12 becomes a problem.
- **The kernel driver's private interface:** changes with any driver, ends `--gds-only`, and saves
  little: the ~0.9 s of `cuInit` is mostly two calls inside the driver.

### What it must do
- **Load Vulkan at run time, as NVML is loaded, and never require it.** Desktops usually have it
  (Ubuntu's desktop task installs `libvulkan1` and `mesa-vulkan-drivers`); servers and containers
  often do not. Without it, the run is a CPU run.
- **Skip software devices** (Mesa's llvmpipe), which are the CPU in disguise.
- **Say why a card is unusable** where the reason is permission: a user on SSH may lack `/dev/dri`
  until they are in the `render` group.
- **Start a device only where it pays**, by the same kind of rule the CUDA cards have.

### The hazards
- **Subgroup width.** The kernels assume a warp of 32 lanes. AMD runs 64 (GCN) or 32 (RDNA), Intel
  8, 16 or 32. v0.19.11 and .12 wrote corrupt frames on Pascal over one assumption about how lanes
  wait (v0.19.13), so expect the new defects here, and test on real cards of each width.
- **Progress between groups.** A decode page waits for the page before it, and CUB's sort and scan
  wait the same way. Vulkan does not promise that a waiting group lets another run, so those steps
  need another design. CUB itself has to be replaced for -4 to -22.
- **Small memory, and a card that also drives the screen:** short jobs, and smaller batches.

### The order
1. **The experiment, which decides the rest: `gzenc.cu` alone (levels to -3; 12 of the 79 kernels,
   no CUB) in Vulkan, on the NVIDIA cards at hand.** Its output must be byte-identical to the CUDA
   kernels', and the measurement is what Vulkan costs in speed. No new hardware is needed.
2. One AMD card and one Intel GPU, old and small ones: the same bytes, and whether they beat the
   CPU of the machine they are in.
3. The decoder, the checks, then -4 to -22.
4. **Both GPUs of one machine.** The task queue already feeds unequal devices, each taking the next
   frame when free. New are a rule that keeps a slow device from holding the last frames, and one that
   leaves out a device that does not make the whole run faster: an integrated GPU takes memory
   bandwidth and power from the CPU's own workers, though it may read their memory without a copy.

## FUTURE: the GPU as a SEQUENCE PRODUCER, not as a codec

**OVERTAKEN.**  v0.19.4 took this split (the cards' parse, ZSTD_compressSequences on the host), and v0.19.11 moved
the entropy coding to the cards as well: with every block of a batch coded at once it takes 4-8 ms per 64 MiB on
an H100, where the host took 4-5 core-seconds a GB.  The table below, which calls it sequential, is wrong for a
batch of thousands of blocks.  Kept as the record of the argument.

**The one GPU idea in this arc whose shape matches what the measurements say is expensive.** The section
above ("is GPU compress worth another round?") asks for a measurement that contradicts its table before
anyone opens a fourth staging redesign. This is not that — it is a different split of the work, and it
does not need the transfer to be free.

### The observation

zstd 1.5.4 added an **external sequence producer** hook (`ZSTD_registerSequenceProducer`, confirmed present
in the 1.5.5 headers gzstd builds against). A plugin is called per BLOCK and returns the LZ77
sequences — literals and matches — and zstd does the entropy coding itself.

That splits the codec along the grain of the hardware:

| stage | character | belongs on |
|---|---|---|
| match finding | parallel search over a window | GPU |
| entropy coding (FSE/Huffman) | sequential, bit-level, data-dependent branching | CPU |

**Running the WHOLE codec on the GPU puts the sequential half on the wrong processor and then pays PCIe
staging on top of it.** That is consistent with what v0.16–v0.17 measured: after the staging defects were
fixed, **the kernel became the dominant term, not the transfers**, and `--gpu-only` still lost to the CPU
pool 10.7 GiB/s against 25.5.

### Why this shape is different from the three attempts that lost

- **The output is ordinary zstd**, produced by zstd itself. Seek tables, per-frame XXH64, `--verify`,
  `zstd -t` compatibility and GNU-tar parity are all untouched. A sequence producer cannot corrupt the
  format; at worst it produces poor matches and the ratio suffers.
- **It composes with the existing CPU worker pool** instead of replacing it — each worker registers a
  producer on its own `CCtx`. No new scheduler, no `ResultStore` interaction, no drain thread.
- **It is vendor-neutral.** The hook is plain zstd; the kernel would be ours, so CUDA and HIP both work
  (see the hipCOMP note) and nothing depends on nvCOMP's API or its zstd implementation.

### Precedent that the hook is real, not theoretical

Intel ships a producer for it today: the **QAT ZSTD Plugin**, where GEN4/GEN5 hardware emits LZ4s that is
post-processed into zstd sequences, and GEN6 offloads zstd natively. Intel claims up to 3.2x throughput and
3.3x perf/watt — **their figures, their configuration, and this project treats vendor numbers as a
hypothesis.** It is on-die on 4th-gen+ Xeon Scalable, so AMD CPUs have no integrated equivalent; whether an
Intel QAT PCIe ADD-IN card works in an EPYC host is unverified and worth checking before planning around it.

### The honest difficulties

- **The match finder is the work.** Writing a competitive one is not an afternoon; zstd's is heavily tuned
  and the ratio has to survive the comparison, not just the throughput.
- 🔴 **The block size is exactly the staging pattern that measured badly here.** zstd blocks are 128 KiB;
  per-block round trips to the GPU are small transfers at high frequency, which is the regime where
  `cudaHostRegister` cost ~0.21 ms/MiB serialised driver-wide and the drain thread became the per-device
  serializer. **Batch many blocks per launch, or this dies the same death as v0.16.2.** Measure it before
  believing otherwise.
- The hook is a compression-only story. Decompression keeps whatever path it has.

### The experiment that would settle it, before any kernel is written

Register a DELIBERATELY TRIVIAL producer (e.g. one that returns "no sequences found" and lets zstd fall
back) and measure the per-block call overhead across a real corpus. If the hook's own cost is already
material at 128 KiB blocks, no kernel will rescue it, and this closes for the price of a few lines.

## FUTURE: a full-screen text-mode interface (Linux)

**rtcheek's idea, recorded vaguely on purpose — no library chosen, no scope fixed.** An `mc`/`ncdu`-style
full-screen interface: browse an archive, select members, extract, watch progress.

### It shares ONE prerequisite with the Windows GUI, and that is the point of writing both down together

Today gzstd is a CLI: `die()` on the error path, progress formatted to stderr, exit codes as the contract.
A TUI and a WinZip-style GUI both need the same thing underneath — a callable core with **structured**
progress and errors, cancellation, and listing/extraction that does not mean spawning a process and
scraping its output. **Design that boundary once, for both**, or it gets invented twice and differently.

### What already fits, and it is more than it looks

The archive index is the reason this is attractive rather than cosmetic:

- **`-l` is O(1) off the seek table**, so a browser can open a 50 GiB archive instantly instead of reading
  it. `tar -t` cannot do that, and neither can Explorer's sequential libarchive path.
- **Selective extraction already reads only the frames a selection touches** (`tarx::build_seek_plan`), so
  "tick three files, press extract" is a cheap operation, not a full decompress.
- Per-frame checksums and `-t` give the interface something honest to show for integrity.
- Terminal handling already exists in part: progress meter, colour, TTY detection, and the refusal to write
  an archive to a terminal.

### The open questions

- **Dependency or not.** ncurses is the obvious choice and the obvious cost: this is a single-file monolith
  that already ships `BUILD_STATIC` portable binaries, and `dlopen`-only/no-new-DEPS discipline runs
  through the GPU code for the same reason. Raw ANSI + `termios` keeps that property and is more work.
- **Where the code lives.** 40,000 lines in one translation unit is already the standing trade; a TUI is a
  lot of state (scroll, selection, filter, key map). A separate binary against a core library is the
  natural answer, which is the boundary question again.
- 🔴 **How it gets TESTED.** This project's rule is that untested code rots and that a cell which cannot
  fail is not a cell. A TUI resists that unless the MODEL is separable from the RENDERING: drive the state
  machine with scripted key input, assert the resulting model (selection set, plan, exit action), and keep
  the drawing layer thin enough to be uninteresting. **Decide this before writing the first screen** — it
  is the difference between a feature and a permanently-unverified corner.
- Scope discipline: an archive BROWSER (list, select, extract, verify) is a weekend-shaped idea; a file
  manager is not. Say which one it is before starting.

## Future Ideas (v2.0+)

### Speculative CPU/GPU Racing
Submit the same frame to both CPU and GPU. Take whichever finishes first, discard the other. Skip GPU D2H transfer when CPU wins.

**Pros:** Optimal for mixed-compressibility data. Minimal cost on 256-core machines (2 speculative CPU threads = <1% overhead).

**Cons:** Fights the auto-tuner (GPU sees stolen frames as lower throughput). Memory pressure (frame exists twice). GPU slot wasted even when CPU wins (H2D already happened). Significant architectural complexity.

**Verdict:** Rate-matched dispatch (Phase 1.3) gets 90% of the benefit with 10% of the complexity. Revisit if benchmarks show specific data patterns where prediction fails.

### Compression-Aware Frame Routing
Sample first few KB of each frame for entropy estimation. Route high-entropy (incompressible) frames to CPU (avoid PCIe overhead). Route low-entropy (highly compressible) frames to GPU (kernel is fast, D2H is small).

**Status:** Partially implemented  trivial frame detection (ratio < 2%) routes to CPU for decompress. Could extend with entropy sampling for compress.

### Network-Distributed Decompression
For truly massive files (TB+), distribute frames across multiple machines. Each machine decompresses its assigned frames and writes to a shared filesystem or sends results back. gzstd could act as coordinator.

**Verdict:** Out of scope for v1.0. Would require significant architectural changes (network protocol, fault tolerance, frame assignment).

---

## Native tar archiving (`--tar`, v0.14.0+)

`--tar` builds a GNU-format `.tar.zst` directly, reading members in parallel and
feeding the existing CPU/GPU pipeline (replaces the single-threaded `tar -cf - |
gzstd` bottleneck). Creation **and** extraction (`-d --tar [-C DIR]`) shipped in
v0.14.0 — extraction overlaps parallel decompression with a file-writer pool and
is secured with `openat`/`O_NOFOLLOW` against path-traversal and symlink-escape.
Since v0.14.19/20 both `-t --tar` (verify) and `-d --tar` (extract) feed the
in-order decompressed frames to the tar parser **in memory** (`FrameSink`), not
through a kernel pipe — verify's `skip()` over file data became pointer
arithmetic (decompress-bound now), and extract dropped the per-byte pipe copy +
syscalls. v0.14.23 made the O_DIRECT large-file writer **persistent across files**
(was spawned/joined per file), so a file's tail writes overlap the next file's
parse/read instead of stalling the parse thread on a per-file join — a structural
win that grows with file count. The tar **parse itself is still serial** on both
paths (one thread walks the stream in order). Open follow-ups:

- **Parallel-dispatch `-d --tar` extraction** — *Priority: Medium | Complexity:
  High | Status: DONE (v0.14.86) — full no-selection extraction now parses +
  dispatches in parallel; serial walk kept as the always-correct fallback.* See
  the resolution note directly below; the design record is retained for context.

  **DONE (v0.14.86):** `Extractor::run_parallel` splits the entries (from our
  index or a foreign header-hop scan) into N contiguous partitions; each worker
  `pread`s + decompresses only its frames (shared `decode_seek_frame`) and runs
  the standard `parse`/`handle_entry` over its slice via a new `StreamReader`
  producer source with a partial-slice limit (clean EOF at the partition's final
  entry boundary), dispatching to the one shared writer pool. The hard parts
  resolved as: **dir-creation ordering** — no upfront pass needed; `mkdirat` is
  atomic and `open_parent(create)` treats `EEXIST` as success, so concurrent
  implicit/explicit dir creation is race-free and true dir mode/ext is reapplied
  once in `finish_deferred`; **hardlink/deferred ordering** — collected into
  per-worker `ParCtx` lists, merged in partition (archive) order after join, so
  hardlinks are created after their targets exist and dir metadata is applied in
  reverse order; **security** — the `openat`/`O_NOFOLLOW` walk is stateless and
  runs per worker unchanged (`map_owner` cache mutex-guarded). Engaged by default
  with automatic fallback to the serial walk (no selection · seekable · not
  `--keep-going` · valid contiguous table · no duplicate names · N≥2 after
  capping by CPU/16/entries/**frames**). Both our indexed and foreign
  zstd-seekable archives supported. ThreadSanitizer-clean; byte-identical to the
  serial walk and to source across mixed trees; corruption → exit 4. The
  current-hardware caveat below still holds (write-bound; the win is
  future-proofing), which is why it stayed Medium and the serial path remains.

  *Original design record (for context):* Today one
  thread walks the decompressed tar stream in order (header → size → next header)
  and dispatches files to a writer pool; the walk is serial because tar has no
  index and each header's position depends on the previous member's size. To
  parallelize the *parse + dispatch*, give workers independent entry-range
  start points. Two routes:
  1. **In-memory entry table (no format change):** a first pass walks headers to
     build an offset→entry map, then N workers each extract a disjoint entry
     range from the already-in-RAM (or re-decompressed) frames. Costs a parse
     pass; only the dispatch parallelizes.
  2. **Skippable-frame parse index (our archives only):** plant a header-boundary
     index in a zstd skippable frame at create time (file stays a standard
     `.tar.zst` — see the parse-index design note); readers seek straight to
     entry boundaries, no pre-walk. Foreign archives fall back to route 1 or the
     serial walk. **Shipped in v0.14.80 for create + `-l` (instant listing;
     records carry hdr_off/data_off/entry_end per member), and in v0.14.82 for
     selective extraction:** the index now also carries a frame table (chunk
     size + per-frame compressed sizes → seek offsets by prefix sum), and
     `-d --tar ARCHIVE MEMBER...` reads/decompresses only the frames the
     selection touches (one file out of a 9.76 GiB archive: 0.58 s / 0.1% read
     vs 6.7 s for the walk). What remains of this item is the NO-selection
     case: parallel parse+dispatch of a full extraction using the same frame
     table (workers start at entry boundaries), which is exactly where the
     hard parts below (dir-creation ordering, write contention, hardlink/
     deferred ordering) live — the selective path sidesteps them by keeping
     the single serial Extractor and only shrinking its input.
  Hard parts independent of which route: **directory-creation ordering** (a
  worker extracting `a/b/f` must not race the creation of `a/`, `a/b/` — needs an
  upfront dir-tree pass or per-prefix coordination), **write-stream contention**
  (see below), **metadata/hardlink/`finish_deferred` ordering**, and **security
  invariant preservation** (`openat`/`O_NOFOLLOW` per worker).

  **Current-hardware caveat (measured, NOT a reason to drop this):** on a Gen5
  NVMe server the array is the wall, not the software — a *single* O_DIRECT write
  stream already reaches the device ceiling (`dd` probe: 1 stream 3.0 GiB/s, 4
  concurrent streams 3.6 GiB/s aggregate ≈ no scaling), and `-d --tar` extract of
  a 130 GiB / large-file archive already runs at ~3.0 GiB/s wall vs a ~3.5 GiB/s
  single-stream write rate. So on *today's* drives the parallel-dispatch win is
  bounded to the ~15% the serial parse/pipeline loses below the device rate — most
  of which the cheap single-writer pipelining cleanup (persistent writer + deeper
  buffer queue, v0.14.22/23) already reclaims, no parallel dispatch needed.
  **The design stays on the roadmap deliberately**: it is correct and future-
  proofs gzstd for arrays whose write fabric *does* scale with concurrent streams
  (multi-controller / CXL / next-gen NVMe), where parallel writers become the
  dominant lever. Re-probe concurrent-O_DIRECT scaling on new hardware; build when
  a target array shows >1.5× aggregate from N streams.

- **Zstd-ecosystem seek interop** — *Priority: Medium | Complexity: Medium |
  Status: (1) and (2) shipped v0.14.83 for seekable-format archives; pzstd
  inline-tag reading deferred (legacy tool, chunks may lack the content-size
  header the map needs, no pzstd available to test against — revisit only if
  real pzstd archives show up).*
  1. **Emit the standard zstd seekable format** (contrib/seekable_format — what
     t2sz produces and indexed_zstd/ratarmount-class readers consume): indexed
     archives end with a spec-conformant seek table (u32 csize/dsize per data
     frame, footer magic at EOF); the GZIDX member index sits immediately
     before it and dropped its private GZFT frame table — the standard table
     now serves outside readers AND our own seek-extract, so foreign tools get
     random access to gzstd archives for free. Omitted only when a frame
     exceeds the format's u32 fields (huge --chunk-size); the index then sits
     at EOF as before and seek-extract falls back to the walk. pzstd's inline
     tags are NOT emitted — legacy format, benefits only pzstd's own
     decompressor (zstd -T superseded it).
  2. **Read foreign seek metadata for selective extraction** (shipped
     v0.14.83 for seekable-format archives): t2sz/seekable archives map
     compressed↔uncompressed offsets. With member selection, header-hop
     (`build_foreign_seek_plan`): walk tar headers decompressing only
     header-bearing frames, skip file data by arithmetic, feed matched ranges
     to the existing seek_feed → Extractor pipeline. Big win on large-file
     archives; degrades toward the full walk when small files put headers in
     every frame. The scan bails to the walk on GNU sparse, pax globals, bad
     checksums, or mid-stream skippables; a scan miss can only produce "Not
     found", never corruption (the Extractor re-parses the sliced stream for
     real). Their formats carry no entry metadata, but a **header-hop -l
     shipped in v0.14.91**: the same scanner also collects the tar-tvf listing
     fields from the hopped headers and feeds the index route's `list_entries`,
     so foreign seekable archives list near-instantly (byte-identical to
     `tar -tvf`, walk fallback on any scan bail). Only pzstd inline-tag reading
     remains deferred (see status above).
- **GNU sparse files** — *Status: DONE (opt-in `--sparse`; PAX GNU.sparse.1.0 default
  since v0.14.89).* `--sparse` on create detects holes via `SEEK_DATA`/`SEEK_HOLE`
  during the parallel stat pass (`probe_sparse`, reads no data) and stores holey
  files compactly as **PAX GNU.sparse.1.0** by default (graceful degradation for
  sparse-unaware readers), or OLDGNU `'S'` via `--format=gnu`/`oldgnu`. Verified:
  a 10 GiB-logical file (data past the 8 GiB base-256 boundary) round-trips
  byte-identical with holes preserved through gzstd, GNU tar, bsdtar, and Python,
  no `--sparse` flag on extract. Left OPT-IN (matching GNU tar); the compressed-size
  win is small (zstd already crushes zero runs) — the real benefit is a smaller
  uncompressed stream and not reading/writing the holes (a large win for VM/DB
  images). Auto-enable on create was considered and is CLOSED as won't-do:
  gzstd matches GNU tar's opt-in `--sparse` (2026-07 decision — not a pending
  item, do not revisit without a user-visible reason).
- **More tar input ergonomics** — *Priority: Low | Complexity: Low | Status:
  DONE (v0.14.90).* `--exclude-from FILE`/`-X` (also `-` = stdin),
  `--exclude-vcs` (GNU tar's version-control table, listing-parity verified),
  `--files-from FILE` (long-only — GNU tar's `-T` short form is taken by
  threads for zstd-CLI compat; lines are literal paths, never options), and
  `-P`/`--absolute-names` (create-only; extraction always strips leading `/`
  and stays contained, so `-P` on extract is refused, not ignored).
- **xattrs / ACLs / SELinux** — *Priority: Low | Complexity: Medium | Status:
  DONE (`--xattrs`/`--acls` v0.14.3; `--selinux` v0.14.91).* Opt-in flags
  store/restore PAX `SCHILY.xattr.*`, `SCHILY.acl.access`/`SCHILY.acl.default`,
  and `RHT.security.selinux` records, GNU-tar interoperable in both directions
  (xattr/ACL round-trips verified gzstd↔GNU tar including directory default
  ACLs; SELinux record handling verified against crafted PAX archives).
  `--selinux` reads/restores through the `security.selinux` xattr directly — no
  libselinux dependency — and restore is best-effort like `--xattrs`. Caveat:
  create-side emission with a REAL context is verifiable only on an
  SELinux-labeled host; spot-check a full round-trip if one becomes available.
- **Parallelize the walk** — *Status: DONE (v0.14.9) — this item was stale.*
  `build_layout` is a three-pass design: Pass A enumerates serially via readdir
  `d_type` (no leaf lstat), Pass B runs every `lstat`/`readlink` (+ `--sparse`
  hole probe) in parallel — the cold-inode storm that measured ~10.7 s / ≈20% of
  cold wall on a 1M-file tree — and Pass C finalizes serially so archives stay
  byte-identical to the old walk. `-v [TIMING]` reports the `enum`/`stat` split;
  if the serial Pass A enumerate ever shows up as the residual bottleneck on a
  cold many-small-file tree, that is the remaining (unmeasured) lever.
- **Cache-bypass / O_DIRECT member reads on `--tar` create** — *Priority: Low |
  Complexity: Medium | Status: investigate + MEASURE, two separate questions.*
  The `--tar` member reader (`assemble()`) opens every member `O_RDONLY` buffered
  and `--direct-read` is a no-op there (only wired to the single-file input path,
  which warns). Motivating use case: a backup-then-delete (deleteuser) reads the
  whole home once and never reuses it, so populating the page cache is pure
  waste — doubly so right before the data is deleted.
  1. **`POSIX_FADV_DONTNEED` after each member read (the likely-right answer).**
     Keep the buffered parallel reader (and its kernel readahead), but drop each
     member's pages from cache once read — fast reads AND no cache pollution.
     Cheapest packaging: make `--direct-read` on `--tar` DO this instead of
     warning, so the obvious flag just works. Gate it (default off): a normal
     user may want the cache warm; a backup does not.
  2. **Actually benchmark a real O_DIRECT multi-reader for `--tar`, cold.** This
     was NEVER tested for the many-small-file case — the measured O_DIRECT loss
     (single-file: buffered readahead ~9.6 GiB/s vs O_DIRECT ~4.5 GiB/s, see the
     `--direct-read` notes) is for ONE large sequential stream, not a parallel
     small-file walk. The a-priori expectation is that O_DIRECT still loses here
     (no cross-file readahead, alignment overhead on small files, and the
     concurrent-O_DIRECT contention already documented), but that's a guess —
     wire O_DIRECT into `assemble()`'s member opens behind a flag and measure
     cold (umount/remount or drop_caches) on Gen4/Gen5 vs the buffered reader
     across a realistic home-dir mix. If it genuinely wins, keep it; if not, (1)
     delivers the actual goal (cache hygiene) without the throughput hit. Either
     way, settle it with numbers rather than the current warning.
- **O_DIRECT extraction writes for large files (Gen4+)** — *Priority: Low |
  Complexity: Medium | Status: investigate, measure first.* Extraction currently
  writes every member buffered (page cache) — the 4 MiB `SMALL_FILE_MAX` cut only
  splits "buffer whole file → writer pool" from "stream inline", both buffered;
  there is no O_DIRECT on the extract side. On fast NVMe (PCIe Gen4/Gen5) and
  memory-bandwidth-bound boxes, writing *large* members (new, higher threshold —
  ~≥32–64 MiB, NOT the 4 MiB cut) via O_DIRECT could sustain device bandwidth and
  avoid evicting the whole page cache during a big restore. Caveats that make it
  measure-first, not obvious: buffered `write()` is already async (writeback
  overlaps decompression) while O_DIRECT is synchronous, so big-file writes must
  move off the parser thread with double-buffered aligned chunks or they stall the
  pipe; alignment + unaligned-tail handling needed (reuse `DirectWriter`);
  concurrent O_DIRECT streams contend (keep to one writer); only helps
  large-file-heavy archives, never the many-small-files case. Gate behind
  `--direct` (+ Gen4 auto, mirroring compress). Prototype + cold-cache benchmark
  on the Gen4+ box before shipping.

---

## Version History Summary

| Version Range | Key Changes |
|--------------|-------------|
| v0.9.50-v0.9.59 | Initial GPU support, scheduler tuning, failed pinned memory & mmap & CUDA warm-up |
| v0.9.60-v0.9.73 | Performance instrumentation, GPU selection, O_DIRECT writer, async write pool, sparse files |
| v0.9.74-v0.9.99 | Semaphore scheduler, VRAM-aware batching, trivial frame detection, per-GPU auto-tuner |
| v0.10.0-v0.10.8 | Binary-search auto-tuner, shared tuning across GPUs, REFINE phase |
| v0.10.9-v0.10.21 | Shared auto-tuner wired for compress+decompress, continuous probing, writer drain diagnostics |
| v0.10.22-v0.10.29 | io_uring (failed), pwrite pool (failed), reverted to O_DIRECT |
| v0.10.30-v0.10.34 | Removed fsync, --sync-output flag, file-size-based decompress batch start |
| v0.11.0-v0.11.19 | Per-GPU result slots, batch-completion notifications, proportional GPU scaling, rate-match (disabled) |
| v0.11.20 | Removed dead liburing references (cleanup) |
| v0.11.21 | CV-based CPU worker scheduling (replaced 9 sleep loops with condition variable waits) |
| v0.11.22 | Early memory release (+7% on mixed data), rescue-safe GPU buffer management |
| v0.11.23 | Write drain progress bar, verbose output cleanup, wrote_bytes tracks physical I/O |
| v0.11.24 | Writer backpressure (+56% hybrid decompress on 432 GiB file, sys time -66%) |
| v0.11.25 | Test mode fixes (wrote_bytes double-counting, backpressure stall, progress label) |
| v0.11.26 | Graceful GPU VRAM skip, structured exit codes, argument hardening, `--threads=N`, `--` support |
| v0.11.27 | Writer deadlock detection (5s timeout → hard error), `die()` cleanup reporting, atomic temp cleanup |
| v0.11.28-29 | Compress backpressure (all paths), RAM budget check, `--cpu-batch` ignored in `--cpu-only`, VRAM retry limit |
| v0.11.30 | Default chunk 16 MiB everywhere, dual-rate progress bar, removed auto-chunk scaling, comprehensive test suite |
| v0.11.31 | Stdout O_DIRECT detection (3× faster piped decompress), GPU backpressure on pop, -t defaults to 2 streams |
| v0.11.38–v0.11.44 | backpressure set_done ordering, fallocate preallocation, hybrid deadlock fixes, thundering herd fix, writer_stalled_ signal |
| v0.12.0 | FrameThrottle: counting semaphore replaces byte-based backpressure (-57 lines, deadlock-free by construction) |
| v0.12.14–20 | Pipeline-depth throttle budget, throttle diagnostics/tunables, thundering herd fix, default buffered I/O, hybrid deadlock fixes, re_enqueue FIFO fix |
| v0.12.21 | mmap zero-copy compression input (3.1s vs 9.9s), benchmark accuracy fix, failed mmap output experiment documented |
| v0.13.0–v0.13.16 | Asymmetric mode + PCIe-gen detection, streaming single-frame decompress, bounded per-worker buffer pools (page-fault storm fix), CV-wait pool drain, skip-serial-GPU-probe, CUDA-init/reader overlap |
| v0.13.17–v0.13.22 | mmap fault-storm investigation: producer prefault and kernel-gated mmap/fread both tried and reverted (pre-6.4-kernel mmap_lock artifact); `--cold` flag for honest cold-cache benchmarking; mmap restored as default everywhere |
| v0.13.23 | AsyncWritePool flush() waits for physical write completion (final-batch I/O errors no longer slip past had_error()) |
| v0.13.24 | Recycled GPU decompress output-buffer pool (DecompStreamCtx::out_pool) — kills per-frame D2H alloc churn; Gen3 proxy −15% faults / −12% RSS on gpu-only -d |
| v0.13.25–v0.14.95 | See `CHANGELOG.md` — the `--direct` defaults, `--tar` archiving and parallel extract, `--verify`, `--keep-going`, xattr/ACL/SELinux storage, the zero-copy extractor and its windowed part-jobs |
| v0.15.0–v0.15.20 | `--adapt`: regime classifier + actuators, per-machine profile priors, the decoupled extract pipeline and its shared CPU/GPU decode pool, the unified start-high/contract bottleneck controller |
| v0.15.21–v0.15.34 | GPU engagement guards (stop paying `cuInit` on inputs too small to use a GPU), the workload-keyed extract writer prior, the end-to-end backend prior, and the CPU-only-build arg-parsing repair |
| v0.15.35 | **Six-angle code review, 17 defects fixed** — a `ResultStore` resize racing the live writer, every `--adapt` prior compiled out of the CPU-only build, a budget-permit leak that hung on a corrupt tar, a `--cpu-batch` deadlock, and the parallel extract path silently memcpy'ing every byte (peak RSS −27% once fixed) |
| v0.15.36 | Backend prior **keyed by input residency** (warm 2.28 vs cold 1.55 GiB/s on the same file; the blended 1.91 described neither) + the four state-machine defects keying exposed |
| v0.15.37–v0.15.39 | **Four independent review passes by a different model** (Codex CLI / GPT-5.6-sol). It found a bug v0.15.37 shipped, three of the fixes that were only half-fixes, and two order-dependence bugs in multi-input handling. Method: ask it to *confirm or reject its own prior findings*, and run it BEFORE the suite — it twice caught what a green suite hid |
| v0.15.73 | **Round 5: `gzstd -t` passed a damaged archive.** Appending the 4-byte zstd magic to a valid file made `-t` report OK and exit 0 where stock zstd says "premature end", and `-d --rm` then deleted it; an empty `.zst` was accepted too. Took THREE decompress paths, not the two reported. One deliberate divergence kept: a truncated trailing SKIPPABLE frame (gzstd's own index trailer) warns and falls back, because it carries no user data — a truncated DATA frame stays fatal. **Round 4's `--tar` fix was a no-op**: `-C` resolution was half the reason, the other half was `--overwrite` unlinking the output BEFORE the identity check ran. Plus the sliding-window verifier accepting truncated frames, the new empty frame skipping `--verify`, `-l` accepting malformed input, the profile lock racing on failure, and a host-endian XXH64 |
| v0.15.72 | **Round 4 found a feature attached to one of four write paths.** `--verify` checked ZERO frames on `-T1` and `--sliding-window` — both bypass the ordered writer the verifier taps — so an integrity request silently did nothing and `--rm` then deleted the source. Sliding-window gets a streaming verifier (constant memory, rolling XXH64) rather than being rejected. The SAME divergence produced a zero-byte output for empty input on 3 of 4 paths, fixed once at `run_one_pass`. Also: gzstd never owned an XXH64 — `extern ZSTD_XXH64` is not exported by stock libzstd, so dynamic GPU builds failed at LOAD; now implemented in-tree and validated 57/57 against libzstd. Plus the `--tar` absent-output race, stdout tails on `/dev/shm`/unlinked fds, the buffered rebuild ignoring `ftruncate`, calibration TOCTOU, global PAX extended metadata, and two `--adapt` profile defects |
| v0.15.71 | **A third review round, deliberately left OPEN** — adjudicate the five, then look anywhere. Nine findings, **one of them a regression v0.15.70 had shipped**: adopting fd 1 for redirected stdout reproduced the data path of the `open(...,O_TRUNC)` it replaced but not the TRUNCATION, so a longer existing target came back as a corrupt concatenation at exit 0. Also `--tar --overwrite` deleting a source before archiving it, the `--calibrate -o` symlink race, `pread` failure as clean EOF in the unknown-frame fallback, xattrs landing on the procfs magic link, global PAX applying to one member, and `--keep-going --tar` reporting 6 over a truncated tree. **Two findings pushed back on**: the xattr trigger is not constructible (Linux refuses `user.*` on symlinks/FIFOs) though the mechanism was real, and the global-PAX fix was reverted in the index builder, which rejects `'g'` outright |
| v0.15.70 | **The re-review rejected five of the eleven v0.15.69 fixes**, each with a concrete trigger, and found no new regressions. The identity check had a TOCTOU window for a not-yet-existing output (now: open without O_TRUNC, `fstat` the FD against the input's, truncate only after); `--direct` discarded the `O_EXCL` guarantee by reopening the temp BY NAME (now `DirectWriter::adopt_fd`, three call sites incl. the rebuild path); two more read-error sites turned `EIO` into a clean EOF; `EINVAL` was forgiven from errno alone, which a FUSE regular file can return, so `--sync-output` could report durability it never obtained; and the compress GPU catch discarded the failure counter, hanging the fixed-share barrier forever when a GPU threw before registration. **Also corrected the record on the v0.15.69 tar-hang call: the finding stood, my rebuttal missed that the pusher waits for the first UNCLAIMED index** |
| v0.15.69 | **An independent whole-codebase review before tagging.** 25,918 lines and the help text, reviewed by a different model primed with `AGENTS.md`: verdict NOT SAFE TO TAG, with **seven CRITICAL findings all of the form "destroys or corrupts data and exits 0"**. Two reproduced verbatim first: `--rm -f -o data data` deleted BOTH the source and the archive after printing a success line, and the fixed `<output>.gzstd.tmp` name was symlink-followed, letting a pre-created symlink redirect the write over any writable file. Also: `fread` errors read as clean EOF at five sites (compress a prefix, install it, exit 0, then `--rm` the source), ignored `ftruncate`/`fsync` failures, device nodes silently skipped on `EPERM`, and a discarded `--rm` failure. Plus three tar write loops that spun on `write()==0`, and `re_enqueue` reintroducing the v0.15.66 seq inversion. **One reported hang did NOT reproduce** (seven fault-injection timings) and is recorded as hardening, not a fix. Help audit: 143 parser spellings vs 79/89 documented, 33 discrepancies, 12 HIGH — including an unqualified "drop-in-compatible" claim over ~30 silently-ignored zstd options |
| v0.15.68 | The last unsorted queue, `RescueQueue`, turned out to be **unreachable** — no producer, no consumer, only `set_done()` — so it was removed (73 lines) rather than guarded. Sorting an unreachable push would have documented a hazard that cannot occur. ROADMAP's own "deadlock-free by construction (FIFO queue guarantees...)" claim annotated with what actually enforces it |
| v0.15.67 | **v0.15.66 fixed two of three cycles.** Validation on the 256-thread box reproduced the deadlock 5/5 pre-fix and **still hung 2/30 after** — rising to 34/40 at 48 readers. The survivor was the cycle the original root-cause note described first: `pooled_read_chunks` claims its chunk index BEFORE acquiring a buffer, so the writer's next frame can be absent from the queue entirely, and sorted insert cannot order a frame that is not there. Fixed with a **bounded (max 1) head-of-line permit overdraft**; the bound matters because `-M` makes the budget a user-visible memory cap (unbounded measured a 2.6x overshoot). Every failing cell to zero, no perf cost |
| v0.15.66 | **Multiple readers had quietly broken the invariant everything else assumed.** `--cpu-only` compress of a WARM source with >=9 pooled readers deadlocked permanently, ~20-25% of runs. One false premise stated in four places and enforced in none: "frames are pushed in seq order". A single reader made it true for free. Fixed by sorted insert in `TaskQueue::push` and by making the four per-worker output pools overdraft instead of block |
| v0.15.65 | The reader controller **was grading noise**: baseline windows 16% apart against a fixed 5% margin. The gate now MEASURES the floor (last 4 baseline windows, `max(5%, spread)`) and holds instead of wandering. Suppression half verified on the server; the "still finds real structure" half is owed on the low-core box |
| v0.15.63–v0.15.64 | **O_DIRECT refused almost every real file** — the v0.15.41 short-read guard could not tell EOF from a mid-file stall, so any input whose size is not 4096-aligned failed with exit 3 and no output, **on the default path**. It survived four versions because every generated test corpus is MiB-sized, hence aligned. Also: `--direct-read` took a memcpy branch the probe did not (1.50x slower on the same input), and the reader search was shown to be non-unimodal on a low-core box |
| v0.15.54–v0.15.62 | **First execution on a PCIe Gen3, low-core box, and it found what only that box could.** The v0.15.48 unwind guard never ran (four defects hid behind it); `--adapt` persisted regime verdicts it never measured; the reader-pool controller climbed the wrong quantity in the 1-9 band the server never enters; the governor could not see three of its own reader paths (all three inputs to its source-busy fraction were wrong, in three different places — every fix corrected a MEASUREMENT, no constant was retuned); and telemetry claimed things it could not know |
| v0.15.48 | **The open-items ledger, closed**: eight carried items (three `--adapt` correctness, two extract-pool sizing, the O(inputs) size estimator, `std::terminate` in the compress reader region, and three CLI ergonomics) plus the `--tar` reader bucket that was never written, plus first validation of `--gpu-only --tar` create |
| v0.15.47 | `--tar` create joins the reader controller, and **four liveness bugs** go with it: the missing notify above, a pre-existing queue-floor deadlock when an explicit hybrid request finds no GPU, a member turning into a FIFO mid-assembly wedging the pusher, and abort not cancelling tar assembly. Plus a controller that could persist an unvalidated probe. Three timeout-guarded regression tests |
| v0.15.46 | The sizing controller becomes shared code and the **decompress prefetch reader** adopts it, replacing a one-shot latch that was inert on any box with >=96 threads. `--tar` create was tried and reverted: parking a reader strands the chunk its pusher is waiting on, and it deadlocked |
| v0.15.45 | The settled reader count **persists, keyed by the regime it was measured in** (residency x sink class) — one number per machine would be re-taught on every workload alternation, and a flat fallback measurably seeded a copy-bound run with the cold bucket's value |
| v0.15.44 | **Adaptive reader-pool sizing** under `--adapt`: a bounded hill-climb that takes a step, measures it, and keeps it only if it pays — because the *direction* is not derivable from the regime label (`SOURCE_BOUND` covers both the copy-bound case, which wants more readers, and the device-saturated case, which wants fewer). +12.8% copy-bound, +11% device-bound, neutral when sink-bound |
| v0.15.41–v0.15.43 | **A cold compress input is read with O_DIRECT**, chosen by timing both read paths on the real data — because O_DIRECT is residency-independent while mmap collapses cold, so the winner *inverts* with residency and neither PCIe generation nor NVMe-ness separates the machines where it wins from the one where it regresses. Default cold 64 GiB compress 25.12 s → 14.06 s. An independent review (Codex CLI) returned NOT SAFE TO TEST on the first cut and was right: the probe never ran on the default path at all, a short `pread` was treated as EOF (pre-existing, silent truncation), and each pass reopened the input by name |
| v0.15.40 | The `--adapt` profile records its **schema epoch** and the writing build's version, and discards itself when the epoch changes — closing the "do the hosts need their cache cleared?" question permanently. The version is never the trigger: it bumps every build |
