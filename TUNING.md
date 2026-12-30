# Calibrating gzstd for your machine

gzstd's defaults are chosen to be safe everywhere, not fastest anywhere. The fastest settings depend
on the machine: how many cores it has, how fast its disks are, how many GPUs it has and what it costs
to start them. gzstd can measure these and remember what it finds. This page explains how.

## The short version

```bash
gzstd --calibrate                      # once per machine: a minute or two
gzstd --adapt BIGFILE -o BIGFILE.zst   # from then on: every run, learning as it goes
```

If the machine has **two or more GPUs** and you use `--gpu-only`, also calibrate once on a file like
the ones you actually compress, and an archive like the ones you decompress (either one alone works
for its own direction):

```bash
gzstd --calibrate /path/to/a/typical/large/file /path/to/a/typical/archive.zst
```

From then on `--gpu-only` starts the number of GPUs those measurements predict is fastest, with or
without `--adapt`. See [How many GPUs](#how-many-gpus-to-use-for---gpu-only).

With any number of GPUs, `--calibrate FILE` also measures **when the default (hybrid) mode should
start them at all**, at the number of CPUs you calibrate with. See
[When a hybrid compress starts its GPUs](#when-a-hybrid-compress-starts-its-gpus).

Everything is stored in one file per user, `${XDG_CACHE_HOME:-~/.cache}/gzstd/profile.json`. Delete
it to start over. `--no-profile` makes a run neither read nor write it, which is what you want for
benchmarks.

## What `--adapt` does

`--adapt` watches each run while it happens and decides what limits it: reading the input, the
compression engines, or writing the output. It then tunes the parts that can change during a run:
reader threads, how much data is in flight, writer threads, GPU batch sizes, and which engine gets
work first. At the end of a clean run of 3 s or more, it saves what it measured, so the next run
starts from the answer instead of looking for it again.

- **Explicit flags always win.** If you pass `--gpu-devices 4` or `-T 16`, `--adapt` never
  overrides it.
- **The profile is per machine.** Entries are keyed by a hardware fingerprint (CPU model and core
  count, GPU names, kernel). Measured GPU values are also tied to the GPU driver version and are
  ignored after a driver change until new runs replace them.
- **Values settle over a few runs.** Each run moves a stored value halfway to what it just measured,
  so one unusual run cannot overwrite a machine's history.
- `-v` prints what it decided, as `[ADAPT]` lines.

`--adapt` is opt-in until v1.0.

## What `--calibrate` measures

`gzstd --calibrate` doesn't process any input. It measures the machine and records the results to
the profile, so that the first `--adapt` run already has them.

| command | measures |
|---|---|
| `gzstd --calibrate` | CPU and GPU compress and decompress rates, on generated data in memory. On a host with 2 or more GPUs, also what it costs to start each number of GPUs. |
| `gzstd --calibrate -o /mnt/data/NEWFILE` | also the write rate of that filesystem: it writes a scratch file there, syncs it, then deletes it. The path must not already exist. |
| `gzstd --calibrate FILE` | also the GPU compression rate at each number of GPUs, on your own data, and when a hybrid compress should start its GPUs. See the next two sections. |
| `gzstd --calibrate ARCHIVE` | also the GPU decompression rate at each number of GPUs, on your own `.zst`, and when a hybrid decode should start its GPUs. gzstd recognizes an archive by its first bytes, not its name; give FILE and ARCHIVE together to measure both. |
| add `--no-profile` | prints the measurements without saving them. |

Calibrate again after a hardware change, a driver update, or a move to a different kind of storage.

## When a hybrid compress starts its GPUs

In the default mode a compress starts on the CPUs, and in its first half second it measures how much
work they have left. Starting GPUs costs about one to two seconds before they help, plus the time to
tear them down when the program exits, so they are only worth it when enough work is left. Without a
measurement for your machine, gzstd's rule depends on the level:

- **up to -12**, it estimates the point from the level's usual speed on this many CPUs and GPUs. `-vv`
  prints the figure used. At -3 with one GPU (v0.19.20) it's 1.8 s of work left on 4 CPUs, 1.9 s on 8
  and 2.1 s on 16;
- **from -13**, it doesn't wait for a measurement. If the GPUs would finish the job first they start
  at once, and the CPUs leave them the frames they would finish first.

Up to -3, a GPU adds less the more the CPUs do by themselves, because they share the memory, the
reader and the CPUs that feed the GPU. Measured on a host with 8 H100 GPUs, compressing a cached 48 GiB
file to `/dev/null`:

| CPUs | level | CPUs only | with one GPU |
|---|---|---|---|
| 8 | -3 | 25.5 s | 7.4 s |
| 8 | -1 | 13.2 s | 5.3 s |
| 16 | -3 | 11.1 s | 5.9 s |
| 16 | -1 | 5.8 s | 4.4 s |
| 32 | -3 | 5.5 s | 4.7 s |
| 32 | -1 | 3.1 s | 3.5 s |
| 64 | -3 | 3.5 s | 4.3 s |

So from about 15 GB/s of CPU compression, the default leaves the GPUs alone at these levels. Before
v0.19.20 it started them whenever more than 4.0 s of work was left.

`gzstd --calibrate FILE` measures that point on your machine, at the number of CPUs it runs with (so
use the `-T` or CPU limit you use for real work). It compresses FILE several times in separate
processes, starting the GPUs early, starting them later, and not starting them, three times each.
Then it repeats that with `--no-mmap` and with `--tar`. It prints one price per way of reading the
input (from -13 there is no price to measure, and it says so):

```
[CALIBRATE] hybrid price (FILE as named): start the GPUs above 7.34 s of CPU work left (in place of the level's own price) -- above both measured points (extrapolated)
```

A later compress uses a price only when it runs the same way: the same way of reading, number of CPU
workers and CPU limit, number of GPUs, frame size, level, `--read-threads` and
`CUDA_VISIBLE_DEVICES`. Otherwise it keeps the rule above. A price measured below that rule's own is used
only when the output goes to `/dev/null`, as during calibration. For any other output gzstd uses the
rule's instead, because when writing the output is the slowest part, faster compression saves nothing.
`-vv` shows which price a run used and why:

```
[GPU] bringup guard: 3.59 s; mmap_w4_a6q0_d2_f16_l3_all, measured to /dev/null at R 6.74 s (saved +1.70 s) and 3.32 s (-0.15 s), bringup 1.66 s: between the measured points
```

FILE has to keep the CPUs busy for a few seconds: about 25 GiB of typical data on 6–8 CPUs, and about
100 GiB on 24. If it's too small, gzstd says so and records nothing for that way of reading. On a
host with many cores, the default CPU count (up to 96 workers) needs more data than a calibration
can reasonably use, so a price is mostly useful at a limited CPU count. Prices are dropped when the
GPU driver changes, and replaced by the next calibration. Prices measured before v0.19.20 are no longer
used, because the GPUs compress faster now: calibrate again.

## When a hybrid decode starts its GPUs

A hybrid `-d` or `-t` makes the same choice, with two more tests: the CPUs must be falling behind
the reader by enough to pay for the GPUs' own threads, and the GPUs must be able to save more than
4.0 s (they can't finish before the reader does). On a host with 8 H100 GPUs, decoding cached
24 GiB and 97 GiB archives of base64 with two GPUs, those rules were right on most CPU counts but
passed up wins on a few. On 6 CPUs, `-t` took 5.15 s where starting the GPUs took 3.5–3.7. Under `-t`
the GPUs verify frames on the card and copy nothing back, so they help more than the estimate
behind the tests assumes.

`gzstd --calibrate ARCHIVE` measures it, as for compress: it decodes ARCHIVE as `-d` to `/dev/null`
and as `-t`, and then only its first frames, starting the GPUs and not starting them, three times
each. ARCHIVE needs a seek table, which gzstd writes by default:

```
[CALIBRATE] hybrid decode price (-t): start the GPUs above 2.27 s of CPU work left (the legacy guard: 4.0 s) -- between the measured points
```

A later decode uses a price only when it runs the same way: `-d` or `-t`, the same way of reading
and number of reader threads, an archive that is also cached (or also not: a calibration caches
an archive that fits in memory, so a cold one keeps the built-in rules), number of CPU decoders and CPU limit, number of GPUs, frame size,
`CUDA_VISIBLE_DEVICES`, and an archive compressed about as well (gzstd groups ratios by powers of
two). Under `-t`, and for `-d` to `/dev/null`, the measured price then replaces the other two
tests: the CPUs only have to be behind the reader, and enough work left. For any other output the
price is used only when it is above 4.0 s, and the other tests stay. `-vv` shows which price a run
used and why. On that host, 6 CPUs and the 24 GiB archive: `-d` to `/dev/null` 5.13 s with `--cpu-only`
and 4.05–4.15 s priced, where 4.0 s started the GPUs in two runs of four.

On a host with two CPU sockets, a cached archive is read faster by CPUs on the socket whose memory
holds it, and that changes what the GPUs save: on that host, a 6-CPU `-t` gained 1.0–1.5 s from the
GPUs with the archive in local memory and almost nothing with it on the other socket in one test.
A price measured with the archive local still paid off with it remote (a 6-CPU `-t` took 4.4 s
against 5.2–5.4 for `--cpu-only`), but calibrate on the CPUs you decode with.

## How many GPUs to use for `--gpu-only`

Using more GPUs isn't free. Before gzstd can use any GPU, the CUDA driver starts every GPU the process
can see, one after another, and on some hosts that takes most of a second each. Past a few GPUs, the
host (its memory bandwidth and PCIe links), not the GPUs, also limits how fast data can be fed to
them. So using fewer GPUs can finish sooner, and how many is best depends on the size of the input.

Measured on a host with 256 CPU cores and 8 H100 GPUs, compressing 195 GiB from memory:

| GPUs visible to CUDA | startup cost |
|---|---|
| 1 | 1.5 s |
| 2 | 2.1 s |
| 4 | 3.6 s |
| 8 | 6.7 s |

| run | time |
|---|---|
| `--gpu-only`, all 8 GPUs | 18.7 s |
| `--gpu-only --adapt`, which settled on 2 GPUs | 13.2–14.7 s |

(On that host `--cpu-only` did the same job in 6.3–6.8 s. With that many cores, the CPU is the fast
path, and the default mode already uses it. `--gpu-only` is for hosts where CPU cores are scarce or
needed for something else.)

### Without `--adapt`

A `--gpu-only` run on regular files starts one GPU per 8 GiB of input (for `-d` and `-t`, of the
archive), and two at most. To compress up to -3 on PCIe 4 or newer (v0.19.20), it starts one per
32 GiB at -3 and one per 64 GiB below that: on the H100 host, one GPU compressed 48 GiB at -1 in
3.2–3.4 s and two took 3.9–4.2. A `--tar` archive counts the size of its files, added up before
CUDA starts, at one GPU per 8 GiB and two at most (v0.19.21; until then it started every GPU). From
-4 the count goes by the level's speed as well.

Those rules were fitted on H100s. A card on PCIe 3 is slower and quicker to start, so it is worth
adding more of them, sooner. Since v0.19.22 a compress there takes about the square root of the input
divided by one card's speed times its start-up time, four at most up to -3. gzstd knows two kinds of
card there, by their PCI ID: Pascal (GTX 10xx), and everything newer, for which it uses a V100's
figures. Wall seconds with `--gpu-only`, the old count and the new one:

| Input | four GTX 1080 Ti, old | new | four Tesla V100, old | new |
|---|---|---|---|---|
| 8 GiB at -1 | 4.65 (1 GPU) | 1.86 (4) | 2.31 (1) | 1.26 (4) |
| 8 GiB at -3 | 8.25 (1) | 2.74 (4) | 3.38 (1) | 1.75 (4), 1.50 with v0.19.24 |
| 1 GiB at -3 | 1.35 (1) | 0.97 (3) | 0.77 (1) | 0.78 (2) |
| 2 GiB at -9 | 7.97 (1) | 2.95 (4) | 3.07 (1) | 1.98 (2) |
| 256 MiB at -19 | 8.42 (1) | 2.99 (4) | 3.70 (1) | 2.39 (2) |

`-d` and `-t` of a plain file take a second GPU there for an archive over 2 GiB, where a faster card
takes it from 8. Since v0.19.23 the default and `--hybrid` count those cards the same way, less the
cards that the CPU workers stand for: a 2 GiB compress at -3 beside 12 CPUs takes three GTX 1080 Ti,
where `--gpu-only` takes four. On that machine, 8 GiB at -3 took 8.3 s on the CPUs alone, 3.67 with the two cards
of older versions, and 2.97 with v0.19.24's four. They also use these figures to decide whether the cards pay at all. An RTX 2080 Ti was not measured
with this rule; on v0.18, two of them beat one from 512 MiB up, by 38% on a 6 GiB compress and by 25% on a
4.5 GiB archive.

A card's own speed and startup cost cannot be read before CUDA starts, so gzstd prefers what it
has measured on this machine. Once the profile has an overhead and a rate for **every** candidate
number of GPUs in a direction, `--gpu-only` uses the number with the lowest predicted time instead
of the rule, exactly as `--adapt` does, but it never runs a slower count to measure it. A profile
missing a count keeps the rule, because it can't see the counts it lacks. `--calibrate FILE` fills
every compress count and `--calibrate ARCHIVE` every decompress count in one run. The cold-input
limit of two still applies, and `--no-profile` or `--gpu-devices N` sets the rule or the count
directly. `-v` shows which one decided:

```
[GPU] devices: 2 of 2 for 6.00 GiB of input (this machine's measured compress model: predicted 4.6 s for 6.0 GiB (overhead 0.60 s, 1.49 GiB/s); --gpu-devices sets the count)
```

### How `--adapt` chooses

For each number of GPUs, the profile stores two measurements:

- **overhead**: the run's time outside GPU work: startup, the first read, the last write.
- **rate**: GiB/s while the GPUs were working.

The predicted time for an input is `overhead + size / rate`, and `--adapt` uses the number of GPUs with
the lowest prediction. The candidates are 1, 2, 4, and so on (doubling), below the number of GPUs you
have, plus all of them. This choice applies to a single-file `--gpu-only` compress, and since
v0.18.43 to a single-file `--gpu-only -d` or `-t`, which keeps its own measurements and sizes the
input by the archive. When `--adapt` can't decide (several input files, nothing measured yet and an
input under 8 GiB, or more than 64 GPUs), it uses the same count as without `--adapt`; until
v0.18.43 it used all visible GPUs there.
The current profile model supports up to 64 visible GPUs; larger fleets also use all visible GPUs.
If `CUDA_VISIBLE_DEVICES` contains entries gzstd cannot verify before CUDA starts (such as MIG
identifiers or a mix of numeric indices and UUIDs), it keeps that list unchanged rather than
narrowing it by a guessed count.

- **Exploring.** On an input of 8 GiB or more, a number of GPUs that has never been measured is
  tried first: all of them, then half, then a quarter, down to 1. Each exploring run is a normal run
  and gives correct output; it may just be slower than the best choice. A count becomes eligible for
  re-measurement after 20 runs in that direction; one stale count is selected per large run.
- **Smaller inputs never explore.** They use the best number measured so far, or with none
  measured, the count `--gpu-only` uses without `--adapt`.
- **Close results go to fewer GPUs.** If two choices are predicted within 3% of each other, `--adapt`
  uses the smaller number, which leaves the other GPUs for other work.
- **Input from stdin**, whose size gzstd can't know, uses the highest measured rate; within 3%, it
  uses fewer GPUs to avoid paying extra startup for a small rate difference.
- An ordinary `--adapt` run records a rate after at least 2 s of GPU work. Shorter runs record only
  the overhead. `--calibrate FILE` records its deliberately measured rate even when shorter.

`-v` shows the choice:

```
[ADAPT] GPU devices: 2 of 8 (predicted 13.5 s for 195.3 GiB (overhead 4.4 s, 21.5 GiB/s))
```

`--gpu-devices N` overrides it for one run.

### Calibrating the GPU count on your own data

To skip the exploring runs, give `--calibrate` a file:

```bash
gzstd --calibrate /data/typical-large-file
```

It compresses the file once for each candidate number of GPUs, and never modifies it. Each run is a
separate process, because only the first process to use a GPU pays its startup cost. It records each
number's overhead and rate, then prints the number it would choose for inputs a tenth of, the same as,
and ten times the file's size:

```
[CALIBRATE] gpu devices: --gpu-only compress of 195.3 GiB (/data/typical-large-file) at each count, one process each (each pays its own cuInit)
[CALIBRATE] gpu devices  1: overhead  3.19 s, busy  13.59 GiB/s
[CALIBRATE] gpu devices  2: overhead  4.43 s, busy  21.54 GiB/s
[CALIBRATE] gpu devices  4: overhead  5.06 s, busy  16.76 GiB/s
[CALIBRATE] gpu devices  8: overhead 11.48 s, busy  31.28 GiB/s
[CALIBRATE] gpu devices: best 19.5 GiB -> 1, 195.3 GiB -> 2, 1953.1 GiB -> 8
```

That is the 8-GPU host above. All 8 GPUs have the highest rate, but they also cost 11.5 s before
and after the work. For a 195 GiB input, 2 GPUs are predicted to finish in 13.5 s and 8 in 17.7 s,
so 2 is the choice. All 8 pay off only at about 2 TB. The whole calibration, including its other
measurements, took 1 min 37 s.

Choose the file carefully:

- **Similar to your real data.** GPU compression speed depends on the data. Data that barely
  compresses sends about four times as much back from the GPU, and was measured at 8.7 GiB/s against
  22.9 GiB/s for typical data on the same 2 GPUs.
- **Large: 60 GiB or more if you can.** The GPU batch size grows during a run, so a short run
  measures a lower rate. That's accurate for files that size but low for much larger ones.

Plain `--calibrate`, without a file, compresses generated data and records **only the overhead** for
each number of GPUs. A rate from generated data doesn't predict the rate on your data, so `--adapt`
learns the rates from your real runs instead.

### Which cards

When gzstd uses only some of the GPUs (`--gpu-devices N` below the device count, the count
`--adapt` chose, or the single card `--gds-only` and `--direct-stage` use), and you have not
set `CUDA_VISIBLE_DEVICES`, it asks NVIDIA's management library (NVML) for each card's
utilization and free VRAM, then picks the least-loaded cards. That costs about 0.4 s, and on a shared
machine it's worth it: a card that is busy with someone else's work can make a run many times slower.
In the default hybrid mode the choice is made only when the GPUs are actually started, while the CPU
is already working, so a run that ends up not using a GPU never pays it.

When it uses every GPU, it keeps CUDA's own order. Ranking all of them first costs the same 0.4 s, and in
every case measured it saved less than that, because the work spreads across all the cards anyway.
`--gpu-order=ranked` turns that ranking back on.

## Host setup: GPU startup cost

To see what GPU startup costs on your machine, compare one GPU against all of them, on a file too
small for the compression itself to matter:

```bash
head -c 256M /dev/urandom > /tmp/gz-probe.bin
time gzstd --gpu-only -q -f -k --gpu-devices=1 /tmp/gz-probe.bin -o /dev/null
time gzstd --gpu-only -q -f -k                 /tmp/gz-probe.bin -o /dev/null
rm /tmp/gz-probe.bin
```

If the second run takes seconds longer, most of that difference is startup cost, and it is paid by
every process that uses the GPUs. On the 8-GPU host above, the two runs took 1.9–2.5 s and 10.2 s.
Two more things about it were measured there:

- **Only the first process to open a GPU pays in full.** Starting all 8 GPUs took 6.97 s in a
  process that ran alone, and 0.44 s while another process already had all 8 open.
- **Persistence mode does not remove it.** `nvidia-smi -pm 1` or `nvidia-persistenced` keeps the
  driver loaded between jobs, and the cost was still there with it on.

So on a machine that runs GPU jobs back to back, a long-running process that keeps a CUDA context open
on every GPU saves most of that time for each job that follows. The costs: the context uses some
memory on each GPU (typically a few hundred MiB), and the process shows up in `nvidia-smi` as a GPU
user. gzstd doesn't provide such a process.

### If GPUDirect Storage is configured: the static BAR1 setting

On the 8-GPU host above, startup had risen from about 0.25 s per GPU to 0.75 s since an earlier
measurement. The change in between was the NVIDIA driver option that GPUDirect Storage's kernel P2PDMA
mode requires:

```
options nvidia NVreg_RegistryDwords="RMForceStaticBar1=1;..."
```

Check whether a host has it with `grep RegistryDwords /proc/driver/nvidia/params`.

With static BAR1, the driver's unified-memory module (`nvidia-uvm`, 570.207) adds the GPU's whole
BAR1 window, 128 GiB on an H100, to the kernel's peer-to-peer memory pool each time a process first
opens that GPU. When the GPU is released, it unmaps the window, but the pool entry is never removed.
Measured on that host:

- **Kernel memory leaks with every GPU process.** Each process start grew each GPU's
  `/sys/bus/pci/devices/*/p2pmem/size` by 128 GiB, and the kernel's `VmallocUsed` by 4 MiB per GPU.
  None of it comes back until a reboot. After 18 days of uptime that was 5,234 additions and 20.4 GiB.
- **Startup: most of the per-GPU cost.** Rebooted without the setting, CUDA startup for 8 GPUs fell
  from 6.34–6.41 s to 1.90–1.96 s (1, 2 and 4 GPUs: 0.53, 0.65 and 1.44 s, against 1.49, 2.11 and
  3.57 s with it), and the leak disappeared.
- **On this host, GPUDirect Storage needs it.** Without it, cuFile's own counter showed every read falling
  back to POSIX I/O, whichever cuFile mode was configured. Since v0.17.76 `gzstd --gds-only` refuses
  in that state instead of running in compat mode.
- **HMM is not the cause.** Reloading `nvidia_uvm` with `uvm_disable_hmm=1` changed nothing (6.93 s
  against 6.91 s for 8 GPUs).

A resident process that keeps every GPU open avoids both costs, because a GPU is only registered
when its first user opens it. While one held all 8 GPUs, two further CUDA starts took 0.44 s each and
leaked nothing.

If you don't need GPUDirect Storage's peer-to-peer path, don't set static BAR1: `--direct-stage` gets
about 95% of `--gds-only`'s benefit without it (see GDS.md).

### What `--adapt` sees

Whatever the host does, `--adapt` measures the startup cost as part of each number of GPUs'
overhead. The measurement ends before process-exit teardown, so a device-count-dependent teardown
cost is absent from the prediction. If startup cost changes, a later re-measurement picks that up.

## Few CPUs beside a GPU (containers): the default stages compression (v0.18.33-34)

A process allowed only a few CPUs (2 or fewer since v0.18.68) — a container's cpuset or CPU quota,
a `taskset` — compresses large named files through `--direct-stage`'s path by default when a GPU is present: since v0.18.34
several of them (each 16 GiB or more) and a `--tar` whose sources reach 16 GiB (thresholds and
conditions: `--help`, under `--direct-stage`). Nothing needs tuning for it, and `-v` reports it.
Decompression is not staged by default: a cold archive's readers (O_DIRECT on 8 CPUs or fewer,
at most three buffered above) make hybrid decode as fast on a small budget, and since v0.18.34 a
cached archive on 4 CPUs or fewer decodes on one CPU worker while the GPU runs (median 15.8 ->
13.85 s on 48.87 GiB; every worker returns if the GPU does not run). Two things are worth knowing:

- **The thresholds were measured on one host** (64 GiB on NVMe, one H100): staging won or tied at
  every cell up to 4 CPUs written to /dev/null, at 16 GiB of input or more: below about 14 GiB the
  staged path's fixed start (about 2 s: CUDA, the pinned pool) outweighs what it saves. Since
  v0.18.68 the default stages up to 2 CPUs: re-measured with files for output, 4 CPUs staged slower
  than `--cpu-only` on every real file and slower than hybrid in five cases of six. A host
  whose drive or GPU is slower crosses over at fewer CPUs, one with more GPU per CPU at more.
  `--adapt` measures cpu-only, hybrid and the staged path at your budget and switches when another
  is more than 5% faster.
  Rates need at least 4 seconds and the profile save floor. A short or unsuccessful probe saves an
  attempt stamp, so it does not repeat on every run; an unmeasurable static choice permits measured
  alternatives. Residency must be known and unaffected by `--cold` or `--direct-read` to use these
  buckets. The budget prior separates residency below 10% (`uncached`), 10% to below 95%
  (`cached`), and at least 95% (`warm`), so partial-cache runs cannot borrow uncached rates.
- **A warm page cache favours hybrid**: the staged path reads the drive even when the file is
  cached. From cache at 4 CPUs the two tie; on 6-8 CPUs hybrid is faster, and it is what runs.

## Other tuning notes

- **Benchmarks:** use `--no-profile`, so that results don't depend on what earlier runs taught the
  profile.
- **Storage:** see `--help` for `--direct`, `--mmap` and `--direct-stage`. GDS.md covers GPUDirect
  Storage.
- **A cold input is read O_DIRECT (v0.18.34).** Compressing a file of 4 GiB or more that the page
  cache does not hold, gzstd times O_DIRECT against buffered reads over the first ~0.2 s of each and
  keeps O_DIRECT unless buffered measures more than 10% faster. O_DIRECT reads through three
  interleaved readers (`--read-threads` sets the count; spinning media keep one). Measured on a
  64.84 GiB file, 256 CPUs: 13.2-13.3 s and 160 CPU-seconds, against buffered reads' 13.7-18.1 s and
  260-355, which also leave the whole input in the page cache. `--no-direct-read` keeps the page
  cache if you will re-read the file soon.
- **Everything `--adapt` stores** is listed under `--adapt` in `gzstd --help`.
