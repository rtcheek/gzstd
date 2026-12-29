#!/bin/bash
# release-check.sh -- a release binary on another machine (RELEASING.md, section 4), 1-3 minutes.
#
# Usage:  release-check.sh [GZSTD [WORKDIR]]
#         GZSTD:   the binary (default: the one beside this script)
#         WORKDIR: an O_DIRECT-capable disk directory with ~4 GB free (default: beside this script)
#
# Needs nothing from the repo: copy this file and the binary over.  It compresses 270 MB of
# mixed data on the GPUs at every kind of level, and reads each archive back with this
# binary on the CPUs and on the GPUs, and with zstd and gzstd when installed.
# RUN IT ON A PASCAL CARD (GTX 10xx) before every tag that changes GPU code: v0.19.12
# passed every suite on newer cards and wrote corrupt frames at -4 to -22 there, exit 0.
# Exit 0: all right; 1: something failed; 2: could not start.
case "${1:-}" in -h|--help) sed -n '2,15p' "$0"; exit 0 ;; esac
set -o pipefail
H=$(cd -- "$(dirname -- "$0")" && pwd) || exit 2
G=$(realpath -e -- "${1:-$H/gzstd}") || exit 2
base=$(realpath -e -- "${2:-$H}") || exit 2
[[ -f $G && -x $G ]] || { echo "no executable gzstd at $G" >&2; exit 2; }
[[ -d $base ]] || { echo "no work directory at $base" >&2; exit 2; }
installed() {
  local path
  path=$(type -P "$1") && realpath -e -- "$path"
}
old=$(installed gzstd)
zstd=$(installed zstd)
[[ $old == "$G" ]] && old=
W=
trap 'if [[ -n $W ]]; then rm -rf -- "$W"; fi' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
W=$(mktemp -d -- "$base/gzcheck.XXXXXX") || exit 2
cd -- "$W" || exit 2
export TMPDIR="$W" XDG_CACHE_HOME="$W/cache" CUDA_CACHE_PATH="$W/cuda-cache"
version=$("$G" --version) && [[ $version == gzstd\ *\ \(MT-CPU\ +\ GPU\ +\ Hybrid\)* ]] || {
  echo "expected a GPU-enabled gzstd at $G" >&2; exit 2;
}
printf '%s\n' "$version"
uname -r; getconf GNU_LIBC_VERSION; nproc
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,pcie.link.gen.max --format=csv,noheader
python3 -I - "$W" "$G" <<'P' || exit 2
import array,os,random,struct,sys
w,g=sys.argv[1:]; r=random.Random(7); o=open(w+'/mix','wb')
text=open(g,'rb').read()
o.write(text)                                                        # a program file
o.write(array.array('I',range(20_000_000)).tobytes())                # 4-byte counters
t=1_700_000_000; b=bytearray()
for i in range(2_500_000):
    t+=r.randrange(9); b+=struct.pack('<IIfI',i,t,r.gauss(0,1),r.randrange(4))   # 16-byte records
o.write(b)
o.write(''.join('%d,%d,%.4f,ok\n'%(1_700_000_000+3*i,i%97,r.random()) for i in range(1_500_000)).encode())
words=[bytes(r.choices(b'etaoinshrdlucmfwyp',k=r.randrange(2,11))) for _ in range(20000)]
o.write(b' '.join(r.choices(words,k=9_000_000)))
noise=r.getrandbits(8*(24<<20)).to_bytes(24<<20,'little')             # seeded, so sizes compare between machines
o.write(noise)
o.write(b'short tail '*23); o.close()
with open(w+'/part','wb') as p:                                       # a smaller input keeps --max practical on few cores
    p.write(text[:5_000_000]); p.write(b[:1_500_000]); p.write(b' '.join(r.choices(words,k=300_000)))
open(w+'/count','wb').write(array.array('I',range(2_000_000)).tobytes())
with open(w+'/far','wb') as p:                                        # the second copy is beyond the card's 16 MiB window
    p.write(noise); p.write(noise[:1<<20])
os.makedirs(w+'/tree')
for i in range(3000):
    n=r.randrange(1,40000); k=r.randrange(len(text)-n)
    open('%s/tree/f%04d'%(w,i),'wb').write(text[k:k+n])
P
F=$W/mix; Z=$W/z; pass=0; fail=0; gpu_expect=
gave_up='rebuilding CPU-only|CPU-only rebuild|GPU initialization failed|finishing .*on CPU'
printf 'test file: %s bytes\n' "$(stat -c%s "$F")"
ck() { if [ "$2" = ok ]; then pass=$((pass+1)); else fail=$((fail+1)); fi; printf '%-34s %-4s %s\n' "$1" "$2" "$3"; }
one() { # name, compress options...
  local n=$1 t0 t1 rc dec=; shift
  size=
  t0=$(date +%s%N)
  rm -f -- "$Z" && "$G" "$@" -f "$F" -o "$Z" 2>"$W/err"; rc=$?
  t1=$(date +%s%N)
  if (( rc != 0 )); then ck "$n" FAIL "exit $rc: $(tail -1 "$W/err")"; return; fi
  if [[ ! -s $Z ]]; then ck "$n" FAIL "no archive produced"; return; fi
  # A card that fails leaves its work to the CPUs, whose archive is right: not "ok" here.
  if grep -aqE "$gave_up" "$W/err"; then ck "$n" FAIL "the CPUs finished it: $(grep -aE "$gave_up" "$W/err" | head -1)"; return; fi
  if [[ -n $gpu_expect ]] && ! grep -aqE -- "$gpu_expect" "$W/err"; then ck "$n" FAIL "not done as asked: no '$gpu_expect'"; return; fi
  "$G" -d --cpu-only -c "$Z" 2>/dev/null | cmp -s - "$F" || dec+=" cpu"
  rm -f -- "$W/st"
  "$G" -d --gpu-only --stats-json "$W/st" -c "$Z" 2>"$W/derr" | cmp -s - "$F" || dec+=" gpu"
  # A frame the cards refuse is decoded by the CPUs, rightly and without a word: count the bytes.
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(sum(g["output_bytes"] for g in d["gpu"]["devices"]) != d["output_bytes"])' "$W/st" 2>/dev/null ||
    dec+=" gpu (the CPUs did part of it)"
  if [[ -n $zstd ]]; then "$zstd" -dqc --long=31 "$Z" | cmp -s - "$F" || dec+=" zstd"; fi
  if [[ -n $old ]]; then "$old" -dc "$Z" 2>/dev/null | cmp -s - "$F" || dec+=" installed-gzstd"; fi
  ck "$n" "$([[ -z $dec ]] && echo ok || echo FAIL)" \
    "$(stat -c%s "$Z") bytes of $(stat -c%s "$F"), $(((t1-t0)/1000000)) ms${dec:+, failed reader:$dec}"
  if [[ -z $dec ]]; then size=$(stat -c%s "$Z"); fi
}
for l in --fast=7 --fast=3 --fast=1 -1 -2 -3 -4 -5 -6 -9 -12 -13 -16 -17 -18 -19; do one "gpu-only $l" --gpu-only $l; done
for l in -20 -21 -22; do one "gpu-only --ultra $l" --gpu-only --ultra $l; done
one "default" ; one "hybrid -T2 -6" --hybrid -T2 -6; one "hybrid -16" --hybrid -16; one "hybrid -T2 -9" --hybrid -T2 -9; one "cpu-only -3" --cpu-only -3
one "gpu-only -9 --sliding-window" --gpu-only -9 --sliding-window; one "gpu-only -19 --sliding-window" --gpu-only -19 --sliding-window; one "-9 --direct-stage" --gpu-only -9 --direct-stage
# What -v must say, so the row tests what it names.
gpu_expect='a ([0-9]+) MiB window; each frame copies from up to \1 MiB before it' \
  one "-19 --sliding-window --ultra" -v --gpu-only -19 --sliding-window --ultra
F=$W/far gpu_expect='[1-9][0-9]* frame\(s\) smaller with them' \
  one "gpu-only -9 --long=27" -v --gpu-only -9 --long=27
F=$W/part gpu_expect='[1-9][0-9]* by libzstd from the cards' \
  one "--max" -v --max --hybrid
F=$W/part gpu_expect='the cards alone' \
  one "--max --gpu-only" -v --max --gpu-only
# Counters: --max took three times what -22 does until v0.19.18.
F=$W/count gpu_expect='[1-9][0-9]* of [0-9]+ GPU frames written on the cards|[1-9][0-9]* by libzstd from the cards' \
  one "--ultra -22, counters" -v --gpu-only --ultra -22
s22=$size
F=$W/count gpu_expect='[1-9][0-9]* by libzstd from the cards' \
  one "--max, counters" -v --max --hybrid
if [[ -n $size && -n $s22 ]] && (( size < s22 )); then
  ck "--max below -22 on counters" ok "$size, $s22"
else
  ck "--max below -22 on counters" FAIL "${size:-no --max size}, ${s22:-no -22 size}"
fi
F=$W/count gpu_expect='the cards alone' \
  one "--max --gpu-only, counters" -v --max --gpu-only
if "$G" --gpu-only -9 -f -o t.zst --tar tree 2>"$W/err" && ! grep -aqE "$gave_up" "$W/err" && mkdir x &&
   "$G" -d --tar -C x t.zst 2>>"$W/err" && diff -r tree x/tree >/dev/null; then
  ck "tar -9 of 3000 files" ok
else
  ck "tar -9 of 3000 files" FAIL "$(tail -1 "$W/err")"
fi
damage="damaged archive refused (exit 4)"
if rm -f -- "$Z" && "$G" --gpu-only -9 -f "$F" -o "$Z" 2>"$W/err" && ! grep -aqE "$gave_up" "$W/err" &&
   [[ $(stat -c%s "$Z") -ge 5000008 ]] && "$G" -t "$Z" 2>>"$W/err" &&
   printf 'XXXXXXXX' | dd of="$Z" bs=1 seek=5000000 conv=notrunc status=none; then
  "$G" -t "$Z" 2>"$W/err"; rc=$?
  ck "$damage" "$([[ $rc == 4 ]] && echo ok || echo FAIL)" "exit $rc"
else
  ck "$damage" FAIL "could not create, verify or damage the fixture"
fi
echo "readers: this gzstd on CPUs and GPUs${zstd:+, zstd $("$zstd" --version | grep -oE 'v[0-9.]+' | head -1)}${old:+, installed $("$old" --version | grep -oE '^gzstd [0-9.]+')}"
echo "$pass ok, $fail failed"; [ $fail = 0 ]
