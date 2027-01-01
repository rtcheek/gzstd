#!/usr/bin/env python3
"""check-warp-sync.py -- no warp-wide operation where a warp's lanes are split.

Usage:  scripts/check-warp-sync.py [-v] [-I DIR] FILE ...
        FILE: a .cu source (compiled with nvcc to PTX for compute capability 6.1), PTX, or a
        binary that carries sm_61 PTX (read with cuobjdump).  -I: where zstd.h is.

WHY.  On Pascal (compute capability 6.x) __syncwarp() emits no machine
instruction. The warp must reconverge before the encoder exchanges states.
Volta and later synchronize the lanes at __syncwarp(), masking this bug:
v0.19.11 and .12 wrote corrupt frames at -4 to -22 on a GTX 1080 Ti, exit 0,
with every suite passing on newer cards. The source looked right:

    if (!lane) { ... if (n) table.setup(...); }
    if (n) chain(...);            // lane 0 computes, __syncwarp, the rest copy

The compiler joined the two tests of n, so lane 0 met the others only AFTER the
chain, and they copied what it had not yet computed.

WHAT IT DOES.  It checks for warp collectives on divergent paths and for CTA
barriers on paths that can differ across warps. It uses post-dominators to find
where paths rejoin. This is a static check of PTX for gzstd's 1D thread blocks.

HOW TO FIX ONE.  Put a CTA-wide __syncthreads() between the lane's own part and
the repeated test, as in gzlv_encode.h. Every thread must reach the barrier.

It assumes loads from one address see the same value and trusts bra.uni within
a warp. It skips CUB entry points and reports reachable device calls as unsupported.
Exit 0: none found; 1: found; 2: analysis could not be completed.
"""
import heapq
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

UNIFORM, TID, LANE = 0, 1, 2      # the same in a warp; the thread's index; anything else
WARP_WIDE = re.compile(r'(bar\.warp\.sync|vote\.|shfl\.|match\.|activemask\.)')
CTA_WIDE = re.compile(r'(bar\.sync|bar\.red|barrier\.)')
REG = re.compile(r'%[A-Za-z_][\w$]*(?:\.[xyzw])?')
LABEL = re.compile(r'([\w$]+):\s*')
TERMINATOR = ('bra', 'brx', 'ret', 'exit', 'trap')


def run(tool, args):
    for exe in (tool, '/usr/local/cuda/bin/' + tool):
        try:
            r = subprocess.run([exe] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        except FileNotFoundError:
            continue
        if r.returncode:
            raise OSError('%s: %s' % (tool, r.stderr.strip()[-600:] or 'failed'))
        return r.stdout
    raise OSError('no %s' % tool)


def ptx_of(path, include):
    if path.endswith('.cu'):
        # As CMake compiles the kernels, as far as their control flow goes.
        stream = ['--default-stream=per-thread', '-DGZLV_ONE_BODY'] if Path(path).name == 'gzlv.cu' else []
        return run('nvcc', ['-ptx', '-O3', '-DNDEBUG', '-std=c++17', '-w', '-arch=compute_61', path,
                            '-o', '/dev/stdout'] + stream + ['-I' + d for d in include])
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] == b'\x7fELF':
        return run('cuobjdump', ['--dump-ptx', path])
    return data.decode('utf-8', 'replace')


def kernels(text):
    """(name, body lines) of each sm_61 entry, including repeated names."""
    text = re.sub(r'//[^\n]*|/\*.*?\*/', ' ', text, flags=re.S)
    target, pos = None, 0
    declaration = re.compile(r'^\s*\.target\s+(\w+)[^\n]*|\.entry\s+([\w$]+)[^{;]*([;{])', re.M)
    braces = re.compile(r'[{}]')
    while m := declaration.search(text, pos):
        pos = m.end()
        if m[1]:
            target = m[1]
        elif m[3] == '{':
            depth = 1
            for brace in braces.finditer(text, pos):
                depth += 1 if brace[0] == '{' else -1
                if not depth:
                    if target == 'sm_61':
                        yield m[2], text[pos:brace.start()].splitlines()
                    pos = brace.end()
                    break
            else:
                raise ValueError('unterminated kernel: ' + m[2])


class Ins:
    __slots__ = ('text', 'pred', 'negated', 'op', 'args', 'dst', 'src')

    def __init__(self, s):
        self.text = s = s.rstrip(';')
        m = re.match(r'@(!?)(%\w+)\s+(.*)', s)
        self.pred = m.group(2) if m else None
        self.negated = bool(m and m.group(1))
        s = m.group(3) if m else s
        parts = s.split(None, 1)
        self.op = parts[0]
        rest = parts[1] if len(parts) > 1 else ''
        self.args = [a.strip() for a in rest.split(',')] if rest else []
        self.dst, self.src = [], REG.findall(rest)
        if not self.op.startswith(('st', 'bra', 'brx', 'bar', 'ret', 'exit', 'trap', 'membar', 'fence', 'prefetch', 'call')):
            head = rest.split('}', 1)[0] + '}' if rest.startswith('{') else rest.split(',', 1)[0]
            self.dst = REG.findall(head)
            self.src = REG.findall(rest[len(head):])
        elif self.op.startswith('bar.red'):
            head = rest.split(',', 1)[0]
            self.dst = REG.findall(head)


def blocks_of(body):
    """Statements joined over lines, cut into basic blocks: [ins], successors, labels."""
    stmts, cur = [], ''
    for s in body:
        if re.match(r'\s*\.(loc|file)\b', s):
            continue
        cur = (cur + ' ' + s).strip()
        while cur:
            cur = cur.lstrip(' {}\t')
            if m := LABEL.match(cur):
                stmts.append(('label', m[1]))
                cur = cur[m.end():]
                continue
            if ';' not in cur:
                break
            one, cur = cur.split(';', 1)
            one, cur = one.strip(' {}\t'), cur.strip()
            if re.match(r'\.branchtargets\s', one):
                stmts.append(('targets', re.split(r'\s*,\s*', one.split(None, 1)[1])))
            elif one and not one.startswith('.'):
                stmts.append(('ins', one))
    blocks, names, where = [[]], [''], {}
    tables, label = {}, None
    for kind, s in stmts:
        if kind == 'targets':
            if label is None:
                raise ValueError('unlabelled .branchtargets')
            tables[label] = s
            del where[label]
            label = None
            continue
        if kind == 'label':
            if blocks[-1]:
                blocks.append([])
                names.append(s)
            else:
                names[-1] = names[-1] or s
            where[s] = len(blocks) - 1
            label = s
            continue
        blocks[-1].append(Ins(s))
        label = None
        if blocks[-1][-1].op.startswith(TERMINATOR):
            blocks.append([])
            names.append('')
    n = len(blocks)
    succ = []
    for i, b in enumerate(blocks):
        out, last = [], b[-1] if b else None
        if last is None or not last.op.startswith(TERMINATOR):
            out = [i + 1 if i + 1 < n else n]
        elif last.op.startswith(('ret', 'exit', 'trap')):
            out = [n] if last.pred is None else [n, i + 1]
        else:
            targets = tables.get(last.args[-1], []) if last.op.startswith('brx') else last.args
            if not targets or any(t not in where for t in targets):
                raise ValueError('cannot follow: ' + last.text)
            out = [where[t] for t in targets]
            if last.pred is not None:
                out.append(i + 1)
        succ.append(sorted(set(out)))
    return blocks, names, succ


def post_dominators(succ):
    """Immediate post-dominator of each block; n is the exit."""
    n = len(succ)
    pred = [[] for _ in range(n + 1)]
    for i, out in enumerate(succ):
        for j in out:
            pred[j].append(i)
    order, seen, stack = [], {n}, [(n, iter(pred[n]))]
    while stack:
        v, it = stack[-1]
        for w in it:
            if w not in seen:
                seen.add(w)
                stack.append((w, iter(pred[w])))
                break
        else:
            order.append(v)
            stack.pop()
    if len(seen) != n + 1:
        # A path into a region with no exit never rejoins a path that returns.
        return post_dominators([out if i in seen else out + [n] for i, out in enumerate(succ)])
    rank = {v: k for k, v in enumerate(order)}
    ipdom = {n: n}
    changed = True
    while changed:
        changed = False
        for v in reversed(order[:-1]):
            new = None
            for w in succ[v]:
                if w not in ipdom:
                    continue
                if new is None:
                    new = w
                    continue
                a, b = w, new
                while a != b:
                    while rank[a] < rank[b]:
                        a = ipdom[a]
                    while rank[b] < rank[a]:
                        b = ipdom[b]
                new = a
            if new is not None and ipdom.get(v) != new:
                ipdom[v] = new
                changed = True
    return ipdom


def in_order(succ):
    """Each block's place in reverse postorder."""
    n, seen, order, stack = len(succ), {0}, [], [(0, iter(succ[0]))]
    while stack:
        v, it = stack[-1]
        for w in it:
            if w < n and w not in seen:
                seen.add(w)
                stack.append((w, iter(succ[w])))
                break
        else:
            order.append(v)
            stack.pop()
    place = {v: k for k, v in enumerate(reversed(order))}
    return [place.get(v, n) for v in range(n)]


def region(succ, b, stop):
    """Blocks a lane can pass from branch b before `stop`."""
    seen, todo = set(), [s for s in succ[b] if s != stop]
    while todo:
        v = todo.pop()
        if v in seen or v == stop or v == len(succ):
            continue
        seen.add(v)
        todo.extend(succ[v])
    return seen


def const(text):
    m = re.search(r',\s*(-?(?:0[xX][0-9a-fA-F]+|\d+))$', text)
    return int(m[1], 16 if 'x' in m[1].lower() else 10) if m else None


def preserves_value(was, writes, at, prior, straight_to_join):
    """Does every write on a divergent path preserve the value at the branch?"""
    if was is None or was.pred:
        return False
    if any(not i.op.startswith('mov.') or i.src or i.pred for i in writes):
        return False
    if was.op.startswith('mov.') and not was.src:
        return all(i.args[1] == was.args[1] for i in writes)

    # In gzdec's page(), nvcc can share the publication block between the
    # literal and sequence paths. It sets rc = stopped ? Deferred : Complete
    # and skips publication on (stopped | tid) != 0. A thread reaching the
    # publication block already has Complete, so writing Complete preserves rc.
    # Prove the local PTX relation each time, independent of names and layout.
    br = at[-1]
    if not straight_to_join or br.op != 'bra' or br.negated or was.op != 'selp.b32':
        return False
    test, select = prior.get(br.pred), prior.get(was.args[3])
    if any(i is None or i.pred or i.op != 'setp.ne.s32' or i.args[-1] != '0' for i in (test, select)):
        return False
    bits = prior.get(test.args[1])
    if bits is None or bits.pred or bits.op != 'or.b32' or select.args[1] not in bits.args[1:]:
        return False
    # The definitions must reach their uses unchanged within this block.
    if not at.index(bits) < at.index(test) or not at.index(select) < at.index(was):
        return False
    if any(select.args[1] in i.dst for i in at[min(at.index(bits), at.index(select)) + 1:]):
        return False
    return all(i.args[1] == was.args[2] for i in writes)


def check(body):
    blocks, names, succ = blocks_of(body)
    place = in_order(succ)
    for b, order in zip(blocks, place):
        if order < len(blocks) and any(i.op.startswith('call') for i in b):
            raise ValueError('reachable device call is unsupported')
    ipdom = post_dominators(succ)
    warp, splits = check_collectives(blocks, succ, place, ipdom, cta=False)
    cta, _ = check_collectives(blocks, succ, place, ipdom, cta=True)
    return sorted(warp + cta, key=lambda row: row[0]), splits, names


def check_collectives(blocks, succ, place, ipdom, cta):
    """Follow uniform values at either warp or CTA scope."""
    n = len(blocks)
    pred = [[] for _ in range(n + 1)]
    for v, out in enumerate(succ):
        for w in out:
            pred[w].append(v)

    def of(r, state):
        if r == '%tid.x':
            return LANE if cta else TID
        if cta and r == '%warpid':
            return LANE
        if r.startswith(('%tid', '%laneid', '%lanemask', '%SP', '%clock', '%globaltimer', '%pm')):
            return LANE
        return state.get(r, UNIFORM)

    def value(i, state, constants):
        op, top = i.op, max((of(r, state) for r in i.src), default=UNIFORM)
        if op.startswith('bar.red'):
            return UNIFORM
        if op.startswith('vote'):
            return LANE if cta or '.sync.' in op and of(i.args[-1], state) != UNIFORM else UNIFORM
        if op.startswith('shfl'):
            # IDX broadcasts only with a common source and a full-width clamp.
            # Otherwise a lane can get its own input when the source is out of range.
            pick, clamp = i.args[2:4]
            full_width = clamp == '31' or constants.get(clamp) == 31
            uniform_mask = '.sync.' not in op or of(i.args[-1], state) == UNIFORM
            if not cta and '.idx.' in op and full_width and uniform_mask and of(pick, state) == UNIFORM:
                return UNIFORM
            return LANE
        if op.startswith(('atom', 'match', 'ld.local')) or cta and op.startswith('activemask'):
            return LANE
        if op.startswith('ld'):
            return LANE if top else UNIFORM
        if top == TID:
            c = const(i.text)
            if op.startswith(('mov', 'cvt')):
                return TID
            if op.startswith('shr') and c is not None and c >= 5:
                return UNIFORM
            if op.startswith('and') and c is not None and c & 31 == 0:
                return UNIFORM
            if op.startswith('setp') and c is not None and len(i.src) == 1:
                rel = op.split('.')[1]
                if rel in ('gt', 'le', 'hi', 'ls') and c % 32 == 31 or rel in ('lt', 'ge', 'lo', 'hs') and c % 32 == 0:
                    return UNIFORM
            return LANE
        return top

    after, regions, forced, split, predicated = [{} for _ in blocks], {}, {}, {}, set()
    collective = CTA_WIDE if cta else WARP_WIDE
    todo = sorted((place[v], v) for v in range(n) if place[v] < n)
    queued = {v for _, v in todo}
    while todo:
        v = heapq.heappop(todo)[1]
        queued.discard(v)
        state = {}
        for w in pred[v]:
            for r, k in after[w].items():
                if k > state.get(r, UNIFORM):
                    state[r] = k
        # Where a split warp meets again, what either part wrote on its way differs.
        for r in forced.get(v, ()):
            state[r] = LANE
        constants = {}
        for i in blocks[v]:
            if i.pred and state.get(i.pred, UNIFORM) and collective.match(i.op):
                predicated.add((v, i))
            if not i.dst:
                continue
            k = value(i, state, constants)
            for d in i.dst:
                constants[d] = const(i.text) if i.op.startswith('mov.') and not i.pred and not i.src else None
                if i.pred and state.get(i.pred, UNIFORM):
                    state[d] = LANE             # some lanes only
                elif i.pred:
                    state[d] = max(k, state.get(d, UNIFORM))
                else:
                    state[d] = k
        last = blocks[v][-1] if blocks[v] else None
        again = []
        branch_inputs = [last.pred] if last and last.pred else []
        if last and last.op.startswith('brx'):
            branch_inputs.append(last.args[0])
        if (v not in split and len(succ[v]) > 1 and (cta or '.uni' not in last.op)
                and any(of(r, state) for r in branch_inputs)):
            stop = ipdom.get(v, n)
            split[v], regions[v] = stop, region(succ, v, stop)
            if stop < n:
                prior = {d: i for i in blocks[v] for d in i.dst}
                writes = {}
                for w in regions[v]:
                    for i in blocks[w]:
                        for d in i.dst:
                            if d in prior:
                                writes.setdefault(d, []).append(i)
                            else:
                                forced.setdefault(stop, set()).add(d)
                forced.setdefault(stop, set()).update(
                    r for r, ins in writes.items()
                    if not preserves_value(prior[r], ins, blocks[v], prior, stop in succ[v] and stop != v + 1))
                again.append(stop)
        if any(k > after[v].get(r, UNIFORM) for r, k in state.items()):
            for r, k in state.items():
                if k > after[v].get(r, UNIFORM):
                    after[v][r] = k
            again += [w for w in succ[v] if w < n]
        for w in again:
            if w not in queued:
                queued.add(w)
                heapq.heappush(todo, (place[w], w))
    found = []
    for v in sorted(split):
        ops = [(w, i) for w in sorted(regions[v]) for i in blocks[w] if collective.match(i.op)]
        if ops:
            found.append((v, blocks[v][-1], split[v], ops))
    for v, b in enumerate(blocks):
        found.extend((v, i, v, [(v, i)]) for i in b if (v, i) in predicated)
    return found, len(split)


def main():
    files, include, verbose, args = [], [], False, sys.argv[1:]
    while args:
        a = args.pop(0)
        if a == '-v':
            verbose = True
        elif a == '-I' and args:
            include.append(args.pop(0))
        elif a.startswith('-'):
            print(__doc__)
            return 0 if a in ('-h', '--help') else 2
        else:
            files.append(a)
    if not files:
        print(__doc__)
        return 2
    count, bad, sites = 0, 0, 0
    try:
        with ThreadPoolExecutor(4) as pool:
            texts = list(pool.map(lambda f: ptx_of(f, include), files))
        for path, text in zip(files, texts):
            before = count
            for name, body in kernels(text):
                if name.startswith('_ZN3cub'):
                    continue
                count += 1
                try:
                    found, nsplit, names = check(body)
                except ValueError as e:
                    raise ValueError(f'{path}: {name}: {e}') from e
                sites += nsplit
                if verbose:
                    print('%-70s %4d warp splits, %d collective findings' % (name[:70], nsplit, len(found)))
                if not found:
                    continue
                bad += 1
                print('%s: %s: %d collective findings' % (path, name, len(found)))
                for bi, br, stop, ops in found[:12 if verbose else 3]:
                    if br is ops[0][1]:
                        print('    "%s" (block %d %s): nonuniform predicate' % (' '.join(br.text.split()), bi, names[bi]))
                        continue
                    print('    "%s" (block %d %s): %d collectives before reconvergence, the first "%s" in block %d %s'
                          % (' '.join(br.text.split()), bi, names[bi], len(ops), ' '.join(ops[0][1].text.split()),
                             ops[0][0], names[ops[0][0]]))
            if count == before:
                raise OSError('no gzstd sm_61 kernel in %s' % path)
    except (OSError, ValueError) as e:
        print('check-warp-sync: %s' % e, file=sys.stderr)
        return 2
    if bad:
        print('check-warp-sync: %d of %d kernels have potentially divergent collectives' % (bad, count))
        return 1
    print('check-warp-sync: OK -- %d kernels, %d branches that split a warp' % (count, sites))
    return 0


if __name__ == '__main__':
    sys.exit(main())
