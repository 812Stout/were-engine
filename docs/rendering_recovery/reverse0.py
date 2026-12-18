import json, re, glob, os, sys, builtins, shutil
S = sys.argv[1]; BASE = sys.argv[2]
BS = chr(92)
real_open = builtins.open
def norm(p):
    p = str(p).replace(BS, '/')
    if 'sponza_renderer/' in p: p = p.split('sponza_renderer/', 1)[1]
    return p
REC = []
class P(str):
    def __new__(cls, path):
        o = str.__new__(cls, 'PROXY'); o.path = path; return o
    def replace(self, o, n, c=-1):
        REC.append(('rep', self.path, o, n, c)); return self
    def __contains__(self, x): return True
    def count(self, x, *a): return 999
    def index(self, x, *a): return 0
    def find(self, x, *a): return 0
    def rstrip(self, *a): return self
    def __add__(self, x):
        REC.append(('append', self.path, x)); return self
class R:
    def __init__(self, path, mode): self.path = norm(path); self.mode = mode
    def read(self): return P(self.path)
    def write(self, x):
        if not isinstance(x, P): REC.append(('create', self.path, x))
        return len(x)
    def __enter__(self): return self
    def __exit__(self, *a): pass
def fake_open(path, mode='r', *a, **k): return R(path, mode)
def capture(src):
    REC.clear()
    g = {'__name__': '__main__', 'open': fake_open, 'print': lambda *a, **k: None}
    try:
        exec(compile(src, 'op', 'exec'), g)
    except SystemExit: pass
    except Exception as e: REC.append(('error', repr(e)[:120], src[:200]))
    return list(REC)
def heredocs(cmd):
    out = []
    for m in re.finditer(r"(python -|cat > (\S+)) <<'(\w+)'\n(.*?)\n\3(\n|$)", cmd, re.S):
        out.append((m.group(2), m.group(4)))
    return out
scripts = {}
ops = []
OPSDIR = sys.argv[3] if len(sys.argv) > 3 else 'ops'
for fn in sorted(glob.glob(f'{S}/{OPSDIR}/*.json')):
    o = json.load(real_open(fn)); a = o['input']; num = os.path.basename(fn)[:3]
    if o['name'] == 'Edit':
        ops.append((num, [('rep', norm(a['file_path']), a['old_string'], a['new_string'], -1 if a.get('replace_all') else 1)])); continue
    if o['name'] == 'Write':
        p = norm(a['file_path'])
        if 'scratchpad/' in p: scripts[os.path.basename(p)] = a['content']
        else: ops.append((num, [('create', p, a['content'])]))
        continue
    cmd = a['command']
    if '.claude/projects' in cmd: continue
    recs = []
    m = re.match(r'python "[^"]*scratchpad/(patch_\w+\.py)"', cmd)
    if m: recs += capture(scripts[m.group(1)])
    for target, h in heredocs(cmd):
        if target: recs.append(('create', norm(target), h))
        else: recs += capture(h)
    for sm in re.finditer(r"sed -i '([^']*)' (\S+)", cmd):
        for expr in re.split(r";\s*(?=s/)", sm.group(1)):
            mm = re.match(r"s/((?:[^/\\]|\\.)*)/((?:[^/\\]|\\.)*)/(\w*)", expr)
            un = lambda t: re.sub(r'\\(.)', lambda m: '\n' if m.group(1) == 'n' else m.group(1), t)
            md = re.match(r"(\d+)\{/(.*)/d\}", expr)
            if md: recs.append(('insertline', sm.group(2).rstrip(';'), int(md.group(1)), md.group(2))); continue
            if mm is None: recs.append(('error', 'SED-UNPARSED ' + expr[:150], sm.group(2))); continue
            recs.append(('rep', sm.group(2).rstrip(';'), un(mm.group(1)), un(mm.group(2)), -1 if 'g' in mm.group(3) else 1))
    ops.append((num, recs))
# clouds.glsl slice (op 016): restore the captured tail
created = set(); log = []
skipdocs = ('README.md', 'NIGHT_SKY_REPORT.md', 'WEATHER_LIGHTING_REPORT.md')
# Slice ops of the weather overhaul (ops0): (file, start marker, end marker); the old text comes from
# transcript line 79 (pre-overhaul), the inserted text from re-running the script on a synthetic file.
SLICES = {}
if OPSDIR == 'ops0':
    l79 = real_open(f'{S}/ops0/line79.txt', encoding='utf-8').read()
    def synth(num, pairs):
        cmd = json.load(real_open(f'{S}/ops0/{num}.json'))['input']['command']
        code = [h for t, h in heredocs(cmd) if not t][0]
        text = ''.join(A + f'@@OLD{i}@@' + B + f'@@GAP{i}@@' for i, (A, B) in enumerate(pairs))
        out = {}
        class W:
            def __init__(s, p, m): pass
            def read(s): return text
            def write(s, x): out['x'] = x
            def __enter__(s): return s
            def __exit__(s, *a): pass
        exec(code, {'open': lambda p, m='r', *a, **k: W(p, m), 'print': lambda *a, **k: None})
        x = out['x']; res = []; pos = 0
        for i, (A, B) in enumerate(pairs):
            k = x.index(B, pos); res.append(x[pos:k]); pos = x.index(f'@@GAP{i}@@', k) + len(f'@@GAP{i}@@')
        return res
    def olds(pairs):
        r = []; pos = 0
        for A, B in pairs:
            i = l79.index(A, pos); j = l79.index(B, i); r.append(l79[i:j]); pos = j
        return r
    P9 = [("    const glm::vec3 key(std::round(sun.x * 50.0f) / 50.0f", "    // Wind and gusts."),
          ("    // Coverage estimate of the sun's disc (for exposure and drying): coverage and density.", "    // Lightning: a Poisson process with the configured rate."),
          ("    // Auto exposure: keep a horizontal surface's illuminance at a fixed middle grey, adapting", "} // namespace weather")]
    P7 = [("// Everything the GPU passes and the audio need for one frame.", "class WeatherSystem {")]
    for num, path, pairs in [('009', 'src/weather/weather_system.cpp', P9), ('007', 'src/weather/weather_system.h', P7)]:
        SLICES[num] = (path, list(zip(synth(num, pairs), olds(pairs))))
for num, recs in reversed(ops):
    if num in SLICES:
        path, parts = SLICES[num]
        recs = [r for r in recs if not (r[0] == 'rep' and r[2] == '') and not (r[0] == 'create' and r[1] == path)]
        fp = f'{BASE}/{path}'; s = real_open(fp, encoding='utf-8').read()
        for new, old in parts:
            if new in s: s = s.replace(new, old, 1); log.append((num, path, 'slice restored'))
            else: log.append((num, path, 'MISSING slice new-block ' + new[:60].replace(chr(10), ' ')))
        real_open(fp, 'w', encoding='utf-8').write(s)
    for r in reversed(recs):
        if r[0] == 'create': created.add(r[1]); continue
        if r[0] == 'append':
            fp = f'{BASE}/{r[1]}'; s = real_open(fp, encoding='utf-8').read()
            NL = chr(10); body = r[2].strip(NL)
            k = s.rfind(body)
            if k < 0: log.append((num, r[1], 'MISSING append')); continue
            s = s[:k].rstrip(NL) + NL + s[k + len(body):].lstrip(NL)
            real_open(fp, 'w', encoding='utf-8').write(s); log.append((num, r[1], 'ok append')); continue
        if r[0] == 'error': log.append((num, 'SCRIPT', 'ERROR ' + r[1] + ' :: ' + r[2][:160].replace(chr(10), ' | '))); continue
        if r[0] == 'insertline':
            fp = f'{BASE}/{r[1]}'; L = real_open(fp, encoding='utf-8').read().split('\n')
            indent = '    '
            L.insert(r[2] - 1, indent + r[3]); real_open(fp, 'w', encoding='utf-8').write('\n'.join(L)); log.append((num, r[1], 'ok insertline')); continue
        _, p, o, n, c = r
        if p in skipdocs or p in created: continue
        fp = f'{BASE}/{p}'
        if not os.path.exists(fp): log.append((num, p, 'NOFILE')); continue
        s = real_open(fp, encoding='utf-8').read()
        if n not in s:
            log.append((num, p, 'MISSING: ' + n[:80].replace('\n', ' '))); continue
        s = s.replace(n, o, 1 if c == 1 else -1)
        real_open(fp, 'w', encoding='utf-8').write(s)
        log.append((num, p, 'ok'))
for p in sorted(created):
    if p in skipdocs: continue
    if os.path.exists(f'{BASE}/{p}'): os.remove(f'{BASE}/{p}'); log.append(('del', p, 'removed (new file)'))
import collections
print(collections.Counter(x[2][:7] for x in log))
for x in log:
    if not x[2].startswith('ok'): print(x)
