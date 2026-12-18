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
    def count(self, x, *a): return 1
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
for fn in sorted(glob.glob(f'{S}/ops/*.json')):
    o = json.load(real_open(fn)); a = o['input']; num = os.path.basename(fn)[:3]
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
            mm = re.match(r"s/((?:[^/\\]|\\.)*)/((?:[^/\\]|\\.)*)/", expr)
            un = lambda t: re.sub(r'\\(.)', r'\1', t)
            recs.append(('rep', sm.group(2).rstrip(';'), un(mm.group(1)), un(mm.group(2)), 1))
    ops.append((num, recs))
# clouds.glsl slice (op 016): restore the captured tail
tail = real_open(f'{S}/ops/clouds_tail_1747.txt', encoding='utf-8').read().split('\n', 1)[1]
tail = tail[:tail.index('#endif // CLOUDS_GLSL')]
created = set(); log = []
skipdocs = ('README.md', 'NIGHT_SKY_REPORT.md')
for num, recs in reversed(ops):
    if num == '016':
        p = 'shaders/clouds.glsl'; s = real_open(f'{BASE}/{p}', encoding='utf-8').read()
        a0 = s.index('float cloudLightDepthDir(vec3 p, vec3 L, int light, int steps'); a1 = s.index('#endif // CLOUDS_GLSL')
        s = s[:a0] + tail + s[a1:]; real_open(f'{BASE}/{p}', 'w', encoding='utf-8').write(s); log.append((num, p, 'slice restored')); continue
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
