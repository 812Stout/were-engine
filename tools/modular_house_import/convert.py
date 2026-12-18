"""Modern Modular House 15 (denniswoo1993, free download) as a map for the renderer.

    python -I convert.py "<Modern Modular house 15 FOR EXPORT.glb>" <output folder>

Unpacks the .glb into map.gltf, map.bin and textures/, and adds what the export does not have: the
camera of the author's picture, the sun, water, glass that lets light through, lamps and an open door.
The download itself is only read."""
import json, math, os, struct, sys

source, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, 'textures'), exist_ok=True)
with open(source, 'rb') as f:
    magic, version, _ = struct.unpack('<4sII', f.read(12))
    assert magic == b'glTF' and version == 2
    size, _ = struct.unpack('<II', f.read(8)); g = json.loads(f.read(size))
    size, _ = struct.unpack('<II', f.read(8)); blob = f.read(size)

views, data, moved = g['bufferViews'], bytearray(), {}
pictures = {im['bufferView'] for im in g['images']}
for n, im in enumerate(g['images']):
    v = views[im.pop('bufferView')]; start = v.get('byteOffset', 0)
    name = f"{n:02d}" + {'image/jpeg': '.jpg', 'image/png': '.png'}[im.pop('mimeType')]
    with open(os.path.join(out, 'textures', name), 'wb') as f: f.write(blob[start:start + v['byteLength']])
    im['uri'] = 'textures/' + name
kept = []
for n, v in enumerate(views):
    if n in pictures: continue
    while len(data) % 4: data.append(0)
    start = v.get('byteOffset', 0); v['byteOffset'] = len(data); v['buffer'] = 0
    data += blob[start:start + v['byteLength']]; moved[n] = len(kept); kept.append(v)
for a in g['accessors']:
    if 'bufferView' in a: a['bufferView'] = moved[a['bufferView']]
g['bufferViews'] = kept

by_name = {m['name']: m for m in g['materials']}
def glass(name, colour, transmission, alpha):
    m = by_name[name]; m.pop('alphaMode', None) # transmission makes it clear; not BLEND, or the player walks through the panes
    m['pbrMetallicRoughness'] = dict(baseColorFactor=[*colour, alpha], metallicFactor=0.0, roughnessFactor=0.0)
    m.pop('normalTexture', None) # tiny scratches of a metal texture: they only blur the panes
    m['extensions'] = dict(KHR_materials_transmission=dict(transmissionFactor=transmission), KHR_materials_ior=dict(ior=1.5))
glass('Glass', [0.86, 0.94, 0.97], 1.0, 0.3)
glass('Tinted glass', [0.10, 0.10, 0.11], 0.9, 0.9)

# Grass and leaves are modelled blade by blade, without an alpha channel. The renderer lets the player
# through surfaces that are not opaque, so as plain opaque ones a lawn would be a field of small walls.
for name in ('Grass particles', 'Tree leaf', 'Plant leaf'): by_name[name].update(alphaMode='MASK', alphaCutoff=0.01)

# --- water around the land ------------------------------------------------------------------------
def add(values, kind, component, fmt, target):
    while len(data) % 4: data.append(0)
    flat = [x for v in values for x in (v if isinstance(v, tuple) else (v,))]
    raw = struct.pack('<%d%s' % (len(flat), fmt), *flat)
    g['bufferViews'].append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw), target=target)); data.extend(raw)
    a = dict(bufferView=len(g['bufferViews']) - 1, componentType=component, count=len(values), type=kind)
    if kind == 'VEC3': a.update(min=[min(v[i] for v in values) for i in range(3)], max=[max(v[i] for v in values) for i in range(3)])
    g['accessors'].append(a); return len(g['accessors']) - 1
def sheet(name, rectangles, y, material):
    points = [(x, y, z) for x0, z0, x1, z1 in rectangles for x, z in ((x0, z0), (x0, z1), (x1, z1), (x1, z0))]
    g['materials'].append(dict(name=name, **material))
    g['meshes'].append(dict(name=name, primitives=[dict(material=len(g['materials']) - 1, attributes=dict(
        POSITION=add(points, 'VEC3', 5126, 'f', 34962), NORMAL=add([(0., 1., 0.)] * len(points), 'VEC3', 5126, 'f', 34962),
        TEXCOORD_0=add([(x / 5, z / 5) for x, _, z in points], 'VEC2', 5126, 'f', 34962)),
        indices=add([4 * r + k for r in range(len(rectangles)) for k in (0, 1, 2, 0, 2, 3)], 'SCALAR', 5125, 'I', 34963))]))
    return len(g['meshes']) - 1
W, (px0, pz0, px1, pz1) = 1500.0, (-3.15, -3.05, -0.05, 0.05) # the sea leaves out the pool
sea = sheet('Water', [(-W, -W, px0, W), (px1, -W, W, W), (px0, -W, px1, pz0), (px0, pz1, px1, W)], -0.9,
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0.02, 0.07, 0.13, 1.0], metallicFactor=0.0, roughnessFactor=0.22)))
# Just under the rim, and solid: whoever steps in can step out again.
pool = sheet('Pool water', [(px0, pz0, px1, pz1)], -0.1, dict(
    pbrMetallicRoughness=dict(baseColorFactor=[0.72, 0.93, 0.97, 0.3], metallicFactor=0.0, roughnessFactor=0.0),
    extensions=dict(KHR_materials_transmission=dict(transmissionFactor=1.0), KHR_materials_ior=dict(ior=1.33))))

# --- camera and sun -------------------------------------------------------------------------------
def look(forward, roll=0.0): # a quaternion whose -z is 'forward'
    n = math.sqrt(sum(c * c for c in forward)); fx, fy, fz = (c / n for c in forward)
    yaw, pitch = math.atan2(-fx, -fz), math.asin(fy)
    def mul(a, b):
        x, y, z, w = a; X, Y2, Z, W2 = b
        return [w * X + x * W2 + y * Z - z * Y2, w * Y2 - x * Z + y * W2 + z * X, w * Z + x * Y2 - y * X + z * W2, w * W2 - x * X - y * Y2 - z * Z]
    return mul([0, math.sin(yaw / 2), 0, math.cos(yaw / 2)], [math.sin(pitch / 2), 0, 0, math.cos(pitch / 2)])
# Solved from the panel edges in the author's picture, just inside the garden fence.
g['cameras'] = [dict(name='Picture', type='perspective', perspective=dict(yfov=math.radians(39.4), znear=0.05, zfar=3000.0))]
g['extensions'] = dict(KHR_lights_punctual=dict(lights=[dict(name='Sun', type='directional', color=[1.0, 0.93, 0.82], intensity=90000.0)]))
sun = (0.6275, 0.6428, 0.4394) # towards the sun; weather.txt has the same one
g['nodes'] += [dict(name='Picture', camera=0, translation=[9.735, 1.181, 11.05], rotation=look((-0.5596, 0.0361, -0.8280))),
               dict(name='Sun', rotation=look(tuple(-c for c in sun)), extensions=dict(KHR_lights_punctual=dict(light=0))),
               dict(name='Water', mesh=sea), dict(name='Pool water', mesh=pool)]
g['scenes'][0]['nodes'] += [len(g['nodes']) - k for k in (4, 3, 2, 1)]
# --- walkable house: the patio door slid open along the outside wall, and light from the ceiling lamps ---
door = next(n for n in g['nodes'] if n.get('name') == 'Door glass E.050')
door['translation'] = [a + b for a, b in zip(door['translation'], (1.5, 0.0, -0.16))]
lights = g['extensions']['KHR_lights_punctual']['lights']
lights.append(dict(name='Ceiling lamp', type='point', color=[1.0, 0.76, 0.55], intensity=14000.0, range=8.0)) # strong, to show next to daylight
for x, z in ((7.08, 3.95), (5.38, 3.95), (1.50, 2.85), (4.30, 2.85), (1.30, 3.60), (2.90, 3.60), (7.10, 2.65)):
    g['nodes'].append(dict(name='Ceiling lamp', translation=[x, 2.62, z], extensions=dict(KHR_lights_punctual=dict(light=1))))
    g['scenes'][0]['nodes'].append(len(g['nodes']) - 1)
g['extensionsUsed'] = sorted(set(g.get('extensionsUsed', [])) | {'KHR_lights_punctual', 'KHR_materials_transmission', 'KHR_materials_ior'})
g['buffers'] = [dict(uri='map.bin', byteLength=len(data))]
with open(os.path.join(out, 'map.bin'), 'wb') as f: f.write(data)
with open(os.path.join(out, 'map.gltf'), 'w') as f: json.dump(g, f, separators=(',', ':'))
print(f"{len(g['nodes'])} nodes, {len(g['meshes'])} meshes, {len(g['images'])} textures, {len(data) / 1e6:.0f} MB of geometry")
