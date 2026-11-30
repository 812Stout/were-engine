"""Generates the alpha-mask test scene (glTF 2.0, no third-party modules).

    python tools/make_alpha_test_scene.py [output directory]

Default output: assets/test_scenes/alpha_test/alpha_test.gltf (+ .bin and PNG textures).

Contents (metres, +Y up), seen from the scene camera at (0, 2.5, 10):
  ground          16 x 16 m checker floor (opaque)
  back wall       16 x 6 m at z = -4 (opaque)
  holes           alpha MASK, cutoff 0.5: a 4 x 3 m panel with a 4 x 3 grid of round holes
                  (texture alpha 0 inside the circles), double-sided, left of centre
  vertex alpha    alpha MASK whose texture is fully opaque but whose COLOR_0 alpha falls from 1
                  (left edge) to 0 (right edge): the right half must disappear wherever the
                  renderer multiplies vertex colour alpha into the material alpha
  blended         alpha BLEND, constant alpha 0.5 (red), above the centre: transparent, no shadow
  emitter         emissive panel (strength 20) on the back wall, right: tests emissive sampling
  sun             directional light from behind/above so the masked panels cast their shadows
                  towards the camera onto the floor

The renderer's alpha checks compare these surfaces between rasterization, ray-traced shadows
and the path tracer (see README "Alpha-masked geometry").
"""
import json, math, os, struct, sys, zlib

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "assets", "test_scenes", "alpha_test")
os.makedirs(OUT, exist_ok=True)


def write_png(path, width, height, rgba_rows):
    raw = b"".join(b"\x00" + bytes(row) for row in rgba_rows)
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


S = 256
# Round holes on a 4 x 3 grid (the panel is 4 x 3 m, so the holes are round in the world).
holes = []
for y in range(S):
    row = []
    for x in range(S):
        u, v = (x + 0.5) / S * 4.0, (y + 0.5) / S * 3.0
        du, dv = u - math.floor(u) - 0.5, v - math.floor(v) - 0.5
        inside = du * du + dv * dv < 0.32 * 0.32
        row += [70, 140, 60, 0 if inside else 255]
    holes.append(row)
write_png(os.path.join(OUT, "holes.png"), S, S, holes)

stripes = []
for y in range(S):
    row = []
    for x in range(S):
        light = (x // 16) % 2 == 0
        row += [200, 170, 60] if light else [90, 60, 30]
        row += [255]
    stripes.append(row)
write_png(os.path.join(OUT, "stripes.png"), S, S, stripes)

checker = []
for y in range(S):
    row = []
    for x in range(S):
        c = 170 if ((x // 32) + (y // 32)) % 2 == 0 else 120
        row += [c, c, c, 255]
    checker.append(row)
write_png(os.path.join(OUT, "checker.png"), S, S, checker)

# --- geometry ---------------------------------------------------------------------------------
buffer = bytearray()
buffer_views = []
accessors = []


def add_view(data, target):
    while len(buffer) % 4:
        buffer.append(0)
    buffer_views.append({"buffer": 0, "byteOffset": len(buffer), "byteLength": len(data), "target": target})
    buffer.extend(data)
    return len(buffer_views) - 1


def add_accessor(values, kind, component, count, minmax=False, normalized=False):
    fmt = {5126: "f", 5123: "H", 5121: "B"}[component]
    data = struct.pack("<" + fmt * len(values), *values)
    view = add_view(data, 34963 if component == 5123 else 34962)
    acc = {"bufferView": view, "componentType": component, "count": count, "type": kind}
    if normalized:
        acc["normalized"] = True
    if minmax:
        n = {"VEC3": 3}[kind]
        acc["min"] = [min(values[i::n]) for i in range(n)]
        acc["max"] = [max(values[i::n]) for i in range(n)]
    accessors.append(acc)
    return len(accessors) - 1


def quad(corners, normal, uvs, colors=None):
    positions = [c for p in corners for c in p]
    attributes = {
        "POSITION": add_accessor(positions, "VEC3", 5126, 4, minmax=True),
        "NORMAL": add_accessor(list(normal) * 4, "VEC3", 5126, 4),
        "TEXCOORD_0": add_accessor([c for uv in uvs for c in uv], "VEC2", 5126, 4),
    }
    if colors:
        attributes["COLOR_0"] = add_accessor([c for col in colors for c in col], "VEC4", 5121, 4, normalized=True)
    indices = add_accessor([0, 1, 2, 0, 2, 3], "SCALAR", 5123, 6)
    return attributes, indices


meshes = []
nodes = []


def add_mesh(name, corners, normal, uvs, material, colors=None):
    attributes, indices = quad(corners, normal, uvs, colors)
    meshes.append({"name": name, "primitives": [{"attributes": attributes, "indices": indices, "material": material}]})
    nodes.append({"name": name, "mesh": len(meshes) - 1})


UV01 = [(0, 1), (1, 1), (1, 0), (0, 0)]  # bottom-left, bottom-right, top-right, top-left (glTF v down)
add_mesh("ground", [(-8, 0, 8), (8, 0, 8), (8, 0, -8), (-8, 0, -8)], (0, 1, 0), [(0, 8), (8, 8), (8, 0), (0, 0)], 0)
add_mesh("back_wall", [(-8, 0, -4), (8, 0, -4), (8, 6, -4), (-8, 6, -4)], (0, 0, 1), [(0, 3), (8, 3), (8, 0), (0, 0)], 0)
add_mesh("holes_panel", [(-5.5, 0.2, 0), (-1.5, 0.2, 0), (-1.5, 3.2, 0), (-5.5, 3.2, 0)], (0, 0, 1), UV01, 1)
add_mesh("vertex_alpha_panel", [(1.5, 0.2, 0), (5.5, 0.2, 0), (5.5, 3.2, 0), (1.5, 3.2, 0)], (0, 0, 1), UV01, 2,
         colors=[(255, 255, 255, 255), (255, 255, 255, 0), (255, 255, 255, 0), (255, 255, 255, 255)])
add_mesh("blended_panel", [(-1.5, 3.6, 0.5), (1.5, 3.6, 0.5), (1.5, 5.4, 0.5), (-1.5, 5.4, 0.5)], (0, 0, 1), UV01, 3)
add_mesh("emitter", [(5.5, 1.0, -3.95), (7.0, 1.0, -3.95), (7.0, 2.0, -3.95), (5.5, 2.0, -3.95)], (0, 0, 1), UV01, 4)


def quat_from_to(a, b):
    ax = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    d = sum(x * y for x, y in zip(a, b))
    w = 1.0 + d
    q = (ax[0], ax[1], ax[2], w)
    n = math.sqrt(sum(c * c for c in q))
    return [c / n for c in q]


def normalize(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def look_rotation(forward, up=(0, 1, 0)):
    f = normalize(forward)
    back = tuple(-c for c in f)
    right = normalize((up[1] * back[2] - up[2] * back[1], up[2] * back[0] - up[0] * back[2], up[0] * back[1] - up[1] * back[0]))
    u = (back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0])
    m = [[right[0], u[0], back[0]], [right[1], u[1], back[1]], [right[2], u[2], back[2]]]
    t = m[0][0] + m[1][1] + m[2][2]
    w = math.sqrt(max(1.0 + t, 1e-9)) / 2.0
    return [(m[2][1] - m[1][2]) / (4 * w), (m[0][2] - m[2][0]) / (4 * w), (m[1][0] - m[0][1]) / (4 * w), w]


sun_direction = normalize((0.25, -0.75, 0.6))  # light travels down and towards the camera
nodes.append({"name": "sun", "rotation": quat_from_to((0, 0, -1), sun_direction),
              "extensions": {"KHR_lights_punctual": {"light": 0}}})
camera_position = (0.0, 2.5, 10.0)
nodes.append({"name": "camera", "translation": list(camera_position),
              "rotation": look_rotation((0.0 - camera_position[0], 1.4 - camera_position[1], 0.0 - camera_position[2])),
              "camera": 0})

textures = [{"source": i, "sampler": 0} for i in range(3)]
images = [{"uri": "checker.png"}, {"uri": "holes.png"}, {"uri": "stripes.png"}]
materials = [
    {"name": "floor", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.8}},
    {"name": "alpha_holes", "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": True,
     "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.0, "roughnessFactor": 0.7}},
    {"name": "alpha_vertex", "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": True,
     "pbrMetallicRoughness": {"baseColorTexture": {"index": 2}, "metallicFactor": 0.0, "roughnessFactor": 0.7}},
    {"name": "blended", "alphaMode": "BLEND", "doubleSided": True,
     "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.1, 0.1, 0.5], "metallicFactor": 0.0, "roughnessFactor": 0.5}},
    {"name": "emitter", "emissiveFactor": [1.0, 0.85, 0.6],
     "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 20.0}},
     "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.1, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}},
]

gltf = {
    "asset": {"version": "2.0", "generator": "sponza_renderer tools/make_alpha_test_scene.py"},
    "extensionsUsed": ["KHR_lights_punctual", "KHR_materials_emissive_strength"],
    "extensions": {"KHR_lights_punctual": {"lights": [{"name": "sun", "type": "directional", "intensity": 4.0,
                                                       "color": [1.0, 0.96, 0.9]}]}},
    "scene": 0,
    "scenes": [{"nodes": list(range(len(nodes)))}],
    "nodes": nodes,
    "meshes": meshes,
    "cameras": [{"type": "perspective", "perspective": {"yfov": math.radians(55.0), "znear": 0.05, "zfar": 200.0}}],
    "materials": materials,
    "textures": textures,
    "images": images,
    "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
    "buffers": [{"uri": "alpha_test.bin", "byteLength": len(buffer)}],
    "bufferViews": buffer_views,
    "accessors": accessors,
}
open(os.path.join(OUT, "alpha_test.bin"), "wb").write(buffer)
json.dump(gltf, open(os.path.join(OUT, "alpha_test.gltf"), "w"), indent=1)
print("wrote", os.path.abspath(os.path.join(OUT, "alpha_test.gltf")))
