"""Generates assets/test_scenes/fire_demo: the volumetric fire demonstration scene (glTF 2.0 + emitters).

A walled stone yard at night (metres, +Y up), built so that every part of the effect has something to act on:
  campfire       a ring of stones and crossed logs in the middle: the light, the shadows of four columns
  polished ball  mirror-like metal and a glossy ball: fire seen in reflections
  brick wall     fine regular pattern behind the fires: heat haze bends it
  barrel fire    under a stone slab: smoke rises against it, spreads and spills over the edge
  wall torch     a third, small fire
fire_demo.fire beside it holds the emitters (loaded automatically with the scene).

Usage: python3 make_fire_demo_scene.py [output directory]. Only the standard library.
"""
import json
import math
import os
import random
import struct
import sys
import zlib

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "test_scenes", "fire_demo")


def png(path, size, channels, pixel):
    rows = b"".join(b"\x00" + bytes(min(max(int(c * 255.0 + 0.5), 0), 255) for x in range(size) for c in pixel(x, y)) for y in range(size))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, {3: 2}[channels], 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


# --- procedural textures -----------------------------------------------------------------------------

def lattice(seed, period):
    rng = random.Random(seed)
    return [[rng.random() for _ in range(period)] for _ in range(period)]


def noise(table, x, y):  # tiling value noise, x and y in lattice units
    n = len(table)
    xi, yi = math.floor(x), math.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = table[yi % n][xi % n], table[yi % n][(xi + 1) % n]
    c, d = table[(yi + 1) % n][xi % n], table[(yi + 1) % n][(xi + 1) % n]
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


class Masonry:
    """Courses of blocks with mortar between: height, colour and roughness at a texel."""

    def __init__(self, size, rows, columns, stagger, base, spread, mortar, seed):
        self.size, self.rows, self.columns, self.stagger = size, rows, columns, stagger
        self.base, self.spread, self.mortar = base, spread, mortar
        rng = random.Random(seed)
        self.tone = [[rng.uniform(-1, 1) for _ in range(columns)] for _ in range(rows)]
        self.tables = [(lattice(seed + i, p), p) for i, p in enumerate((8, 16, 32, 64, 128))]

    def rough(self, u, v):
        total, weight = 0.0, 0.5
        for table, p in self.tables:
            total += weight * (noise(table, u * p, v * p) - 0.5)
            weight *= 0.62
        return total

    def at(self, x, y):
        u, v = (x % self.size + 0.5) / self.size, (y % self.size + 0.5) / self.size
        n = self.rough(u, v)
        row = int(v * self.rows) % self.rows
        bu = u * self.columns + (0.5 if self.stagger and row % 2 else 0.0)
        column = int(bu) % self.columns
        # Distance to the block's edge in block heights, roughened.
        ex = min(bu % 1.0, 1.0 - bu % 1.0) * self.rows / self.columns
        ey = min((v * self.rows) % 1.0, 1.0 - (v * self.rows) % 1.0)
        edge = min(ex, ey) + 0.05 * n
        block = min(max((edge - 0.035) / 0.06, 0.0), 1.0)
        block = block * block * (3 - 2 * block)
        height = block * (0.75 + 0.06 * self.tone[row][column]) + 0.35 * n
        shade = 1.0 + self.spread * self.tone[row][column] + 0.55 * n
        colour = [m * (1.0 + 0.5 * n) * (1 - block) + b * shade * block for b, m in zip(self.base, self.mortar)]
        return height, colour, block, n


def write_material(name, masonry, size, strength, rough_range):
    cells = [[masonry.at(x, y) for x in range(size)] for y in range(size)]
    png(os.path.join(OUT, name + "_color.png"), size, 3, lambda x, y: cells[y][x][1])

    def normal(x, y):
        dx = (cells[y][(x + 1) % size][0] - cells[y][x - 1][0]) * strength
        dy = (cells[(y + 1) % size][x][0] - cells[y - 1][x][0]) * strength
        length = math.sqrt(dx * dx + dy * dy + 1.0)
        return (-dx / length * 0.5 + 0.5, dy / length * 0.5 + 0.5, 1.0 / length * 0.5 + 0.5)
    png(os.path.join(OUT, name + "_normal.png"), size, 3, normal)
    lo, hi = rough_range
    png(os.path.join(OUT, name + "_rough.png"), size, 3,
        lambda x, y: (1.0, min(max(hi + (lo - hi) * cells[y][x][2] + 0.3 * cells[y][x][3], 0.08), 1.0), 0.0))


# --- geometry ------------------------------------------------------------------------------------------

class Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors, self.meshes, self.nodes = [], [], [], []

    def accessor(self, values, kind, per, component=5126, target=34962, bounds=False):
        while len(self.bin) % 4:
            self.bin.append(0)
        data = struct.pack("<" + ("f" if component == 5126 else "I") * len(values), *values)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data), "target": target})
        self.bin += data
        acc = {"bufferView": len(self.views) - 1, "componentType": component, "count": len(values) // per, "type": kind}
        if bounds:
            acc["min"] = [min(values[i::3]) for i in range(3)]
            acc["max"] = [max(values[i::3]) for i in range(3)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add(self, name, mesh, material):
        pos, nrm, tan, uv, idx = mesh
        self.meshes.append({"name": name, "primitives": [{
            "attributes": {"POSITION": self.accessor(pos, "VEC3", 3, bounds=True), "NORMAL": self.accessor(nrm, "VEC3", 3),
                           "TANGENT": self.accessor(tan, "VEC4", 4), "TEXCOORD_0": self.accessor(uv, "VEC2", 2)},
            "indices": self.accessor(idx, "SCALAR", 1, component=5125, target=34963), "material": material}]})
        self.nodes.append({"mesh": len(self.meshes) - 1, "name": name})


def unit(v):
    length = math.sqrt(sum(c * c for c in v)) or 1.0
    return [c / length for c in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def quads(items, texel=0.5):
    """items: (corner, edge_u, edge_v) rectangles facing u x v; texture coordinates in 1/texel metres."""
    pos, nrm, tan, uv, idx = [], [], [], [], []
    for corner, eu, ev in items:
        n, t = unit(cross(eu, ev)), unit(eu)
        lu, lv = math.sqrt(sum(c * c for c in eu)), math.sqrt(sum(c * c for c in ev))
        base = len(pos) // 3
        for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
            pos += [corner[i] + a * eu[i] + b * ev[i] for i in range(3)]
            nrm += n
            tan += t + [1.0]
            uv += [a * lu * texel, (1 - b) * lv * texel]
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return pos, nrm, tan, uv, idx


def box(cx, cy, cz, sx, sy, sz, texel=0.5):
    x, y, z = cx - sx / 2, cy - sy / 2, cz - sz / 2
    X, Y, Z = x + sx, y + sy, z + sz
    return quads([([x, y, Z], [sx, 0, 0], [0, sy, 0]), ([X, y, z], [-sx, 0, 0], [0, sy, 0]), ([X, y, Z], [0, 0, -sz], [0, sy, 0]),
                  ([x, y, z], [0, 0, sz], [0, sy, 0]), ([x, Y, Z], [sx, 0, 0], [0, 0, -sz]), ([x, y, z], [sx, 0, 0], [0, 0, sz])], texel)


def revolve(profile, origin, axis, segments, texel=0.5, wobble=None):
    """Surface of revolution of (radius, height) points about 'axis' from 'origin'. wobble(angle, height) scales the radius."""
    w = unit(axis)
    u = unit(cross([0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0], w))
    v = cross(w, u)
    grid = []
    for r, h in profile:
        row = []
        for s in range(segments + 1):
            a = 2 * math.pi * (s % segments) / segments
            rr = r * (wobble(a, h) if wobble else 1.0)
            row.append([origin[i] + w[i] * h + rr * (u[i] * math.cos(a) + v[i] * math.sin(a)) for i in range(3)])
        grid.append(row)
    pos, nrm, tan, uv, idx = [], [], [], [], []
    along = 0.0
    for j, row in enumerate(grid):
        if j:
            along += math.hypot(profile[j][0] - profile[j - 1][0], profile[j][1] - profile[j - 1][1])
        for s, p in enumerate(row):
            s0, s1 = (s - 1) % segments, (s + 1) % segments
            du = [row[s1][i] - row[s0][i] for i in range(3)]
            up, down = grid[min(j + 1, len(grid) - 1)][s], grid[max(j - 1, 0)][s]
            dv = [up[i] - down[i] for i in range(3)]
            if sum(c * c for c in du) < 1e-12:  # a pole: the axis is the normal
                n = [c * (1.0 if j else -1.0) for c in w]
                t = u
            else:
                n, t = unit(cross(du, dv)), unit(du)
            pos += p
            nrm += n
            tan += t + [1.0]
            uv += [s / segments * 2 * math.pi * max(max(r for r, _ in profile), 0.05) * texel, -along * texel]
    columns = segments + 1
    for j in range(len(grid) - 1):
        for s in range(segments):
            a, b = j * columns + s, (j + 1) * columns + s
            if profile[j][0] > 1e-6:
                idx += [a, a + 1, b + 1 if profile[j + 1][0] > 1e-6 else b]
            if profile[j + 1][0] > 1e-6:
                idx += [a, b + 1, b]
    return pos, nrm, tan, uv, idx


def ball(cx, cy, cz, r, squash=1.0, wobble=None, segments=48):
    profile = [(r * math.sin(math.pi * i / (segments // 2)), -r * squash * math.cos(math.pi * i / (segments // 2))) for i in range(segments // 2 + 1)]
    profile[0], profile[-1] = (0.0, profile[0][1]), (0.0, profile[-1][1])
    return revolve(profile, [cx, cy, cz], [0, 1, 0], segments, wobble=wobble)


def log(a, b, radius, seed):
    rng = random.Random(seed)
    phases = [(rng.uniform(0, 6.28), rng.randint(5, 13), rng.uniform(0.015, 0.05)) for _ in range(4)]
    axis = [b[i] - a[i] for i in range(3)]
    length = math.sqrt(sum(c * c for c in axis))
    profile = [(0.0, 0.0), (radius, 0.0)] + [(radius * (1.0 - 0.12 * k / 10), length * k / 10) for k in range(1, 11)] + [(0.0, length)]
    return revolve(profile, a, axis, 24, 1.0, lambda t, h: 1.0 + sum(m * math.sin(f * t + p + 2.1 * h) for p, f, m in phases))


def main():
    os.makedirs(OUT, exist_ok=True)
    brick = Masonry(512, 12, 6, True, (0.30, 0.17, 0.12), 0.25, (0.28, 0.26, 0.23), 11)
    write_material("brick", brick, 512, 2.2, (0.82, 0.95))
    stone = Masonry(512, 4, 3, True, (0.27, 0.255, 0.235), 0.14, (0.09, 0.085, 0.08), 23)
    write_material("stone", stone, 512, 2.0, (0.42, 0.9))

    def textured(name, label):
        n = {"brick": 0, "stone": 1}[name] * 3
        return {"name": label, "pbrMetallicRoughness": {"baseColorTexture": {"index": n}, "metallicRoughnessTexture": {"index": n + 2},
                "metallicFactor": 0.0, "roughnessFactor": 1.0}, "normalTexture": {"index": n + 1}}

    def plain(label, colour, metallic, roughness):
        return {"name": label, "pbrMetallicRoughness": {"baseColorFactor": list(colour) + [1.0], "metallicFactor": metallic, "roughnessFactor": roughness}}

    BRICK, STONE, WOOD, ROCK, METAL, GLOSS, PLASTER, IRON = range(8)
    materials = [textured("brick", "brick"), textured("stone", "stone"), plain("charred wood", (0.045, 0.03, 0.022), 0.0, 0.9),
                 plain("rock", (0.18, 0.175, 0.17), 0.0, 0.85), plain("polished metal", (0.95, 0.93, 0.88), 1.0, 0.04),
                 plain("glazed ceramic", (0.12, 0.16, 0.32), 0.0, 0.12), plain("plaster", (0.62, 0.60, 0.56), 0.0, 0.8),
                 plain("rusty iron", (0.12, 0.075, 0.055), 0.6, 0.65)]
    b = Builder()
    b.add("floor", quads([([-8, 0, 9], [16, 0, 0], [0, 0, -14])], 0.4), STONE)
    b.add("back wall", box(0, 2.1, -4.15, 16, 4.2, 0.3, 0.6), BRICK)
    # The left wall has a window: firelight falls through it onto the ground outside.
    for name, part in (("wall below", (-6.15, 0.6, 1.5, 0.3, 1.2, 11.0)), ("wall above", (-6.15, 3.5, 1.5, 0.3, 1.4, 11.0)),
                       ("wall behind", (-6.15, 2.0, -2.0, 0.3, 1.6, 4.0)), ("wall before", (-6.15, 2.0, 4.4, 0.3, 1.6, 5.2))):
        b.add(name, box(*part, 0.6), BRICK)
    for i, (x, z) in enumerate(((-2.3, -2.0), (2.3, -2.0), (-2.6, 1.7), (2.6, 1.7))):
        shaft = [(0.36, 0.18), (0.30, 0.26), (0.27, 0.34), (0.255, 1.5), (0.235, 2.7), (0.28, 2.8), (0.34, 2.9)]
        top = 1.35 if i == 3 else 2.9 # one is broken off
        shaft = [(r, h) for r, h in shaft if h <= top + 0.2]
        if i == 3:
            shaft += [(0.25, 1.62), (0.14, 1.7), (0.0, 1.66)]
        b.add(f"column {i}", revolve(shaft, [x, 0, z], [0, 1, 0], 48, 1.0), PLASTER)
        b.add(f"column base {i}", box(x, 0.09, z, 0.86, 0.18, 0.86, 0.5), STONE)
        if i != 3:
            b.add(f"capital {i}", box(x, 2.98, z, 0.8, 0.16, 0.8, 0.5), STONE)
    b.add("lintel", box(0, 3.2, -2.0, 5.6, 0.28, 0.6, 0.5), STONE)

    # campfire
    rng = random.Random(5)
    for i in range(13):
        a = 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / 13
        p1, p2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        r = rng.uniform(0.09, 0.13)
        b.add(f"ring stone {i}", ball(0.58 * math.cos(a), 0.06, 0.58 * math.sin(a), r, rng.uniform(0.65, 0.9),
                                      lambda t, h, p1=p1, p2=p2: 1.0 + 0.10 * math.sin(2 * t + p1 + 9 * h) + 0.06 * math.sin(5 * t + p2), 20), ROCK)
    for i in range(5):
        a = 2 * math.pi * i / 5 + 0.4
        b.add(f"log {i}", log([0.46 * math.cos(a), 0.05, 0.46 * math.sin(a)], [-0.06 * math.cos(a), 0.30, -0.06 * math.sin(a)], 0.055, 40 + i), WOOD)

    b.add("polished ball", ball(1.55, 0.42, 0.75, 0.42, segments=64), METAL)
    b.add("glazed ball", ball(-1.45, 0.3, 0.9, 0.3, segments=64), GLOSS)
    b.add("plaster block", box(-1.25, 0.3, -0.95, 0.6, 0.6, 0.6), PLASTER)

    # barrel fire below a slab: smoke meets an obstacle
    barrel = [(0.30, 0.0), (0.31, 0.03), (0.29, 0.06), (0.29, 0.28), (0.305, 0.30), (0.29, 0.32), (0.29, 0.56), (0.305, 0.58), (0.29, 0.60),
              (0.29, 0.86), (0.31, 0.88), (0.29, 0.90), (0.27, 0.88), (0.27, 0.62), (0.0, 0.60)]
    b.add("barrel", revolve(barrel, [4.2, 0, -1.6], [0, 1, 0], 48, 1.0), IRON)
    b.add("slab", box(4.35, 2.72, -2.4, 2.6, 0.22, 3.2, 0.5), STONE)
    b.add("slab post", box(5.5, 1.3, -1.1, 0.3, 2.62, 0.3, 0.5), STONE)

    # wall torch
    b.add("torch stick", revolve([(0.0, 0.0), (0.022, 0.0), (0.03, 0.52), (0.055, 0.56), (0.06, 0.66), (0.0, 0.66)], [-3.9, 1.42, -3.93], [0.0, 0.94, 0.34], 20, 1.0), WOOD)
    b.add("torch bracket", box(-3.9, 1.62, -3.95, 0.05, 0.05, 0.16), IRON)

    def look_at(eye, target):
        z = unit([eye[i] - target[i] for i in range(3)])
        x = unit(cross([0, 1, 0], z))
        y = cross(z, x)
        return [*x, 0, *y, 0, *z, 0, *eye, 1]
    for label, eye, target in (("overview", (1.3, 1.75, 6.6), (0.2, 1.15, -1.2)), ("campfire", (-0.9, 0.95, 2.9), (0.15, 0.62, 0.0)),
                               ("smoke under the slab", (1.9, 1.5, 1.6), (4.3, 1.7, -1.8))):
        b.nodes.append({"camera": 0, "name": label, "matrix": look_at(eye, target)})
    textures = [f"{m}_{kind}.png" for m in ("brick", "stone") for kind in ("color", "normal", "rough")]
    gltf = {"asset": {"version": "2.0", "generator": "make_fire_demo_scene.py"}, "scene": 0, "scenes": [{"nodes": list(range(len(b.nodes)))}],
            "nodes": b.nodes, "meshes": b.meshes, "materials": materials, "cameras": [{"type": "perspective", "perspective": {"yfov": 0.85, "znear": 0.05, "zfar": 200.0}}],
            "images": [{"uri": t} for t in textures], "textures": [{"source": i, "sampler": 0} for i in range(len(textures))],
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "buffers": [{"uri": "fire_demo.bin", "byteLength": len(b.bin)}], "bufferViews": b.views, "accessors": b.accessors}
    with open(os.path.join(OUT, "fire_demo.bin"), "wb") as f:
        f.write(b.bin)
    with open(os.path.join(OUT, "fire_demo.gltf"), "w") as f:
        json.dump(gltf, f)
    with open(os.path.join(OUT, "fire_demo.fire"), "w") as f:
        f.write(FIRES)


FIRES = """# Fires of the demonstration scene (see src/fire/fire_params.cpp for every key).
[emitter]
name = campfire
position = 0 0.04 0
size = 2 3.6 2
burner_radius = 0.34
fuel_rate = 1
smoke_yield = 0.35

[emitter]
name = barrel
position = 4.2 0.62 -1.6
size = 2.4 2.6 2.4
burner_radius = 0.2
fuel_rate = 1
smoke_yield = 1.5
smoke_albedo = 0.3 0.28 0.26
seed = 7

[emitter]
name = torch
position = -3.9 2.02 -3.7
size = 0.7 1.4 0.7
burner_radius = 0.06
burn_rate = 4
soot_absorption = 14
smoke_yield = 0.2
seed = 3
"""

if __name__ == "__main__":
    main()
