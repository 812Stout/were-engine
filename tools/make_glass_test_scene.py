"""Generates assets/test_scenes/glass_test: a glTF 2.0 scene for the transmission tests (--glass-test).

Layout (metres, +Y up, camera at (0, 1.7, 4) looking down -Z):
  ground          white diffuse plane, 30 x 30 m
  backdrop        vertical wall at z = -4 with black / white stripes (0.25 m)
  clear pane      thin glass, KHR_materials_transmission 1, KHR_materials_ior 1.5, centred x = -2.2
  frosted pane    the same, roughness 0.6, centred x = 0
  tinted slab     closed box 0.1 m thick, KHR_materials_volume (attenuation colour 0.25 0.6 0.95 at
                  0.1 m), centred x = 2.2
  shadow panes    1.6 x 1.6 m at y = 2.4: thin clear glass at x 1.0..2.6, opaque grey at x -2.6..-1.0
                  (their shadows on the ground: what the sun brings through glass vs nothing)

glass_test_reference.gltf is the same scene without the three vertical panes (the reference for
the transmission measurements). Only the standard library: the PNG is written with zlib.
"""
import json
import math
import os
import struct
import zlib

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "test_scenes", "glass_test")


def png(path, width, height, pixel):
    rows = b"".join(b"\x00" + bytes(c for x in range(width) for c in pixel(x, y)) for y in range(height))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


class Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors, self.meshes, self.nodes = [], [], [], []

    def _view(self, data, target):
        while len(self.bin) % 4:
            self.bin.append(0)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data), "target": target})
        self.bin += data
        return len(self.views) - 1

    def _accessor(self, values, kind, count_per, component=5126, target=34962, minmax=False):
        fmt = "<" + ("f" if component == 5126 else "I") * len(values)
        view = self._view(struct.pack(fmt, *values), target)
        acc = {"bufferView": view, "componentType": component, "count": len(values) // count_per, "type": kind}
        if minmax:
            acc["min"] = [min(values[i::3]) for i in range(3)]
            acc["max"] = [max(values[i::3]) for i in range(3)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def mesh(self, quads, material):
        """quads: list of (corner, edge_u, edge_v, uv_scale) - each a rectangle with outward normal u x v."""
        pos, nrm, uv, idx = [], [], [], []
        for corner, eu, ev, (su, sv) in quads:
            n = [eu[1] * ev[2] - eu[2] * ev[1], eu[2] * ev[0] - eu[0] * ev[2], eu[0] * ev[1] - eu[1] * ev[0]]
            ln = math.sqrt(sum(c * c for c in n))
            n = [c / ln for c in n]
            base = len(pos) // 3
            for (a, b) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                pos += [corner[i] + a * eu[i] + b * ev[i] for i in range(3)]
                nrm += n
                uv += [a * su, (1 - b) * sv]
            idx += [base, base + 1, base + 2, base, base + 2, base + 3]
        prim = {"attributes": {"POSITION": self._accessor(pos, "VEC3", 3, minmax=True),
                               "NORMAL": self._accessor(nrm, "VEC3", 3),
                               "TEXCOORD_0": self._accessor(uv, "VEC2", 2)},
                "indices": self._accessor(idx, "SCALAR", 1, component=5125, target=34963),
                "material": material}
        self.meshes.append({"primitives": [prim]})
        self.nodes.append({"mesh": len(self.meshes) - 1})


def box(cx, cy, cz, sx, sy, sz):
    x0, y0, z0 = cx - sx / 2, cy - sy / 2, cz - sz / 2
    return [
        ((x0, y0, z0 + sz), (sx, 0, 0), (0, sy, 0), (1, 1)),   # +z
        ((x0 + sx, y0, z0), (-sx, 0, 0), (0, sy, 0), (1, 1)),  # -z
        ((x0, y0, z0), (0, 0, sz), (0, sy, 0), (1, 1)),        # -x
        ((x0 + sx, y0, z0 + sz), (0, 0, -sz), (0, sy, 0), (1, 1)),  # +x
        ((x0, y0 + sy, z0 + sz), (sx, 0, 0), (0, 0, -sz), (1, 1)),  # +y
        ((x0, y0, z0), (sx, 0, 0), (0, 0, sz), (1, 1)),        # -y
    ]


def write(name, with_panes):
    os.makedirs(OUT, exist_ok=True)
    png(os.path.join(OUT, "stripes.png"), 64, 4, lambda x, y: (230, 230, 230) if (x // 8) % 2 == 0 else (15, 15, 15))
    b = Builder()
    glass = {"KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": 1.5}}
    materials = [
        {"name": "ground", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1], "metallicFactor": 0, "roughnessFactor": 0.9}},
        {"name": "backdrop_stripes", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.9}},
        {"name": "glass_clear", "doubleSided": True, "extensions": glass,
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.0}},
        {"name": "glass_frosted", "doubleSided": True, "extensions": glass,
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.6}},
        {"name": "glass_tinted_volume", "extensions": dict(glass, KHR_materials_volume={
            "thicknessFactor": 0.1, "attenuationColor": [0.25, 0.6, 0.95], "attenuationDistance": 0.1}),
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.0}},
        {"name": "opaque_grey", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1], "metallicFactor": 0, "roughnessFactor": 0.8}},
    ]
    b.mesh([((-15, 0, 15), (30, 0, 0), (0, 0, -30), (1, 1))], 0)                     # ground (normal +y)
    b.mesh([((-6, 0, -4), (12, 0, 0), (0, 4, 0), (12 / 0.5, 1))], 1)                 # backdrop, stripes 0.25 m
    if with_panes:
        b.mesh([((-2.9, 1.0, -2), (1.4, 0, 0), (0, 1.4, 0), (1, 1))], 2)             # clear pane
        b.mesh([((-0.7, 1.0, -2), (1.4, 0, 0), (0, 1.4, 0), (1, 1))], 3)             # frosted pane
        b.mesh(box(2.2, 1.7, -2, 1.4, 1.4, 0.1), 4)                                  # tinted slab (closed)
    b.mesh([((1.0, 2.4, 2.4), (1.6, 0, 0), (0, 0, -1.6), (1, 1))], 2)                # glass shadow pane
    b.mesh(box(-1.8, 2.4, 1.6, 1.6, 0.05, 1.6), 5)                                   # opaque shadow slab
    gltf = {
        "asset": {"version": "2.0", "generator": "make_glass_test_scene.py"},
        "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_ior", "KHR_materials_volume"],
        "scene": 0, "scenes": [{"nodes": list(range(len(b.nodes)))}], "nodes": b.nodes, "meshes": b.meshes,
        "materials": materials, "textures": [{"source": 0, "sampler": 0}], "images": [{"uri": "stripes.png"}],
        "samplers": [{"magFilter": 9728, "minFilter": 9986}],
        "buffers": [{"uri": name + ".bin", "byteLength": len(b.bin)}], "bufferViews": b.views, "accessors": b.accessors,
    }
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(b.bin)
    with open(os.path.join(OUT, name + ".gltf"), "w") as f:
        json.dump(gltf, f, indent=1)
    print("written", os.path.join(OUT, name + ".gltf"))


def main():
    write("glass_test", True)
    # The same scene without the three vertical panes: the reference the test compares the same
    # pixels against (identical lighting otherwise).
    write("glass_test_reference", False)


if __name__ == "__main__":
    main()
