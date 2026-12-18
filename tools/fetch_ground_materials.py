"""Complete the forest pack's ground / bark materials from Poly Haven (CC0).

The pack (assets/polyhaven_forest/05_Ground_and_Bark_Materials) shipped only the OpenGL normal map
of each material. This fetches the rest of each set at the pack's resolution: diffuse (albedo),
ARM (R = AO, G = roughness, B = metallic, the glTF convention the pack's models use) and
displacement, verifies size and MD5 against the Poly Haven API, and records the files in the
pack's manifest.json (a backup is kept as manifest.before_ground_fetch.json).

Usage: python -I tools/fetch_ground_materials.py [--maps Diffuse,arm,Displacement] [--res 4k]
Already present and verified files are skipped, so it can be re-run after an interruption.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK = os.path.join(ROOT, "assets", "polyhaven_forest")
CATEGORY = "05_Ground_and_Bark_Materials"
USER_AGENT = "were-engine-asset-fetch/1.0"


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, size, md5):
    if os.path.exists(path) and os.path.getsize(path) == size and md5_of(path) == md5:
        return "present"
    tmp = path + ".part"
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            if os.path.getsize(tmp) == size and md5_of(tmp) == md5:
                os.replace(tmp, path)
                return "downloaded"
            print(f"    checksum mismatch on attempt {attempt + 1}")
        except OSError as error:
            print(f"    attempt {attempt + 1} failed: {error}")
        time.sleep(2.0 * (attempt + 1))
    if os.path.exists(tmp):
        os.remove(tmp)
    raise SystemExit(f"could not download {url}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", default="Diffuse,arm,Displacement")
    parser.add_argument("--res", default="4k")
    a = parser.parse_args()
    maps = a.maps.split(",")

    manifest_path = os.path.join(PACK, "manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    backup = os.path.join(PACK, "manifest.before_ground_fetch.json")
    if not os.path.exists(backup):
        shutil.copy2(manifest_path, backup)

    materials = [x for x in manifest["assets"] if x.get("category") == CATEGORY]
    print(f"{len(materials)} materials, maps {maps} at {a.res}")
    added_bytes = 0
    for asset in materials:
        asset_id = asset["id"]
        files = json.loads(get(f"https://api.polyhaven.com/files/{asset_id}"))
        known = {entry["path"] for entry in asset["files"]}
        for map_name in maps:
            entry = files.get(map_name, {}).get(a.res, {}).get("jpg")
            if entry is None:
                print(f"  {asset_id}: no {map_name} at {a.res} (not published)")
                continue
            name = entry["url"].rsplit("/", 1)[1]
            rel = f"{CATEGORY}/{asset_id}/{name}"
            state = download(entry["url"], os.path.join(PACK, rel.replace("/", os.sep)), entry["size"], entry["md5"])
            if state == "downloaded":
                added_bytes += entry["size"]
            print(f"  {asset_id}: {name} {entry['size'] / 1e6:.1f} MB {state}")
            if rel not in known:
                asset["files"].append({"path": rel, "url": entry["url"], "size": entry["size"], "md5": entry["md5"]})
                manifest["total_bytes"] = manifest.get("total_bytes", 0) + entry["size"]
        with open(manifest_path, "w", encoding="utf-8") as f:  # after each material: resumable
            json.dump(manifest, f, indent=2)
        time.sleep(0.5)  # polite to the API
    print(f"done: {added_bytes / 1e6:.0f} MB downloaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
