#!/usr/bin/env python3
"""Write a small MagicaVoxel test scene with a glass window.

A 4 x 2 x 4 m room (0.1 m voxels) whose +Z wall has a 2 x 1 m pane of
`_glass` material. At noon (`--time 12`) the sun comes from +Z, so a camera
inside sees a sun patch on the floor when glass is see-through and none with
`--no-glass`:

  python3 -I scripts/make-glass-room.py            # writes assets/scenes/glass-room.vox
  target/release/microvox-example --headless --scene scenes/glass-room.vox --time 12
  python3 -I scripts/microvox-ctl.py camera 0.6 1.2 0.4 --look-at 2.0 0.2 3.2
"""

import os
import struct
import sys

# MagicaVoxel is Z-up: vox (x, y, z) becomes Bevy (x, z, -y), so the wall
# at vox y = 0 is the room's +Z wall.
SX, SY, SZ = 40, 40, 20
WALL, DARK, GLASS, FLOOR = 0, 1, 2, 3


def chunk(tag, content, children=b""):
    return tag + struct.pack("<ii", len(content), len(children)) + content + children


def dict_bytes(entries):
    out = struct.pack("<i", len(entries))
    for key, value in entries.items():
        out += struct.pack("<i", len(key)) + key.encode()
        out += struct.pack("<i", len(value)) + value.encode()
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "assets/scenes/glass-room.vox"
    voxels = []
    for x in range(SX):
        for y in range(SY):
            for z in range(SZ):
                if not (x in (0, SX - 1) or y in (0, SY - 1) or z in (0, SZ - 1)):
                    continue
                if y == 0 and 10 <= x < 30 and 5 <= z < 15:
                    index = GLASS
                elif z == 0:
                    index = FLOOR
                else:
                    index = WALL
                voxels.append((x, y, z, index + 1))
    size = chunk(b"SIZE", struct.pack("<iii", SX, SY, SZ))
    xyzi = chunk(
        b"XYZI",
        struct.pack("<i", len(voxels)) + b"".join(struct.pack("<BBBB", *v) for v in voxels),
    )
    palette = [(200, 200, 200, 255), (150, 30, 30, 255), (230, 240, 255, 255), (180, 180, 170, 255)]
    palette += [(0, 0, 0, 255)] * (256 - len(palette))
    rgba = chunk(b"RGBA", b"".join(struct.pack("<BBBB", *c) for c in palette))
    glass = {"_type": "_glass", "_alpha": "0.85", "_trans": "0.85", "_weight": "1"}
    matl = chunk(b"MATL", struct.pack("<i", GLASS + 1) + dict_bytes(glass))
    data = b"VOX " + struct.pack("<i", 150) + chunk(b"MAIN", b"", size + xyzi + rgba + matl)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    print(f"wrote {path}: {len(voxels)} voxels")


if __name__ == "__main__":
    main()
