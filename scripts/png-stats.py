#!/usr/bin/env python3
"""Quick checks on headless screenshots without any image library.

    png-stats.py mean SHOT.png [SHOT2.png ...]
        Mean brightness (sum of r, g, b, so 0..765) of the whole image and of
        its bottom-right quarter, for comparing lighting between runs.

    png-stats.py specks [--threshold N] SHOT.png [SHOT2.png ...]
        Isolated pixels whose brightness differs from all eight neighbours by
        more than the threshold (default 60). Cracks between quads, shadow
        ray leaks and similar single-pixel artifacts show up here; close-up
        voxel edges do not, distant sub-pixel voxels do, so compare views
        with the same framing.

Reads 8-bit RGB and RGBA PNGs, which is what the app writes.
"""

import struct
import sys
import zlib


def read_png(path):
    data = open(path, "rb").read()
    pos, idat = 8, b""
    width = height = bpp = None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color = struct.unpack(">IIBB", chunk[:10])
            if depth != 8 or color not in (2, 6):
                sys.exit(f"{path}: only 8-bit RGB/RGBA PNGs are supported")
            bpp = 3 if color == 2 else 4
        elif kind == b"IDAT":
            idat += chunk
    raw = zlib.decompress(idat)
    stride = width * bpp
    rows, prev, pos = [], bytearray(stride), 0
    for _ in range(height):
        filt = raw[pos]
        line = bytearray(raw[pos + 1 : pos + 1 + stride])
        pos += 1 + stride
        if filt == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif filt == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif filt == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + (left + prev[i]) // 2) & 255
        elif filt == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 255
        rows.append(bytes(line))
        prev = line
    return width, height, bpp, rows


def brightness(rows, bpp, x, y):
    row = rows[y]
    return row[x * bpp] + row[x * bpp + 1] + row[x * bpp + 2]


def mean(width, height, bpp, rows, x0, y0, x1, y1):
    total = count = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            total += brightness(rows, bpp, x, y)
            count += 1
    return total / max(count, 1)


def specks(width, height, bpp, rows, threshold):
    found = []
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            centre = brightness(rows, bpp, x, y)
            neighbours = [
                brightness(rows, bpp, x + dx, y + dy)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if dx or dy
            ]
            if centre - max(neighbours) > threshold:
                found.append((x, y, "bright", centre, max(neighbours)))
            elif min(neighbours) - centre > threshold:
                found.append((x, y, "dark", centre, min(neighbours)))
    return found


def main(argv):
    if len(argv) < 3 or argv[1] not in ("mean", "specks"):
        sys.exit(__doc__)
    command, args = argv[1], argv[2:]
    threshold = 60
    if args and args[0] == "--threshold":
        threshold = int(args[1])
        args = args[2:]
    for path in args:
        width, height, bpp, rows = read_png(path)
        if command == "mean":
            whole = mean(width, height, bpp, rows, 0, 0, width, height)
            corner = mean(
                width, height, bpp, rows, width * 3 // 4, height * 3 // 4, width, height
            )
            print(f"{path}: mean {whole:.1f}, bottom-right quarter {corner:.1f}")
        else:
            found = specks(width, height, bpp, rows, threshold)
            print(f"{path}: {len(found)} specks")
            for x, y, kind, centre, neighbour in found[:20]:
                print(f"  ({x}, {y}) {kind} {centre} vs {neighbour}")


if __name__ == "__main__":
    main(sys.argv)
