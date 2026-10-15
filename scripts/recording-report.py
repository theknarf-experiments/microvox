#!/usr/bin/env python3
"""Summarise a recording (from F9 in the example, `microvox-ctl.py record`
or `replay`): per-frame mean brightness, the share of pixels that jump
between consecutive frames, the camera path, and a contact sheet PNG of
every frame so the sequence can be looked at in one image.

Usage:
  recording-report.py DIR [--sheet OUT.png] [--cols N] [--scale N] [--jump T]

Pure Python (no PIL): frames are downscaled by --scale (default 8) for the
metrics and the sheet. A frame whose mean brightness moves more than 15%
from the previous one is flagged FLASH; the per-pixel jump share counts
downscaled pixels whose summed RGB moved more than --jump (default 60 of
765, i.e. 20/255 per channel). With a moving camera, pixel jumps include
the motion itself; the mean brightness and the sheet are what to read.
"""

import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import zlib


def load(path):
    data = open(path, "rb").read()
    pos, idat, w, h, ct = 8, b"", 0, 0, 6
    while pos < len(data):
        n = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + n]
        if kind == b"IHDR":
            w, h, _bd, ct = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    bpp = 4 if ct == 6 else 3
    stride = w * bpp
    rows, prev, i = [], bytearray(stride), 0
    for _ in range(h):
        f = raw[i]
        i += 1
        line = bytearray(raw[i : i + stride])
        i += stride
        if f == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 255
        elif f == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif f == 3:
            for x in range(stride):
                line[x] = (line[x] + ((line[x - bpp] if x >= bpp else 0) + prev[x]) // 2) & 255
        elif f == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                q = a + b - c
                pa, pb, pc = abs(q - a), abs(q - b), abs(q - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(line)
        prev = line
    return w, h, bpp, rows


def load_header(path):
    """(width, height) from the PNG header."""
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def downscale(w, h, bpp, rows, factor):
    W, H = w // factor, h // factor
    out = []
    for Y in range(H):
        r = bytearray(W * 3)
        for X in range(W):
            for k in range(3):
                s = 0
                for yy in range(factor):
                    row = rows[Y * factor + yy]
                    for xx in range(factor):
                        s += row[(X * factor + xx) * bpp + k]
                r[X * 3 + k] = s // (factor * factor)
        out.append(r)
    return W, H, out


def save_png(path, W, H, rows):
    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("--sheet", help="contact sheet PNG (default DIR/sheet.png)")
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--scale", type=int, default=8)
    parser.add_argument("--jump", type=int, default=60)
    args = parser.parse_args()
    files = sorted(glob.glob(os.path.join(args.dir, "f*.png")))
    if not files:
        raise SystemExit(f"no frames in {args.dir}")
    # Decoding full frames in pure Python is slow; on macOS let `sips`
    # shrink them first and decode the thumbnails instead.
    thumb_dir = os.path.join(args.dir, ".thumbs")
    thumbed = False
    if shutil.which("sips"):
        os.makedirs(thumb_dir, exist_ok=True)
        probe = load_header(files[0])
        target = max(1, probe[0] // args.scale)
        done = subprocess.run(
            ["sips", "-Z", str(target), *files, "--out", thumb_dir],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        thumbed = done.returncode == 0
    meta = {}
    meta_path = os.path.join(args.dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = {frame["index"]: frame for frame in json.load(f).get("frames", [])}
    thumbs, prev, prev_mean = [], None, None
    print(f"{'frame':>6} {'t':>6} {'mean':>6} {'jump%':>6} {'up%':>5} {'down%':>5}  position / look at")
    for path in files:
        index = int(os.path.basename(path)[1:5])
        thumb = os.path.join(thumb_dir, os.path.basename(path))
        if thumbed and os.path.exists(thumb):
            W, H, bpp, rows = load(thumb)
            t = [bytearray(r[x * bpp + k] for x in range(W) for k in range(3)) for r in rows]
        else:
            w, h, bpp, rows = load(path)
            W, H, t = downscale(w, h, bpp, rows, args.scale)
        thumbs.append(t)
        mean = sum(sum(r) for r in t) / (W * H * 3)
        jump = up = down = 0
        if prev is not None:
            for y in range(H):
                a, b = t[y], prev[y]
                for x in range(W):
                    d = (a[x * 3] + a[x * 3 + 1] + a[x * 3 + 2]) - (b[x * 3] + b[x * 3 + 1] + b[x * 3 + 2])
                    if d > args.jump:
                        jump += 1
                        up += 1
                    elif d < -args.jump:
                        jump += 1
                        down += 1
        n = W * H
        flag = ""
        if prev_mean is not None and prev_mean > 1 and abs(mean - prev_mean) / prev_mean > 0.15:
            flag = "  FLASH"
        frame = meta.get(index, {})
        pose = ""
        if frame:
            p = frame["position"]
            l = frame["look_at"]
            pose = f"({p[0]:.1f},{p[1]:.1f},{p[2]:.1f}) -> ({l[0]:.1f},{l[1]:.1f},{l[2]:.1f}) {frame.get('frame_time_ms') or 0:.1f} ms"
        print(f"{index:6d} {frame.get('time', 0):6.2f} {mean:6.1f} {100 * jump / n:6.1f} {100 * up / n:5.1f} {100 * down / n:5.1f}  {pose}{flag}")
        prev, prev_mean = t, mean
    cols = max(1, args.cols)
    rows_n = (len(thumbs) + cols - 1) // cols
    SW, SH = W * cols, H * rows_n
    sheet = [bytearray(SW * 3) for _ in range(SH)]
    for i, t in enumerate(thumbs):
        cx, cy = (i % cols) * W, (i // cols) * H
        for y in range(H):
            sheet[cy + y][cx * 3 : (cx + W) * 3] = t[y]
    out = args.sheet or os.path.join(args.dir, "sheet.png")
    save_png(out, SW, SH, sheet)
    print(f"sheet: {out} ({SW}x{SH}, {len(thumbs)} frames, {cols} per row)")


if __name__ == "__main__":
    main()
