#!/usr/bin/env python3
"""Judge the renderer the way a moving player sees it.

Runs the example headlessly through camera moves that reveal unseen
geometry (a 180-degree snap, a 90-degree turn, a walk along the street),
at night and by day, each from a cold light cache, and compares what the
player sees on arrival with the same view a few seconds later. A fixed
renderer shows the same image on arrival as after settling, and nothing
changes while the camera holds still.

Usage:
  motion-check.py [--binary target/release/microvox-example] [--out DIR]
                  [--resolution 2560x1440] [--only night|day] [--scenario NAME]

Per scenario it writes `<out>/<time>-<scenario>/` with the arrival frames
(`arrive.png`, `after-0.3s.png`, `after-1s.png`), the settled frame
(`settled.png`), a 10 fps recording of the move (`rec/`, with a contact
sheet `rec/sheet.png` and `rec/report.txt`), and prints one line per
scenario with:

  reveal%   pixels (of a 320 px thumbnail) that differ by more than
            20/255 per channel between the arrival frame and the settled
            frame: the pump a player sees after the move. Pass: < 3%.
  bright%   mean brightness of the arrival frame relative to settled.
            Pass: within 6%.
  hold%     largest share of pixels that jump between consecutive frames
            while the camera holds still after the move. Pass: < 1%.
  moving%   mean share of pixels that jump between consecutive recording
            frames during the move (motion itself counts; informational).

Exit status 1 when any scenario fails. Thumbnails come from `sips`
(macOS); elsewhere the pure-Python decoder is used and is slow.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
report = importlib.import_module("recording-report")

PORT = 15702

# Bistro poses. "snap" turns from the lit terrace to the street behind it
# at once, "turn" sweeps a quarter circle in two seconds, "flick" swings
# a quarter circle in a third of a second like a mouse flick, "walk" moves
# 10 m down the long street.
SCENARIOS = {
    "snap": {
        "settle": ((40, 8, 66), (42, 8.5, 59)),
        "moves": [((40, 8, 66), (33, 8.5, 68))],
        "duration": 0.0,
    },
    "turn": {
        "settle": ((40, 8, 66), (33, 8.5, 68)),
        "moves": [((40, 8, 66), (45, 8.2, 72))],
        "duration": 2.0,
    },
    "flick": {
        "settle": ((82, 6.4, 88), (62, 7, 70)),
        "moves": [((82, 6.4, 88), (96, 7, 76))],
        "duration": 0.3,
    },
    "walk": {
        "settle": ((82, 6.4, 88), (62, 7, 70)),
        "moves": [((72, 6.6, 79), (62, 7, 70))],
        "duration": 3.0,
    },
}

THRESHOLDS = {"reveal": 3.0, "bright": 6.0, "hold": 1.0}


def rpc(method, params=None, timeout=10):
    body = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        body["params"] = params
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        reply = json.load(resp)
    if "error" in reply:
        raise SystemExit(f"{method}: {reply['error']}")
    return reply.get("result")


def wait_ready(timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status = rpc("microvox/status")
            if status["volumes"] > 0 and status["ready_volumes"] == status["volumes"]:
                return status
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError, SystemExit):
            pass
        time.sleep(0.25)
    raise SystemExit("timed out waiting for the scene")


def camera(position, look_at):
    rpc("microvox/camera", {"position": list(position), "look_at": list(look_at)})


def shot(path):
    path = os.path.abspath(path)
    if os.path.exists(path):
        os.remove(path)
    rpc("microvox/screenshot", {"path": path})
    return path


def wait_files(paths, timeout=15):
    """Waits for the screenshots; one that never lands (Bevy skips a
    second capture of the same target in a frame) is requested again."""
    for path in paths:
        deadline = time.time() + timeout
        retried = False
        while not os.path.exists(path):
            if time.time() > deadline:
                if retried:
                    raise SystemExit(f"timed out waiting for {path}")
                shot(path)
                retried = True
                deadline = time.time() + timeout
            time.sleep(0.05)


def thumbs(paths, out_dir, width=320):
    """Downscaled RGB rows per image, via sips when available."""
    os.makedirs(out_dir, exist_ok=True)
    if shutil.which("sips"):
        subprocess.run(
            ["sips", "-Z", str(width), *paths, "--out", out_dir],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    result = []
    for path in paths:
        thumb = os.path.join(out_dir, os.path.basename(path))
        if os.path.exists(thumb):
            W, H, bpp, rows = report.load(thumb)
            result.append((W, H, [bytearray(r[x * bpp + k] for x in range(W) for k in range(3)) for r in rows]))
        else:
            w, h, bpp, rows = report.load(path)
            result.append(report.downscale(w, h, bpp, rows, max(1, w // width)))
    return result


def mean_brightness(t):
    W, H, rows = t
    return sum(sum(r) for r in rows) / (W * H * 3)


def jump_share(a, b, threshold=60):
    W, H, ra = a
    _, _, rb = b
    jumped = 0
    for y in range(H):
        p, q = ra[y], rb[y]
        for x in range(W):
            d = (p[x * 3] + p[x * 3 + 1] + p[x * 3 + 2]) - (q[x * 3] + q[x * 3 + 1] + q[x * 3 + 2])
            if d > threshold or d < -threshold:
                jumped += 1
    return 100.0 * jumped / (W * H)


def run_scenario(name, spec, out):
    os.makedirs(out, exist_ok=True)
    settle_pos, settle_look = spec["settle"]
    camera(settle_pos, settle_look)
    time.sleep(4.0)
    rec_dir = os.path.join(out, "rec")
    shutil.rmtree(rec_dir, ignore_errors=True)
    rpc("microvox/record", {"action": "start", "dir": os.path.abspath(rec_dir)})
    time.sleep(0.5)
    # The move: interpolate pose over the duration, like a player.
    start_pos, start_look = settle_pos, settle_look
    (end_pos, end_look) = spec["moves"][-1]
    steps = max(1, int(spec["duration"] * 20))
    for i in range(1, steps + 1):
        t = i / steps
        pos = [a + (b - a) * t for a, b in zip(start_pos, end_pos)]
        look = [a + (b - a) * t for a, b in zip(start_look, end_look)]
        camera(pos, look)
        if i < steps:
            time.sleep(spec["duration"] / steps)
    shots = [shot(os.path.join(out, "arrive.png"))]
    time.sleep(0.3)
    shots.append(shot(os.path.join(out, "after-0.3s.png")))
    time.sleep(0.7)
    shots.append(shot(os.path.join(out, "after-1s.png")))
    time.sleep(2.5)
    rpc("microvox/record", {"action": "stop"})
    time.sleep(0.5)
    shots.append(shot(os.path.join(out, "settled.png")))
    wait_files(shots, 60)
    time.sleep(1.0)
    # Metrics.
    t = thumbs(shots, os.path.join(out, ".thumbs"))
    settled = t[-1]
    reveal = jump_share(t[0], settled)
    bright = 100.0 * mean_brightness(t[0]) / max(mean_brightness(settled), 1e-3)
    # Hold stability from the recording's frames after the move ended.
    rec_frames = sorted(
        os.path.join(rec_dir, f) for f in os.listdir(rec_dir) if f.startswith("f") and f.endswith(".png")
    )
    hold = moving = 0.0
    if len(rec_frames) > 3:
        rt = thumbs(rec_frames, os.path.join(rec_dir, ".thumbs"))
        with open(os.path.join(rec_dir, "meta.json")) as f:
            meta = json.load(f)
        # A frame holds when its pose equals the previous frame's and the
        # move's end pose; it moves when its pose changed.
        def pose(i):
            f = meta["frames"][min(i, len(meta["frames"]) - 1)]
            return tuple(round(v, 2) for v in f["position"] + f["look_at"])

        final = tuple(round(v, 2) for v in list(end_pos) + list(end_look))
        hold_jumps, move_jumps = [], []
        for i in range(1, len(rt)):
            j = jump_share(rt[i - 1], rt[i])
            if pose(i) == pose(i - 1) == final:
                hold_jumps.append(j)
            elif pose(i) != pose(i - 1):
                move_jumps.append(j)
        hold = max(hold_jumps) if hold_jumps else 0.0
        moving = sum(move_jumps) / len(move_jumps) if move_jumps else 0.0
        subprocess.run(
            [sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "recording-report.py"), rec_dir, "--cols", "8"],
            stdout=open(os.path.join(rec_dir, "report.txt"), "w"),
            stderr=subprocess.DEVNULL,
        )
    return {"reveal": reveal, "bright": bright, "hold": hold, "moving": moving}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default="target/release/microvox-example")
    parser.add_argument("--out", default="motion-check")
    parser.add_argument("--resolution", default="2560x1440")
    parser.add_argument("--scene", default="bistro")
    parser.add_argument("--only", choices=["night", "day"])
    parser.add_argument("--scenario", action="append", help="run only these scenarios (repeatable)")
    parser.add_argument("--app-args", default="", help="extra arguments for the example")
    args = parser.parse_args()
    times = [("night", "--night"), ("day", "--time 12")]
    if args.only:
        times = [t for t in times if t[0] == args.only]
    scenarios = {k: v for k, v in SCENARIOS.items() if not args.scenario or k in args.scenario}
    results = {}
    failed = False
    env = dict(os.environ, RUST_LOG=os.environ.get("RUST_LOG", "warn"))
    for label, time_arg in times:
        subprocess.run(["pkill", "-f", os.path.basename(args.binary)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, f"{label}-log.txt"), "w")
        proc = subprocess.Popen(
            [args.binary, "--headless", "--scene", args.scene, "--resolution", args.resolution, *time_arg.split(), *args.app_args.split()],
            stdout=log,
            stderr=log,
            env=env,
        )
        try:
            wait_ready(300)
            time.sleep(1)
            for name, spec in scenarios.items():
                out = os.path.join(args.out, f"{label}-{name}")
                results[f"{label}-{name}"] = run_scenario(name, spec, out)
            try:
                rpc("microvox/exit")
            except Exception:
                pass
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
        log.close()
        with open(os.path.join(args.out, f"{label}-log.txt")) as f:
            errors = [line for line in f if "ERROR" in line]
        if errors:
            print(f"{label}: {len(errors)} errors in the app log, first: {errors[0].strip()[:160]}")
            failed = True
    print(f"{'scenario':<12} {'reveal%':>8} {'bright%':>8} {'hold%':>7} {'moving%':>8}  verdict")
    for key, r in results.items():
        bad = []
        if r["reveal"] >= THRESHOLDS["reveal"]:
            bad.append("reveal")
        if abs(r["bright"] - 100.0) >= THRESHOLDS["bright"]:
            bad.append("bright")
        if r["hold"] >= THRESHOLDS["hold"]:
            bad.append("hold")
        verdict = "PASS" if not bad else "FAIL " + ",".join(bad)
        failed = failed or bool(bad)
        print(f"{key:<12} {r['reveal']:8.2f} {r['bright']:8.1f} {r['hold']:7.2f} {r['moving']:8.1f}  {verdict}")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("FAIL" if failed else "PASS", f"(details in {args.out})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
