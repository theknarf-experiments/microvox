#!/usr/bin/env python3
"""Measure headless frame rates of the example at fixed camera positions.

Usage:
  bench.py [--binary target/release/microvox-example] [--port N] [--samples 5]
           [--app-args "--no-occlusion --no-shadows"]
           SCENE POS LOOK_AT [POS LOOK_AT ...]

POS and LOOK_AT are "x,y,z" triples. Example:
  bench.py sponza 8,1.6,9.2 28,3.5,9.2 15,7,9.2 2,2.5,9.2
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


def rpc(port, method, params=None):
    body = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        body["params"] = params
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        reply = json.load(resp)
    if "error" in reply:
        raise SystemExit(f"{method}: {reply['error']}")
    return reply.get("result")


def wait_ready(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status = rpc(port, "microvox/status")
            if status["volumes"] > 0 and status["ready_volumes"] == status["volumes"]:
                return status
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise SystemExit("timed out waiting for the scene to load")


def triple(s):
    parts = [float(v) for v in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected x,y,z, got {s!r}")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default="target/release/microvox-example")
    parser.add_argument("--port", type=int, default=15702)
    parser.add_argument("--samples", type=int, default=5, help="status samples per position (0.5 s apart)")
    parser.add_argument("--settle", type=float, default=1.5, help="seconds to wait after moving the camera")
    parser.add_argument("--app-args", default="", help="extra arguments passed to the example")
    parser.add_argument("--timings", action="store_true", help="print per-pass GPU timings at each position")
    parser.add_argument("scene")
    parser.add_argument("views", type=triple, nargs="+", help="POS LOOK_AT pairs")
    args = parser.parse_args()
    if len(args.views) % 2:
        parser.error("views must be POS LOOK_AT pairs")

    env = dict(os.environ, RUST_LOG=os.environ.get("RUST_LOG", "warn"))
    proc = subprocess.Popen(
        [args.binary, "--headless", "--scene", args.scene, *args.app_args.split()],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    try:
        status = wait_ready(args.port, 300)
        print(f"{args.scene} {args.app_args}: {status['chunks']} chunks, {status['faces']} faces")
        print(f"{'position':>18} {'look at':>18} {'fps':>8} {'frame ms':>9}")
        for pos, look in zip(args.views[::2], args.views[1::2]):
            rpc(args.port, "microvox/camera", {"position": pos, "look_at": look})
            time.sleep(args.settle)
            fps, ms = [], []
            for _ in range(args.samples):
                s = rpc(args.port, "microvox/status")
                if "fps" in s:
                    fps.append(s["fps"])
                    ms.append(s["frame_time_ms"])
                time.sleep(0.5)
            fmt = lambda v: ",".join(f"{x:g}" for x in v)
            if fps:
                print(f"{fmt(pos):>18} {fmt(look):>18} {sum(fps)/len(fps):8.1f} {sum(ms)/len(ms):9.2f}")
            else:
                print(f"{fmt(pos):>18} {fmt(look):>18} {'n/a':>8}")
            if args.timings:
                gpu = rpc(args.port, "microvox/status").get("gpu_ms", {})
                total = sum(gpu.values())
                for name, value in sorted(gpu.items(), key=lambda kv: -kv[1]):
                    if value >= 0.05:
                        print(f"{'':>8}{name:<44}{value:7.2f} ms")
                print(f"{'':>8}{'sum of timed passes':<44}{total:7.2f} ms")
        try:
            rpc(args.port, "microvox/exit")
        except Exception:
            pass
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    main()
