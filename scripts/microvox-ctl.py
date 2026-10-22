#!/usr/bin/env python3
"""Drive a running microvox app over the Bevy Remote Protocol.

Usage:
  microvox-ctl.py [--port N] status
  microvox-ctl.py [--port N] wait [--timeout S]          wait until all volumes are ready
  microvox-ctl.py [--port N] camera X Y Z [--look-at X Y Z]
  microvox-ctl.py [--port N] screenshot PATH [--timeout S]
  microvox-ctl.py [--port N] destruct [--radius M] [--range M]
                                                         carve where the camera aims
  microvox-ctl.py [--port N] fly X Y Z --to X Y Z --look-at X Y Z [--seconds S] [--steps N] [--shot PATH]
                                                         move the camera like a player and screenshot on arrival
  microvox-ctl.py [--port N] clouds [--on|--off] [--coverage C] [--wind X Z] [--offset X Y Z]
                                                         change the cloud layer; --wind 0 0 with an --offset
                                                         freezes it for reproducible shots
  microvox-ctl.py [--port N] record start [--dir DIR] | record stop
                                                         record frames + camera path (see recording-report.py)
  microvox-ctl.py [--port N] replay RECORDING --out DIR   drive the camera along a recording's meta.json,
                                                         capturing the same frames headlessly
  microvox-ctl.py [--port N] exit
  microvox-ctl.py [--port N] rpc METHOD [JSON_PARAMS]     raw request, e.g. world.query
"""

import argparse
import json
import os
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
    while True:
        try:
            status = rpc(port, "microvox/status")
            if status["volumes"] > 0 and status["ready_volumes"] == status["volumes"]:
                return status
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            status = None
        if time.time() > deadline:
            raise SystemExit(f"timed out waiting for volumes; last status: {status}")
        time.sleep(0.25)


def wait_file(path, timeout):
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            raise SystemExit(f"timed out waiting for {path}")
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=15702)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    p = sub.add_parser("wait")
    p.add_argument("--timeout", type=float, default=60)
    p = sub.add_parser("camera")
    p.add_argument("position", type=float, nargs=3)
    p.add_argument("--look-at", type=float, nargs=3)
    p = sub.add_parser("fly")
    p.add_argument("start", type=float, nargs=3)
    p.add_argument("--to", type=float, nargs=3, required=True)
    p.add_argument("--look-at", type=float, nargs=3, required=True)
    p.add_argument("--seconds", type=float, default=3.0, help="flight time")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--shot", help="screenshot taken the frame the camera arrives, no settling")
    p.add_argument("--timeout", type=float, default=30)
    p = sub.add_parser("screenshot")
    p.add_argument("path")
    p.add_argument("--timeout", type=float, default=30)
    p = sub.add_parser("clouds")
    switch = p.add_mutually_exclusive_group()
    switch.add_argument("--on", dest="enabled", action="store_const", const=True)
    switch.add_argument("--off", dest="enabled", action="store_const", const=False)
    p.add_argument("--coverage", type=float)
    p.add_argument("--wind", type=float, nargs=2)
    p.add_argument("--offset", type=float, nargs=3)
    p = sub.add_parser("destruct", help="carve voxels at the camera aim or an explicit world-space sphere/ray")
    p.add_argument("--center", type=float, nargs=3)
    p.add_argument("--origin", type=float, nargs=3)
    p.add_argument("--direction", type=float, nargs=3)
    p.add_argument("--radius", type=float, default=1.5)
    p.add_argument("--range", type=float, default=30.0)
    p = sub.add_parser("equipment", help="select or use gun/TNT with the camera or an explicit aim ray")
    p.add_argument("--item", choices=["gun", "tnt"])
    p.add_argument("--use", action="store_true")
    p.add_argument("--origin", type=float, nargs=3)
    p.add_argument("--direction", type=float, nargs=3)
    p = sub.add_parser("lab", help="inspect or reset the destruction lab")
    p.add_argument("action", choices=["status", "reset"], default="status", nargs="?")
    p = sub.add_parser("record")
    p.add_argument("action", choices=["start", "stop"])
    p.add_argument("--dir")
    p = sub.add_parser("replay")
    p.add_argument("recording", help="directory holding meta.json")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=120)
    sub.add_parser("exit")
    p = sub.add_parser("rpc")
    p.add_argument("method")
    p.add_argument("params", nargs="?")
    args = parser.parse_args()

    if args.command == "status":
        result = rpc(args.port, "microvox/status")
    elif args.command == "wait":
        result = wait_ready(args.port, args.timeout)
    elif args.command == "camera":
        params = {"position": args.position}
        if args.look_at:
            params["look_at"] = args.look_at
        result = rpc(args.port, "microvox/camera", params)
    elif args.command == "destruct":
        if bool(args.origin) != bool(args.direction) or (args.center and args.origin):
            parser.error("provide --center, both --origin and --direction, or neither to use the camera")
        params = {"radius": args.radius, "range": args.range}
        for name in ("center", "origin", "direction"):
            value = getattr(args, name)
            if value is not None:
                params[name] = value
        result = rpc(args.port, "microvox/destruct", params)
    elif args.command == "equipment":
        if bool(args.origin) != bool(args.direction):
            parser.error("provide both --origin and --direction")
        params = {"action": "use" if args.use else "select" if args.item else "status"}
        for name in ("item", "origin", "direction"):
            value = getattr(args, name)
            if value is not None:
                params[name] = value
        result = rpc(args.port, "microvox/equipment", params)
    elif args.command == "lab":
        result = rpc(args.port, "microvox/lab", {"action": args.action})
    elif args.command == "fly":
        # What a moving player sees: the camera steps along a straight path
        # and the screenshot is requested the moment it arrives.
        for i in range(args.steps + 1):
            t = i / args.steps
            position = [a + (b - a) * t for a, b in zip(args.start, args.to)]
            rpc(args.port, "microvox/camera", {"position": position, "look_at": args.look_at})
            if i < args.steps:
                time.sleep(args.seconds / args.steps)
        result = {"position": args.to}
        if args.shot:
            path = os.path.abspath(args.shot)
            if os.path.exists(path):
                os.remove(path)
            result = rpc(args.port, "microvox/screenshot", {"path": path})
            wait_file(path, args.timeout)
    elif args.command == "screenshot":
        path = os.path.abspath(args.path)
        if os.path.exists(path):
            os.remove(path)
        result = rpc(args.port, "microvox/screenshot", {"path": path})
        wait_file(path, args.timeout)
    elif args.command == "clouds":
        params = {}
        if args.enabled is not None:
            params["enabled"] = args.enabled
        if args.coverage is not None:
            params["coverage"] = args.coverage
        if args.wind:
            params["wind"] = args.wind
        if args.offset:
            params["offset"] = args.offset
        result = rpc(args.port, "microvox/clouds", params)
    elif args.command == "record":
        params = {"action": args.action}
        if args.dir:
            params["dir"] = os.path.abspath(args.dir)
        result = rpc(args.port, "microvox/record", params)
    elif args.command == "replay":
        with open(os.path.join(args.recording, "meta.json")) as f:
            meta = json.load(f)
        out = os.path.abspath(args.out)
        os.makedirs(out, exist_ok=True)
        if meta["frames"] and "hour" in meta["frames"][0]:
            try:
                rpc(args.port, "microvox/time", {"hour": meta["frames"][0]["hour"]})
            except SystemExit:
                pass
        paths = []
        started = time.time()
        for frame in meta["frames"]:
            delay = started + frame["time"] - time.time()
            if delay > 0:
                time.sleep(delay)
            if "clouds" in frame:
                # Put back where they stood when the frame was recorded;
                # the wind stays as it was (its direction leans the cloud
                # tops), so they drift only the moment until the capture.
                cl = frame["clouds"]
                rpc(args.port, "microvox/clouds", {"enabled": cl["enabled"], "coverage": cl["coverage"], "wind": cl["wind"], "offset": cl["offset"]})
            camera = {"position": frame["position"]}
            if "rotation" in frame:
                camera["rotation"] = frame["rotation"]
            else:
                camera["look_at"] = frame["look_at"]
            rpc(args.port, "microvox/camera", camera)
            path = os.path.join(out, f"f{frame['index']:04d}.png")
            if os.path.exists(path):
                os.remove(path)
            rpc(args.port, "microvox/screenshot", {"path": path})
            paths.append(path)
        for path in paths:
            wait_file(path, args.timeout)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        result = {"frames": len(paths), "out": out}
    elif args.command == "exit":
        result = rpc(args.port, "microvox/exit")
    else:
        params = json.loads(args.params) if args.params else None
        result = rpc(args.port, args.method, params)
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
