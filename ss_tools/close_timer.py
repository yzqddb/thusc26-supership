"""End-to-end timing under the clarified SuperShip rule: the clock stops when the output file is
closed for the last time (all results written). After that the output must not be reopened or
modified, and the worker must still exit with code 0.

Same start as supership/benchmark_submission.py (right before the request is sent, after READY).
The close is observed with inotify (IN_CLOSE_WRITE on the output path), independent of the worker.

Usage: python ss_tools/close_timer.py --image-dir D --meta-file M --output-file O [--runs 3] -- CMD...
"""
import argparse
import ctypes
import json
import os
import select
import statistics
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "supership"))
from benchmark_submission import wait_for_ready, live_group_members, terminate  # noqa: E402
from submission import validate_output  # noqa: E402

IN_MODIFY, IN_CLOSE_WRITE, IN_OPEN = 0x2, 0x8, 0x20
libc = ctypes.CDLL("libc.so.6", use_errno=True)


def run_once(args, index):
    out = os.path.abspath(args.output_file)
    if args.runs > 1:
        stem, ext = os.path.splitext(out)
        out = "%s.run%d%s" % (stem, index + 1, ext)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    fd = libc.inotify_init1(os.O_NONBLOCK)
    wd = libc.inotify_add_watch(fd, os.path.dirname(out).encode(), IN_CLOSE_WRITE | IN_MODIFY | IN_OPEN)
    if fd < 0 or wd < 0:
        raise OSError(ctypes.get_errno(), "inotify")
    name = os.path.basename(out).encode()
    events = []  # (monotonic time, mask)
    stop = threading.Event()

    def watch():
        buf = b""
        while not stop.is_set():
            r, _, _ = select.select([fd], [], [], 0.002)
            if not r:
                continue
            now = time.monotonic()
            try:
                buf += os.read(fd, 65536)
            except BlockingIOError:
                continue
            while len(buf) >= 16:
                _, mask, _, length = struct.unpack_from("iIII", buf)
                fname = buf[16:16 + length].rstrip(b"\0")
                buf = buf[16 + length:]
                if fname == name:
                    events.append((now, mask))

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    p = subprocess.Popen(args.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                         start_new_session=True)
    try:
        wait_for_ready(p, args.init_timeout)
        req = json.dumps({"image_dir": os.path.abspath(args.image_dir), "meta_file": os.path.abspath(args.meta_file),
                          "output_file": out}, separators=(",", ":"))
        t0 = time.monotonic()
        p.stdin.write((req + "\n").encode())
        p.stdin.close()
        code = p.wait(timeout=args.run_timeout)
        t_exit = time.monotonic()
        while live_group_members(p.pid):
            time.sleep(0.001)
        time.sleep(0.05)  # let the watcher drain trailing events
    finally:
        stop.set()
        th.join()
        terminate(p, process_group=True)
        os.close(fd)
    if code != 0:
        raise RuntimeError("worker exit code %d" % code)
    closes = [t for t, m in events if m & IN_CLOSE_WRITE]
    if not closes:
        raise RuntimeError("output was never closed after writing")
    last_close = closes[-1]
    after = [m for t, m in events if t > last_close and m & (IN_OPEN | IN_MODIFY)]
    if after:
        raise RuntimeError("output reopened or modified after the last close")
    n = validate_output(out, args.meta_file)
    return last_close - t0, t_exit - t0, len(closes), n, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--meta-file", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--init-timeout", type=float, default=300)
    ap.add_argument("--run-timeout", type=float, default=3600)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    res = []
    for i in range(args.runs):
        t_close, t_exit, ncl, n, out = run_once(args, i)
        res.append(t_close)
        print("run %d/%d: close %.6f s (exit %.6f s, %d close events), %d detections, %s"
              % (i + 1, args.runs, t_close, t_exit, ncl, n, out), flush=True)
    print(json.dumps({"close_seconds": res, "median_close_seconds": statistics.median(res)}))


if __name__ == "__main__":
    main()
