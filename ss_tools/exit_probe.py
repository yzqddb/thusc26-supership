"""Diagnose time outside the pipeline: launch worker like the official harness, send request,
record worker MARK lines (CLOCK_MONOTONIC) and the group exit time."""
import json, os, subprocess, sys, time
sys.path.insert(0, "supership")
from benchmark_submission import wait_for_ready, live_group_members
cmd = sys.argv[1:]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                     start_new_session=True, env=dict(os.environ, SS_MARKS="1"))
wait_for_ready(p, 1200)
req = json.dumps({"image_dir": os.path.abspath("data/SuperShip/reference/images"),
                  "meta_file": os.path.abspath("data/SuperShip/reference/reference_images_meta.json"),
                  "output_file": "/dev/shm/probe.json"})
t0 = time.monotonic()
p.stdin.write((req + "\n").encode()); p.stdin.close()
err = p.stderr.read().decode(errors="replace")
p.wait(); t_exit = time.monotonic()
while live_group_members(p.pid): time.sleep(0.001)
t_grp = time.monotonic()
for line in err.splitlines():
    if line.startswith("MAINCPU"):
        print(line)
    if line.startswith("MARK "):
        _, name, t = line.split()
        print("%-14s %+.4f" % (name, float(t) - t0))
print("%-14s %+.4f" % ("proc_exit", t_exit - t0))
print("%-14s %+.4f" % ("group_exit", t_grp - t0))
