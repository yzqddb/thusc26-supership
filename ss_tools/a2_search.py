"""Per-layer implementation search for the encoder-part engine (backlog A2).

Start: every layer pinned to the implementation the adopted build chose (base_algo.json). Then, layer by layer in
order of profiled time, try each other candidate implementation with all other layers pinned, time the whole engine
against the current best, and keep a change only if it is faster in two separate timings and the engine's INT8
tensors stay inside the QAT union. State is saved after every trial (resumable).

usage: python3 a2_search.py  (run from /data/lotto/a2, with a2lib.sh providing bA / tm)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

W = "/data/lotto/a2"
os.chdir(W)
LIB = "source /data/lotto/a2lib.sh; "
MIN_US = float(os.environ.get("MIN_US", "4"))      # skip layers faster than this
GAIN = float(os.environ.get("GAIN", "0.004"))      # ms per batch needed to accept


def sh(cmd, timeout=1800):
    r = subprocess.run(["bash", "-c", LIB + cmd], capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def log(msg):
    with open("search.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def times(*engines):
    out = sh("tm " + " ".join(engines))
    res = {}
    for line in out.splitlines():
        m = re.match(r"(\S+)\s+median ([\d.]+) ms", line)
        if m:
            res[m.group(1)] = float(m.group(2))
    return [res.get(os.path.basename(e)) for e in engines]


def build(pins, out):
    json.dump(pins, open("force.json", "w"))
    o = sh(f"ALGO_FORCE={W}/force.json ALGO_LOG={W}/last_algo.json bA --output {out} > {W}/last_build.log 2>&1; tail -1 {W}/last_build.log")
    return os.path.exists(out) and "built compatible engine" in o


def union_ok(engine):
    o = sh(f"LD_LIBRARY_PATH=$SITE/tensorrt_libs:$SITE/nvidia/cuda_runtime/lib $PY $T/inspect_engine.py $PL {engine} {W}/u_layers.json > /dev/null 2>&1; "
           f"python3 $T/make_qlist.py {W}/u_layers.json {W}/u_qlist.json > /dev/null; "
           "python3 -c \"import json; u=set(map(str,json.load(open('$T/int8/qlist_union.json'))['tensors'])); "
           f"n=set(map(str,json.load(open('{W}/u_qlist.json'))['tensors'])); print('OUT', len(n-u))\"")
    m = re.search(r"OUT (\d+)", o)
    return m is not None and m.group(1) == "0"


base = json.load(open("base_algo.json"))
choices = base["choices"]
prof = []
for line in open("base_prof.txt"):
    m = re.match(r"\s*([\d.]+) us\s+cum\s+[\d.]+\s+(.*)", line)
    if m:
        prof.append((float(m.group(1)), m.group(2).strip()))
layer_time = {}
for name in choices:
    layer_time[name] = sum(t for t, p in prof if name.startswith(p) or p.startswith(name[:140]))
order = [n for n in sorted(choices, key=lambda n: -layer_time[n]) if len(choices[n]) > 1 and layer_time[n] >= MIN_US]

state = json.load(open("state.json")) if os.path.exists("state.json") else None
if state is None:
    pins = {k: v[:2] for k, v in base["chosen"].items()}
    assert build(pins, f"{W}/best.engine"), "pinned base build failed"
    t_best, t_ref = times(f"{W}/best.engine", "/data/lotto/A8q4.engine")
    log(f"pinned base {t_best} (adopted engine {t_ref}); {len(order)} layers to search, "
        f"{sum(len(choices[n]) - 1 for n in order)} candidates")
    state = {"pins": pins, "done": [], "best_ms": t_best, "accepted": []}
    json.dump(state, open("state.json", "w"))

for name in order:
    for alt in choices[name]:
        key = name + "|" + json.dumps(alt)
        if key in state["done"] or alt == state["pins"].get(name):
            continue
        trial = dict(state["pins"]); trial[name] = alt
        ok = build(trial, f"{W}/cand.engine")
        note = "build failed"
        if ok:
            tb, tc = times(f"{W}/best.engine", f"{W}/cand.engine")
            note = f"best {tb} cand {tc}"
            if tb and tc and tc < tb - GAIN:
                tb2, tc2 = times(f"{W}/best.engine", f"{W}/cand.engine")
                note += f" | recheck best {tb2} cand {tc2}"
                if tb2 and tc2 and tc2 < tb2 - GAIN:
                    if union_ok(f"{W}/cand.engine"):
                        shutil.copy(f"{W}/cand.engine", f"{W}/best.engine")
                        state["pins"] = trial; state["best_ms"] = tc2
                        state["accepted"].append({"layer": name, "alt": alt, "ms": tc2})
                        json.dump(trial, open("best_pins.json", "w"))
                        note += " | ACCEPTED"
                    else:
                        note += " | outside union"
        log(f"{layer_time[name]:6.1f}us {name[:80]} {alt} {note}")
        state["done"].append(key)
        json.dump(state, open("state.json", "w"))
log(f"SEARCH_DONE best {state['best_ms']} accepted {len(state['accepted'])}")
