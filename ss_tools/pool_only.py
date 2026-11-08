"""Decode pool alone (no CUDA in the parent): same worker code and protocol as the pipeline."""
import json, os, struct, sys, time
sys.path.insert(0, ".")
import numpy as np
os.environ["SS_WSTATS"] = "1"
from supership.ship_pipeline import DecodePool, YUV
W = int(sys.argv[1]); mode = sys.argv[2]
d = "data/SuperShip/reference"
meta = json.load(open(d + "/reference_images_meta.json"))["images"]
paths = [os.path.join(d, "images", m["file_name"]) for m in meta] * int(os.environ.get("REPS", "1"))
eng = {"yuv": [1024, YUV + 1024], "rgb": [1024]}[mode]
slot = 1024 * 1024 * 3
pool = DecodePool(W, 40, slot, eng)
for w in range(W): pool.send(w, 0, "\n".join(paths).encode())
time.sleep(0.5)
if os.environ.get("SPIN"):
    # keep all cores busy right up to the start (models a warm machine)
    import multiprocessing as mp
    def burn(t):
        e = time.perf_counter() + t
        if os.environ.get("SPIN_KIND") == "yield":
            while time.perf_counter() < e: os.sched_yield()
        elif os.environ.get("SPIN_KIND") == "read":
            r, w = os.pipe(); os.set_blocking(r, False)
            while time.perf_counter() < e:
                try: os.read(r, 8)
                except BlockingIOError: pass
        else:
            while time.perf_counter() < e: pass
    ps = [mp.Process(target=burn, args=(float(os.environ["SPIN"]),)) for _ in range(10)]
    [p.start() for p in ps]; [p.join() for p in ps]
for f in os.listdir("/dev/shm"):
    if f.startswith("wstats_"): os.remove("/dev/shm/" + f)
t0 = time.perf_counter()
n = len(paths); nxt = 0; got = 0; free = list(range(40)); rec = struct.Struct("<iiiii"); w = 0
while got < n:
    while free and nxt < n:
        pool.send(w, 1, np.array([[nxt, free.pop()]], dtype=np.int32).tobytes()); nxt += 1; w = (w + 1) % W
    data = pool.result_file.read(rec.size)
    got += 1; free.append(rec.unpack(data)[1])
print("W=%d %s: %.3f s for %d images" % (W, mode, time.perf_counter() - t0, n))
pool.kill()
