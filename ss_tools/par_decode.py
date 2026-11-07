"""Parallel Huffman-only decode throughput with N processes (no GPU), files read from disk."""
import ctypes, os, sys, time, multiprocessing as mp
sys.path.insert(0, ".")
import numpy as np
from supership.ship_pipeline import load_decoder, coef_bytes
d = sys.argv[1]; N = int(sys.argv[2]); reps = 21
files = [os.path.join(d, f) for f in sorted(os.listdir(d))]
def work(k, q):
    dec = load_decoder(); buf = np.zeros(coef_bytes(1024) // 2, np.int16)
    W, H = ctypes.c_int(), ctypes.c_int()
    mine = [f for i, f in enumerate(files * reps) if i % N == k]
    t0 = time.perf_counter(); cpu0 = time.process_time()
    for f in mine:
        b = np.fromfile(f, dtype=np.uint8)
        dec.ss_decode_coef(b.ctypes.data, b.size, buf.ctypes.data, buf.nbytes, ctypes.byref(W), ctypes.byref(H))
    q.put((len(mine), time.perf_counter() - t0, time.process_time() - cpu0))
load_decoder()
q = mp.Queue(); ps = [mp.Process(target=work, args=(k, q)) for k in range(N)]
t0 = time.perf_counter(); [p.start() for p in ps]; [p.join() for p in ps]; wall = time.perf_counter() - t0
res = [q.get() for _ in ps]; n = sum(r[0] for r in res)
print("N=%d: %d imgs in %.3f s -> %.3f ms/img wall, %.3f ms cpu/img/proc" % (N, n, wall, wall * 1e3 / n, sum(r[2] for r in res) * 1e3 / n))
