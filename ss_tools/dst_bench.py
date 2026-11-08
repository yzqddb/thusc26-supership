"""Single-process YUV decode cost by destination memory type and file-read method."""
import ctypes, mmap, os, sys, time
sys.path.insert(0, ".")
import numpy as np
from supership.ship_pipeline import load_decoder
dec = load_decoder()
d = sys.argv[1]; files = [os.path.join(d, f) for f in sorted(os.listdir(d))][:100]
W, H, S = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
blobs = [np.fromfile(f, dtype=np.uint8) for f in files]
slot = 1024 * 1024 * 3 // 2
priv = np.empty(slot * 40, dtype=np.uint8); priv[:] = 0
shm = mmap.mmap(-1, slot * 40, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS); shm_np = np.frombuffer(shm, dtype=np.uint8)
shm2 = mmap.mmap(-1, slot * 40, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS); shm2_np = np.frombuffer(shm2, dtype=np.uint8); shm2_np[:] = 0
def run(name, base, read_files=False):
    t0 = time.perf_counter()
    for r in range(3):
        for i, b in enumerate(blobs):
            if read_files: b = np.fromfile(files[i], dtype=np.uint8)
            dst = base + ((r * 100 + i) % 40) * slot
            assert dec.ss_decode_yuv(b.ctypes.data, b.size, dst, slot, ctypes.byref(W), ctypes.byref(H), ctypes.byref(S)) == 0
    print("%-34s %.3f ms/img" % (name, (time.perf_counter() - t0) * 1e3 / 300), flush=True)
run("private (touched)", priv.ctypes.data)
run("shared anon (first touch)", shm_np.ctypes.data)
run("shared anon (pre-touched)", shm2_np.ctypes.data)
run("private + read file each time", priv.ctypes.data, True)
