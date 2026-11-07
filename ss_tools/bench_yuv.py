"""Single-core decode cost: RGB vs planar YUV (ctypes, into a preallocated buffer)."""
import ctypes, os, sys, time
sys.path.insert(0, ".")
import numpy as np
from supership.ship_pipeline import load_decoder
dec = load_decoder()
dec.ss_decode_yuv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                              ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
d = sys.argv[1]
files = sorted(os.listdir(d))[:100]
blobs = [np.frombuffer(open(os.path.join(d, f), "rb").read(), dtype=np.uint8) for f in files]
out = np.empty(8 << 20, dtype=np.uint8)
W, H, S = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
def rgb(b, num=1, den=1): return dec.ss_decode_rgb(b.ctypes.data, b.size, num, den, out.ctypes.data, out.size, ctypes.byref(W), ctypes.byref(H))
def yuv(b): return dec.ss_decode_yuv(b.ctypes.data, b.size, out.ctypes.data, out.size, ctypes.byref(W), ctypes.byref(H), ctypes.byref(S))
for name, fn in (("rgb", rgb), ("rgb 1/2", lambda b: rgb(b, 1, 2)), ("yuv", yuv)):
    fn(blobs[0]); t0 = time.perf_counter()
    for _ in range(3):
        for b in blobs: assert fn(b) == 0
    print("%-8s %.3f ms/img" % (name, (time.perf_counter() - t0) * 1e3 / (3 * len(blobs))), flush=True)
print("subsamp", S.value, W.value, H.value)
