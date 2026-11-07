"""DALI mixed-backend JPEG decode (GPU Huffman for large images): wall, CPU time, pixel diff vs CPU."""
import os, sys, time, resource
import numpy as np
from nvidia.dali import fn, pipeline_def, types
d = sys.argv[1]
files = sorted(os.listdir(d))[:192]
blobs = [np.fromfile(os.path.join(d, f), dtype=np.uint8) for f in files]
for bs, thr, nt in ((32, 0, 2), (64, 0, 2), (64, 0, 1), (64, 1 << 30, 2)):
    @pipeline_def(batch_size=bs, num_threads=nt, device_id=0, prefetch_queue_depth=2)
    def pipe():
        enc = fn.external_source(name="enc", dtype=types.UINT8, ndim=1, batch=True)
        return fn.decoders.image(enc, device="mixed", output_type=types.RGB, hybrid_huffman_threshold=thr)
    p = pipe(); p.build()
    def feed(i):
        p.feed_input("enc", [blobs[(i * bs + k) % len(blobs)] for k in range(bs)])
    for i in range(3): feed(i); p.run()
    n = 12
    r0 = resource.getrusage(resource.RUSAGE_SELF); t0 = time.perf_counter()
    for i in range(n): feed(i); out = p.run()
    t = time.perf_counter() - t0; r1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    print("bs=%d thr=%d threads=%d: wall %.3f ms/img, cpu %.3f ms/img" % (bs, thr, nt, t * 1e3 / (n * bs), cpu * 1e3 / (n * bs)), flush=True)
from PIL import Image
g = np.array(out[0].as_cpu()[0]); c = np.asarray(Image.open(os.path.join(d, files[(n - 1) * bs % len(files)])).convert("RGB"))
print("gpu vs PIL: max %d, frac diff %.3f" % (np.abs(g.astype(int) - c).max(), (g != c).mean()))
