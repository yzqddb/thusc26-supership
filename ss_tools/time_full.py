"""GPU ms/img of full-runtime batch-16 engines from eval_size ONNX graphs (CUDA graph replay, interleaved)."""
import sys, time
sys.path.insert(0, ".")
from supership.trt_engine import TrtRunner
rs = []
for e in sys.argv[1:]:
    r = TrtRunner(e); r.tensors["images"].random_(0, 255); r.tensors["sizes"].fill_(1024); r.capture(); rs.append((e, r))
res = {e: [] for e, _ in rs}
for _ in range(5):
    for e, r in rs:
        for _ in range(5): r.launch()
        r.stream.synchronize(); t0 = time.perf_counter()
        for _ in range(50): r.launch()
        r.stream.synchronize(); res[e].append((time.perf_counter() - t0) * 1e3 / 50 / 16)
for e in res: print("%-55s %.4f ms/img" % (e, sorted(res[e])[2]))
