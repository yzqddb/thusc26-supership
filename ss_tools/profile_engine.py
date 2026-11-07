"""Per-layer GPU time of a serialized engine (grouped by module prefix)."""
import collections, sys
sys.path.insert(0, ".")
import tensorrt as trt, torch
from supership.trt_engine import TrtRunner
r = TrtRunner(sys.argv[1])
times = collections.defaultdict(float)
class P(trt.IProfiler):
    def __init__(self):
        trt.IProfiler.__init__(self)
    def report_layer_time(self, name, ms):
        times[name] += ms
r.tensors["images"].copy_(torch.randint(0, 256, r.tensors["images"].shape, dtype=torch.uint8))
r.tensors["sizes"].fill_(1024.0)
for _ in range(3): r.execute()
torch.cuda.synchronize()
r.context.profiler = P()
N = 20
for _ in range(N):
    r.execute(); r.stream.synchronize()
tot = sum(times.values()) / N
print("total %.3f ms/batch" % tot)
groups = collections.defaultdict(float)
for k, v in times.items():
    parts = k.replace("[", "/").split("/")
    key = "/".join(p for p in parts[:4] if p)[:80]
    groups[key] += v / N
for k, v in sorted(groups.items(), key=lambda x: -x[1])[:40]:
    print("%7.3f ms %5.1f%%  %s" % (v, 100 * v / tot, k))
print("--- top layers")
for k, v in sorted(times.items(), key=lambda x: -x[1])[:30]:
    print("%7.3f ms  %s" % (v / N, k[:150]))
