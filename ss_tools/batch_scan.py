import os, subprocess, sys, time
sys.path.insert(0, ".")
from supership.trt_engine import build_engine, bench
for n, b in [(int(x.split("x")[0]), int(x.split("x")[1])) for x in sys.argv[1:]]:
    onnx = "runtime/size_n%d_b%d.onnx" % (n, b)
    if not os.path.exists(onnx):
        subprocess.run([sys.executable, "supership/export_fused.py", "--resize", "none", "--in-size", str(n), "--net-size", str(n),
                        "--topk", "100", "--batch", str(b), "--out", onnx], check=True, capture_output=True)
    eng = "runtime/trt_cache/size_n%d_b%d.engine" % (n, b)
    if not os.path.exists(eng):
        build_engine(onnx, eng, fp16=True, level=3, timing_cache="runtime/timing.cache")
    bench(eng)
