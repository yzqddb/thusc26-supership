"""val / reference AP50 of a checkpoint at input size N with Q decoder queries (PIL resize, TRT FP16 level 3).
Usage: python ss_tools/eval_ckpt.py N Q ckpt1 [ckpt2 ...]"""
import os, subprocess, sys
n, q, ckpts = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_size  # noqa: E402  (no specs given: only defines helpers)
from supership.trt_engine import build_engine  # noqa: E402
for ck in ckpts:
    tag = "ck_%s_n%dq%d" % (ck.replace("/", "_").replace(".pth", ""), n, q)
    onnx, eng = "runtime/%s.onnx" % tag, "runtime/trt_cache/%s.engine" % tag
    if not os.path.exists(onnx):
        subprocess.run([sys.executable, "supership/export_fused.py", "--weights", ck, "--resize", "none", "--in-size", str(n),
                        "--net-size", str(n), "--topk", "100", "--batch", "16", "--queries", str(q), "--out", onnx],
                       check=True, capture_output=True)
    if not os.path.exists(eng):
        build_engine(onnx, eng, fp16=True, level=3, timing_cache="runtime/timing.cache")
    print("%s: val AP50 %s  ref AP50 %s" % (ck, eval_size.run("val", n, eng, 16), eval_size.run("reference", n, eng, 16)), flush=True)
