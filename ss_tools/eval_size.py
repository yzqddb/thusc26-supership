"""val/reference AP50 and GPU time vs network input size N (PIL decode + PIL BILINEAR resize to N, TRT FP16)."""
import json, os, subprocess, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from multiprocessing import Pool
from PIL import Image
from supership.trt_engine import build_engine, TrtRunner

def load(args):
    path, n = args
    im = Image.open(path).convert("RGB"); w, h = im.size
    return np.asarray(im.resize((n, n), Image.BILINEAR)), (w, h)

def run(split, n, eng, batch):
    root = "data/SuperShip/%s" % split
    gt = "%s/annotations/instances_%s.json" % (root, split)
    meta = json.load(open(gt))["images"]
    r = TrtRunner(eng); res = []
    with Pool(9) as pool:
        items = pool.map(load, [("%s/images/%s" % (root, m["file_name"]), n) for m in meta], chunksize=8)
    for i in range(0, len(meta), batch):
        chunk = items[i:i + batch]; k = len(chunk)
        arr = np.stack([c[0] for c in chunk] + [chunk[-1][0]] * (batch - k))
        sz = np.array([c[1] for c in chunk] + [chunk[-1][1]] * (batch - k), np.float32)
        r.tensors["images"].copy_(torch.from_numpy(arr)); r.tensors["sizes"].copy_(torch.from_numpy(sz))
        r.execute(); r.stream.synchronize()
        lab = r.tensors["labels"].cpu().numpy(); box = r.tensors["boxes"].cpu().numpy(); sco = r.tensors["scores"].cpu().numpy()
        for j in range(k):
            for q in range(lab.shape[1]):
                x1, y1, x2, y2 = box[j, q].tolist()
                res.append({"image_id": int(meta[i + j]["id"]), "category_id": int(lab[j, q]),
                            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)], "score": round(float(sco[j, q]), 5)})
    out = "/dev/shm/size_%s_%d.json" % (split, n); json.dump(res, open(out, "w"))
    s = subprocess.run([sys.executable, "supership/score_submission.py", "--gt", gt, "--submission", out], capture_output=True, text=True).stdout
    return [l.split()[-1] for l in s.splitlines() if "AP@0.50" in l][0]

batch = 16
for spec in sys.argv[1:]:
    n, q = (int(spec.split("q")[0]), int(spec.split("q")[1])) if "q" in spec else (int(spec), 0)
    tag = "n%d" % n + ("q%d" % q if q else "") + os.environ.get("TAG_SUFFIX", "")  # e.g. _e1 with SS_EVAL_IDX=1
    onnx = "runtime/size_%s.onnx" % tag
    if not os.path.exists(onnx):
        subprocess.run([sys.executable, "supership/export_fused.py", "--resize", "none", "--in-size", str(n), "--net-size", str(n),
                        "--topk", "100", "--batch", str(batch), "--queries", str(q), "--out", onnx], check=True, capture_output=True)
    if os.environ.get("QMODE"):
        qonnx = "runtime/size_%s_%s.onnx" % (tag, os.environ["QMODE"])
        if not os.path.exists(qonnx):
            subprocess.run([sys.executable, "supership/quantize_onnx.py", onnx, qonnx, "--mode", os.environ["QMODE"],
                            "--count", os.environ.get("QCOUNT", "128"), "--eps", os.environ.get("QEPS", "cpu")] +
                           os.environ.get("QARGS", "").split(), check=True)
        onnx, tag = qonnx, tag + "_" + os.environ["QMODE"]
    eng = "runtime/trt_cache/size_%s.engine" % tag
    if not os.path.exists(eng):
        build_engine(onnx, eng, fp16=True, level=3, timing_cache="runtime/timing.cache")
    r = TrtRunner(eng); r.tensors["images"].random_(0, 255); r.tensors["sizes"].fill_(1024); r.capture()
    for _ in range(5): r.launch()
    r.stream.synchronize(); t0 = time.perf_counter()
    for _ in range(50): r.launch()
    r.stream.synchronize(); ms = (time.perf_counter() - t0) * 1e3 / (50 * batch)
    print("%s: N=%d gpu %.4f ms/img  val AP50 %s  ref AP50 %s" % (tag, n, ms, run("val", n, eng, batch), run("reference", n, eng, batch)), flush=True)
