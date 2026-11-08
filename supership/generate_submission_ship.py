"""Worker entry point for the SuperShip TensorRT pipeline (``bash run.sh --worker``).

Init (untimed): export ONNX if missing, build/load TensorRT engines, fork the
decode workers, capture CUDA graphs, warm up.  Then print THU_RS_READY, read
one JSON request line and process it.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())

READY_MARKER = "THU_RS_READY"
NET = int(os.environ.get("SS_NET", "640"))
_MARKS = os.environ.get("SS_MARKS") == "1"


def mark(name):
    if _MARKS:
        import time

        sys.stderr.write("MARK %s %.6f\n" % (name, time.monotonic()))
        sys.stderr.flush()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def ensure_onnx(path, edge, batch, topk):
    if os.path.exists(path):
        return path
    if edge >= 20000:
        resize, edge = "yuvpil", edge - 20000
    else:
        resize = "none" if edge == NET else ("bilinear" if edge < NET else "pil")
    cmd = [sys.executable, "supership/export_fused.py", "--resize", resize, "--in-size", str(edge),
           "--net-size", str(NET), "--queries", os.environ.get("SS_NUM_QUERIES", "0"),
           "--batch", str(batch), "--topk", str(topk), "--out", path]
    subprocess.run(cmd, check=True, stdout=sys.stderr)
    return path


def ensure_engine(onnx_path, cache_dir, level, int8=False, calib_dir="data/SuperShip/train/images"):
    from supership.trt_engine import build_engine
    import tensorrt as trt

    os.makedirs(cache_dir, exist_ok=True)
    import torch

    gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    key = "%s-%s-l%d-%s-%s%s" % (os.path.basename(onnx_path), sha(onnx_path), level, trt.__version__, gpu,
                                  "-int8" if int8 else "")
    engine = os.path.join(cache_dir, key + ".engine")
    tc = os.path.join(cache_dir, "timing.cache")
    seed = os.path.join(os.path.dirname(os.path.abspath(onnx_path)), "timing.cache")
    if not os.path.exists(tc) and os.path.exists(seed):
        import shutil

        shutil.copyfile(seed, tc)
    if not os.path.exists(engine):
        tmp = engine + ".tmp%d" % os.getpid()
        calib_cache = os.path.join(os.path.dirname(os.path.abspath(onnx_path)), "int8_calib.cache")
        build_engine(onnx_path, tmp, fp16=True, int8=int8, level=level,
                     timing_cache=os.path.join(cache_dir, "timing.cache"),
                     calib_dir=calib_dir, calib_cache=calib_cache)
        os.replace(tmp, engine)
    return engine


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--img-folder")
    p.add_argument("--ann-file")
    p.add_argument("-o", "--output", default="submission.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--edges", default="1024", help="extra square input edges with in-engine PIL resize")
    p.add_argument("--topk", type=int, default=100)
    p.add_argument("--keep", type=int, default=100)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--level", type=int, default=3)
    p.add_argument("--runtime-dir", default="runtime")
    p.add_argument("--cache-dir", default="runtime/trt_cache")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--pre-edges", default="", help="square sizes resized by the GPU kernels into the 640 engine")
    p.add_argument("--pre-yuv", action="store_true", help="decode --pre-edges images to YUV (4:2:0) on the CPU")
    p.add_argument("--pre-coef", action="store_true",
                   help="Huffman-only CPU decode; dequantization + IDCT on the GPU (bit-exact)")
    p.add_argument("--yuv-edges", default="", help="square 4:2:0 sizes decoded to YUV, converted in-engine")
    p.add_argument("--half-edges", default="", help="square sizes decoded at 1/2 scale (DCT domain)")
    return p.parse_args()


def main():
    args = parse_args()
    half = [int(e) for e in args.half_edges.split(",") if e]
    edges = [NET] + [int(e) for e in args.edges.split(",") if e and int(e) not in (640, NET)]
    edges += [h // 2 for h in half if h // 2 not in edges]
    edges += [20000 + int(e) for e in args.yuv_edges.split(",") if e]
    engines = {}
    for edge in edges:
        tag = "" if (NET == 640 and not os.environ.get("SS_NUM_QUERIES")) else "_n%d_q%s" % (
            NET, os.environ.get("SS_NUM_QUERIES", "300"))
        onnx = os.path.join(args.runtime_dir, "ship_e%d_b%d_k%d%s.onnx" % (edge, args.batch_size, args.topk, tag))
        ensure_onnx(onnx, edge, args.batch_size, args.topk)
        engines[edge] = onnx
    # Engine building needs CUDA in this process, and the decode pool must be
    # forked before CUDA starts, so build in a child process.
    script = (
        "import sys, json; sys.path.insert(0, '.');"
        "from supership.generate_submission_ship import ensure_engine;"
        "print(json.dumps({e: ensure_engine(p, %r, %d, %r) for e, p in json.loads(sys.argv[1]).items()}))"
        % (args.cache_dir, args.level, args.int8)
    )
    out = subprocess.run([sys.executable, "-c", script, json.dumps(engines)], check=True,
                         stdout=subprocess.PIPE, text=True).stdout
    built = {int(k): v for k, v in json.loads(out.strip().splitlines()[-1]).items()}

    from supership.ship_pipeline import ShipDetector

    det = ShipDetector(built, batch=args.batch_size, workers=args.workers, keep=args.keep,
                       threshold=args.threshold, device=args.device, half_sizes=half,
                       pre_sizes=[int(e) for e in args.pre_edges.split(",") if e], pre_yuv=args.pre_yuv, pre_coef=args.pre_coef)

    if args.worker:
        spin = os.environ.get("SS_SPIN", "1") == "1"
        if spin:
            det.pool.start_spinning()
            # CPU warm-up (untimed, no evaluation data): keep every core busy for a moment so the
            # VM's vCPUs are awake and at full speed when the request arrives.
            import time as _time

            end = _time.perf_counter() + float(os.environ.get("SS_SPIN_WARM", "0.6"))
            while _time.perf_counter() < end:
                pass
        print(READY_MARKER, flush=True)
        if spin:
            # Busy-poll stdin (sched_yield between polls) so this core is active when the request lands.
            fd = sys.stdin.fileno()
            os.set_blocking(fd, False)
            buf = b""
            while not buf.endswith(b"\n"):
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    os.sched_yield()
                    continue
                if not chunk:
                    break
                buf += chunk
            line = buf.decode("utf-8")
        else:
            line = sys.stdin.readline()
        mark("request")
        if not line:
            raise RuntimeError("stdin closed before an inference request was received")
        req = json.loads(line)
        stats = det.run(req["image_dir"], req["meta_file"], req["output_file"])
    else:
        stats = det.run(args.img_folder, args.ann_file, args.output)
    sys.stderr.write("wrote %d detections for %d images in %.3fs\n"
                     % (stats["detections"], stats["images"], stats["seconds"]))
    mark("before_exit")
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
