"""Worker entry point for the fast SuperShip pipeline.

Same command line surface and same stdout protocol as
``supership/generate_submission.py``, but the inference work is done by
:class:`supership.fast_pipeline.FastDetector`.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())  # Run from the RT-DETRv4 repository root.

from supership.fast_pipeline import FastDetector  # noqa: E402

READY_MARKER = "THU_RS_READY"


def read_worker_request():
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("stdin closed before an inference request was received")
    request = json.loads(line)
    required = {"image_dir", "meta_file", "output_file"}
    missing = required.difference(request)
    if missing:
        raise ValueError(f"worker request is missing: {sorted(missing)}")
    return request


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-w", "--weights", required=True)
    parser.add_argument("--img-folder")
    parser.add_argument("--ann-file")
    parser.add_argument("-o", "--output", default="submission.json")
    parser.add_argument("-d", "--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prefetch", type=int, default=4)
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--no-deploy", dest="deploy", action="store_false", default=True)
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--writers", type=int, default=2, help="JSON writer processes")
    parser.add_argument(
        "--backend",
        choices=("torch", "trt"),
        default="torch",
        help="torch: cuDNN/CUDA-graph path; trt: TensorRT engine through ONNX Runtime",
    )
    parser.add_argument("--onnx", default="runtime/model_fp16.onnx", help="fused ONNX model")
    parser.add_argument("--trt-cache", default="/dev/shm/ssrun-trt", help="engine cache dir")
    parser.add_argument("--trt-builder-level", type=int, default=1)
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.0,
        help="drop detections below this score (COCO ignores them well below 0.01)",
    )
    parser.add_argument(
        "--gpu-resize",
        dest="gpu_resize",
        action="store_true",
        default=None,
        help="resample the decoded batch to the network input on the GPU (TRT only)",
    )
    parser.add_argument("--no-gpu-resize", dest="gpu_resize", action="store_false")
    parser.add_argument("--size", type=int, default=640, help="network input edge")
    parser.add_argument(
        "--gpu-decode",
        dest="gpu_decode",
        action="store_true",
        default=True,
        help="decode JPEGs on the GPU with DALI (falls back to CPU workers)",
    )
    parser.add_argument("--no-gpu-decode", dest="gpu_decode", action="store_false")
    parser.add_argument(
        "--no-antialias",
        dest="antialias",
        action="store_false",
        default=True,
        help="cheaper bilinear resize without the antialias prefilter",
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help="decode JPEGs through PIL draft (scaled DCT) before the 640 resize",
    )
    parser.add_argument(
        "--decoder",
        choices=("auto", "turbo", "tv"),
        default="auto",
        help="auto/turbo: libjpeg-turbo bindings when available; tv: torchvision codec path",
    )
    parser.add_argument(
        "--decode-scale",
        type=int,
        default=1,
        help="2 decodes large JPEGs at half size (DCT domain) before the 640 resize",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="initialize, print READY, then receive test paths as one JSON line",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    detector = FastDetector(
        args.config,
        args.weights,
        device=args.device,
        fp16=args.fp16,
        channels_last=args.channels_last,
        deploy=args.deploy,
        batch_size=args.batch_size,
        workers=args.workers,
        prefetch=args.prefetch,
        warmup_batches=args.warmup_batches,
        cuda_graph=args.cuda_graph,
        writers=args.writers,
        backend=args.backend,
        onnx_path=args.onnx,
        trt_cache=args.trt_cache,
        trt_builder_level=args.trt_builder_level,
        antialias=args.antialias,
        draft=args.draft,
        decoder=args.decoder,
        gpu_decode=args.gpu_decode,
        decode_scale=args.decode_scale,
        score_threshold=args.score_threshold,
        gpu_resize=args.gpu_resize,
        size=args.size,
    )

    if args.worker:
        print(READY_MARKER, flush=True)
        request = read_worker_request()
        if os.environ.get("SS_MARK") == "1":
            print("MARK req %.6f" % __import__("time").time(), file=sys.stderr, flush=True)
        stats = detector.run(request["image_dir"], request["meta_file"], request["output_file"])
    else:
        if not args.img_folder or not args.ann_file:
            raise SystemExit("--img-folder and --ann-file are required without --worker")
        stats = detector.run(args.img_folder, args.ann_file, args.output)

    if os.environ.get("SS_MARK") == "1":
        print("MARK done %.6f" % __import__("time").time(), file=sys.stderr, flush=True)

    print(
        "wrote %d detections for %d images in %.3fs"
        % (stats["detections"], stats["images"], stats["seconds"]),
        file=sys.stderr,
        flush=True,
    )

    # The timed window lasts until the whole process group is gone, so skip the
    # interpreter teardown (CUDA context, atexit hooks, module cleanup).
    if os.environ.get("FAST_EXIT", "1") == "1":
        sys.stdout.flush()
        sys.stderr.flush()
        if os.environ.get("SS_DEVICE_RESET") == "1":
            try:
                import torch

                torch.cuda.cudart().cudaDeviceReset()
            except Exception:
                pass
        os._exit(0)


if __name__ == "__main__":
    main()
