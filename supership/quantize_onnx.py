"""INT8 post-training quantization (explicit Q/DQ) of a fused SuperShip ONNX with NVIDIA ModelOpt.

Calibration uses training images only (as the task recommends), resized with PIL
BILINEAR to the ONNX input edge, i.e. the same transform the timed path feeds.
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image


def calib_data(image_dir, edge, count, batch):
    files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(".jpg"))
    step = max(1, len(files) // count)
    files = files[::step][: (count // batch) * batch]
    imgs = np.empty((len(files), edge, edge, 3), dtype=np.uint8)
    sizes = np.empty((len(files), 2), dtype=np.float32)
    for i, f in enumerate(files):
        im = Image.open(os.path.join(image_dir, f)).convert("RGB")
        sizes[i] = im.size
        if im.size != (edge, edge):
            im = im.resize((edge, edge), Image.BILINEAR)
        imgs[i] = np.asarray(im)
    return {"images": imgs, "sizes": sizes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx")
    p.add_argument("out")
    p.add_argument("--calib-dir", default="data/SuperShip/train/images")
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--method", default="entropy", choices=("entropy", "max"))
    p.add_argument("--mode", default="int8", choices=("int8", "fp8"))
    p.add_argument("--eps", default="cuda:0,cpu")
    p.add_argument("--exclude", default="", help="comma separated node name regexes left unquantized")
    p.add_argument("--op-types", default="", help="comma separated op types to quantize (default modelopt set)")
    args = p.parse_args()

    import onnx
    from modelopt.onnx.quantization import quantize

    model = onnx.load(args.onnx)
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    batch, edge = shape[0], shape[1]
    data = calib_data(args.calib_dir, edge, args.count, batch)
    print("calibration: %d images at %d, batch %d" % (len(data["images"]), edge, batch), flush=True)
    kwargs = dict(
        onnx_path=args.onnx,
        quantize_mode=args.mode,
        calibration_data=data,
        calibration_method=args.method if args.mode == "int8" else "max",
        output_path=args.out,
        high_precision_dtype=os.environ.get("SS_HP_DTYPE", "fp32"),
    )
    if args.exclude:
        kwargs["nodes_to_exclude"] = [x for x in args.exclude.split(",") if x]
    if args.op_types:
        kwargs["op_types_to_quantize"] = [x for x in args.op_types.split(",") if x]
    try:
        quantize(calibration_eps=args.eps.split(","), **kwargs)
    except TypeError:
        quantize(**kwargs)
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
