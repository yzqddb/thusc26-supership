"""INT8 QAT with explicit Q/DQ placement that TensorRT executes exactly as simulated.

Quantisation points: every tensor read by a backbone/encoder convolution is quantised ONCE, right
after the op that produced it (one shared per-tensor scale for all its consumer convolutions; the
backbone input too); conv weights per output channel. The AIFI attention stays FP. Scales: max
calibration in floating point, re-calibrated while training. Training: distillation of the encoder
outputs from the FP model on training images (no labels). Export (QEXPORT=1): the same graph with
QuantizeLinear/DequantizeLinear and constant scales.

python ss_tools/qat_qdq.py OUT.pth [EPOCHS] [LR]
"""
import copy, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
from torch.overrides import TorchFunctionMode
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
os.environ.setdefault("SS_EVAL_IDX", "1"); os.environ.setdefault("SS_NUM_QUERIES", "150")
import qat

ST = {"mode": "fp", "skip": 0, "discover": False}
QSITES = set()          # call sites whose output feeds a convolution
AMAX = {}               # call site -> amax tensor
SKIP_DW = os.environ.get("QSKIP_DW", "0") == "1"
HEAVY = os.environ.get("QHEAVY", "0") == "1"
# QPLACE=module: quantise at TensorRT fusion boundaries (outputs of conv+activation modules and of
# cat / add / interpolate / max-pool) instead of at every conv input
PLACE = os.environ.get("QPLACE", "conv_in")
# QPLACE=list: exactly the INT8 tensors of a TensorRT engine (make_qlist.py output in QLIST)
QL = {"prod": set(), "cons": set(), "convs": set()}
if PLACE == "list":
    import json as _json
    _q = _json.load(open(os.environ["QLIST"]))
    QL = {"prod": set(map(tuple, _q["tensors"])), "cons": set(map(tuple, _q["consumer"])), "convs": set(_q["convs"])}
# QTIE=groups.json (tie_ranges.py): lists of ONNX tensor names that share one INT8 range (the largest of
# the group), as the engine build does for the tensors joined by a Concat. Ranges of group members that
# are not quantised themselves are still measured, so the shared range is the same as in the build.
TIE_GROUPS, TIE_TAGS = [], set()
if os.environ.get("QTIE"):
    import json as _json, re as _re
    def _module_path(scope):
        parts = [x for x in scope.split("/") if x][1:]
        keep = [x for i, x in enumerate(parts) if not (i + 1 < len(parts) and parts[i + 1].startswith(x + "."))]
        return ".".join(keep)
    for _g in _json.load(open(os.environ["QTIE"])):
        tags = []
        for name in _g:
            mm = _re.match(r"^(/model/.*)/([A-Za-z]+)(?:_(\d+))?_output_(\d+)$", name)
            assert mm, name
            tags.append((_module_path(mm.group(1)), mm.group(2), int(mm.group(3) or 0), int(mm.group(4))))
        TIE_GROUPS.append(tags); TIE_TAGS.update(tags)


def tie_ranges():
    for tags in TIE_GROUPS:
        keys = [pre + "%s|%s|%d|%d" % t for t in tags for pre in ("L:", "C:", "T:")]
        vals = [AMAX[k] for k in keys if k in AMAX]
        if not vals:
            continue
        top = torch.stack(vals).max()
        for k in keys:
            if k in AMAX: AMAX[k] = top


def tie_note(t, out):
    """calibration: range of a tied tensor that is not quantised itself"""
    if ST["mode"] == "calib" and t in TIE_TAGS and torch.is_tensor(out):
        k = "T:%s|%s|%d|%d" % t
        a = AMAX.get(k); v = out.detach().abs().amax()
        AMAX[k] = v if a is None else torch.maximum(a, v)


ONNX_TYPE = {"conv2d": "Conv", "relu": "Relu", "relu_": "Relu", "__mul__": "Mul", "mul": "Mul", "__rmul__": "Mul",
             "__add__": "Add", "add": "Add", "__radd__": "Add", "__iadd__": "Add", "cat": "Concat", "sigmoid": "Sigmoid",
             "silu": "Mul", "interpolate": "Resize", "max_pool2d": "MaxPool", "pad": "Pad", "chunk": "Split", "split": "Split",
             "reshape": "Reshape", "flatten": "Reshape", "view": "Reshape", "permute": "Transpose", "transpose": "Transpose",
             "__sub__": "Sub", "sub": "Sub", "__truediv__": "Div", "div": "Div"}
OUT_TYPES = {"ConvBNAct", "LightConvBNAct", "ConvNormLayer_fuse", "VGGBlock", "SCDown", "StemBlock", "HG_Block", "HG_Stage",
             "CSPLayer", "RepNCSPELAN4"}
BOUNDARY_OPS = {"cat", "add", "__add__", "__iadd__", "interpolate", "max_pool2d", "pad"}  # only groups-1 convolutions with >= 64 input and output channels


def fq(x, amax):
    s = (amax / 127.0).clamp(min=1e-8)
    y = torch.maximum(torch.minimum(x, 127 * s), -128 * s)
    return y + ((y / s).round() * s - y).detach()


STACK = []  # [module path, {op name: count}] of the modules being executed (forward hooks)


class QMode(TorchFunctionMode):
    def __init__(self):
        super().__init__(); self.site = {}; self.keep = []
        self.top = {}; self.qids = set(); self.cons_key = {}
        ST["qm"] = self

    def onnx_tag(self, func):
        # (module path, ONNX op type, index of that type in this module call); counted per type
        path, counts = STACK[-1] if STACK else ("<top>", self.top)
        typ = ONNX_TYPE.get(getattr(func, "__name__", ""), None)
        if typ is None:
            return None
        ck = "#onnx#" + typ
        n = counts.get(ck, 0); counts[ck] = n + 1
        return (path, typ, n)

    def key(self, func):
        # stable call-site key: innermost module + op name + occurrence within this module call
        path, counts = STACK[-1] if STACK else ("<top>", self.top)
        name = getattr(func, "__name__", str(func))
        n = counts.get(name, 0); counts[name] = n + 1
        return "%s|%s|%d" % (path, name, n)

    def quant(self, k, out):
        if ST["mode"] == "fp" or k not in QSITES:
            return out
        if ST["mode"] == "calib":
            a = AMAX.get(k)
            AMAX[k] = out.detach().abs().amax() if a is None else torch.maximum(a, out.detach().abs().amax())
            return out
        if ST["mode"] == "export":
            return torch.fake_quantize_per_tensor_affine(out, float(AMAX[k]) / 127.0, 0, -128, 127)
        return fq(out, AMAX[k])

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if ST["skip"] == 0 and func is F.conv2d:
            x, w = args[0], args[1]
            dw = (SKIP_DW and w.shape[1] == 1) or (HEAVY and not (w.shape[0] >= 64 and w.shape[1] >= 64))
            if ST["discover"] and not dw and PLACE == "conv_in":
                QSITES.add(self.site.get(id(x), -1))
            if PLACE == "list":
                cpath = STACK[-1][0] if STACK else ""
                ck = self.cons_key.get(id(x))
                if ck is not None:
                    QSITES.add(ck)
                    with torch._C.DisableTorchFunction():
                        x = self.quant(ck, x)
                    args = (x,) + tuple(args[1:])
                dw = cpath not in QL["convs"]
                in_q = True
            else:
                in_q = (id(x) in self.qids) if PLACE == "module" else (self.site.get(id(x), -1) in QSITES)
            if ST["mode"] in ("q", "export") and not dw and in_q:
                if ST["mode"] == "export":
                    ws = torch.tensor((w.detach().abs().amax(dim=(1, 2, 3)) / 127).clamp(min=1e-8).cpu().tolist(), device=w.device)
                    w = torch.fake_quantize_per_channel_affine(w, ws, torch.zeros(ws.shape, dtype=torch.int32, device=w.device), 0, -128, 127)
                else:
                    ws = (w.detach().abs().amax(dim=(1, 2, 3)) / 127).clamp(min=1e-8)
                    w = torch.fake_quantize_per_channel_affine(w, ws, torch.zeros_like(ws, dtype=torch.int32), 0, -127, 127)
                args = (x, w) + tuple(args[2:])
        out = func(*args, **kwargs)
        if PLACE == "list" and not ST["skip"] and isinstance(out, (tuple, list)):
            tag = self.onnx_tag(func)
            if tag is not None:
                res = []
                for j, piece in enumerate(out):
                    t = tag + (j,)
                    tie_note(t, piece)
                    if torch.is_tensor(piece) and t in QL["prod"] and ST["mode"] != "fp":
                        k = "L:%s|%s|%d|%d" % t; QSITES.add(k); piece = self.quant(k, piece)
                    if torch.is_tensor(piece) and t in QL["cons"]:
                        self.cons_key[id(piece)] = "C:%s|%s|%d|%d" % t
                    self.keep.append(piece); res.append(piece)
                return type(out)(res) if isinstance(out, tuple) else res
        if not ST["skip"] and isinstance(out, (tuple, list)) and args and torch.is_tensor(args[0]) and id(args[0]) in self.site:
            # chunk/split pieces share the quantisation point of the tensor they come from
            for piece in out:
                if torch.is_tensor(piece):
                    self.site[id(piece)] = self.site[id(args[0])]; self.keep.append(piece)
                    if id(args[0]) in self.qids: self.qids.add(id(piece))
            return out
        # call sites: feature maps only (>= 3 dims), so tracing-time scalar/shape tensors do not shift the numbering
        if ST["skip"] or not torch.is_tensor(out) or not out.is_floating_point() or out.dim() < 3:
            return out
        if PLACE == "list":
            tag = self.onnx_tag(func)
            if tag is not None:
                t = tag + (0,)
                tie_note(t, out)
                if t in QL["prod"] and ST["mode"] != "fp":
                    k = "L:%s|%s|%d|%d" % t; QSITES.add(k); out = self.quant(k, out)
                if t in QL["cons"]:
                    self.cons_key[id(out)] = "C:%s|%s|%d|%d" % t
            self.keep.append(out)
            return out
        k = self.key(func)
        if PLACE == "module":
            if getattr(func, "__name__", "") in BOUNDARY_OPS and ST["mode"] != "fp":
                QSITES.add(k); out = self.quant(k, out); self.qids.add(id(out))
        else:
            out = self.quant(k, out)
        self.site[id(out)] = k; self.keep.append(out)
        return out


def run_q(model, x):
    """backbone + encoder with the backbone input as call site -1"""
    with QMode() as m:
        with torch._C.DisableTorchFunction():  # the fake-quant ops themselves are not call sites
            x = m.quant(-1, x)
        m.site[id(x)] = -1; m.keep.append(x)
        if PLACE == "module" and ST["mode"] != "fp": m.qids.add(id(x))
        return model.encoder(model.backbone(x))


def calibrate(model, imgs, cal, n=256):
    prev = ST["mode"]; ST["mode"] = "calib"; AMAX.clear()
    with torch.no_grad():
        for i in range(0, n, 16):
            run_q(model, imgs[cal[i:i + 16]].cuda().permute(0, 3, 1, 2).float().div(255.0))
    tie_ranges()
    ST["mode"] = "q" if prev in ("fp", "calib") else prev


def _mod_out(path):
    def hook(mod, inp, out):
        qm = ST.get("qm")
        if PLACE != "module" or ST["skip"] or qm is None or ST["mode"] == "fp" or not torch.is_tensor(out):
            return None
        k = "mod:" + path; QSITES.add(k)
        with torch._C.DisableTorchFunction():  # the fake-quant ops themselves are not call sites
            q = qm.quant(k, out)
        qm.site[id(q)] = k; qm.keep.append(q); qm.qids.add(id(q))
        return q
    return hook


def setup(model):
    if PLACE == "module":
        for pname in ("backbone", "encoder"):
            for name, m in getattr(model, pname).named_modules():
                if type(m).__name__ in OUT_TYPES and not (pname == "encoder" and name.startswith("encoder")):
                    m.register_forward_hook(_mod_out(pname + "." + name))
    for pname in ("backbone", "encoder"):
        for name, m in getattr(model, pname).named_modules():
            path = pname + ("." + name if name else "")
            m.register_forward_pre_hook(lambda mod, inp, path=path: STACK.append((path, {})))
            m.register_forward_hook(lambda mod, inp, out: (STACK.pop(), None)[1])  # must return None
    model.encoder.encoder.register_forward_pre_hook(lambda m, i: ST.__setitem__("skip", ST["skip"] + 1))
    model.encoder.encoder.register_forward_hook(lambda m, i, o: ST.__setitem__("skip", ST["skip"] - 1))
    def full(x, *a, **k):
        return model.decoder(run_q(model, x), *a, **k)
    model.forward = full


def discover(model):
    if PLACE == "module":
        QSITES.add(-1)
    ST["discover"] = True; ST["mode"] = "fp"
    with torch.no_grad():
        run_q(model, torch.rand(2, 3, qat.N, qat.N, device="cuda"))
    ST["discover"] = False


def load_cal():
    root = "data/SuperShip/train/images"
    files = sorted(os.listdir(root))
    with Pool(9) as pool:
        train = pool.map(qat.load, [os.path.join(root, f) for f in files], chunksize=8)
    imgs = torch.from_numpy(np.stack([t[0] for t in train]))
    cal_files = list(files); random.Random(20261109).shuffle(cal_files)
    idx_of = {f: i for i, f in enumerate(files)}
    return imgs, [idx_of[f] for f in cal_files[:256]]


def main():
    out = sys.argv[1]
    epochs = float(sys.argv[2]) if len(sys.argv) > 2 else 6
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    torch.manual_seed(0); random.seed(0)
    model, post, nf = qat.build()
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    if os.environ.get("QINIT"):  # start from an earlier QAT checkpoint; the teacher stays the FP baseline
        model.load_state_dict(torch.load(os.environ["QINIT"], map_location="cuda")["state"], strict=True)
    setup(model); discover(model)
    print("quantised tensors (conv inputs):", len(QSITES), flush=True)
    imgs, cal = load_cal()
    print("FP ref AP50 %.4f" % qat.evaluate(model, post, "reference"), flush=True)
    calibrate(model, imgs, cal)
    print("PTQ: ref AP50 %.4f" % qat.evaluate(model, post, "reference"), flush=True)
    if epochs > 0:
        for p in model.decoder.parameters(): p.requires_grad_(False)
        params = [p for p in list(model.backbone.parameters()) + list(model.encoder.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        B = 8; iters = int(epochs * len(imgs) / B); t0 = time.time()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        best = (-1, None)
        for it in range(iters):
            idx = [random.randrange(len(imgs)) for _ in range(B)]
            x = imgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
            if random.random() < 0.5: x = x.flip(3)
            with torch.no_grad(): tf = teacher.encoder(teacher.backbone(x))
            sf = run_q(model, x)
            loss = sum(F.mse_loss(s, t) / t.pow(2).mean() for s, t in zip(sf, tf))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if (it + 1) % 200 == 0:
                calibrate(model, imgs, cal)
                print("it %d/%d loss %.5f %.0fs" % (it + 1, iters, loss.item(), time.time() - t0), flush=True)
            if (it + 1) % max(1, iters // 6) == 0:
                if os.environ.get("QSEL") == "val":  # keep the weights with the best validation AP50 (validation set only)
                    calibrate(model, imgs, cal)
                    v = qat.evaluate(model, post, "val")
                    print("  it %d: val AP50 %.4f" % (it + 1, v), flush=True)
                    if v > best[0]:
                        best = (v, {k: t.detach().clone() for k, t in model.state_dict().items()})
                else:
                    print("  it %d: ref AP50 %.4f" % (it + 1, qat.evaluate(model, post, "reference")), flush=True)
        if best[1] is not None:
            model.load_state_dict(best[1]); print("best val checkpoint: %.4f" % best[0], flush=True)
        calibrate(model, imgs, cal)
    print("final: ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(model, post, "reference"), qat.evaluate(model, post, "val")), flush=True)
    del model.forward
    torch.save({"state": model.state_dict()}, out)


if __name__ == "__main__":
    main()
