"""INT8 QAT simulating TensorRT implicit quantisation of every backbone/encoder tensor.

A TorchFunctionMode intercepts every torch op executed by the backbone and encoder (outside the
AIFI attention) and fake-quantises each floating-point output with >= 3 dims, one fixed per-tensor
scale per call site (max calibration in floating point, as TensorRT's min/max calibrator), and
conv weights per output channel. That quantises at least every tensor TensorRT can quantise
(more, where TensorRT fuses), so the simulation is conservative. Distillation of the encoder
outputs from the FP model on training images (no labels).

python ss_tools/qat_full2.py OUT.pth [EPOCHS] [LR]
"""
import copy, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
from torch.overrides import TorchFunctionMode
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
os.environ.setdefault("SS_EVAL_IDX", "1"); os.environ.setdefault("SS_NUM_QUERIES", "150")
import qat

STATE = {"mode": "fp", "skip": 0}
AMAX = []  # per call site


def fq(x, amax):
    s = (amax / 127.0).clamp(min=1e-8)
    y = torch.maximum(torch.minimum(x, 127 * s), -128 * s)
    return y + ((y / s).round() * s - y).detach()


def wq(w):
    ws = (w.detach().abs().amax(dim=tuple(range(1, w.dim()))) / 127).clamp(min=1e-8)
    return torch.fake_quantize_per_channel_affine(w, ws, torch.zeros_like(ws, dtype=torch.int32), 0, -127, 127)


class QMode(TorchFunctionMode):
    def __init__(self):
        super().__init__(); self.i = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if STATE["skip"] == 0 and STATE["mode"] == "q" and func is F.conv2d:
            args = list(args); args[1] = wq(args[1])
        out = func(*args, **kwargs)
        if STATE["skip"] or STATE["mode"] == "fp" or not torch.is_tensor(out) or not out.is_floating_point() or out.dim() < 3:
            return out
        k = self.i; self.i += 1
        while len(AMAX) <= k:
            AMAX.append(torch.zeros((), device=out.device))
        if STATE["mode"] == "calib":
            AMAX[k] = torch.maximum(AMAX[k], out.detach().abs().amax())
            return out
        return fq(out, AMAX[k])


def feats(model, x):
    with QMode():
        return model.encoder(model.backbone(x))


def model_forward_q(model):
    # full model forward for evaluation: quantised backbone/encoder, FP decoder
    orig = model.forward
    def fwd(x, *a, **k):
        return orig(x, *a, **k)
    return fwd


def calibrate(model, imgs, cal, n=256):
    STATE["mode"] = "calib"
    for i in range(len(AMAX)): AMAX[i] = torch.zeros_like(AMAX[i])
    with torch.no_grad():
        for i in range(0, n, 16):
            x = imgs[cal[i:i + 16]].cuda().permute(0, 3, 1, 2).float().div(255.0)
            feats(model, x)
    STATE["mode"] = "q"


def main():
    out = sys.argv[1]
    epochs = float(sys.argv[2]) if len(sys.argv) > 2 else 6
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    torch.manual_seed(0); random.seed(0)
    model, post, nf = qat.build()
    teacher = copy.deepcopy(model).eval()
    if os.environ.get("INIT"):  # start from another QAT checkpoint (plain weights)
        st = torch.load(os.environ["INIT"], map_location="cuda")["state"]
        model.load_state_dict({k: v for k, v in st.items() if not k.endswith("amax")}, strict=True)
        print("init from", os.environ["INIT"], flush=True)
    for p in teacher.parameters(): p.requires_grad_(False)
    # AIFI attention stays floating point unless QAIFI=1 (then TensorRT quantises it too: INT8_AIFI=1)
    if os.environ.get("QAIFI") != "1":
      model.encoder.encoder.register_forward_pre_hook(lambda m, i: STATE.__setitem__("skip", STATE["skip"] + 1))
      model.encoder.encoder.register_forward_hook(lambda m, i, o: STATE.__setitem__("skip", STATE["skip"] - 1))
    # evaluation runs the whole model; quantise exactly the backbone/encoder part
    for part in (model.backbone, model.encoder):
        pass
    orig_bb, orig_enc = model.backbone.forward, model.encoder.forward
    def enc_q(*a, **k):
        with QMode():
            return orig_enc(*a, **k)
    def bb_q(*a, **k):
        with QMode():
            return orig_bb(*a, **k)
    root = "data/SuperShip/train/images"
    files = sorted(os.listdir(root))
    with Pool(9) as pool:
        train = pool.map(qat.load, [os.path.join(root, f) for f in files], chunksize=8)
    imgs = torch.from_numpy(np.stack([t[0] for t in train])); del train
    cal_files = list(files); random.Random(20261109).shuffle(cal_files)
    idx_of = {f: i for i, f in enumerate(files)}
    cal = [idx_of[f] for f in cal_files[:256]]
    STATE["mode"] = "fp"
    print("FP ref AP50 %.4f" % qat.evaluate(model, post, "reference"), flush=True)
    calibrate(model, imgs, cal)
    print("call sites quantised:", len(AMAX), flush=True)
    # one QMode per backbone call and one per encoder call: call-site indices restart per mode,
    # so evaluation (model forward) must use the same split as feats(): backbone then encoder in one mode
    def full_q(x, *a, **k):
        with QMode():
            f = model.encoder(model.backbone(x))
        return model.decoder(f, *a, **k)
    model.forward = full_q
    print("PTQ (every tensor, max calibration): ref AP50 %.4f" % qat.evaluate(model, post, "reference"), flush=True)
    if epochs > 0:
        for p in model.decoder.parameters(): p.requires_grad_(False)
        params = [p for p in list(model.backbone.parameters()) + list(model.encoder.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        B = 8; iters = int(epochs * len(imgs) / B); t0 = time.time()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for it in range(iters):
            idx = [random.randrange(len(imgs)) for _ in range(B)]
            x = imgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
            if random.random() < 0.5: x = x.flip(3)
            with torch.no_grad(): tf = teacher.encoder(teacher.backbone(x))
            sf = feats(model, x)
            loss = sum(F.mse_loss(s, t) / t.pow(2).mean() for s, t in zip(sf, tf))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if (it + 1) % 200 == 0:
                calibrate(model, imgs, cal)
                print("it %d/%d loss %.5f %.0fs" % (it + 1, iters, loss.item(), time.time() - t0), flush=True)
            if (it + 1) % max(1, iters // 6) == 0:
                print("  it %d: ref AP50 %.4f" % (it + 1, qat.evaluate(model, post, "reference")), flush=True)
        calibrate(model, imgs, cal)
    print("final (re-calibrated): ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(model, post, "reference"), qat.evaluate(model, post, "val")), flush=True)
    del model.forward
    torch.save({"state": model.state_dict()}, out)


if __name__ == "__main__":
    main()
