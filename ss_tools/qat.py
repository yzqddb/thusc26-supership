"""INT8 quantisation-aware fine-tuning of the backbone + encoder convolutions, distilled from the
FP model itself on training images (no labels, no evaluation data in training).

Weights: per-output-channel symmetric INT8 (STE). Activations (conv inputs): per-tensor symmetric
INT8 with a learned scale (LSQ), initialised by max calibration on training images. Loss: MSE of
the three encoder output maps against the FP teacher (normalised per level). The decoder, the AIFI
attention and the postprocessor stay floating point.

python ss_tools/qat.py OUT.pth [EPOCHS] [LR]     (EPOCHS=0: calibration only = PTQ)
"""
import copy, json, os, random, subprocess, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, ".")
os.environ.setdefault("SS_EVAL_IDX", "1"); os.environ.setdefault("SS_NUM_QUERIES", "150")
N = int(os.environ.get("SS_N", "576"))


def load(path):
    im = Image.open(path).convert("RGB"); w, h = im.size
    return np.asarray(im.resize((N, N), Image.BILINEAR)), (w, h)


def fold(conv, bn):
    std = (bn.running_var + bn.eps).sqrt(); g = bn.weight / std
    conv.weight.data = conv.weight.data * g.reshape(-1, 1, 1, 1)
    b = conv.bias.data if conv.bias is not None else torch.zeros_like(bn.running_mean)
    conv.bias = nn.Parameter((b - bn.running_mean) * g + bn.bias)


def fold_all(m):
    n = 0
    for mod in m.modules():
        if hasattr(mod, "conv") and isinstance(getattr(mod, "bn", None), nn.BatchNorm2d):
            fold(mod.conv, mod.bn); mod.bn = nn.Identity(); n += 1
        if isinstance(mod, nn.Sequential) and "conv" in mod._modules and isinstance(mod._modules.get("norm"), nn.BatchNorm2d):
            fold(mod._modules["conv"], mod._modules["norm"]); mod._modules["norm"] = nn.Identity(); n += 1
    return n


def fq_lsq(x, s):
    g = 1.0 / (x.numel() * 127) ** 0.5
    s = s * g + (s - s * g).detach()
    q = torch.clamp(x / s, -128, 127)
    q = (q.round() - q).detach() + q
    return q * s


class QConv(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.log_s = nn.Parameter(torch.zeros((), device=conv.weight.device))
        self.register_buffer("amax", torch.zeros((), device=conv.weight.device))
        self.mode = "fp"

    def wq(self):
        w = self.conv.weight
        if self.mode == "export":  # constant scales (TensorRT needs Q/DQ scales to be initializers)
            ws = self.ws_const
        else:
            ws = (w.detach().abs().amax(dim=(1, 2, 3)) / 127).clamp(min=1e-8)
        # scale = max|w| / 127, so no weight reaches -128: (-128, 127) (ONNX's range) gives the same values
        lo = -128 if self.mode == "export" else -127
        return torch.fake_quantize_per_channel_affine(w, ws, torch.zeros_like(ws, dtype=torch.int32), 0, lo, 127)

    def forward(self, x):
        c = self.conv
        if self.mode == "calib":
            self.amax = torch.maximum(self.amax, x.detach().abs().amax())
            return c(x)
        if self.mode == "fp":
            return c(x)
        if self.mode == "export":
            xq = torch.fake_quantize_per_tensor_affine(x, float(self.log_s.exp()), 0, -128, 127)
        else:
            xq = fq_lsq(x, self.log_s.exp())
        return F.conv2d(xq, self.wq(), c.bias, c.stride, c.padding, c.dilation, c.groups)


def selected(conv, part):
    rule = os.environ.get("QRULE", "all")
    if rule == "all":
        return True
    heavy = conv.groups == 1 and conv.in_channels >= 64 and conv.out_channels >= 64
    if rule == "heavy":
        return heavy
    if rule == "enc":
        return heavy and part == "encoder"
    raise ValueError(rule)


def wrap(model):
    # QRULE: all (every conv of backbone + encoder), heavy (groups 1, >= 64 in/out channels), enc (heavy, encoder only)
    qs = []
    for pname in ("backbone", "encoder"):
        part = getattr(model, pname)
        for name, mod in list(part.named_modules()):
            for cn, child in list(mod.named_children()):
                if isinstance(child, nn.Conv2d) and selected(child, pname):
                    q = QConv(child); setattr(mod, cn, q); qs.append(q)
    return qs


def set_mode(qs, mode):
    for q in qs:
        if mode == "export":
            w = q.conv.weight.detach()
            q.ws_const = (w.abs().amax(dim=(1, 2, 3)) / 127).clamp(min=1e-8).clone()
        q.mode = mode


def build():
    from supership.fast_pipeline import build_runtime_fast
    cfg, model, post = build_runtime_fast("configs/dfine/dfine_hgnetv2_s_supership.yml", "weights/baseline.pth", "cuda", size=N)
    model = model.deploy().eval(); post = post.deploy().eval()
    nf = fold_all(model)
    return model, post, nf


def feats(m, x):
    return m.encoder(m.backbone(x))


_cache = {}
def evaluate(model, post, split):
    root = "data/SuperShip/%s" % split
    gt = "%s/annotations/instances_%s.json" % (root, split)
    meta = json.load(open(gt))["images"]
    if split not in _cache:
        with Pool(9) as pool:
            _cache[split] = pool.map(load, ["%s/images/%s" % (root, m["file_name"]) for m in meta], chunksize=8)
    items = _cache[split]; res = []
    with torch.no_grad():
        for i in range(0, len(meta), 16):
            ch = items[i:i + 16]
            x = torch.from_numpy(np.stack([c[0] for c in ch])).cuda().permute(0, 3, 1, 2).float().div(255.0)
            sz = torch.tensor([c[1] for c in ch], dtype=torch.float32, device="cuda")
            lab, box, sco = post(model(x), sz)
            lab, box, sco = lab.cpu().numpy(), box.cpu().numpy(), sco.cpu().numpy()
            for j in range(len(ch)):
                for q in range(lab.shape[1]):
                    x1, y1, x2, y2 = box[j, q].tolist()
                    res.append({"image_id": int(meta[i + j]["id"]), "category_id": int(lab[j, q]),
                                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)], "score": round(float(sco[j, q]), 5)})
    out = "/dev/shm/qat_%s.json" % split; json.dump(res, open(out, "w"))
    s = subprocess.run([sys.executable, "supership/score_submission.py", "--gt", gt, "--submission", out], capture_output=True, text=True).stdout
    return float([l.split()[-1] for l in s.splitlines() if "AP@0.50" in l][0])


def main():
    out = sys.argv[1]
    epochs = float(sys.argv[2]) if len(sys.argv) > 2 else 2
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    torch.manual_seed(0); random.seed(0)
    model, post, nf = build()
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    print("folded BN:", nf, "| FP ref AP50 %.4f" % evaluate(model, post, "reference"), flush=True)
    qs = wrap(model)
    print("quantised convs:", len(qs), flush=True)
    root = "data/SuperShip/train/images"
    files = sorted(os.listdir(root))
    with Pool(9) as pool:
        train = pool.map(load, [os.path.join(root, f) for f in files], chunksize=8)
    imgs = torch.from_numpy(np.stack([t[0] for t in train]))  # N,H,W,3 uint8 (CPU)
    del train
    order = list(range(len(imgs))); random.shuffle(order)
    set_mode(qs, "calib")
    with torch.no_grad():
        for i in range(0, 256, 16):
            x = imgs[order[i:i + 16]].cuda().permute(0, 3, 1, 2).float().div(255.0)
            feats(model, x)
    for q in qs:
        q.log_s.data = (q.amax.clamp(min=1e-6) / 127).log()
    set_mode(qs, "q")
    print("PTQ (max calibration): ref AP50 %.4f" % evaluate(model, post, "reference"), flush=True)
    if epochs > 0:
        scale_params = [q.log_s for q in qs]
        sp = set(id(p) for p in scale_params)
        wparams = [p for p in list(model.backbone.parameters()) + list(model.encoder.parameters()) if id(p) not in sp]
        for p in model.decoder.parameters(): p.requires_grad_(False)
        opt = torch.optim.AdamW([{"params": wparams, "lr": lr, "weight_decay": 0.0},
                                 {"params": scale_params, "lr": lr * 100, "weight_decay": 0.0}])
        B = 8; iters = int(epochs * len(imgs) / B); t0 = time.time()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for it in range(iters):
            idx = [random.randrange(len(imgs)) for _ in range(B)]
            x = imgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
            if random.random() < 0.5: x = x.flip(3)
            with torch.no_grad(): tf = feats(teacher, x)
            sf = feats(model, x)
            loss = sum(F.mse_loss(s, t) / t.pow(2).mean() for s, t in zip(sf, tf))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if (it + 1) % 100 == 0:
                print("it %d/%d loss %.5f %.0fs" % (it + 1, iters, loss.item(), time.time() - t0), flush=True)
            if (it + 1) % max(1, iters // 4) == 0 or it + 1 == iters:
                print("  it %d: ref AP50 %.4f" % (it + 1, evaluate(model, post, "reference")), flush=True)
    print("final: ref AP50 %.4f  val AP50 %.4f" % (evaluate(model, post, "reference"), evaluate(model, post, "val")), flush=True)
    torch.save({"state": model.state_dict()}, out)


if __name__ == "__main__":
    main()
