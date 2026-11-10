"""Lower-resolution student with INT8 QAT, distilled without labels from the FP baseline at a higher
input resolution: the student's three encoder output maps (input SS_N) are matched to the teacher's
(input QTEACH_N) resized to the student's grid. Same quantisation simulation as qat_qdq.py.

SS_N=544 QTEACH_N=640 QPLACE=list QLIST=ss_tools/int8/qlist_union.json [QINIT=ckpt] [QMODE=fp] [QDEC=1]
    python ss_tools/qat_res.py OUT.pth [EPOCHS] [LR]
QMODE=fp: no quantisation (resolution distillation only). QDEC=1: also train the decoder with an
output-feature loss (decoder hidden states are not matched; only encoder maps are)."""
import os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
import qat, qat_qdq as Q

NT = int(os.environ.get("QTEACH_N", qat.N))
FP = os.environ.get("QMODE", "q") == "fp"


def load_t(path):
    return np.asarray(Image.open(path).convert("RGB").resize((NT, NT), Image.BILINEAR))


def build_teacher():
    from supership.fast_pipeline import build_runtime_fast
    _, model, _ = build_runtime_fast("configs/dfine/dfine_hgnetv2_s_supership.yml", "weights/baseline.pth", "cuda", size=NT)
    model = model.deploy().eval(); qat.fold_all(model)
    for p in model.parameters(): p.requires_grad_(False)
    return model


def calib(model, imgs, cal):
    if FP:
        Q.ST["mode"] = "fp"
    else:
        Q.calibrate(model, imgs, cal)


def main():
    out = sys.argv[1]
    epochs = float(sys.argv[2]) if len(sys.argv) > 2 else 8
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    torch.manual_seed(0); random.seed(0)
    model, post, nf = qat.build()
    if os.environ.get("QINIT"):
        # decoder.anchors / valid_mask depend on the input size: keep the ones built for this size
        st = torch.load(os.environ["QINIT"], map_location="cuda")["state"]
        own = model.state_dict()
        skipped = [k for k in st if k in own and st[k].shape != own[k].shape]
        assert set(skipped) <= {"decoder.anchors", "decoder.valid_mask"}, skipped
        model.load_state_dict({k: v for k, v in st.items() if k not in skipped}, strict=False)
    teacher = build_teacher()
    Q.setup(model); Q.discover(model)
    imgs, cal = Q.load_cal()
    if NT != qat.N:
        root = "data/SuperShip/train/images"
        with Pool(9) as pool:
            timgs = torch.from_numpy(np.stack(pool.map(load_t, [os.path.join(root, f) for f in sorted(os.listdir(root))], chunksize=8)))
    else:
        timgs = imgs
    print("student %d teacher %d mode %s images %d" % (qat.N, NT, "fp" if FP else "int8", len(imgs)), flush=True)
    calib(model, imgs, cal)
    print("init: ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(model, post, "reference"), qat.evaluate(model, post, "val")), flush=True)
    if epochs > 0:
        for p in model.decoder.parameters(): p.requires_grad_(False)
        params = [p for p in list(model.backbone.parameters()) + list(model.encoder.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        B = 8; iters = int(epochs * len(imgs) / B); t0 = time.time()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for it in range(iters):
            idx = [random.randrange(len(imgs)) for _ in range(B)]
            x = imgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
            xt = timgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
            if random.random() < 0.5: x = x.flip(3); xt = xt.flip(3)
            with torch.no_grad():
                tf = teacher.encoder(teacher.backbone(xt))
            sf = Q.run_q(model, x)
            loss = 0.0
            for s, t in zip(sf, tf):
                if t.shape[-2:] != s.shape[-2:]:
                    t = F.interpolate(t, size=s.shape[-2:], mode="bilinear", antialias=True, align_corners=False)
                loss = loss + F.mse_loss(s, t) / t.pow(2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if (it + 1) % 200 == 0:
                calib(model, imgs, cal)
                print("it %d/%d loss %.5f %.0fs" % (it + 1, iters, loss.item(), time.time() - t0), flush=True)
            if (it + 1) % max(1, iters // 4) == 0 and it + 1 < iters:
                calib(model, imgs, cal)
                print("  it %d: ref AP50 %.4f  val AP50 %.4f" % (it + 1, qat.evaluate(model, post, "reference"), qat.evaluate(model, post, "val")), flush=True)
        calib(model, imgs, cal)
    print("final: ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(model, post, "reference"), qat.evaluate(model, post, "val")), flush=True)
    del model.forward
    torch.save({"state": model.state_dict()}, out)


if __name__ == "__main__":
    main()
