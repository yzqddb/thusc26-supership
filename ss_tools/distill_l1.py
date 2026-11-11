"""One-layer decoder distilled from the two-layer decoder (training images only, no labels).

The deployed model uses the first two decoder layers (eval_idx 1). This trains the parts of the decoder engine (B)
for eval_idx 0 -- decoder layer 0, its quality estimator (LQE), its score / box heads, the query position MLP and
the pre-box head -- so that the first layer's output reproduces the two-layer output. Backbone, encoder, query
selection and anchors (the encoder-part engine A) are frozen, so teacher and student select the same queries and A
is unchanged. Loss: BCE of the student's class logits against the teacher's probabilities plus L1 of the boxes,
both weighted by the teacher's top class probability, on the first B_QUERIES queries (the ones B decodes).

python ss_tools/distill_l1.py CKPT OUT.pth [EPOCHS] [LR]
Evaluation on the reference / validation sets happens once, after training (no checkpoint selection)."""
import os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
os.environ.setdefault("SS_NUM_QUERIES", "150")
import qat

QB = int(os.environ.get("B_QUERIES", "120"))


def build(eval_idx, ckpt):
    os.environ["SS_EVAL_IDX"] = str(eval_idx)
    model, post, _ = qat.build()
    st = torch.load(ckpt, map_location="cuda")["state"]; own = model.state_dict()
    skip = [k for k in st if k in own and st[k].shape != own[k].shape]
    assert set(skip) <= {"decoder.anchors", "decoder.valid_mask"}, skip
    missing, _ = model.load_state_dict({k: v for k, v in st.items() if k not in skip}, strict=False)
    # keys the checkpoint does not have (it was saved from the two-layer deployed model, which drops layer 0's score
    # head and LQE) keep the baseline weights qat.build() loaded; QAT never trained the decoder
    missing = [k for k in missing if k not in ("decoder.anchors", "decoder.valid_mask")]
    assert all(k.startswith("decoder.") for k in missing), missing[:10]
    if missing: print("from the baseline weights:", len(missing), "decoder tensors", flush=True)
    return model.eval(), post.eval()


def load_train():
    root = "data/SuperShip/train/images"
    files = sorted(os.listdir(root))
    with Pool(9) as pool:
        data = pool.map(qat.load, [os.path.join(root, f) for f in files], chunksize=8)
    return torch.from_numpy(np.stack([d[0] for d in data]))


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    epochs = float(sys.argv[3]) if len(sys.argv) > 3 else 8
    lr = float(sys.argv[4]) if len(sys.argv) > 4 else 5e-5
    torch.manual_seed(0); random.seed(0)
    teacher, _ = build(1, ckpt)
    student, post0 = build(0, ckpt)
    for p in list(teacher.parameters()) + list(student.parameters()):
        p.requires_grad_(False)
    d = student.decoder
    train = [d.decoder.layers, d.decoder.lqe_layers, d.dec_score_head, d.dec_bbox_head, d.query_pos_head, d.pre_bbox_head]
    params = []
    for m in train:
        for p in m.parameters():
            p.requires_grad_(True); params.append(p)
    print("trainable parameters: %d" % sum(p.numel() for p in params), flush=True)
    if os.environ.get("EVAL0"):
        print("before: ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(student, post0, "reference"), qat.evaluate(student, post0, "val")), flush=True)
    imgs = load_train()
    B = 16; iters = int(epochs * len(imgs) / B)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    for it in range(iters):
        idx = [random.randrange(len(imgs)) for _ in range(B)]
        x = imgs[idx].cuda().permute(0, 3, 1, 2).float().div(255.0)
        if random.random() < 0.5:
            x = x.flip(3)
        with torch.no_grad():
            f = teacher.encoder(teacher.backbone(x))
            t = teacher.decoder(f)
            tl, tb = t["pred_logits"][:, :QB], t["pred_boxes"][:, :QB]
            tp = tl.sigmoid(); w = tp.amax(-1)
        s = student.decoder(f)
        sl, sb = s["pred_logits"][:, :QB], s["pred_boxes"][:, :QB]
        lc = (F.binary_cross_entropy_with_logits(sl, tp, reduction="none").mean(-1) * (0.1 + w)).mean()
        lb = (((sb - tb).abs().sum(-1)) * w).mean()
        loss = lc + 5.0 * lb
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (it + 1) % 100 == 0:
            print("it %d/%d loss %.5f (cls %.5f box %.5f) %.0fs" % (it + 1, iters, loss.item(), lc.item(), lb.item(), time.time() - t0), flush=True)
    student.eval()
    torch.save({"state": student.state_dict()}, out)
    print("final: ref AP50 %.4f  val AP50 %.4f" % (qat.evaluate(student, post0, "reference"), qat.evaluate(student, post0, "val")), flush=True)


if __name__ == "__main__":
    main()
