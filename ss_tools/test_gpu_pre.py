"""Check GPU preprocessing kernels against the CPU baseline transform, and time them."""
import ctypes, os, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from PIL import Image
from supership.ship_pipeline import load_decoder
from supership.gpu_pre import GpuPre
d = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
dec = load_decoder()
files = sorted(os.listdir(d))[:n]
S = 1024; B = 16
pre = GpuPre([S], B)
W, H, SS = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
yuv = np.zeros((B, S * S * 3 // 2), np.uint8); rgb = np.zeros((B, S * S * 3), np.uint8); ref = []
for i, f in enumerate(files[:B]):
    blob = np.fromfile(os.path.join(d, f), dtype=np.uint8)
    assert dec.ss_decode_yuv(blob.ctypes.data, blob.size, yuv[i].ctypes.data, yuv[i].size, ctypes.byref(W), ctypes.byref(H), ctypes.byref(SS)) == 0
    assert dec.ss_decode_rgb(blob.ctypes.data, blob.size, 1, 1, rgb[i].ctypes.data, rgb[i].size, ctypes.byref(W), ctypes.byref(H)) == 0
    pil = np.asarray(Image.open(os.path.join(d, f)).convert("RGB").resize((640, 640), Image.BILINEAR))
    ref.append(pil)
ref = np.stack(ref)
dy = torch.from_numpy(yuv).cuda(); dr = torch.from_numpy(rgb).cuda()
out = torch.zeros((B, 640, 640, 3), dtype=torch.uint8, device="cuda")
st = torch.cuda.current_stream().cuda_stream
for kind, src in (("yuv", dy), ("rgb", dr)):
    out.zero_(); pre.run(kind, src, S, len(files[:B]), out, st); torch.cuda.synchronize()
    got = out.cpu().numpy()[: len(ref)]
    print("%s kernel vs PIL baseline: %d / %d values differ" % (kind, int((got != ref).sum()), ref.size), flush=True)
    for _ in range(3): pre.run(kind, src, S, B, out, st)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(50): pre.run(kind, src, S, B, out, st)
    torch.cuda.synchronize()
    print("%s kernels: %.4f ms/img" % (kind, (time.perf_counter() - t0) * 1e3 / (50 * B)), flush=True)
# Huffman-only + GPU IDCT path
from supership.ship_pipeline import coef_bytes
cb = coef_bytes(S)
coef = np.zeros((B, cb // 2), np.int16)
OW, OH = ctypes.c_int(), ctypes.c_int()
for i, f in enumerate(files[:B]):
    blob = np.fromfile(os.path.join(d, f), dtype=np.uint8)
    rc = dec.ss_decode_coef(blob.ctypes.data, blob.size, coef[i].ctypes.data, coef[i].nbytes, ctypes.byref(OW), ctypes.byref(OH))
    assert rc == 0, rc
dc = torch.from_numpy(coef).cuda()
out.zero_(); pre.run("coef", dc, S, len(files[:B]), out, st); torch.cuda.synchronize()
yb = pre.yuvbuf.cpu().numpy()[: len(ref)]
print("coef->YUV planes vs libjpeg-turbo YUV: %d / %d differ" % (int((yb != yuv[: len(ref)]).sum()), yb.size), flush=True)
got = out.cpu().numpy()[: len(ref)]
print("coef kernel vs PIL baseline: %d / %d values differ" % (int((got != ref).sum()), ref.size), flush=True)
for _ in range(3): pre.run("coef", dc, S, B, out, st)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(50): pre.run("coef", dc, S, B, out, st)
torch.cuda.synchronize()
print("coef kernels: %.4f ms/img" % ((time.perf_counter() - t0) * 1e3 / (50 * B)), flush=True)
import time as _t
blobs = [np.fromfile(os.path.join(d, f), dtype=np.uint8) for f in sorted(os.listdir(d))[:100]]
buf = np.zeros(cb // 2, np.int16)
t0 = _t.perf_counter()
for _ in range(3):
    for b in blobs: dec.ss_decode_coef(b.ctypes.data, b.size, buf.ctypes.data, buf.nbytes, ctypes.byref(OW), ctypes.byref(OH))
print("cpu huffman-only into slot: %.3f ms/img" % ((_t.perf_counter() - t0) * 1e3 / (3 * len(blobs))), flush=True)
