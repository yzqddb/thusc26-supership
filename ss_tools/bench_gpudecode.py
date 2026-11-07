"""GPU (nvJPEG via torchvision) batched decode throughput vs CPU, and pixel agreement."""
import os, sys, time
import numpy as np, torch, torchvision
from torchvision.io import decode_jpeg, ImageReadMode
d = sys.argv[1]
files = sorted(os.listdir(d))[:192]
datas = [torchvision.io.read_file(os.path.join(d, f)) for f in files]
for bs in (16, 64):
    for _ in range(2):
        decode_jpeg(datas[:bs], device="cuda", mode=ImageReadMode.RGB)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i in range(0, len(datas) - bs + 1, bs):
        out = decode_jpeg(datas[i:i + bs], device="cuda", mode=ImageReadMode.RGB)
    torch.cuda.synchronize(); n = (len(datas) // bs) * bs
    print("tv gpu decode bs=%d: %.3f ms/img wall" % (bs, (time.perf_counter() - t0) * 1e3 / n), flush=True)
g = decode_jpeg(datas[0], device="cuda", mode=ImageReadMode.RGB).cpu()
c = decode_jpeg(datas[0], mode=ImageReadMode.RGB)
diff = (g.int() - c.int()).abs()
print("gpu vs cpu pixels: max %d mean %.4f frac!=0 %.4f" % (diff.max(), diff.float().mean(), (diff > 0).float().mean()))
# Sampling / quality info
from PIL import Image
im = Image.open(os.path.join(d, files[0]))
print("jpeg info:", im.size, im.mode, getattr(im, "layer", None), im.info.get("progressive"), im.info.get("jfif"))
try:
    from PIL import JpegImagePlugin
    print("subsampling:", JpegImagePlugin.get_sampling(im), "quant tables:", len(im.quantization))
    print("q0 first row:", im.quantization[0][:8])
except Exception as e:
    print(e)
