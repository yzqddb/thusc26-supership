"""Single-core JPEG decode/resize timings for the candidate CPU paths."""
import os, sys, time
import numpy as np
from PIL import Image
from turbojpeg import TurboJPEG, TJPF_RGB
d = sys.argv[1]
files = sorted(os.listdir(d))[:100]
blobs = [open(os.path.join(d, f), "rb").read() for f in files]
jpeg = TurboJPEG(os.environ.get("SS_TURBOJPEG_LIB"))
def t(name, fn):
    fn(blobs[0]); t0 = time.perf_counter()
    for b in blobs: fn(b)
    print("%-28s %.3f ms/img" % (name, (time.perf_counter() - t0) * 1e3 / len(blobs)), flush=True)
import io
t("turbo full", lambda b: jpeg.decode(b, pixel_format=TJPF_RGB))
t("turbo 1/2", lambda b: jpeg.decode(b, pixel_format=TJPF_RGB, scaling_factor=(1, 2)))
t("turbo 5/8", lambda b: jpeg.decode(b, pixel_format=TJPF_RGB, scaling_factor=(5, 8)))
t("turbo full fastdct", lambda b: jpeg.decode(b, pixel_format=TJPF_RGB, flags=2048))
t("pil open+convert", lambda b: Image.open(io.BytesIO(b)).convert("RGB"))
t("pil +resize640", lambda b: Image.open(io.BytesIO(b)).convert("RGB").resize((640, 640), Image.BILINEAR))
a = jpeg.decode(blobs[0], pixel_format=TJPF_RGB); p = np.asarray(Image.open(io.BytesIO(blobs[0])).convert("RGB"))
print("turbo==pil pixels:", np.array_equal(a, p), a.shape, flush=True)
