import sys, numpy as np, onnxruntime as ort
a, b = sys.argv[1:3]
sa = ort.InferenceSession(a, providers=["CPUExecutionProvider"])
sb = ort.InferenceSession(b, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
feeds = {}
for i in sa.get_inputs():
    shp = [d if isinstance(d, int) else 8 for d in i.shape]
    if "uint8" in i.type: feeds[i.name] = rng.integers(0, 256, shp, dtype=np.uint8)
    elif "int64" in i.type: feeds[i.name] = np.full(shp, 1024, dtype=np.int64)
    else: feeds[i.name] = rng.random(shp, dtype=np.float32)
    print(i.name, i.type, shp)
oa = sa.run(None, feeds); ob = sb.run(None, feeds)
for x, y in zip(oa, ob):
    print(x.shape, "identical" if np.array_equal(x, y) else "max diff %g" % np.abs(x.astype(np.float64) - y).max())
