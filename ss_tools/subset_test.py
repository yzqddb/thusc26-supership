"""Run the installed worker on the first n reference images for several n and compare every image's detections
with the full 200-image run: python subset_test.py"""
import json, os, subprocess, sys
root = "data/SuperShip/reference"
meta = json.load(open(root + "/reference_images_meta.json"))
os.makedirs("output/tmp/subset", exist_ok=True)
def run(n):
    m = dict(meta); m["images"] = meta["images"][:n]
    mf = "output/tmp/subset/meta_%d.json" % n; out = "output/tmp/subset/out_%d.json" % n
    json.dump(m, open(mf, "w"))
    r = subprocess.run([sys.executable, "supership/benchmark_submission_close.py", "--image-dir", root + "/images", "--meta-file", mf,
                        "--output-file", out, "--runs", "1", "--", "env", "PYTHON_BIN=" + sys.executable, "bash", "run.sh", "--worker"],
                       capture_output=True, text=True)
    path = out.replace(".json", ".run1.json")
    if not os.path.exists(path): path = out
    if r.returncode != 0 or not os.path.exists(path):
        return None, (r.stdout + r.stderr)[-300:]
    by = {}
    for d in json.load(open(path)): by.setdefault(d["image_id"], []).append((d["category_id"], d["score"], tuple(d["bbox"])))
    return by, ""
full, err = run(len(meta["images"]))
assert full is not None, err
print("full run:", len(full), "images,", sum(map(len, full.values())), "detections")
for n in [1, 8, 9, 17, 33, 40, 100]:
    by, err = run(n)
    if by is None: print(n, "FAILED", err); continue
    ids = [im["id"] for im in meta["images"][:n]]
    ok = set(by) == set(ids); maxd = 0.0; diff = 0; boxd = 0.0
    for i in ids:
        a, b = full.get(i, []), by.get(i, [])
        if len(a) != len(b): diff += 1; continue
        for cls in set(x[0] for x in a) | set(x[0] for x in b):
            sa = sorted((x for x in a if x[0] == cls), key=lambda x: -x[1]); sb = sorted((x for x in b if x[0] == cls), key=lambda x: -x[1])
            if len(sa) != len(sb): diff += 1; break
            for x, y in zip(sa, sb):
                maxd = max(maxd, abs(x[1] - y[1]))
                if x[1] > 0.3: boxd = max(boxd, max(abs(p - q) for p, q in zip(x[2], y[2])))
    print("n=%3d images ok=%s detections=%d images differing in count=%d max score difference (rank-matched per class)=%.5f max box difference of detections scoring > 0.3 = %.2f px" % (n, ok, sum(map(len, by.values())), diff, maxd, boxd))
