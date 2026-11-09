"""Reference AP50 of an exported (u8 interface, batch B) ONNX graph with ONNX Runtime: python ss_tools/ort_eval.py MODEL.onnx [threads]"""
import json, subprocess, sys
import numpy as np, onnxruntime as ort
sys.path.insert(0, "."); sys.path.insert(0, "ss_tools")
import qat
from multiprocessing import Pool
so = ort.SessionOptions(); so.intra_op_num_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 9
sess = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
B = sess.get_inputs()[0].shape[0]
root = "data/SuperShip/reference"; gt = root + "/annotations/instances_reference.json"
meta = json.load(open(gt))["images"]
with Pool(9) as pool:
    items = pool.map(qat.load, [root + "/images/" + m["file_name"] for m in meta], chunksize=8)
res = []
for i in range(0, len(meta), B):
    ch = items[i:i + B]; k = len(ch); ch = ch + [ch[-1]] * (B - k)
    img = np.stack([c[0] for c in ch]).transpose(0, 3, 1, 2).copy()
    sz = np.array([c[1] for c in ch], np.int64)
    lab, box, sco = sess.run(None, {"images": img, "sizes": sz})
    for j in range(k):
        for q in range(lab.shape[1]):
            x1, y1, x2, y2 = box[j, q].tolist()
            res.append({"image_id": int(meta[i + j]["id"]), "category_id": int(lab[j, q]),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)], "score": round(float(sco[j, q]), 5)})
json.dump(res, open("/dev/shm/ort_ref.json", "w"))
s = subprocess.run([sys.executable, "supership/score_submission.py", "--gt", gt, "--submission", "/dev/shm/ort_ref.json"], capture_output=True, text=True).stdout
print(sys.argv[1], [l.split()[-1] for l in s.splitlines() if "AP@0.50" in l][0])
