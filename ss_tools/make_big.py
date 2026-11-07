"""Build a hidden-set sized proxy (reference images replicated) under /tmp/ssd/big."""
import json, os, sys
src = "/tmp/ssd/reference"; dst = "/tmp/ssd/big"; reps = int(sys.argv[1]) if len(sys.argv) > 1 else 21
os.makedirs(dst + "/images", exist_ok=True)
meta = json.load(open(src + "/reference_images_meta.json"))
gt = json.load(open(src + "/annotations/instances_reference.json"))
images, anns = [], []
for r in range(reps):
    for im in meta["images"]:
        name = "r%02d_%s" % (r, im["file_name"]); p = os.path.join(dst, "images", name)
        if not os.path.exists(p): os.link(os.path.join(src, "images", im["file_name"]), p)
        images.append(dict(im, id=r * 100000 + im["id"], file_name=name))
json.dump({"images": images, "categories": meta["categories"]}, open(dst + "/meta.json", "w"))
print(len(images))
