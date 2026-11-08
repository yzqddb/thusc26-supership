"""GPU throughput of the fused detector with pruned encoder ELAN width (random weights)."""
import os, sys, time
sys.path.insert(0, ".")
import torch
from engine.core import YAMLConfig
from supership.export_fused import Fused
from supership.trt_engine import build_engine, bench

size = int(sys.argv[1])
for spec in sys.argv[2:]:
    # spec: c3:layers:queries
    c3, layers, queries = [int(v) for v in spec.split(":")]
    cfg = YAMLConfig("configs/dfine/dfine_hgnetv2_s_supership.yml")
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    cfg.yaml_cfg["eval_spatial_size"] = [size, size]
    cfg.yaml_cfg["DFINETransformer"]["num_queries"] = queries
    cfg.yaml_cfg["HybridEncoder"]["elan_c3"] = c3
    cfg.yaml_cfg["DFINETransformer"]["num_layers"] = layers
    model = cfg.model.eval().deploy()
    post = cfg.postprocessor.deploy()
    fused = Fused(model, post, size, "none", net_size=size, topk=100).eval()
    x = torch.randint(0, 256, (16, size, size, 3), dtype=torch.uint8); s = torch.full((16, 2), 1024.0)
    onnx = "/tmp/pruned_%s.onnx" % spec.replace(":", "_")
    with torch.no_grad():
        fused(x, s)
        torch.onnx.export(fused, (x, s), onnx, input_names=["images", "sizes"], output_names=["labels", "boxes", "scores"],
                          opset_version=17, do_constant_folding=True)
    eng = "/tmp/pruned_%s.engine" % spec.replace(":", "_")
    build_engine(onnx, eng, fp16=True, level=3, timing_cache="runtime/timing.cache")
    print("c3=%d layers=%d queries=%d:" % (c3, layers, queries), end=" "); bench(eng)
