"""Frozen copy of the baseline detector used as a feature-distillation teacher.

Returns the three HybridEncoder outputs (FPN/PAN features, stride 8/16/32) of the baseline model,
run at `size` (the baseline resolution); the student matches them (see RTv4.forward).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfTeacherModel(nn.Module):
    def __init__(self, config, weights, size=640):
        super().__init__()
        from ..core import YAMLConfig
        cfg = YAMLConfig(config)
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        cfg.yaml_cfg["eval_spatial_size"] = [size, size]
        # the config registry is shared with the student: restore the original widths explicitly
        cfg.yaml_cfg.setdefault("HybridEncoder", {})["elan_c3"] = None
        cfg.yaml_cfg.setdefault("DFINETransformer", {})["num_queries"] = 300
        model = cfg.model
        state = torch.load(weights, map_location="cpu")
        sd = state["ema"]["module"] if "ema" in state and "module" in state.get("ema", {}) else state["model"]
        sd = {k: v for k, v in sd.items() if k not in ("decoder.anchors", "decoder.valid_mask")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("SelfTeacherModel: missing", len(missing), "unexpected", len(unexpected))
        self.backbone = model.backbone
        self.encoder = model.encoder
        self.size = size
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, samples):
        x = samples
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        outs = self.encoder(self.backbone(x))
        if isinstance(outs, tuple):
            outs = outs[0]
        return [o.detach() for o in outs]
