import torch
import torch.nn as nn
import logging
from pathlib import Path
from monai.networks.nets import DenseNet121
from .utils_first_layer import expand_first_conv

class DenseNet121_3D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, pretrained_path: str = None):
        super().__init__()
        self.backbone = DenseNet121(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            init_features=64,
            growth_rate=32,
            block_config=(6, 12, 24, 16),
            bn_size=4,
            dropout_prob=0.0
        )
        if pretrained_path:
            self._load_pretrained(pretrained_path, in_channels)

    def _load_pretrained(self, path: str, in_ch: int):
        if not Path(path).exists():
            logging.warning(f"DenseNet121 weights missing at {path}; using random init")
            return
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        own = self.backbone.state_dict()
        adapted = {}
        for k, v in sd.items():
            k2 = k.replace("module.", "")
            if k2 == "features.conv0.weight" and v.ndim == 4:
                v = expand_first_conv(v, in_ch)
            if k2 in own and own[k2].shape == v.shape:
                adapted[k2] = v
        own.update(adapted)
        self.backbone.load_state_dict(own, strict=False)
        logging.info(f"DenseNet121_3D loaded {len(adapted)} layers from '{path}'")

    def forward(self, x: torch.Tensor):
        return {"class_logits": self.backbone(x)}

