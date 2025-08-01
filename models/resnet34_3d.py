import torch
import torch.nn as nn
import logging
from pathlib import Path
from monai.networks.nets import resnet34
from .utils_first_layer import expand_first_conv

class ResNet34_3D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, pretrained_path: str = None):
        super().__init__()
        # Build MONAI’s 3D ResNet-34
        self.backbone = resnet34(
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=num_classes
        )
        # Only load if a path is provided
        if pretrained_path:
            self._load_pretrained(pretrained_path, in_channels)

    def _load_pretrained(self, path: str, in_ch: int):
        if not Path(path).exists():
            logging.warning(f"ResNet34 weights not found at {path}, using random init")
            return
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        own = self.backbone.state_dict()
        adapted = {}
        for k, v in sd.items():
            k2 = k.replace("module.", "")
            if k2 == "conv1.weight" and v.ndim == 4:
                v = expand_first_conv(v, in_ch)
            if k2 in own and own[k2].shape == v.shape:
                adapted[k2] = v
        own.update(adapted)
        self.backbone.load_state_dict(own, strict=False)
        logging.info(f"ResNet34_3D loaded {len(adapted)} layers from '{path}'")

    def forward(self, x: torch.Tensor):
        return {"class_logits": self.backbone(x)}
