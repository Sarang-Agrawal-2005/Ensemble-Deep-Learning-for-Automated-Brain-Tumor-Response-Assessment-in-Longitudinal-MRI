import torch

def expand_first_conv(weight_2d: torch.Tensor, out_ch: int) -> torch.Tensor:
    """
    Expand pretrained RGB kernels (out,3,k,k) to 3D (out,out_ch,3,k,k).
    Replicates depth=3 and copies RGB into channels 0–2, fills 3–out_ch with mean(RGB).
    """
    if weight_2d.ndim == 4:  # [out,3,k,k] → add depth=3
        weight_2d = weight_2d.unsqueeze(2).repeat(1, 1, 3, 1, 1) / 3.0
    out, _, d, h, w = weight_2d.shape
    expanded = torch.zeros(out, out_ch, d, h, w, device=weight_2d.device)
    expanded[:, :3] = weight_2d
    rgb_mean = weight_2d.mean(dim=1, keepdim=True)
    for c in range(3, out_ch):
        expanded[:, c:c+1] = rgb_mean
    return expanded
