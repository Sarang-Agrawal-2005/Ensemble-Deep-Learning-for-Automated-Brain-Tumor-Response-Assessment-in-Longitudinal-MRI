import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction

    def forward(self, pred, target):
        ce = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce)
        fl = (1 - pt) ** self.gamma * ce
        if self.alpha is not None:
            # If alpha is a sequence/tensor of class weights:
            if isinstance(self.alpha, (list, tuple, torch.Tensor)):
                alpha_t = torch.tensor(self.alpha, device=pred.device)[target]
                fl = alpha_t * fl
            else:
                # Scalar alpha
                fl = self.alpha * fl

        if self.reduction == 'mean':
            return fl.mean()
        if self.reduction == 'sum':
            return fl.sum()
        return fl

class CombinedLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cw = torch.tensor(cfg['class_handling']['weights'], dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=cfg['class_handling']['label_smoothing'])
        self.focal = FocalLoss(alpha=cfg['class_handling']['focal_alpha'],
                               gamma=cfg['class_handling']['focal_gamma'])
        self.reg = nn.SmoothL1Loss()

    def forward(self, out, tgt):
        ce = self.ce(out['class_logits'], tgt['labels'])
        fl = self.focal(out['class_logits'], tgt['labels'])
        cls_loss = 0.6*ce + 0.4*fl
        if 'volume_change' in out:
            r = self.reg(out['volume_change'], tgt.get('volume_change', torch.zeros_like(out['volume_change'])))
            total = cls_loss + 0.2*r
            return total, {'total': total, 'cls': cls_loss, 'reg': r}
        return cls_loss, {'total': cls_loss}
