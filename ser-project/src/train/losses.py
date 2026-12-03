import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class weighting `alpha`."""

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        if alpha is not None and not isinstance(alpha, torch.Tensor):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        if alpha is not None:
            self.register_buffer('alpha', alpha.float())
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        log_pt = -F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(log_pt)
        focal_loss = ((1.0 - pt) ** self.gamma) * (-log_pt)
        if self.alpha is not None:
            alpha = self.alpha.to(device=inputs.device, dtype=focal_loss.dtype)
            focal_loss = alpha[targets] * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        if self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def get_loss_fn(loss_type='ce', train_targets=None, n_classes=8, device='cpu'):
    """Return configured PyTorch loss module ('ce', 'focal', or 'cbfocal')."""
    if loss_type == 'ce':
        return nn.CrossEntropyLoss().to(device)

    if loss_type == 'focal':
        return FocalLoss(gamma=2.0).to(device)

    if loss_type == 'cbfocal':
        beta = 0.999
        alpha = None
        if train_targets is not None:
            counts = np.bincount(np.asarray(train_targets, dtype=np.int64), minlength=n_classes)
            effective_num = np.where(counts > 0, 1.0 - np.power(beta, counts), 1.0)
            weights = np.where(counts > 0, (1.0 - beta) / effective_num, 0.0)
            total_w = np.sum(weights)
            if total_w > 0:
                weights = weights / total_w * n_classes
            alpha = torch.tensor(weights, dtype=torch.float32, device=device)
        return FocalLoss(alpha=alpha, gamma=2.0).to(device)

    raise ValueError(f"Unknown loss_type: {loss_type}")


# Backward-compatibility alias
build = get_loss_fn
