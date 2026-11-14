import torch
import torch.nn as nn
import torch.optim as optim

try:
    from pytorch_msssim import MS_SSIM
except ImportError:
    class MS_SSIM(nn.Module):
        def __init__(self, data_range=1.0, size_average=True, channel=13, win_size=7):
            super().__init__()
            self.data_range = data_range
        def forward(self, x, y):
            return 1.0 - torch.mean(torch.abs(x - y))


def gradient_loss(pred, target):
    """Compute first-order spatial gradient difference."""
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return torch.abs(pred_dx - target_dx).mean() + torch.abs(pred_dy - target_dy).mean()


def spectral_angle_loss(pred, target):
    """Spectral Angle Mapper (SAM) loss across spectral bands."""
    dot = (pred * target).sum(dim=1, keepdim=True)
    norm_p = pred.norm(dim=1, keepdim=True).clamp(min=1e-8)
    norm_t = target.norm(dim=1, keepdim=True).clamp(min=1e-8)
    cos_sim = (dot / (norm_p * norm_t)).clamp(-1.0, 1.0)
    return (1.0 - cos_sim).mean()


class SafePretrainLoss(nn.Module):
    def __init__(
        self,
        cloud_weight: float = 2.0,
        l1_weight: float = 0.5,
        msssim_weight: float = 0.5,
        gradient_weight: float = 0.05,
        spectral_weight: float = 0.15,
        identity_weight: float = 0.25,
        num_channels: int = 13,
        data_range: float = 1.0,
        charbonnier_eps: float = 1e-3,
    ):
        super().__init__()
        self.cloud_weight = cloud_weight
        self.l1_weight = l1_weight
        self.msssim_weight = msssim_weight
        self.gradient_weight = gradient_weight
        self.spectral_weight = spectral_weight
        self.identity_weight = identity_weight
        self.charbonnier_eps = charbonnier_eps
        self.data_range = data_range

        self.ms_ssim_module = MS_SSIM(
            data_range=data_range,
            size_average=True,
            channel=num_channels,
            win_size=7,
        )

    def _charbonnier(self, pred, target):
        diff = pred - target
        return torch.sqrt(diff * diff + self.charbonnier_eps ** 2)

    def forward(self, pred, target, cloud_mask, input_cloudy=None):
        weight_map = 1.0 + cloud_mask * (self.cloud_weight - 1.0)
        fidelity = self._charbonnier(pred, target)
        weighted_l1 = (fidelity * weight_map).mean()

        pred_f32 = pred.float().clamp(0.0, self.data_range)
        target_f32 = target.float().clamp(0.0, self.data_range)

        msssim_val = self.ms_ssim_module(pred_f32, target_f32)
        if torch.isnan(msssim_val) or torch.isinf(msssim_val):
            msssim_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        else:
            msssim_loss = 1.0 - msssim_val

        total_loss = self.l1_weight * weighted_l1 + self.msssim_weight * msssim_loss

        if self.gradient_weight > 0:
            total_loss = total_loss + self.gradient_weight * gradient_loss(pred_f32, target_f32)

        if self.spectral_weight > 0:
            total_loss = total_loss + self.spectral_weight * spectral_angle_loss(pred_f32, target_f32)

        if input_cloudy is not None and self.identity_weight > 0:
            s2_input = input_cloudy[:, 2:].float()
            clear_mask = (torch.abs(s2_input - target_f32) < 0.02).float()
            if clear_mask.sum() > 0:
                id_loss = (clear_mask * torch.abs(pred_f32 - s2_input)).sum() / (clear_mask.sum() + 1e-8)
                total_loss = total_loss + self.identity_weight * id_loss

        return total_loss


def build_loss_and_optimizer(model, lr=5e-5, weight_decay=1e-4, epochs=25):
    """Instantiate criterion, optimizer, and learning rate scheduler."""
    criterion = SafePretrainLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    return criterion, optimizer, scheduler
