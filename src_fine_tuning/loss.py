import torch
import torch.nn as nn
import torch.optim as optim
from pytorch_msssim import MS_SSIM

from setup import device
from model import model


class OptionalVGGPerceptualRGB(nn.Module):
    def __init__(self, rgb_band_indices=(3, 2, 1)):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.rgb_band_indices = rgb_band_indices
        self.register_buffer(
            "imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, pred, target):
        b4, b3, b2 = self.rgb_band_indices
        pred_rgb = torch.stack([pred[:, b4], pred[:, b3], pred[:, b2]], dim=1).clamp(0, 1)
        target_rgb = torch.stack([target[:, b4], target[:, b3], target[:, b2]], dim=1).clamp(0, 1)

        pred_rgb = (pred_rgb - self.imagenet_mean) / self.imagenet_std
        target_rgb = (target_rgb - self.imagenet_mean) / self.imagenet_std

        pred_feat = self.vgg(pred_rgb)
        target_feat = self.vgg(target_rgb)
        return nn.functional.l1_loss(pred_feat, target_feat)

def gradient_loss(pred, target):
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return (torch.abs(pred_dx - target_dx).mean() +
            torch.abs(pred_dy - target_dy).mean())


def spectral_angle_loss(pred, target):
    """Ranglar orasidagi burchakni kamaytirish — rang to'g'riligini ta'minlaydi.
    SAM (Spectral Angle Mapper) ga asoslangan loss.
    """
    dot = (pred * target).sum(dim=1, keepdim=True)
    norm_p = pred.norm(dim=1, keepdim=True).clamp(min=1e-8)
    norm_t = target.norm(dim=1, keepdim=True).clamp(min=1e-8)
    cos_sim = (dot / (norm_p * norm_t)).clamp(-1, 1)
    return (1 - cos_sim).mean()


class CombinedLoss(nn.Module):
    def __init__(
        self,
        cloud_weight: float = 3.0,
        l1_weight: float = 0.6,
        msssim_weight: float = 0.4,
        perceptual_weight: float = 0.05,
        gradient_weight: float = 0.05,
        spectral_weight: float = 0.1,
        identity_weight: float = 0.3,
        num_channels: int = 13,
        data_range: float = 1.0,
        msssim_win_size: int = 7,
        use_charbonnier: bool = False,
        charbonnier_eps: float = 1e-3,
        use_perceptual: bool = True,    
    ):
        super().__init__()
        assert abs((l1_weight + msssim_weight) - 1.0) < 1e-6, (
            "l1_weight + msssim_weight 1.0 ga teng bo'lishi kerak"
        )

        self.cloud_weight = cloud_weight
        self.l1_weight = l1_weight
        self.msssim_weight = msssim_weight
        self.perceptual_weight = perceptual_weight
        self.gradient_weight = gradient_weight
        self.spectral_weight = spectral_weight
        self.identity_weight = identity_weight
        self.use_perceptual = use_perceptual
        self.data_range = data_range

        self.use_charbonnier = use_charbonnier
        self.charbonnier_eps = charbonnier_eps
        self.l1 = nn.L1Loss(reduction='none')

        self.ms_ssim_module = MS_SSIM(
            data_range=data_range,
            size_average=True,
            channel=num_channels,
            win_size=msssim_win_size,
        )

        if self.use_perceptual:
            self.perceptual_module = OptionalVGGPerceptualRGB()

    def _charbonnier(self, pred, target):
        diff = pred - target
        return torch.sqrt(diff * diff + self.charbonnier_eps ** 2)

    def forward(self, pred, target, cloud_mask, input_cloudy=None):
        weight_map = 1.0 + cloud_mask * (self.cloud_weight - 1.0)  

        if self.use_charbonnier:
            fidelity_map = self._charbonnier(pred, target)
        else:
            fidelity_map = self.l1(pred, target)

        weighted_fidelity = (fidelity_map * weight_map).mean()

        pred_c = pred.clamp(0.0, self.data_range)
        target_c = target.clamp(0.0, self.data_range)

        msssim_val = self.ms_ssim_module(pred_c, target_c)

        if torch.isnan(msssim_val) or torch.isinf(msssim_val):
            msssim_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        else:
            msssim_loss = 1.0 - msssim_val

        loss = self.l1_weight * weighted_fidelity + self.msssim_weight * msssim_loss

        if self.use_perceptual:
            perceptual_loss = self.perceptual_module(pred_c, target_c)
            loss = loss + self.perceptual_weight * perceptual_loss

        grad_loss = gradient_loss(pred_c, target_c)
        loss = loss + self.gradient_weight * grad_loss

        # Spectral angle loss — rang to'g'riligini saqlash uchun
        sam_loss = spectral_angle_loss(pred_c, target_c)
        loss = loss + self.spectral_weight * sam_loss

        if input_cloudy is not None and self.identity_weight > 0:
            input_s2 = input_cloudy[:, 2:]  # 13 ta S2 band
            # Faqat haqiqatan toza (bulutsiz, soyasiz) piksellar — threshold 0.02
            clear_mask = (torch.abs(input_s2 - target_c) < 0.02).float()
            identity_loss = (clear_mask * torch.abs(pred_c - input_s2)).sum() / (clear_mask.sum() + 1e-8)
            loss = loss + self.identity_weight * identity_loss

       
        return loss


# ── Loss funksiyasi ─────────────────────────────────────────────────
criterion = CombinedLoss(
    cloud_weight=3.0,
    l1_weight=0.5,             # Charbonnier bilan birga ishlaydi
    msssim_weight=0.5,         # SSIM ni kuchaytirish — 0.90+ uchun
    perceptual_weight=0.03,    # Minimal — faqat tuzilmaviy nazorat uchun
    gradient_weight=0.10,      # OSHIRILDI: xiralikni yo'qotib, qirralarni tiklaydi
    spectral_weight=0.25,      # OSHIRILDI (0.15->0.25): suv va yer ranglarini to'g'ri bo'yash uchun
    identity_weight=0.4,       # Toza joylarni himoyalash
    use_charbonnier=True,      # L1 o'rniga Charbonnier — xiralikni kamaytiradi
    charbonnier_eps=1e-3,
    use_perceptual=True,
).to(device)

# ── Training parametrlari (100 ta epochlik to'liq rejim) ───────────
EPOCHS = 100
patience = 20

# ── Optimizer — Differential Learning Rate ─────────────────────────
# up1-4 (Bilinear+Conv2d) — noldan o'rganadi → yuqori LR
# Qolgan barcha layerlar (enc, bottleneck, att, dec) — pretrained → past LR
_up_params = (
    list(model.up4.parameters()) + list(model.up3.parameters()) +
    list(model.up2.parameters()) + list(model.up1.parameters())
)
_up_ids = set(id(p) for p in _up_params)
_pretrained_params = [p for p in model.parameters() if id(p) not in _up_ids]

optimizer = optim.AdamW([
    {'params': _pretrained_params, 'lr': 5e-5, 'weight_decay': 1e-4},  # pretrained
    {'params': _up_params,         'lr': 2e-4, 'weight_decay': 1e-4},  # noldan
])
print(f"Optimizer: pretrained={len(_pretrained_params)} params @ lr=5e-5 | "
      f"up1-4 (yangi)={len(_up_params)} params @ lr=2e-4")

# ── Scheduler — LR Warmup + Cosine Annealing ───────────────────────
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

warmup_epochs = 5
warmup_scheduler = LinearLR(
    optimizer, start_factor=0.1, total_iters=warmup_epochs
)
cosine_scheduler = CosineAnnealingLR(
    optimizer, T_max=EPOCHS - warmup_epochs, eta_min=1e-7
)
scheduler = SequentialLR(
    optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Fine-tuning: {total_params:,} parametr, lr=5e-5, warmup={warmup_epochs} epoch")