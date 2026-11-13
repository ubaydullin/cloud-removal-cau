"""
model.py - Attention U-Net Modeli (Pretraining va Fine-tuning 100% mos)

Arxitektura:
- 15 ta Kirish kanali: 2 SAR (VV, VH) + 13 Sentinel-2 optik bandlar
- 13 ta Chiqish kanali: 13 Sentinel-2 tiklangan toza optik bandlar
- Attention Gates: Qor va bulut orasidagi kontrastni chuqur ajratadi
- Bilinear Resize-Conv (nn.Upsample + nn.Conv2d): Checkerboard artifactlarini yo'qotadi
- Layer nomlari src_fine_tuning/model.py bilan 100% bir xil (to'g'ridan-to'g'ri transfer bo'ladi)
"""

import os
import torch
import torch.nn as nn
from setup import device, IN_CHANNELS, OUT_CHANNELS


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_1, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_1, F_int, 1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = nn.functional.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class UNetAttention(nn.Module):
    def __init__(self, in_ch=15, out_ch=13):
        super().__init__()
        # ── Encoder ──────────────────────────────────────────────
        self.enc1 = ConvBlock(in_ch, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2)

        # ── Bottleneck ───────────────────────────────────────────
        self.bottleneck = ConvBlock(512, 1024)

        # ── Attention Gates ──────────────────────────────────────
        self.att4 = AttentionGate(512, 512, 256)
        self.att3 = AttentionGate(256, 256, 128)
        self.att2 = AttentionGate(128, 128, 64)
        self.att1 = AttentionGate(64,  64,  32)

        # ── Decoder (Bilinear Resize-Conv) ──────────────────────
        # Transposed conv o'rniga Bilinear + Conv2d: silliq va sifatli qirralar
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(1024, 512, 3, padding=1)
        )
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(512, 256, 3, padding=1)
        )
        self.dec3 = ConvBlock(512, 256)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1)
        )
        self.dec2 = ConvBlock(256, 128)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1)
        )
        self.dec1 = ConvBlock(128, 64)

        # ── Chiqish qatlami ──────────────────────────────────────
        self.out = nn.Conv2d(64, out_ch, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder + Attention Skip Connections
        d4 = self.up4(b)
        e4_att = self.att4(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4_att], dim=1))

        d3 = self.up3(d4)
        e3_att = self.att3(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3_att], dim=1))

        d2 = self.up2(d3)
        e2_att = self.att2(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2_att], dim=1))

        d1 = self.up1(d2)
        e1_att = self.att1(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1_att], dim=1))

        return self.sigmoid(self.out(d1))


def build_model(in_ch=IN_CHANNELS, out_ch=OUT_CHANNELS, target_device=device):
    """Modelni yaratish va qurilmaga yuklash."""
    net = UNetAttention(in_ch=in_ch, out_ch=out_ch).to(target_device)
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[*] UNetAttention yaratildi | Jami parametrlar: {total_params / 1e6:.2f}M | Trainable: {trainable_params / 1e6:.2f}M")
    return net


def save_pretrained_weights(model, save_path):
    """
    Faqat model state_dict'ni saqlaydi (Fine-tuning uchun 100% mos formatda).
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[✓] Pretrained vaznlar muvaffaqiyatli saqlandi: {save_path}")


def load_pretrained_weights(model, load_path, target_device=device):
    """
    Saqlangan vaznlarni tekshirib, xavfsiz yuklaydi.
    """
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Vazn fayli topilmadi: {load_path}")
    
    state = torch.load(load_path, map_location=target_device, weights_only=True)
    if 'model_state' in state:
        state = state['model_state']
    
    model_state = model.state_dict()
    matched = {k: v for k, v in state.items() if k in model_state and model_state[k].shape == v.shape}
    missing = [k for k in model_state if k not in matched]
    unexpected = [k for k in state if k not in model_state]
    
    model.load_state_dict(matched, strict=False)
    print(f"[*] Yuklangan qatlamlar: {len(matched)}/{len(model_state)}")
    if missing:
        print(f"[!] Yuklanmagan qatlamlar: {len(missing)} ta")
    if unexpected:
        print(f"[!] Mos kelmagan qatlamlar: {len(unexpected)} ta")
    return model


if __name__ == "__main__":
    m = build_model()
    dummy = torch.randn(2, IN_CHANNELS, 256, 256).to(device)
    out = m(dummy)
    print(f"Test forward muvaffaqiyatli! Kirish: {dummy.shape} -> Chiqish: {out.shape}")
