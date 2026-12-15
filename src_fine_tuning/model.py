import torch
import torch.nn as nn
import os

from setup import device


class ConvBlock(nn.Module):
  def __init__(self, in_ch, out_ch):
    super().__init__()
    self.block = nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )
  def forward(self, x):
    return self.block(x)


class AttentionGate(nn.Module):
  def __init__(self, F_g, F_1, F_int):
    super().__init__()
    self.W_g = nn.Sequential(
        nn.Conv2d(F_g, F_int, 1),
        nn.BatchNorm2d(F_int)
    )

    self.W_x = nn.Sequential(
        nn.Conv2d(F_1, F_int, 1),
        nn.BatchNorm2d(F_int)
    )

    self.psi = nn.Sequential(
        nn.Conv2d(F_int, 1, 1),
        nn.BatchNorm2d(1),
        nn.Sigmoid()
    )

    self.relu = nn.ReLU(inplace=True)

  def forward(self, g, x):
    g1 = self.W_g(g)
    x1 = self.W_x(x)

    if g1.shape != x1.shape:
      g1 = nn.functional.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)
    psi = self.relu(g1 + x1)
    psi = self.psi(psi)
    return x * psi


class UNetAttention(nn.Module):
  def __init__(self, in_ch=15, out_ch=13):
    super().__init__()
    # Encoder
    self.enc1 = ConvBlock(in_ch, 64)
    self.enc2 = ConvBlock(64, 128)
    self.enc3 = ConvBlock(128, 256)
    self.enc4 = ConvBlock(256, 512)
    self.pool = nn.MaxPool2d(2)

    # Bottleneck
    self.bottleneck = ConvBlock(512, 1024)

    # Attention Gates
    self.att4 = AttentionGate(512, 512, 256)
    self.att3 = AttentionGate(256, 256, 128)
    self.att2 = AttentionGate(128, 128, 64)
    self.att1 = AttentionGate(64,  64,  32)

    # Decoder - Bilinear Upsample + Conv2d
    # ConvTranspose2d dan farqli: silliq interpolatsiya → checkerboard artifact YO'Q
    # (Odena et al. "Deconvolution and Checkerboard Artifacts", Distill.pub, 2016)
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

    # output
    self.out = nn.Conv2d(64, out_ch, 1)
    self.sigmoid = nn.Sigmoid()

  def features(self, x):
    # Encoder
    e1 = self.enc1(x)
    e2 = self.enc2(self.pool(e1))
    e3 = self.enc3(self.pool(e2))
    e4 = self.enc4(self.pool(e3))

    # Bottleneck
    b = self.bottleneck(self.pool(e4))

    d4 = self.up4(b)
    e4 = self.att4(d4, e4)
    d4 = self.dec4(torch.cat([d4, e4], dim=1))

    d3 = self.up3(d4)
    e3 = self.att3(d3, e3)
    d3 = self.dec3(torch.cat([d3, e3], dim=1))

    d2 = self.up2(d3)
    e2 = self.att2(d2, e2)
    d2 = self.dec2(torch.cat([d2, e2], dim=1))

    d1 = self.up1(d2)
    e1 = self.att1(d1, e1)
    d1 = self.dec1(torch.cat([d1, e1], dim=1))

    return d1

  def forward(self, x):
    return self.sigmoid(self.out(self.features(x)))


class TemporalUNet(UNetAttention):
  """v5: input = 15 bands + the last clear S2 image (13).
  output = prior + gate * (cloudy - prior) + change
  gate (0..1) takes today's pixel where the sky is clear; change is the predicted surface change.
  Both start near zero, so an untrained head equals the "copy the last clear image" baseline.
  Samples whose prior is all zeros (none available) use the original direct head."""
  def __init__(self, out_ch=13):
    super().__init__(in_ch=15 + out_ch, out_ch=out_ch)
    self.change = nn.Conv2d(64, out_ch, 1)
    self.gate = nn.Conv2d(64, 1, 1)
    for head in (self.change, self.gate):
      nn.init.zeros_(head.weight)
      nn.init.zeros_(head.bias)
    nn.init.constant_(self.gate.bias, -3.0)

  def forward(self, x):
    prior = x[:, 15:]
    features = self.features(x)
    has_prior = (prior.abs().amax((1, 2, 3), keepdim=True) > 0).float()
    direct = self.sigmoid(self.out(features))
    gate = self.sigmoid(self.gate(features))
    temporal = prior + gate * (x[:, 2:15] - prior) + self.change(features)
    return has_prior * temporal + (1 - has_prior) * direct


model = UNetAttention(in_ch=15, out_ch=13).to(device)

# ── Pretrained weights yuklash ──────────────────────────────────────
checkpoint_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "output_data",
    "best_model_13band.pth"
)

if os.path.exists(checkpoint_path):
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_dict = model.state_dict()
    compatible = {k: v for k, v in state_dict.items()
                  if k in model_dict and model_dict[k].shape == v.shape}
    skipped = [k for k in state_dict if k not in compatible]
    model_dict.update(compatible)
    model.load_state_dict(model_dict)
    print(f"Pretrained weights loaded: {len(compatible)}/{len(state_dict)} layers matched")
    if skipped:
        print(f"Skipped layers: {skipped}")
    else:
        print("All layers loaded successfully.")
else:
    print(f"Checkpoint not found: {checkpoint_path}")
    print("Training model from scratch.")