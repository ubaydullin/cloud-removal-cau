from resource_limit import limit_resources

import os
import torch
import torch.nn as nn
import torch.optim as optim


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=13):
        super().__init__()
        def block(in_f, out_f, norm=True):
            layers = [nn.Conv2d(in_f, out_f, 4, stride=2, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        self.model = nn.Sequential(
            *block(in_ch, 64, norm=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1)
        )
    def forward(self, x):
        return self.model(x)


def run_gan_epoch(model, discriminator, loader, train_mode, device,
                   optimizer_G, optimizer_D, adv_criterion, criterion, ADV_WEIGHT):
    model.train() if train_mode else model.eval()
    discriminator.train() if train_mode else discriminator.eval()
    total_g_loss, total_d_loss, n_batches = 0.0, 0.0, 0
    for batch_idx, (c, cl, cm) in enumerate(loader):
        c, cl, cm = c.to(device), cl.to(device), cm.to(device)
        pred = model(c)
        if train_mode:
            if batch_idx % 4 == 0:
                optimizer_D.zero_grad()
                real_out = discriminator(cl)
                fake_out = discriminator(pred.detach())
                d_loss = 0.5 * (
                    adv_criterion(real_out, torch.ones_like(real_out) * 0.9) +
                    adv_criterion(fake_out, torch.zeros_like(fake_out) + 0.1)
                )
                d_loss.backward()
                optimizer_D.step()
            else:
                with torch.no_grad():
                    fake_out = discriminator(pred.detach())
                    real_out = discriminator(cl)
                    d_loss = 0.5 * (
                        adv_criterion(real_out, torch.ones_like(real_out)) +
                        adv_criterion(fake_out, torch.zeros_like(fake_out) + 0.1)
                    )

            optimizer_G.zero_grad()
            fake_out = discriminator(pred)
            adv_loss = adv_criterion(fake_out, torch.ones_like(fake_out))
            recon_loss = criterion(pred, cl, cm, c)
            g_loss = recon_loss + ADV_WEIGHT * adv_loss
            g_loss.backward()
            optimizer_G.step()
        else:
            with torch.no_grad():
                recon_loss = criterion(pred, cl, cm, c)
                fake_out = discriminator(pred)
                adv_loss = adv_criterion(fake_out, torch.ones_like(fake_out))
                g_loss = recon_loss + ADV_WEIGHT * adv_loss
                real_out = discriminator(cl)
                d_loss = 0.5 * (
                    adv_criterion(real_out, torch.ones_like(real_out)) +
                    adv_criterion(fake_out, torch.zeros_like(fake_out) + 0.1)
                )

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()
        n_batches += 1
    return total_g_loss / n_batches, total_d_loss / n_batches


def main():
    limit_resources(cpu_percent=85, ram_gb=36, gpu_memory_fraction=0.85)

    from setup import device
    from model import model
    from loss import criterion
    from split_data import train_loader, test_loader

    os.makedirs("output", exist_ok=True)

    # --- Hozirgi (81-epochda o'qitilgan eng yaxshi) modelni yuklaymiz ---
    BASE_MODEL_PATH = "output/finetuned_uzbekistan_v2_fixed.pth"
    model.load_state_dict(torch.load(BASE_MODEL_PATH, map_location=device, weights_only=True))
    print(f"Boshlang'ich model yuklandi: {BASE_MODEL_PATH}")

    discriminator = PatchDiscriminator(in_ch=13).to(device)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=1e-5, betas=(0.5, 0.999))
    adv_criterion = nn.BCEWithLogitsLoss()

    # Barcha qatlamlar allaqachon yaxshi o'qitilgan, shuning uchun yagona barqaror past lr beramiz
    optimizer_G = optim.Adam(model.parameters(), lr=1e-5, betas=(0.5, 0.999), weight_decay=1e-5)

    ADV_WEIGHT = 0.015      # Barqarorlik va o'tkirlik balansi
    GAN_EPOCHS = 15
    patience = 7

    CHECKPOINT_PATH = "output/gan_checkpoint.pth"
    FINAL_MODEL_PATH = "output/finetuned_uzbekistan_gan.pth"


    start_epoch = 1
    best_val = float('inf')
    best_state = None
    epochs_no_improve = 0

    if os.path.exists(CHECKPOINT_PATH):
        print(f"GAN checkpoint topildi: {CHECKPOINT_PATH} — davom etilyapti...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state'])
        discriminator.load_state_dict(ckpt['discriminator_state'])
        optimizer_G.load_state_dict(ckpt['optimizer_G_state'])
        optimizer_D.load_state_dict(ckpt['optimizer_D_state'])
        start_epoch = ckpt['epoch'] + 1
        best_val = ckpt['best_val']
        epochs_no_improve = ckpt['epochs_no_improve']
        if ckpt.get('best_state') is not None:
            best_state = ckpt['best_state']
        print(f"{start_epoch}-epoch'dan davom etyapti. Best G: {best_val:.4f}")
    else:
        print("GAN checkpoint topilmadi — noldan boshlanyapti.")

    for epoch in range(start_epoch, GAN_EPOCHS + 1):
        train_g, train_d = run_gan_epoch(
            model, discriminator, train_loader, True, device,
            optimizer_G, optimizer_D, adv_criterion, criterion, ADV_WEIGHT
        )
        val_g, val_d = run_gan_epoch(
            model, discriminator, test_loader, False, device,
            optimizer_G, optimizer_D, adv_criterion, criterion, ADV_WEIGHT
        )

        improved = val_g < best_val
        if improved:
            best_val = val_g
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(f"Epoch [{epoch}/{GAN_EPOCHS}] G: {train_g:.4f}/{val_g:.4f} | "
              f"D: {train_d:.4f}/{val_d:.4f} | Best G: {best_val:.4f}")

        torch.save({
            'epoch': epoch,
            'model_state': {k: v.cpu() for k, v in model.state_dict().items()},
            'discriminator_state': {k: v.cpu() for k, v in discriminator.state_dict().items()},
            'optimizer_G_state': optimizer_G.state_dict(),
            'optimizer_D_state': optimizer_D.state_dict(),
            'best_val': best_val,
            'epochs_no_improve': epochs_no_improve,
            'best_state': best_state,
        }, CHECKPOINT_PATH)
        print(f"  GAN checkpoint saqlandi: {CHECKPOINT_PATH}")

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    print(f"\nGAN fine-tuning completed")
    print(f"Saved to: {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()