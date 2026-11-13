"""
train.py - SEN12MS-CR-TS Pretraining Asosiy Dasturi

Xususiyatlari:
1. Mixed Precision (PyTorch AMP) - GPU da 2x tezroq va 50% kam VRAM.
2. Gradient Clipping (0.5) - Gradient portlashidan to'liq himoya.
3. Scene-Level Train / Validation loop (zero leakage).
4. Avtomatik Checkpoint saqlash:
   - best_pretrained_sen12ms_model.pth (faqat model weights - to'g'ridan-to'g'ri fine-tuningga mos)
   - pretrain_checkpoint.pth (o'qitishni to'xtab qolgan joyidan davom ettirish uchun)

Ishga tushirish:
  python train.py
  python train.py --epochs 30 --batch_size 16 --lr 5e-5
  python train.py --resume
"""

import os
import sys
import time
import argparse
import numpy as np
import torch

from setup import (
    device,
    PATCH_SAVE_DIR,
    MODEL_SAVE_DIR,
    BEST_MODEL_PATH,
    CHECKPOINT_PATH,
    TRAIN_BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EPOCHS,
    GRAD_CLIP,
)
from model import build_model, save_pretrained_weights
from loss import build_loss_and_optimizer
from split_data import get_dataloaders


def calculate_psnr(pred, target, max_val=1.0):
    """PSNR (Peak Signal-to-Noise Ratio) metrikasi (dB da)."""
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0 or np.isnan(mse):
        return float('nan')
    return 10.0 * np.log10((max_val ** 2) / mse)


def run_epoch(model, loader, train_mode, optimizer, criterion, scaler, device):
    """Bitta to'liq epoch (o'qitish yoki validatsiya)."""
    model.train() if train_mode else model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    n_batches = 0

    use_amp = (device.type == 'cuda')
    context = torch.enable_grad() if train_mode else torch.no_grad()

    with context:
        for c, cl, cm in loader:
            c = c.to(device, non_blocking=True)
            cl = cl.to(device, non_blocking=True)
            cm = cm.to(device, non_blocking=True)

            if train_mode:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(c)
                loss = criterion(pred, cl, cm, c)

            if train_mode:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()
            with torch.no_grad():
                psnr_val = calculate_psnr(pred, cl)
                if not np.isnan(psnr_val):
                    total_psnr += psnr_val

            n_batches += 1

    avg_loss = total_loss / max(1, n_batches)
    avg_psnr = total_psnr / max(1, n_batches)
    return avg_loss, avg_psnr


def main():
    parser = argparse.ArgumentParser(description="Attention U-Net Pretraining on SEN12MS-CR-TS")
    parser.add_argument("--patch_dir", type=str, default=PATCH_SAVE_DIR, help="Batchlar joylashgan papka")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Epochlar soni")
    parser.add_argument("--batch_size", type=int, default=TRAIN_BATCH_SIZE, help="Batch hajmi")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--resume", action="store_true", help="Checkpointdan davom ettirish")
    args = parser.parse_args()

    print(f"\n{'='*75}")
    print(f"[*] Pretraining Boshlanmoqda:")
    print(f" - Patchlar papkasi: {args.patch_dir}")
    print(f" - Epochlar soni:    {args.epochs}")
    print(f" - Batch hajmi:      {args.batch_size}")
    print(f" - Boshlang'ich LR:  {args.lr}")
    print(f" - Qurilma (Device): {device}")
    print(f"{'='*75}\n")

    # 1. DataLoaderlarni tayyorlash
    train_loader, val_loader = get_dataloaders(patch_dir=args.patch_dir, batch_size=args.batch_size)

    # 2. Model, Loss, Optimizer
    model = build_model(target_device=device)
    criterion, optimizer, scheduler = build_loss_and_optimizer(
        model, lr=args.lr, weight_decay=WEIGHT_DECAY, epochs=args.epochs
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    start_epoch = 1
    best_val_loss = float('inf')
    best_val_psnr = 0.0

    # 3. Checkpointdan davom ettirish
    if args.resume and os.path.exists(CHECKPOINT_PATH):
        print(f"[*] Checkpoint topildi: {CHECKPOINT_PATH} — Yuklanmoqda...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        if 'scaler_state' in ckpt and ckpt['scaler_state'] is not None:
            scaler.load_state_dict(ckpt['scaler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        best_val_psnr = ckpt.get('best_val_psnr', 0.0)
        print(f"[✓] {start_epoch}-epochdan davom etiladi. Eng yaxshi Val Loss: {best_val_loss:.4f} | PSNR: {best_val_psnr:.2f} dB")

    # 4. Asosiy o'qitish davri
    print(f"\n{'Epoch':<8} | {'Train Loss':<12} | {'Val Loss':<12} | {'Val PSNR':<12} | {'LR':<10} | {'Vaqt':<8}")
    print("-" * 75)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_psnr = run_epoch(model, train_loader, True, optimizer, criterion, scaler, device)
        val_loss, val_psnr = run_epoch(model, val_loader, False, optimizer, criterion, scaler, device)
        scheduler.step()

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]['lr']

        print(f"[{epoch:02d}/{args.epochs:02d}]  | {train_loss:<12.4f} | {val_loss:<12.4f} | {val_psnr:<12.2f} | {current_lr:<10.2e} | {elapsed:<6.1f}s")

        # Eng yaxshi modelni saqlash (Val Loss bo'yicha)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_psnr = val_psnr
            save_pretrained_weights(model, BEST_MODEL_PATH)
            print(f"       >>> [YANGI REKORD] Best model saqlandi: {BEST_MODEL_PATH} (PSNR: {val_psnr:.2f} dB)")

        # Muntazam Checkpoint saqlash (istalgan vaqtda qayta davom ettirish uchun)
        checkpoint_data = {
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'scaler_state': scaler.state_dict() if scaler.is_enabled() else None,
            'best_val_loss': best_val_loss,
            'best_val_psnr': best_val_psnr,
        }
        torch.save(checkpoint_data, CHECKPOINT_PATH)

    print(f"\n{'='*75}")
    print(f"[✓] Pretraining Muvaffaqiyatli Yakunlandi!")
    print(f" - Eng yaxshi Val Loss: {best_val_loss:.4f}")
    print(f" - Eng yaxshi Val PSNR: {best_val_psnr:.2f} dB")
    print(f" - Pretrained model:    {BEST_MODEL_PATH}")
    print(f" - Endi bu modelni fine-tuning folderiga ko'chirishingiz mumkin:")
    print(f"   copy \"{BEST_MODEL_PATH}\" \"../src_fine_tuning/output_data/best_model_13band.pth\"")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
