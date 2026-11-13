from resource_limit import limit_resources
import os
import torch


def run_epoch(model, loader, train_mode, device, optimizer, criterion):
    model.train() if train_mode else model.eval()
    total_loss = 0.0
    n_batches = 0
    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for c, cl, cm in loader:
            c = c.to(device, non_blocking=True)
            cl = cl.to(device, non_blocking=True)
            cm = cm.to(device, non_blocking=True)

            if train_mode:
                optimizer.zero_grad()

            pred = model(c)
            loss = criterion(pred, cl, cm, c)

            if train_mode:
                loss.backward()
                # Gradient clipping — training barqarorligi uchun
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(1, n_batches)


def main():
    limit_resources(cpu_percent=85, ram_gb=36, gpu_memory_fraction=0.85)

    from setup import device
    from model import model
    from loss import criterion, EPOCHS, patience, optimizer, scheduler
    from split_data import train_loader, test_loader

    CHECKPOINT_PATH = "output/train_checkpoint.pth"
    FINAL_MODEL_PATH = "output/finetuned_uzbekistan_v2_fixed.pth"
    os.makedirs('output', exist_ok=True)

    start_epoch = 1
    best_val = float('inf')
    best_state = None
    epochs_no_improve = 0

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Checkpoint topildi: {CHECKPOINT_PATH} — davom etilyapti...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

        # Arxitektura o'zgarganda (masalan up1-4 ConvTranspose → Bilinear+Conv2d)
        # faqat shape mos keladigan layerlarni yuklash — ConvTranspose2d weights skip
        ckpt_model = ckpt['model_state']
        model_dict  = model.state_dict()
        compatible  = {k: v for k, v in ckpt_model.items()
                       if k in model_dict and model_dict[k].shape == v.shape}
        skipped = [k for k in ckpt_model if k not in compatible]
        model_dict.update(compatible)
        model.load_state_dict(model_dict)
        print(f"  Model: {len(compatible)}/{len(ckpt_model)} layer yuklandi")
        if skipped:
            print(f"  Skipped (shape mos kelmadi / arxitektura o'zgardi): {skipped}")

        # Optimizer state: param groups o'zgarganda qaytadan boshlash
        try:
            optimizer.load_state_dict(ckpt['optimizer_state'])
        except Exception as e:
            print(f"  Optimizer state yuklanmadi ({e}) — optimizer noldan boshlandi")

        scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_val = ckpt['best_val']
        epochs_no_improve = ckpt['epochs_no_improve']
        if ckpt.get('best_state') is not None:
            best_state = ckpt['best_state']
        print(f"{start_epoch}-epoch'dan davom etyapti. Best val: {best_val:.4f}")

    else:
        print("Checkpoint topilmadi — noldan boshlanyapti.")

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, True, device, optimizer, criterion)
        val_loss = run_epoch(model, test_loader, False, device, optimizer, criterion)
        scheduler.step()

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(f"Epoch [{epoch}/{EPOCHS}] Train: {train_loss:.4f} | Val: {val_loss:.4f} | Best: {best_val:.4f}")

        torch.save({
            'epoch': epoch,
            'model_state': {k: v.cpu() for k, v in model.state_dict().items()},
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_val': best_val,
            'epochs_no_improve': epochs_no_improve,
            'best_state': best_state,
        }, CHECKPOINT_PATH)
        print(f"  Checkpoint saqlandi: {CHECKPOINT_PATH}")

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping! in {epoch} epoch stopped.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    print(f"\nFine-tuning completed")
    print(f"Saved to: {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    main()