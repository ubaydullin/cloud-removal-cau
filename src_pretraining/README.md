# SEN12MS-CR-TS Multi-Temporal Cloud Removal Pretraining

Ushbu papka **SEN12MS-CR-TS** (`asiaWest` va `asiaEast`) global datasetlarida **Attention U-Net** modelini to'liq pretraining qilish uchun mo'ljallangan.

Tuzilishi `src_fine_tuning` loyihangiz bilan 100% mos va qatlam nomlari bir xil bo'lib, o'qitilgan vaznlar (`best_pretrained_sen12ms_model.pth`) to'g'ridan-to'g'ri O'zbekiston fine-tuning datasetiga ko'chiriladi.

---

## 📁 Fayllar Strukturasi

```
src_pretraining/
│
├── setup.py               # Global konfiguratsiya, GPU aniqlash, yo'llar va giperparametrlar
├── model.py               # Attention U-Net (Bilinear Resize-Conv, 15ch in -> 13ch out)
├── generate_patches.py    # asiaWest + asiaEast bittada skanerlab, toza juftliklarni ajratuvchi
├── dataset.py             # Memory-mapped (RAM to'lmaydigan) Lazy DataLoader + Augmentations
├── split_data.py          # Scene darajasidagi Train / Validation split (Leakage-free)
├── loss.py                # SafePretrainLoss (Charbonnier L1 + MS-SSIM + SAM + Gradient Loss)
├── train.py               # AMP (Mixed Precision) va Gradient Clipping bilan asosiy o'qitish loop
├── evaluate.py            # PSNR, SAM, MAE va Cloud Opacity Bins bo'yicha ilmiy baholash
└── visualize.py           # SAR, Cloudy, Mask, Ground Truth, Output va Error xaritasini chizish
```

---

## 🚀 Qadam-ba-qadam Ishga Tushirish Qo'llanmasi

### 1-Qadam: Bog'liqliklarni Tekshirish
Agar kerak bo'lsa, quyidagi kutubxonalarni o'rnating:
```bash
pip install torch torchvision rasterio numpy matplotlib pytorch-msssim
```

### 2-Qadam: Patchlarni Ajratish va Filtrlash (asiaWest + asiaEast)
GPU kompyuteringizdagi dataset papkalarini ko'rsatib ishga tushiring:
```bash
# Standart yo'llar bilan (setup.py dagi yo'llar bo'yicha):
python generate_patches.py

# Yoki o'z papkalaringizni berib:
python generate_patches.py --dataset_dirs "D:/datasets/asiaWest" "D:/datasets/asiaEast" --output_dir "output/pretrain_patches"
```
* **Nima qiladi?** Har bir patch uchun Band 10 (Cirrus) orqali eng toza sanani aniqlaydi, 5%-85% bulutli juftlikni tanlaydi, optik + SAR ni birlashtirib `cloudy_batch_XXXX.npy`, `cloudless_batch_XXXX.npy`, `cloudmask_batch_XXXX.npy` va `manifest.json` qilib saqlaydi.

### 3-Qadam: Pretrainingni Boshlash (O'qitish)
Patchlar tayyor bo'lgach, modelni o'qiting:
```bash
python train.py --epochs 25 --batch_size 16 --lr 5e-5
```
* **Mixed Precision (AMP):** GPU da 2x tezroq ishlaydi.
* **Auto Checkpoint:** Eng yaxshi model avtomatik ravishda `output/models/best_pretrained_sen12ms_model.pth` ga saqlanadi.
* **Qayta davom ettirish:** Agar o'qitish to'xtab qolsa:
  ```bash
  python train.py --resume
  ```

### 4-Qadam: Baholash va Ilmiy Hisobot (Dr. Kiani E3 Talabi)
```bash
python evaluate.py
```
Bu skript barcha metrikalarni (PSNR, SAM, MAE) hisoblab, **Cloud Opacity Bins** (Yupqa, O'rta, Qalin bulutlar) bo'yicha tahlil jadvalini chiqaradi va `output/evaluation_report.json` ga yozadi.

### 5-Qadam: Vizual Natijalarni Saqlash
```bash
python visualize.py --num_samples 4
```
Natija `output/visualizations/pretrain_restoration_samples.png` faylida SAR, Bulutli, Haqiqiy toza va Model tiklagan tasvirlar sifatida saqlanadi.

---

## 🎯 Fine-Tuning Bilan Bog'lash (Transfer Learning)

Pretraining tugagach, hosil bo'lgan `best_pretrained_sen12ms_model.pth` faylini O'zbekiston fine-tuning papkasiga ko'chiring:

```bash
# Windows uchun:
copy "output\models\best_pretrained_sen12ms_model.pth" "..\src_fine_tuning\output_data\best_model_13band.pth"

# Linux / Mac uchun:
cp output/models/best_pretrained_sen12ms_model.pth ../src_fine_tuning/output_data/best_model_13band.pth
```

Endi `src_fine_tuning` papkasida:
```bash
cd ../src_fine_tuning
python train.py
```
`model.py` dagi barcha qatlamlar (220/220) nomlari va o'lchamlari 100% bir xil bo'lgani uchun, pretrained model hech qanday xatosiz to'liq yuklanadi!
