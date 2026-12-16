# Results

All numbers come from [`results/metrics.json`](results/metrics.json) (per patch: `results/per_patch.json`).
Patches are 256 x 256 px at 10 m, metrics use the 12 real bands. Paper: [`submission/P36_paper.pdf`](submission/P36_paper.pdf).

## Uzbekistan, external test: Namangan and Termez (28 patches, in no training set)

| Method | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Cloudy input | 22.16 | 0.712 | 12.40 | 0.106 |
| UnCRtainTS, public one-date weights | 21.17 | 0.629 | 18.89 | 0.265 |
| Single-date v4 | 26.78 | 0.787 | 7.92 | 0.082 |
| Copy of last clear image | 32.98 | 0.929 | 3.96 | 0.062 |
| Cloud-mask fill | 32.24 | 0.921 | 4.01 | 0.061 |
| **Temporal v5 (ours)** | 33.00 | 0.928 | 4.26 | 0.047 |

## Uzbekistan, cross-validation by location (6 locations, 80 patches)

| Method | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Cloudy input | 14.33 | 0.541 | 17.60 | 0.163 |
| UnCRtainTS, public one-date weights | 21.37 | 0.604 | 18.32 | 0.227 |
| Copy of last clear image | 28.67 | 0.850 | 5.69 | 0.085 |
| Cloud-mask fill | 28.16 | 0.843 | 5.96 | 0.086 |
| **Temporal v5 (ours)** | 28.71 | 0.854 | 5.66 | 0.083 |

## All 7 external locations in Central Asia (107 patches)

| Method | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Cloudy input | 17.10 | 0.601 | 17.16 | 0.190 |
| UnCRtainTS, public one-date weights | 20.00 | 0.592 | 21.88 | 0.239 |
| Single-date v4 | 25.42 | 0.740 | 7.65 | 0.120 |
| Copy of last clear image | 30.43 | 0.895 | 4.44 | 0.074 |
| Cloud-mask fill | 29.49 | 0.885 | 4.63 | 0.073 |
| **Temporal v5 (ours)** | 30.56 | 0.897 | 4.59 | 0.069 |

## Ablations: cross-validation, 15 locations, 230 patches

| Variant | PSNR, dB ↑ | SSIM ↑ | SAM, ° ↓ | NDVI error ↓ |
|---|---|---|---|---|
| Copy of last clear image | 31.47 | 0.896 | 4.45 | 0.063 |
| **v5, full** | 31.35 | 0.898 | 4.52 | 0.063 |
| v5, prior removed at test time | 24.42 | 0.704 | 8.50 | 0.129 |
| No gate and change heads | 19.22 | 0.738 | 16.18 | 0.129 |
| No radar | 31.45 | 0.898 | 4.47 | 0.061 |
| Spring scenes only | 30.16 | 0.896 | 4.57 | 0.060 |
| No augmentation | 31.39 | 0.898 | 4.48 | 0.062 |
| 4-fold augmentation | 31.37 | 0.898 | 4.47 | 0.061 |
| Single-date, same budget (undertrained) | 18.83 | 0.660 | 16.19 | 0.132 |
| Single-date, 4x budget | 25.31 | 0.756 | 7.11 | 0.112 |

## How to read this

- v5 is far ahead of the single-date v4: +6.2 dB on the Uzbek test.
- v5 and a plain copy of the last clear image are level in PSNR. v5 has the lower NDVI error on the two Uzbek test places,
  mostly Termez in spring under full cloud. In cross-validation the two are level.
- Two places and 28 patches are a small test. Differences of a few tenths of a dB are not meaningful.
- v4 and v5 differ in the input and in the training recipe. The fair test is the single-date network with 4x budget on the
  same split: 25.3 dB against 31.3 dB.
- Radar does not improve the restoration. The application uses it to find new water.
