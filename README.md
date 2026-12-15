# AgroCloud: Seeing Fields Under Clouds

Temporal cloud removal for crop monitoring in Uzbekistan. The web application removes clouds from a satellite image of a chosen field
then reports plant condition (NDVI levels), new water from radar (possible flooding) and the NDVI curve of the season.
The rules are in [`backend/services/field_analysis.py`](backend/services/field_analysis.py).

Computer Vision final project (4-COV-10-413, project P36), Central Asian University.
Ruslan Axmedov (230183), Saidakbar Ubaydullin (230557).

**Question.** Does giving a SAR-optical cloud-removal network the last clear image of the same
place improve reconstruction at unseen locations, compared with a single-date network and with
simply reusing that last clear image?

**Input:** cloudy Sentinel-2 (13 bands), Sentinel-1 SAR (VV, VH), last clear Sentinel-2 image taken before it.
**Output:** cloud-free Sentinel-2 patch, 13 bands, 256x256 px at 10 m.

Paper, poster, slides and demo video: [`submission/`](submission/)

Measured results: [RESULTS.md](RESULTS.md) · raw numbers: [`results/metrics.json`](results/metrics.json)

## Method in one line

`output = prior + gate * (cloudy - prior) + change`. An Attention U-Net predicts the per-pixel
`gate` (meant to take today's pixel where the sky is clear; in training it stayed near 0.05, see the paper) and `change` (what changed since the last clear image).
Code: `TemporalUNet` in [`src_fine_tuning/model.py`](src_fine_tuning/model.py).

## Run the demo

Python 3.10-3.12 and Node 20+.

```bash
cd backend
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# put cloud_removal_v5_temporal.pth into backend/weights/   (see "Weights")
python main.py                                     # http://127.0.0.1:8000/docs

cd ../frontend && npm ci && npm run dev            # http://localhost:5173
```

Windows shortcut after installation: `START_ALL.bat`.

- **With Earth Engine:** put a service-account key at `backend/credentials/service-account.json`, or run
  `earthengine authenticate` and set `GEE_PROJECT_ID` in `.env`.
- **Offline:** choose *Advanced: analyze custom raster files* and load `demo/cloudy_15band.npy` and
  `demo/last_clear_13band.npy` (Namangan, Sep 2025: a location no model was trained on).
- Check: `GET /api/status` must report `"model_mode": "neural"`. `demo_baseline` means the weights were not found.

## Reproduce the main results

```bash
pip install -r requirements-train.txt
python src_fine_tuning/ca_data.py        # Earth Engine export, resumable (~1 h)
sh src_fine_tuning/run_all.sh            # 23 trainings + evaluation, resumable
python src_fine_tuning/ca_eval.py        # self-check of the metrics and the split
```

`run_all.sh` writes `results/metrics.json` and `results/per_patch.json`. It needs the warm-start weights
`backend/weights/finetuned_uzbekistan_v3.pth`. The v4 row needs `finetuned_uzbekistan_v4.pth`; the UnCRtainTS row
needs `UNCRTAINTS_DIR` (public weights without a licence, so not redistributed here).

| Setting | Value |
|---|---|
| Split | 15 locations, 3 folds (5 test / 2 validation / 8 train), both seasons of a place stay together, seed 42 |
| External test | 7 further locations, never used for training or model selection |
| Optimiser | AdamW, one-cycle, peak LR 1e-4 (5e-4 for new layers), weight decay 1e-4, weight averaging 0.98 |
| Budget | 15 epochs x 40 steps, batch 16, random 128x128 crops; identical for every configuration |
| Loss | 0.5 Charbonnier (cloud weight 3) + 0.5 MS-SSIM + 0.03 VGG + 0.10 gradient + 0.25 spectral angle + 0.4 identity |
| Metrics | 12 real bands; B10 is a constant zero in L2A and is excluded |

## Data sources

Copernicus Sentinel-1 GRD, Sentinel-2 L2A (`S2_SR_HARMONIZED`) and Sentinel-2 cloud probability, all through Google
Earth Engine. Coordinates and date windows are in [`src_fine_tuning/ca_data.py`](src_fine_tuning/ca_data.py).
Contains modified Copernicus Sentinel data 2024-2025.

## Weights

`.pth` files are about 140 MB each and are not stored in git.
Download `cloud_removal_v5_temporal.pth` from the
[v5.0 release](https://github.com/ubaydullin/cloud-removal-cau/releases/tag/v5.0) and put it into `backend/weights/`.

## Structure

```
backend/            FastAPI service: Earth Engine access, preprocessing, inference
frontend/           React + MapLibre application
src_fine_tuning/    ca_data.py (corpus), ca_experiment.py (training), ca_eval.py (metrics), model.py, loss.py
src_pretraining/    original pretraining code
submission/         paper, A1 poster, slides, demo video        report/  scripts that build them
results/            measured results        demo/   rasters for the offline demo
```

`train_ca_lightning.py`, `local_train.py` and the notebooks are the earlier v4 pipeline, kept for history. Its
test set was also used for early stopping, so use the numbers in `RESULTS.md` instead.

## Credits

- **Shared base.** The web platform and the single-date Attention U-Net come from the joint project of V. Ernazarov,
  R. Axmedov, S. Ubaydullin and Sh. Kurbanov for another course
  ([base repository](https://github.com/VorisbekErnazarov/satellite-cloud-removal)). The group then split into two teams.
- **New in this project (P36).** The temporal model (v5), the Central Asia corpus, the location-disjoint evaluation
  and its baselines. Team CloudVision (P21) works on a different model.
- Attention U-Net (Oktay et al., 2018); resize-convolution (Odena et al., 2016); UnCRtainTS (Ebel et al., 2023) as external baseline.
