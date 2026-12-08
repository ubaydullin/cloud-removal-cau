# Satellite Cloud Removal Platform

Interactive web platform for cloud removal from Sentinel-2 imagery using Sentinel-1 SAR data and deep learning.
Midterm project of the AgroCloud Temporal Lab — see `CS1_2_23_Proposal.pdf` for the research context.

## Features

- Interactive map selection (Leaflet)
- Automatic Sentinel-2 image retrieval via Google Earth Engine
- Automatic Sentinel-1 (SAR) matching
- AI-based cloud removal (Attention U-Net, SAR + cloudy optical → 13-band clear optical)
- Classical temporal-interpolation **demo baseline** when no trained checkpoint is present
- Upload-your-own-data inference path (no GEE required)
- Before/After visualization

## Tech Stack

### Backend
- FastAPI + Uvicorn
- PyTorch (CPU or GPU)
- Google Earth Engine Python API
- rasterio / NumPy / Pillow

### Frontend
- React + TypeScript (Vite)
- Leaflet.js
- CSS

## Quick Start

### 1. Backend (Python 3.10–3.12)

```bash
cd backend
python -m venv .venv
./.venv/Scripts/pip install -r requirements.txt          # Windows
# Linux/macOS: .venv/bin/pip install -r requirements.txt
# CPU-only machines can install torch from the CPU index:
#   pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

cp .env.example .env                                     # then edit paths below
```

`.env` keys:

| Key | Meaning |
|---|---|
| `GEE_KEY_PATH` | path to the Earth Engine service-account JSON (`credentials/service-account.json`) |
| `MODEL_WEIGHTS_PATH` | path to the trained Attention U-Net checkpoint (`.pth`) |
| `PATCH_SIZE` | model input patch size (256) |

Run:

```bash
./.venv/Scripts/python main.py     # http://127.0.0.1:8000  (docs at /docs)
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173
# or: npm run build && npm run preview
```

## Runtime Modes

Check `GET /api/status`:

| Field | Meaning |
|---|---|
| `gee_ready` | Earth Engine service account initialized — enables location search/analysis |
| `model_mode` | `neural` (trained checkpoint loaded) or `demo_baseline` |
| `weights_found` | whether the checkpoint file exists at `MODEL_WEIGHTS_PATH` |

- **Demo baseline**: if the trained checkpoint is missing, the backend runs a classical
  temporal-interpolation baseline (fills cloudy pixels from the nearest clear acquisition,
  or spatially inpaints when no reference exists). The full pipeline — GEE retrieval,
  cloud masks, before/after rendering — remains fully functional. Drop the trained
  `.pth` into `MODEL_WEIGHTS_PATH` and restart to switch to the neural model; no code
  changes needed.
- **Upload mode**: `POST /api/analyze-upload` accepts raw `.npy`/GeoTIFF rasters
  (combined 15-band `[VV,VH,B1..B12]`, or separate SAR + S2 files) and works without
  Earth Engine credentials.

## Earth Engine Access

The backend authenticates with a service account: put the JSON key at
`credentials/service-account.json` and register the service-account email in a
Google Cloud project with the **Earth Engine API** enabled
([sign-up](https://code.earthengine.google.com/register)). Never commit the key —
`credentials/*.json` is git-ignored. If a plain API key (`AIza…`) is all you have, it
does **not** work with the Earth Engine Python API; use a service account or
`earthengine authenticate` (interactive OAuth) instead.

## API Summary

| Endpoint | Purpose |
|---|---|
| `POST /api/search` | list cloudy Sentinel-2 candidates for a point + date range (with ROI cloud %) |
| `POST /api/analyze` | fetch best S1+S2 pair, run cloud removal, return before/after images |
| `POST /api/analyze-upload` | run cloud removal on uploaded rasters (no GEE) |
| `GET /api/status` | runtime capabilities |
| `GET /health` | liveness |

## Training / Fine-tuning

`src_pretraining/` and `src_fine_tuning/` contain the pipeline used to train the
Attention U-Net on SEN12MS-CR-style data and fine-tune it on Uzbekistan GEE patches:
`generate_patches.py` → `split_data.py` → `train.py` (see the READMEs inside).

## Project Structure

```
backend/            FastAPI service, GEE integration, inference
  models/unet.py    Attention U-Net (15→13 bands)
  services/         GEE, preprocessing, inference, uploads
  weights/          trained checkpoints (git-ignored)
  credentials/      GEE service-account JSON (git-ignored)
frontend/           React + Leaflet dashboard
src_pretraining/    pretraining pipeline (SEN12MS-CR-style data)
src_fine_tuning/    regional fine-tuning pipeline (Uzbekistan tiles)
```
