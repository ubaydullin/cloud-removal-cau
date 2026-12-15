# QUICKSTART: запуск с нуля

1. **Backend**
   ```bash
   cd backend
   python -m venv .venv
   .venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
   cp .env.example .env
   ```
   Положите `cloud_removal_v5_temporal.pth` в `backend/weights/`, затем `.venv/bin/python main.py`.
   Проверка: http://127.0.0.1:8000/api/status → `"model_mode": "neural"`.
2. **Frontend:** `cd frontend && npm ci && npm run dev` → http://localhost:5173
3. **Earth Engine:** ключ service-account в `backend/credentials/service-account.json`.
   Без ключа работает офлайн-режим: *Advanced* → файлы из папки `demo/`.

| Симптом | Причина и решение |
|---|---|
| `model_mode: demo_baseline` | веса не найдены: проверьте `MODEL_WEIGHTS_PATH` в `.env` |
| `Satellite data · offline` | нет ключа Earth Engine; офлайн-режим при этом работает |
| `Invalid JWT Signature` | ключ отозван, создайте новый в Google Cloud |
| `No Sentinel-2 reference image` | рядом нет ясного снимка: возьмите другую дату |

Обучение и воспроизведение результатов: раздел *Reproduce the main results* в [README.md](README.md).
