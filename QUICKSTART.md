# QUICKSTART — запуск проекта с нуля (для сокомандника)

## 1. Backend (API + нейромодель)

```bash
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # Linux: .venv/bin/pip install -r requirements.txt
```

CPU-only машина: torch ставьте из CPU-индекса:
```bash
.venv\Scripts\pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
```

Создайте `backend/.env`:
```
GEE_KEY_PATH=credentials/service-account.json
GEE_PROJECT_ID=eighth-epsilon-425604-s4
MODEL_WEIGHTS_PATH=weights/finetuned_uzbekistan_v_final_changed_loss.pth
PATCH_SIZE=256
LOG_LEVEL=INFO
```

Запуск:
```bash
.venv\Scripts\python main.py      # http://127.0.0.1:8000/docs
```

**Проверка:** `GET /api/status` → `"model_mode": "neural"`, `"gee_ready": true`.

- Веса уже в архиве: `backend/weights/finetuned_uzbekistan_v_final_changed_loss.pth` (139 МБ).
- GEE: нужен доступ к проекту `eighth-epsilon-425604-s4` (OAuth при первом запросе) либо
  свой service-account JSON в `credentials/`. Без GEE работает `/api/analyze-upload`
  (свои .npy/.tif) и весь UI, кроме поиска по карте.

## 2. Frontend

```bash
cd frontend
npm install
npm run dev       # http://localhost:5173
```

## 3. Дообучение модели (Google Colab)

Ноутбук: **TeamB_CA_TRAINING_v4.ipynb** (в корне репо).

1. Colab → File → Upload notebook → выбрать файл.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all.

Ноутбук сам: клонирует этот репозиторий, монтирует Drive, докачивает 15 CA-тайлов
(докачивает только недостающие), генерирует патчи, обучает 150 эпох (восстанавливаясь
с последнего чекпойнта на Drive) и сохраняет
`MyDrive/cloud_removal_ca/checkpoints/finetuned_uzbekistan_v4_150ep.pth`.

Готовый чекпойнт → `backend/weights/finetuned_uzbekistan_v_final_changed_loss.pth`
→ перезапустить backend → `model_mode: neural`.

## 4. Частые проблемы

| Симптом | Причина | Решение |
|---|---|---|
| `num_samples=0` при обучении | патчи не сгенерированы (тайлы не скачаны) | выполните ячейку 2 до `EXPORT DONE`, затем ячейку 3 |
| `must have 13 or 15 bands` | частичная выгрузка тайла | перезапустите ячейку 2 — докачает недостающие файлы |
| `KeyError: '_schedulers'` | старый train.py | в репо исправлено (try/except); сделайте `git pull` |
| `Device: cpu` | T4-квота исчерпана | подождите сброс квоты или обучайте на CPU (медленно, чекпойнт синкается на Drive каждую минуту) |
| `model_mode: demo_baseline` | веса не найдены | проверьте `MODEL_WEIGHTS_PATH` в `.env` и наличие `.pth` |
| `GEE · offline` в UI | нет авторизации EE | `ee.Authenticate()` в Colab или service-account JSON |
