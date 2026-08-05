# Uzcosmos — Cloud Removal Frontend

React + Vite + TypeScript + Leaflet asosida qurilgan frontend. FastAPI backend (`/api/search`, `/api/analyze`) bilan ishlaydi.

## Ishga tushirish

```bash
npm install
npm run dev
```

`.env` faylida `VITE_API_BASE_URL` ni backend manzilingizga moslang (default: `http://localhost:8000`).

## Papka strukturasi

```
src/
├── api/client.ts          # FastAPI bilan bog'lanish (axios)
├── types/index.ts         # Backend schema'lariga mos TypeScript type'lar
├── styles/tokens.css      # Dizayn tokenlari (rang, tipografiya, spacing)
├── components/
│   ├── Header/             # Wordmark + qadam indikatori
│   ├── MapView/             # Leaflet xarita, nuqta tanlash
│   ├── ControlPanel/        # Koordinata va sana oralig'i
│   ├── DateSelector/        # Thumbnail bilan bulutli sanalar ro'yxati
│   └── ResultComparison/    # Cloudy/cleaned rasm solishtirish slayderi
├── pages/Dashboard.tsx      # Asosiy sahifa, barcha state shu yerda
└── utils/date.ts
```

## Ish oqimi

1. Foydalanuvchi xaritada nuqta bosadi (yoki lon/lat kiritadi) va sana oralig'ini tanlaydi
2. "Qidirish" — `/api/search` chaqiriladi, natijada thumbnail + cloud % bilan sanalar ro'yxati chiqadi
3. Foydalanuvchi bitta sanani tanlaydi — `/api/analyze` shu sanaga toraytirilgan oraliq bilan chaqiriladi
4. Natija: cloudy va cleaned rasmlar drag-slider orqali solishtiriladi
