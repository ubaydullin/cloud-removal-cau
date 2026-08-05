# Uzcosmos — Cloud Removal Frontend

React + Vite + TypeScript + Leaflet frontend for the FastAPI backend (`/api/search`, `/api/analyze`).

## Getting started

```bash
npm install
npm run dev
```

Set `VITE_API_BASE_URL` in `.env` to the backend address (default: `http://localhost:8000`).

## Project structure

```
src/
├── api/client.ts          # FastAPI client (Axios)
├── types/index.ts         # TypeScript types matching backend schemas
├── styles/tokens.css      # Design tokens
├── components/
│   ├── Header/             # Wordmark and progress indicator
│   ├── MapView/            # Leaflet map and point selection
│   ├── ControlPanel/       # Coordinates and date range
│   ├── DateSelector/       # Cloudy-image selection with thumbnails
│   └── ResultComparison/   # Cloudy and cleaned image comparison
├── pages/Dashboard.tsx     # Main page and application state
└── utils/date.ts
```

## Workflow

1. Select a point on the map or enter coordinates, then choose a date range.
2. `/api/search` returns candidate acquisition dates with thumbnails and cloud coverage.
3. Select an acquisition date to call `/api/analyze` for that date.
4. Compare the cloudy and cleaned images with the drag slider.
