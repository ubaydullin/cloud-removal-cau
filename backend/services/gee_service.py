import logging
import io
from datetime import datetime, timedelta
import ee
import numpy as np
import requests
from backend.config import settings

logger = logging.getLogger(__name__)

S2_BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B10', 'B11', 'B12']
S1_BANDS = ['VV', 'VH']

def init_gee() -> None:
    credentials = ee.ServiceAccountCredentials(email=None, key_file=settings.gee_key_path)
    ee.Initialize(credentials)
    logger.info("GEE initialized successfully")


def _get_region(lon: float, lat: float) -> ee.Geometry:
    return ee.Geometry.Point([lon, lat]).buffer(640).bounds()


def _ee_to_numpy(image: ee.Image, region: ee.Geometry) -> np.ndarray:
    url = image.getDownloadURL({
        'scale': 10,
        'region': region,
        'format': 'NPY',
        'dimensions': f'{settings.patch_size}x{settings.patch_size}'
    })
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    arr = np.load(io.BytesIO(response.content), allow_pickle=True)
    return np.stack([arr[name] for name in arr.dtype.names], axis=0).astype(np.float32)


def _normalize_s2(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, settings.s2_clip_min, settings.s2_clip_max) / settings.s2_clip_max


def _normalize_s1(arr: np.ndarray) -> np.ndarray:
    clipped = np.clip(arr, settings.s1_clip_min, settings.s1_clip_max)
    return (clipped - settings.s1_clip_min) / (settings.s1_clip_max - settings.s1_clip_min)


def search_cloudy_images(lon: float, lat: float, start_date: str, end_date: str) -> list[dict]:
    region = _get_region(lon, lat)

    collection = (
        ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .sort('CLOUDY_PIXEL_PERCENTAGE', False)
        .limit(settings.max_candidates)
    )

    features = collection.getInfo()['features']
    candidates = []

    for item in features:
        props = item['properties']
        date_ms = props.get('system:time_start', 0)
        date = datetime.utcfromtimestamp(date_ms / 1000).strftime('%Y-%m-%d')

        candidates.append({
            'date': date,
            'cloud_percent': round(props.get('CLOUDY_PIXEL_PERCENTAGE', 0), 1),
            'image_id': item['id']
        })

    logger.info(f"Found {len(candidates)} candidates for lon={lon}, lat={lat}")
    return candidates


def load_best_pair(lon: float, lat: float, start_date: str, end_date: str) -> tuple[np.ndarray, dict]:
    region = _get_region(lon, lat)

    s2_image = (
        ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
          .filterBounds(region)
          .filterDate(start_date, end_date)
          .sort('CLOUDY_PIXEL_PERCENTAGE', False)
          .first()
          .select(S2_BANDS)
    )

    s2_props      = s2_image.getInfo()['properties']
    s2_date       = datetime.utcfromtimestamp(s2_props['system:time_start'] / 1000)
    cloud_percent = round(s2_props.get('CLOUDY_PIXEL_PERCENTAGE', 0), 1)

    logger.info(f"Best S2: {s2_date.strftime('%Y-%m-%d')} ({cloud_percent}% cloud)")

    s1_start = (s2_date - timedelta(days=settings.s1_date_window)).strftime('%Y-%m-%d')
    s1_end   = (s2_date + timedelta(days=settings.s1_date_window)).strftime('%Y-%m-%d')

    s1_image = (
        ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(region)
          .filterDate(s1_start, s1_end)
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
          .first()
          .select(S1_BANDS)
    )

    s1_props = s1_image.getInfo()['properties']
    s1_date  = datetime.utcfromtimestamp(s1_props['system:time_start'] / 1000)

    logger.info(f"Matched S1: {s1_date.strftime('%Y-%m-%d')}")

    s2_arr   = _normalize_s2(_ee_to_numpy(s2_image, region))
    s1_arr   = _normalize_s1(_ee_to_numpy(s1_image, region))

    combined = np.concatenate([s1_arr, s2_arr], axis=0)       

    metadata = {
        's2_date':       s2_date.strftime('%Y-%m-%d'),
        's1_date':       s1_date.strftime('%Y-%m-%d'),
        'cloud_percent': cloud_percent,
        'location':      {'lon': lon, 'lat': lat}
    }

    return combined, metadata