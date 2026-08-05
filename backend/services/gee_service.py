import logging
import io
from datetime import datetime, timedelta
from typing import Optional
import ee
import numpy as np
import requests
from config import settings

logger = logging.getLogger(__name__)

S2_BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B10', 'B11', 'B12']
S1_BANDS = ['VV', 'VH']

def init_gee() -> None:
    credentials = ee.ServiceAccountCredentials(email=None, key_file=settings.gee_key_path)
    ee.Initialize(credentials)
    logger.info("GEE initialized successfully")


def _get_region(lon: float, lat: float) -> ee.Geometry:
    meters_per_pixel = 10  # SEN12MS-CR / Sentinel-1/2 native GSD
    half_side = (settings.patch_size * meters_per_pixel) / 2
    return ee.Geometry.Point([lon, lat]).buffer(half_side).bounds()


def _ee_to_numpy(image: ee.Image, region: ee.Geometry) -> np.ndarray:
    url = image.getDownloadURL({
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


def _cloud_mask_percent(image: ee.Image, region: ee.Geometry) -> float:
    """Calculate cloud coverage on the exact model ROI using a cloud mask."""
    image_index = image.get('system:index')
    probabilities = (
        ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
          .filter(ee.Filter.eq('system:index', image_index))
    )

    if probabilities.size().getInfo() > 0:
        probability = ee.Image(probabilities.first()).select('probability')
    else:
        # Defensive fallback for acquisitions missing from the probability
        # collection. QA60 bits 10 and 11 represent cloud and cirrus.
        qa = image.select('QA60')
        probability = (
            qa.bitwiseAnd(1 << 10).neq(0)
              .Or(qa.bitwiseAnd(1 << 11).neq(0))
              .multiply(100)
              .rename('probability')
        )
        logger.warning("Cloud probability unavailable; using QA60 mask")

    probability_arr = _ee_to_numpy(probability, region)[0]
    cloud_mask = probability_arr >= settings.cloud_probability_threshold
    return round(float(cloud_mask.mean() * 100), 1)


def _find_s1_image(
    region: ee.Geometry,
    s2_date: datetime,
) -> tuple[ee.Image, datetime, dict]:
    """
    S2 sanasi atrofidan S1 tasvirini qidiradi. Agar boshlang'ich oyna (s1_date_window)
    ichida topilmasa, oynani ikki barobar kengaytirib settings.s1_max_window
    chegarasigacha qayta uradi. Hech narsa topilmasa aniq xabar bilan xato beradi.
    """
    window = settings.s1_date_window
    max_window = getattr(settings, "s1_max_window", window * 4)

    while window <= max_window:
        s1_start = (s2_date - timedelta(days=window)).strftime('%Y-%m-%d')
        s1_end   = (s2_date + timedelta(days=window)).strftime('%Y-%m-%d')

        base_collection = (
            ee.ImageCollection('COPERNICUS/S1_GRD')
              .filterBounds(region)
              .filterDate(s1_start, s1_end)
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .filter(ee.Filter.eq('resolution_meters', 10))
              .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
              .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        )

        # Prefer acquisitions whose footprint contains the whole model ROI,
        # avoiding partially missing/border patches. Fall back to intersecting
        # scenes only when no full-coverage acquisition exists.
        full_coverage = base_collection.filter(
            ee.Filter.contains(leftField='.geo', rightValue=region)
        )
        has_full_coverage = full_coverage.size().getInfo() > 0
        s1_collection = full_coverage if has_full_coverage else base_collection

        target_date = ee.Date(s2_date.strftime('%Y-%m-%d'))
        s1_collection = s1_collection.map(
            lambda image: image.set(
                'date_distance_days',
                image.date().difference(target_date, 'day').abs(),
            )
        ).sort('date_distance_days')

        size = s1_collection.size().getInfo()
        if size > 0:
            s1_image = s1_collection.first().select(S1_BANDS)
            s1_props = s1_image.getInfo()['properties']
            s1_date  = datetime.utcfromtimestamp(s1_props['system:time_start'] / 1000)
            s1_metadata = {
                's1_days_gap': abs((s1_date - s2_date).days),
                's1_orbit_pass': s1_props.get('orbitProperties_pass', 'unknown'),
                's1_platform': s1_props.get('platform_number', 'unknown'),
                's1_full_roi_coverage': has_full_coverage,
            }

            if window != settings.s1_date_window:
                logger.warning(
                    f"S1 image found only after widening window to +/-{window} days"
                )
            logger.info(
                "Selected nearest quality S1: %s, gap=%s days, pass=%s, full_roi=%s",
                s1_date.strftime('%Y-%m-%d'),
                s1_metadata['s1_days_gap'],
                s1_metadata['s1_orbit_pass'],
                has_full_coverage,
            )
            return s1_image, s1_date, s1_metadata

        logger.warning(f"No S1 image within +/-{window} days, widening search window")
        window *= 2

    raise ValueError(
        f"No Sentinel-1 image found near {s2_date.strftime('%Y-%m-%d')} "
        f"within +/-{max_window} days for this location. Try a different date range or location."
    )


def _find_reference_s2(
    region: ee.Geometry,
    cloudy_date: datetime,
) -> tuple[np.ndarray, datetime, float]:
    """Find a low-cloud S2 image near the cloudy acquisition as a GT proxy."""
    window = settings.reference_date_window
    start = (cloudy_date - timedelta(days=window)).strftime('%Y-%m-%d')
    # Earth Engine filterDate uses an exclusive end date.
    end = (cloudy_date + timedelta(days=window + 1)).strftime('%Y-%m-%d')
    collection = (
        ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
          .filterBounds(region)
          .filterDate(start, end)
          .sort('CLOUDY_PIXEL_PERCENTAGE', True)
    )

    if collection.size().getInfo() == 0:
        raise ValueError(
            f"No Sentinel-2 reference image found within +/-{window} days."
        )

    image = collection.first()
    props = image.getInfo()['properties']
    reference_date = datetime.utcfromtimestamp(props['system:time_start'] / 1000)
    cloud_percent = _cloud_mask_percent(image, region)
    reference = _normalize_s2(_ee_to_numpy(image.select(S2_BANDS), region))
    logger.info(
        "Reference S2: %s (%s%% cloud)",
        reference_date.strftime('%Y-%m-%d'),
        cloud_percent,
    )
    return reference, reference_date, cloud_percent


def _thumbnail_url(image_id: str, region: ee.Geometry) -> Optional[str]:
    """
    Berilgan S2 tasvir uchun kichik RGB thumbnail URL generatsiya qiladi.
    Bu faqat URL yaratadi (og'ir emas), haqiqiy rasm brauzerda so'ralganda yuklanadi.
    Agar biror sabab bilan generatsiya qilinmasa (masalan xato bandlar), None qaytaradi
    va chaqiruvchi tomon buni frontendda placeholder bilan almashtiradi.
    """
    try:
        image = ee.Image(image_id).select(['B4', 'B3', 'B2'])
        return image.getThumbURL({
            'region': region,
            'dimensions': 256,
            'min': 0,
            'max': 3000,
            'format': 'png'
        })
    except Exception as e:
        logger.warning(f"Thumbnail generation failed for {image_id}: {e}")
        return None


def _select_cloud_diversity(candidates: list[dict], limit: int) -> list[dict]:
    """Select images spread across the available ROI cloud percentages."""
    remaining = candidates.copy()
    selected = []
    if not remaining or limit <= 0:
        return selected

    targets = np.linspace(100, 0, min(limit, len(remaining)))
    for target in targets:
        best = min(
            remaining,
            key=lambda candidate: abs(candidate['cloud_percent'] - target),
        )
        selected.append(best)
        remaining.remove(best)

    selected.sort(key=lambda candidate: candidate['cloud_percent'], reverse=True)
    return selected


def search_cloudy_images(lon: float, lat: float, start_date: str, end_date: str) -> list[dict]:
    region = _get_region(lon, lat)

    collection = (
        ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
        .filterBounds(region)
        .filterDate(start_date, end_date)
        # Sample across the date range first. Sorting by cloudiness here used
        # to make every returned image nearly 100% cloudy.
        .randomColumn('search_sample', 42)
        .sort('search_sample')
        .limit(settings.candidate_pool_size)
    )

    features = collection.getInfo()['features']
    candidates = []

    for item in features:
        props = item['properties']
        date_ms = props.get('system:time_start', 0)
        date = datetime.utcfromtimestamp(date_ms / 1000).strftime('%Y-%m-%d')

        candidates.append({
            'date': date,
            # This is the selected model ROI percentage, not the metadata
            # percentage for the entire Sentinel-2 granule.
            'cloud_percent': _cloud_mask_percent(ee.Image(item['id']), region),
            'image_id': item['id'],
            'thumbnail_url': _thumbnail_url(item['id'], region)
        })

    candidates = _select_cloud_diversity(candidates, settings.max_candidates)

    logger.info(f"Found {len(candidates)} candidates for lon={lon}, lat={lat}")
    return candidates


def load_best_pair(
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    region = _get_region(lon, lat)

    s2_collection = (
        ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
          .filterBounds(region)
          .filterDate(start_date, end_date)
          .sort('CLOUDY_PIXEL_PERCENTAGE', False)
    )

    if s2_collection.size().getInfo() == 0:
        raise ValueError(
            f"No Sentinel-2 image found between {start_date} and {end_date} for this location."
        )

    s2_source = ee.Image(s2_collection.first())
    s2_image = s2_source.select(S2_BANDS)

    s2_props      = s2_image.getInfo()['properties']
    s2_date       = datetime.utcfromtimestamp(s2_props['system:time_start'] / 1000)
    cloud_percent = _cloud_mask_percent(s2_source, region)

    logger.info(f"Best S2: {s2_date.strftime('%Y-%m-%d')} ({cloud_percent}% cloud)")

    s1_image, s1_date, s1_metadata = _find_s1_image(region, s2_date)

    logger.info(f"Matched S1: {s1_date.strftime('%Y-%m-%d')}")

    s2_arr   = _normalize_s2(_ee_to_numpy(s2_image, region))
    s1_arr   = _normalize_s1(_ee_to_numpy(s1_image, region))
    reference_arr, reference_date, reference_cloud = _find_reference_s2(
        region, s2_date
    )

    combined = np.concatenate([s1_arr, s2_arr], axis=0)

    metadata = {
        's2_date':       s2_date.strftime('%Y-%m-%d'),
        's1_date':       s1_date.strftime('%Y-%m-%d'),
        **s1_metadata,
        'cloud_percent': cloud_percent,
        'reference_date': reference_date.strftime('%Y-%m-%d'),
        'reference_cloud_percent': reference_cloud,
        'cloud_probability_threshold': settings.cloud_probability_threshold,
        'location':      {'lon': lon, 'lat': lat}
    }

    return combined, reference_arr, metadata
