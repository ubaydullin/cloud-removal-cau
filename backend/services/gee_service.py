import logging
import io
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import ee
import numpy as np
import requests
from config import settings
from services.preprocessing import (
    S1_BANDS,
    S2_BANDS,
    S2_SOURCE_BANDS,
    insert_zero_b10,
    normalize_s2,
    preprocess_model_input,
)

logger = logging.getLogger(__name__)

# Simple in-memory TTL cache for expensive GEE round-trips (per-process).
_CACHE: dict[tuple, tuple[float, object]] = {}
_CACHE_TTL_SECONDS = 7200


def _cache_get(key: tuple):
    hit = _CACHE.get(key)
    if hit and (time.time() - hit[0]) < _CACHE_TTL_SECONDS:
        return hit[1]
    _CACHE.pop(key, None)
    return None


def _cache_put(key: tuple, value: object) -> None:
    _CACHE[key] = (time.time(), value)

def init_gee() -> None:
    """Authenticate with Earth Engine.

    Prefers a service-account JSON key; falls back to persisted user OAuth
    credentials (from `earthengine authenticate`), which is the recommended
    setup for local development without downloadable keys.
    """
    key_path = Path(settings.gee_key_path)
    if key_path.exists():
        credentials = ee.ServiceAccountCredentials(email=None, key_file=settings.gee_key_path)
        ee.Initialize(credentials)
        logger.info("GEE initialized successfully (service account)")
        return
    if not settings.gee_project_id:
        raise ValueError(
            "No GEE key file and no gee_project_id set. Either place a service-account "
            "JSON at the configured gee_key_path or run `earthengine authenticate` "
            "and set GEE_PROJECT_ID in .env."
        )
    ee.Initialize(project=settings.gee_project_id)
    logger.info("GEE initialized successfully (user OAuth credentials, project=%s)", settings.gee_project_id)


def _get_region(lon: float, lat: float) -> ee.Geometry:
    meters_per_pixel = 10  # SEN12MS-CR / Sentinel-1/2 native GSD
    half_side = (settings.patch_size * meters_per_pixel) / 2
    return ee.Geometry.Point([lon, lat]).buffer(half_side).bounds()


def _utm_epsg_from_lon_lat(lon: float, lat: float) -> str:
    """Return the local UTM CRS used for the model patch."""
    zone = int((lon + 180) // 6) + 1
    hemisphere_base = 32600 if lat >= 0 else 32700
    return f"EPSG:{hemisphere_base + zone}"


def _reproject_s2(image: ee.Image, crs: str) -> ee.Image:
    return image.select(S2_SOURCE_BANDS).reproject(crs=crs, scale=10)


def _reproject_s1(image: ee.Image, crs: str) -> ee.Image:
    return image.select(S1_BANDS).resample('bilinear').reproject(crs=crs, scale=10)


def _ee_to_numpy(
    image: ee.Image,
    region: ee.Geometry,
    *,
    expected_bands: Optional[list[str]] = None,
    request_name: str = "Earth Engine image",
) -> np.ndarray:
    url = image.getDownloadURL({
        'region': region,
        'format': 'NPY',
        'dimensions': f'{settings.patch_size}x{settings.patch_size}'
    })
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    arr = np.load(io.BytesIO(response.content), allow_pickle=True)
    field_names = arr.dtype.names
    if expected_bands is not None:
        logger.info(
            "%s NPY field order: returned=%s; expected=%s; matches=%s",
            request_name,
            field_names,
            expected_bands,
            tuple(field_names or ()) == tuple(expected_bands),
        )
    return np.stack([arr[name] for name in arr.dtype.names], axis=0).astype(np.float32)

def _cloud_probability_array(
    image: ee.Image,
    region: ee.Geometry,
    crs: Optional[str] = None,
) -> np.ndarray:
    """Cloud probability (0-100) for the exact model ROI, shape (H, W)."""
    image_index = image.get('system:index')
    probabilities = (
        ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
          .filter(ee.Filter.eq('system:index', image_index))
    )

    if probabilities.size().getInfo() > 0:
        probability = ee.Image(probabilities.first()).select('probability')
    else:
        # QA60 bits 10 and 11 flag cloud and cirrus when probability data is missing.
        qa = image.select('QA60')
        probability = (
            qa.bitwiseAnd(1 << 10).neq(0)
              .Or(qa.bitwiseAnd(1 << 11).neq(0))
              .multiply(100)
              .rename('probability')
        )
        logger.warning("Cloud probability unavailable; using QA60 mask")

    if crs is not None:
        # Match pixel grid to target CRS and resolution
        probability = probability.resample('bilinear').reproject(crs=crs, scale=10)

    return _ee_to_numpy(probability, region)[0]


def _cloud_mask_percent(image: ee.Image, region: ee.Geometry) -> float:
    """Calculate cloud coverage on the exact model ROI using a cloud mask."""
    probability_arr = _cloud_probability_array(image, region)
    cloud_mask = probability_arr >= settings.cloud_probability_threshold
    return round(float(cloud_mask.mean() * 100), 1)


def _find_s1_image(
    region: ee.Geometry,
    s2_date: datetime,
    target_crs: str,
) -> tuple[ee.Image, datetime, dict]:
    """Find the nearest S1 acquisition, widening the date window if needed."""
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

        # Prefer full-ROI coverage; fall back to intersecting scenes.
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
            s1_image = _reproject_s1(s1_collection.first(), target_crs)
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
    target_crs: str,
    exclude_index: Optional[str] = None,
) -> tuple[np.ndarray, datetime, float]:
    """Find a low-cloud S2 image near the cloudy acquisition as a GT proxy."""
    window = settings.reference_date_window
    start = (cloudy_date - timedelta(days=window)).strftime('%Y-%m-%d')
    # Earth Engine filterDate excludes the end date.
    end = (cloudy_date + timedelta(days=window + 1)).strftime('%Y-%m-%d')
    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(region)
          .filterDate(start, end)
          .sort('CLOUDY_PIXEL_PERCENTAGE', True)
    )
    if exclude_index:
        # Never hand back the cloudy target itself as "ground truth".
        collection = collection.filter(ee.Filter.neq('system:index', exclude_index))

    if collection.size().getInfo() == 0:
        raise ValueError(
            f"No Sentinel-2 reference image found within +/-{window} days."
        )

    image = collection.first()
    props = image.getInfo()['properties']
    reference_date = datetime.utcfromtimestamp(props['system:time_start'] / 1000)
    cloud_percent = _cloud_mask_percent(image, region)
    reference_raw_12 = _ee_to_numpy(_reproject_s2(image, target_crs), region)
    reference = normalize_s2(insert_zero_b10(reference_raw_12))
    logger.info(
        "Reference S2: %s (%s%% cloud)",
        reference_date.strftime('%Y-%m-%d'),
        cloud_percent,
    )
    return reference, reference_date, cloud_percent


def _thumbnail_url(image_id: str, region: ee.Geometry) -> Optional[str]:
    """Return an RGB thumbnail URL, or None if generation fails."""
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
    """List candidate cloudy S2 acquisitions for the ROI.

    Fast path: cloud coverage is read from the scene metadata
    (CLOUDY_PIXEL_PERCENTAGE) inside a single Earth Engine request instead of
    one round-trip per candidate. Results are cached for 10 minutes.
    """
    cache_key = ("search", round(lon, 4), round(lat, 4), start_date, end_date)
    cached = _cache_get(cache_key)
    if cached is not None:
        logger.info("search cache hit for %s", cache_key)
        return cached

    region = _get_region(lon, lat)

    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(region)
        .filterDate(start_date, end_date)
        # Random sampling avoids returning only the cloudiest scenes.
        .randomColumn('search_sample', 42)
        .sort('search_sample')
        .limit(settings.candidate_pool_size)
    )

    # Single getInfo: id, date and scene-level cloud metadata per candidate.
    features = collection.getInfo()['features']
    candidates = []
    for item in features:
        props = item['properties']
        date_ms = props.get('system:time_start', 0)
        candidates.append({
            'date': datetime.utcfromtimestamp(date_ms / 1000).strftime('%Y-%m-%d'),
            'cloud_percent': round(float(props.get('CLOUDY_PIXEL_PERCENTAGE', 0)), 1),
            'image_id': item['id'],
            'thumbnail_url': _thumbnail_url(item['id'], region),
        })

    candidates = _select_cloud_diversity(candidates, settings.max_candidates)
    _cache_put(cache_key, candidates)

    logger.info("Found %d candidates for lon=%s, lat=%s (metadata-based)", len(candidates), lon, lat)
    return candidates

def compute_ndvi_series(
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
    max_reconstruct: int = 4,
) -> list[dict]:
    """NDVI per S2 acquisition over the range.

    Clear acquisitions (scene cloud <= 20%) are observed directly; cloudy ones
    are reconstructed with the model core (or demo baseline) and their NDVI is
    derived from the prediction. Results cached for 10 minutes.
    """
    cache_key = ("ndvi", round(lon, 4), round(lat, 4), start_date, end_date, max_reconstruct)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    from services.cloud_removal_inference import predict_reflectance, mean_ndvi
    from services.preprocessing import insert_zero_b10, normalize_s2

    region = _get_region(lon, lat)
    target_crs = _utm_epsg_from_lon_lat(lon, lat)

    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(region)
          .filterDate(start_date, end_date)
          .sort('system:time_start')
    )
    features = collection.getInfo()['features']
    if not features:
        raise ValueError("No Sentinel-2 acquisitions in the requested range.")

    # Classify by scene metadata first (no extra requests).
    items = []
    for item in features:
        props = item['properties']
        items.append({
            'id': item['id'],
            'date': datetime.utcfromtimestamp(props.get('system:time_start', 0) / 1000),
            'cloud': float(props.get('CLOUDY_PIXEL_PERCENTAGE', 100)),
        })
    cloudy = sorted([it for it in items if it['cloud'] > 20], key=lambda x: -x['cloud'])
    reconstruct_ids = {it['id'] for it in cloudy[:max_reconstruct]}

    points: list[dict] = []
    for it in items:
        point = {'date': it['date'].strftime('%Y-%m-%d'),
                 'cloud_percent': round(it['cloud'], 1),
                 'source': None, 'ndvi': None}
        try:
            image = ee.Image(it['id'])
            if it['id'] in reconstruct_ids:
                # Reconstruct: cloudy S2 + nearest S1 + nearest clear reference.
                s2_raw_12 = _ee_to_numpy(
                    _reproject_s2(image, target_crs), region,
                    expected_bands=S2_SOURCE_BANDS, request_name="NDVI cloudy S2",
                )
                s2_raw = insert_zero_b10(s2_raw_12)
                s1_image, s1_date, _meta = _find_s1_image(region, it['date'], target_crs)
                s1_raw = _ee_to_numpy(
                    _reproject_s1(s1_image, target_crs), region,
                    expected_bands=S1_BANDS, request_name="NDVI S1",
                )
                combined, _diag = preprocess_model_input(s1_raw, s2_raw)
                reference_arr, _ref_date, _ref_cloud = _find_reference_s2(
                    region, it['date'], target_crs, exclude_index=it['id'].split('/')[-1]
                )
                cloud_prob = _cloud_probability_array(image, region, target_crs)
                cloud_mask = (cloud_prob >= settings.cloud_probability_threshold).astype(np.float32)
                pred13, mode = predict_reflectance(combined, reference_arr, cloud_mask)
                # The reconstructed pixels ARE the product here — filtering them
                # out by the cloud mask would return null on ~100% cloudy dates.
                point['ndvi'] = mean_ndvi(pred13)
                point['source'] = 'reconstructed_' + mode
                point['s1_date'] = s1_date.strftime('%Y-%m-%d')
            elif it['cloud'] <= 20:
                s2_raw_12 = _ee_to_numpy(
                    _reproject_s2(image, target_crs), region,
                    expected_bands=S2_SOURCE_BANDS, request_name="NDVI observed S2",
                )
                s2_raw = insert_zero_b10(s2_raw_12)
                obs = normalize_s2(s2_raw)
                point['ndvi'] = mean_ndvi(obs)
                point['source'] = 'observed'
            else:
                point['source'] = 'cloudy_skipped'
        except Exception as exc:
            logger.warning("NDVI point failed for %s: %s", point['date'], exc)
            point['source'] = 'error'
            point['error'] = str(exc)[:200]
        points.append(point)
        logger.info("NDVI %s: %s (%s)", point['date'], point['ndvi'], point['source'])

    _cache_put(cache_key, points)
    return points


def load_best_pair(
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    region = _get_region(lon, lat)
    target_crs = _utm_epsg_from_lon_lat(lon, lat)

    s2_collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(region)
          .filterDate(start_date, end_date)
          .sort('CLOUDY_PIXEL_PERCENTAGE', False)
    )

    if s2_collection.size().getInfo() == 0:
        raise ValueError(
            f"No Sentinel-2 image found between {start_date} and {end_date} for this location."
        )

    s2_source = ee.Image(s2_collection.first())
    s2_image = _reproject_s2(s2_source, target_crs)

    s2_props      = s2_image.getInfo()['properties']
    s2_date       = datetime.utcfromtimestamp(s2_props['system:time_start'] / 1000)
    cloud_percent = _cloud_mask_percent(s2_source, region)

    cloud_prob = _cloud_probability_array(s2_source, region, target_crs)
    cloud_mask = (cloud_prob >= settings.cloud_probability_threshold).astype(np.float32)



    logger.info(f"Best S2: {s2_date.strftime('%Y-%m-%d')} ({cloud_percent}% cloud)")

    s1_image, s1_date, s1_metadata = _find_s1_image(region, s2_date, target_crs)

    logger.info(f"Matched S1: {s1_date.strftime('%Y-%m-%d')}")

    s2_raw_12 = _ee_to_numpy(
        s2_image,
        region,
        expected_bands=S2_SOURCE_BANDS,
        request_name="S2 model-input request",
    )
    s2_raw = insert_zero_b10(s2_raw_12)
    logger.info("S2 B10 fallback: inserted constant zero band at channel index 10")
    s1_raw = _ee_to_numpy(
        s1_image,
        region,
        expected_bands=S1_BANDS,
        request_name="S1 model-input request",
    )
    combined, _diagnostics = preprocess_model_input(s1_raw, s2_raw)
    reference_arr, reference_date, reference_cloud = _find_reference_s2(
        region, s2_date, target_crs, exclude_index=s2_props.get('system:index')
    )

    metadata = {
        's2_date':       s2_date.strftime('%Y-%m-%d'),
        's1_date':       s1_date.strftime('%Y-%m-%d'),
        **s1_metadata,
        'cloud_percent': cloud_percent,
        'reference_date': reference_date.strftime('%Y-%m-%d'),
        'reference_cloud_percent': reference_cloud,
        'cloud_probability_threshold': settings.cloud_probability_threshold,
        'target_crs': target_crs,
        'location':      {'lon': lon, 'lat': lat}
    }

    return combined, reference_arr, metadata, cloud_mask
