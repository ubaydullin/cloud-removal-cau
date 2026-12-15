import logging
import io
import time
from concurrent.futures import ThreadPoolExecutor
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
_CACHE_MAX_ITEMS = 64


def _cache_get(key: tuple):
    hit = _CACHE.get(key)
    if hit and (time.time() - hit[0]) < _CACHE_TTL_SECONDS:
        return hit[1]
    _CACHE.pop(key, None)
    return None


def _cache_put(key: tuple, value: object) -> None:
    if len(_CACHE) >= _CACHE_MAX_ITEMS:
        _CACHE.pop(next(iter(_CACHE)), None)     # oldest first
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


def _covering(collection: ee.ImageCollection, region: ee.Geometry) -> ee.ImageCollection:
    """Only images that contain the whole patch: others come back partly black."""
    return collection.filter(ee.Filter.contains('.geo', region))


def _clear_scenes(region: ee.Geometry, start: datetime, end: datetime) -> list[dict]:
    """Every S2 pass that covers the patch, with its cloud share over the patch itself (0-1).

    Scene-level cloud is not enough: a clear scene can be cloudy over our 2.5 km.
    One Earth Engine request answers for both the prior and the reference.
    """
    def measure(image):
        empty = image.select('B4').mask().Not()                      # outside the swath
        cloudy = image.select('probability').gte(30).unmask(1).Or(empty).rename('probability')
        return ee.Feature(None, {
            'id': image.get('system:index'),
            'time': image.get('system:time_start'),
            'cloud': cloudy.reduceRegion(ee.Reducer.mean(), region, 40).get('probability'),
        })

    collection = _covering(
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region), region
    ).filterDate(start, end).linkCollection(
        ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY').filterBounds(region), ['probability'])
    rows = [f['properties'] for f in ee.FeatureCollection(collection.map(measure)).getInfo()['features']]
    return [{'id': 'COPERNICUS/S2_SR_HARMONIZED/' + r['id'], 'cloud': r['cloud'],
             'date': datetime.utcfromtimestamp(r['time'] / 1000)} for r in rows if r.get('cloud') is not None]


def _pick_prior(scenes: list[dict], cloudy_date: datetime) -> Optional[dict]:
    """Last clear pass before the cloudy day: the temporal input of the v5 model.

    Fields change, so a fresh pass with a little cloud beats an old spotless one: 5 days cost as much as 1 % cloud."""
    oldest = cloudy_date.date() - timedelta(days=settings.prior_date_window)
    before = [s for s in scenes if oldest <= s['date'].date() < cloudy_date.date() and s['cloud'] <= 0.3]
    return min(before, key=lambda s: s['cloud'] + 0.002 * (cloudy_date - s['date']).days, default=None)


def _pick_reference(scenes: list[dict], cloudy_date: datetime, prior: Optional[dict]) -> Optional[dict]:
    """Clearest, then nearest pass around the cloudy day. Never a day the model has seen:
    neighbouring MGRS tiles repeat the same overpass under another id."""
    seen = {cloudy_date.date()} | ({prior['date'].date()} if prior else set())
    near = [s for s in scenes if s['date'].date() not in seen
            and abs((s['date'].date() - cloudy_date.date()).days) <= settings.reference_date_window]
    return min(near, key=lambda s: (round(s['cloud'], 2), abs(s['date'] - cloudy_date)), default=None)


def _fetch_s2(scene: dict, region: ee.Geometry, target_crs: str) -> np.ndarray:
    raw = _ee_to_numpy(_reproject_s2(ee.Image(scene['id']), target_crs), region)
    return normalize_s2(insert_zero_b10(raw))


def _one_per_day(features: list[dict]) -> list[dict]:
    """Neighbouring MGRS tiles list one overpass twice; keep the first image of each date."""
    by_day: dict[str, dict] = {}
    for item in features:
        ms = item['properties'].get('system:time_start', 0)
        by_day.setdefault(datetime.utcfromtimestamp(ms / 1000).strftime('%Y-%m-%d'), item)
    return list(by_day.values())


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
    one round-trip per candidate. Results are cached for 2 hours.
    """
    cache_key = ("search", round(lon, 4), round(lat, 4), start_date, end_date)
    cached = _cache_get(cache_key)
    if cached is not None:
        logger.info("search cache hit for %s", cache_key)
        return cached

    region = _get_region(lon, lat)

    collection = (
        _covering(ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region), region)
        .filterDate(start_date, end_date)
        # Random sampling avoids returning only the cloudiest scenes.
        .randomColumn('search_sample', 42)
        .sort('search_sample')
        .limit(settings.candidate_pool_size)
    )

    # Single getInfo: id, date and scene-level cloud metadata per candidate.
    features = collection.getInfo()['features']
    candidates = []
    for item in _one_per_day(features):
        props = item['properties']
        date_ms = props.get('system:time_start', 0)
        candidates.append({
            'date': datetime.utcfromtimestamp(date_ms / 1000).strftime('%Y-%m-%d'),
            'cloud_percent': round(float(props.get('CLOUDY_PIXEL_PERCENTAGE', 0)), 1),
            'image_id': item['id'],
        })

    candidates = _select_cloud_diversity(candidates, settings.max_candidates)
    with ThreadPoolExecutor(8) as pool:      # one request per shown card, all at once
        urls = list(pool.map(lambda c: _thumbnail_url(c['image_id'], region), candidates))
    for candidate, url in zip(candidates, urls):
        candidate['thumbnail_url'] = url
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
    derived from the prediction. Results cached for 2 hours.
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
        _covering(ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region), region)
          .filterDate(start_date, end_date)
          .sort('system:time_start')
    )
    features = collection.getInfo()['features']
    if not features:
        raise ValueError("No Sentinel-2 acquisitions in the requested range.")

    # Classify by scene metadata first (no extra requests).
    items = []
    for item in _one_per_day(features):
        props = item['properties']
        items.append({
            'id': item['id'],
            'date': datetime.utcfromtimestamp(props.get('system:time_start', 0) / 1000),
            'cloud': float(props.get('CLOUDY_PIXEL_PERCENTAGE', 100)),
        })
    cloudy = sorted([it for it in items if it['cloud'] > 20], key=lambda x: -x['cloud'])
    reconstruct_ids = {it['id'] for it in cloudy[:max_reconstruct]}

    def build_point(it: dict) -> dict:
        point = {'date': it['date'].strftime('%Y-%m-%d'),
                 'cloud_percent': round(it['cloud'], 1),
                 'source': None, 'ndvi': None}
        try:
            image = ee.Image(it['id'])
            if it['id'] in reconstruct_ids:
                # Reconstruct: cloudy S2 + nearest S1 + last clear S2 before it.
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
                scene = _pick_prior(clear_scenes.result(), it['date'])
                prior = _fetch_s2(scene, region, target_crs) if scene else None
                cloud_prob = _cloud_probability_array(image, region, target_crs)
                cloud_mask = (cloud_prob >= settings.cloud_probability_threshold).astype(np.float32)
                pred13, mode = predict_reflectance(combined, prior, cloud_mask)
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
        logger.info("NDVI %s: %s (%s)", point['date'], point['ndvi'], point['source'])
        return point

    with ThreadPoolExecutor(8) as pool:
        clear_scenes = pool.submit(_clear_scenes, region,
                                   items[0]['date'] - timedelta(days=settings.prior_date_window + 1),
                                   items[-1]['date'] + timedelta(days=1))
        points = list(pool.map(build_point, items))

    _cache_put(cache_key, points)
    return points


def load_best_pair(
    lon: float,
    lat: float,
    start_date: str,
    end_date: str,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, Optional[np.ndarray]]:
    cache_key = ("pair", round(lon, 4), round(lat, 4), start_date, end_date)
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    region = _get_region(lon, lat)
    target_crs = _utm_epsg_from_lon_lat(lon, lat)

    s2_collection = (
        _covering(ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region), region)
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

    def fetch_s1():
        image, date, meta = _find_s1_image(region, s2_date, target_crs)
        return _ee_to_numpy(image, region, expected_bands=S1_BANDS,
                            request_name="S1 model-input request"), date, meta

    def fetch_prior_and_reference():
        scenes = _clear_scenes(region, s2_date - timedelta(days=settings.prior_date_window + 1),
                               s2_date + timedelta(days=settings.reference_date_window + 1))
        prior = _pick_prior(scenes, s2_date)
        reference = _pick_reference(scenes, s2_date, prior)
        if reference is None:
            raise ValueError(f"No Sentinel-2 reference image found within +/-{settings.reference_date_window} days.")
        with ThreadPoolExecutor(2) as images:
            f_prior = images.submit(_fetch_s2, prior, region, target_crs) if prior else None
            reference_arr = _fetch_s2(reference, region, target_crs)
            return (f_prior.result() if f_prior else None, prior and prior['date'],
                    (reference_arr, reference['date'], round(reference['cloud'] * 100, 1)))

    # Independent Earth Engine round-trips: run them side by side.
    with ThreadPoolExecutor(4) as pool:
        f_prob = pool.submit(_cloud_probability_array, s2_source, region, target_crs)
        f_s2 = pool.submit(_ee_to_numpy, s2_image, region, expected_bands=S2_SOURCE_BANDS,
                           request_name="S2 model-input request")
        f_s1 = pool.submit(fetch_s1)
        f_refs = pool.submit(fetch_prior_and_reference)
        cloud_prob, s2_raw_12 = f_prob.result(), f_s2.result()
        s1_raw, s1_date, s1_metadata = f_s1.result()
        prior, prior_date, (reference_arr, reference_date, reference_cloud) = f_refs.result()

    cloud_mask = (cloud_prob >= settings.cloud_probability_threshold).astype(np.float32)
    cloud_percent = round(float(cloud_mask.mean() * 100), 1)
    logger.info("S2 %s (%s%% cloud), S1 %s", s2_date.date(), cloud_percent, s1_date.date())
    s2_raw = insert_zero_b10(s2_raw_12)
    logger.info("S2 B10 fallback: inserted constant zero band at channel index 10")
    combined, _diagnostics = preprocess_model_input(s1_raw, s2_raw)

    metadata = {
        's2_date':       s2_date.strftime('%Y-%m-%d'),
        's1_date':       s1_date.strftime('%Y-%m-%d'),
        **s1_metadata,
        'cloud_percent': cloud_percent,
        'prior_date':    prior_date.strftime('%Y-%m-%d') if prior_date else None,
        'reference_date': reference_date.strftime('%Y-%m-%d'),
        'reference_cloud_percent': reference_cloud,
        'cloud_probability_threshold': settings.cloud_probability_threshold,
        'target_crs': target_crs,
        'location':      {'lon': lon, 'lat': lat}
    }

    result = combined, reference_arr, metadata, cloud_mask, prior
    _cache_put(cache_key, result)
    return result
