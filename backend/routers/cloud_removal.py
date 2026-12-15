import logging
from typing import Optional
from fastapi import APIRouter, File, HTTPException, UploadFile
from schemas.cloud_removal import (
    SearchRequest, SearchResponse,
    AnalyzeRequest, AnalyzeResponse, AnalyzeUploadResponse,
    NdviSeriesResponse,
)
from services.gee_service import search_cloudy_images, load_best_pair, compute_ndvi_series
from services.cloud_removal_inference import run_cloud_removal, MODEL_AVAILABLE
from image_processing.image_utils import numpy_to_base64
from services.upload_service import prepare_prior, prepare_upload_input, read_raster_upload

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Cloud Removal"])


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    try:
        candidates = search_cloudy_images(
            lon        = req.lon,
            lat        = req.lat,
            start_date = req.start_date.isoformat(),
            end_date   = req.end_date.isoformat()
        )
        return {"status": "success", "candidates": candidates}

    except Exception as e:
        logger.error(f"/search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ndvi-series", response_model=NdviSeriesResponse)
def ndvi_series(req: SearchRequest):
    """NDVI per Sentinel-2 acquisition over the range: observed for clear
    scenes, reconstructed (neural or demo baseline) for cloudy ones."""
    try:
        points = compute_ndvi_series(
            lon=req.lon, lat=req.lat,
            start_date=req.start_date.isoformat(), end_date=req.end_date.isoformat(),
        )
        from services.cloud_removal_inference import MODEL_AVAILABLE as _m
        return {"status": "success", "model_mode": "neural" if _m else "demo_baseline", "points": points}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("/ndvi-series error")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    try:
        combined, reference, metadata, cloud_mask, prior, radar = load_best_pair(
            lon        = req.lon,
            lat        = req.lat,
            start_date = req.start_date.isoformat(),
            end_date   = req.end_date.isoformat()
        )
        result = run_cloud_removal(combined, reference, cloud_mask, prior, radar)

        return {
            "status":      "success",
            "cloudy_img":  result['cloudy_b64'],
            "cleaned_img": result['cleaned_b64'],
            "sar_img":     numpy_to_base64(result['sar_rgb']),
            "ground_truth_img": result['reference_b64'],
            "prior_img":   result['prior_b64'],
            "vegetation_img": result['vegetation_b64'],
            "water_img":   result['water_b64'],
            "metadata":    {**metadata, "model_mode": result['mode'],
                            "vegetation": result['vegetation'], "water": result['water']}
        }

    except Exception as e:
        logger.error(f"/analyze error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze-upload", response_model=AnalyzeUploadResponse)
def analyze_upload(
    combined_file: Optional[UploadFile] = File(default=None, description="15-band .npy or GeoTIFF [VV,VH,B1...B12]"),
    sar_file: Optional[UploadFile] = File(default=None, description="2-band raw-dB SAR .npy or GeoTIFF [VV,VH]"),
    s2_file: Optional[UploadFile] = File(default=None, description="12/13-band raw S2 .npy or GeoTIFF"),
    prior_file: Optional[UploadFile] = File(default=None, description="Optional last clear S2 image, 12/13 raw bands"),
):
    """Run inference from raw uploaded rasters, without fetching imagery from GEE."""
    try:
        supplied = [item for item in (combined_file, sar_file, s2_file) if item is not None]
        if not supplied:
            raise ValueError("Provide one combined_file, or both sar_file and s2_file.")
        arrays = {}
        for field_name, upload in (("combined", combined_file), ("sar", sar_file), ("s2", s2_file), ("prior", prior_file)):
            if upload is not None:
                payload = upload.file.read()
                if not payload:
                    raise ValueError(f"{field_name}_file is empty.")
                if len(payload) > 200 * 1024 * 1024:
                    raise ValueError(f"{field_name}_file exceeds the 200 MB upload limit.")
                arrays[field_name] = read_raster_upload(payload, upload.filename)
        prior = prepare_prior(arrays.pop("prior")) if "prior" in arrays else None
        model_input, diagnostics = prepare_upload_input(**arrays)
    except ValueError as exc:
        logger.warning("/analyze-upload validation error: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("/analyze-upload upload-reader error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        result = run_cloud_removal(model_input, prior=prior)
        return {
            "status": "success",
            "cloudy_img":  result["cloudy_b64"],
            "cleaned_img": result["cleaned_b64"],
            "sar_img":     numpy_to_base64(result["sar_rgb"]),
            "ground_truth_img": None,
            "prior_img":   result["prior_b64"],
            "vegetation_img": result["vegetation_b64"],
            "metadata": {**diagnostics, "model_mode": result["mode"], "vegetation": result["vegetation"]},
        }
    except Exception as exc:
        logger.exception("/analyze-upload inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc