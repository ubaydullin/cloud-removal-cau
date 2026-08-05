import logging
from fastapi import APIRouter, HTTPException
from schemas.cloud_removal import (
    SearchRequest, SearchResponse,
    AnalyzeRequest, AnalyzeResponse
)
from services.gee_service import search_cloudy_images, load_best_pair
from services.cloud_removal_inference import run_cloud_removal
from image_processing.image_utils      import numpy_to_base64, to_rgb

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Cloud Removal"])


@router.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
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


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    try:
        combined, reference, metadata = load_best_pair(
            lon        = req.lon,
            lat        = req.lat,
            start_date = req.start_date.isoformat(),
            end_date   = req.end_date.isoformat()
        )
        result = run_cloud_removal(combined)

        return {
            "status":      "success",
            "cloudy_img":  numpy_to_base64(result['cloudy_rgb']),
            "cleaned_img": numpy_to_base64(result['cleaned_rgb']),
            "sar_img": numpy_to_base64(result['sar_rgb']),
            "ground_truth_img": numpy_to_base64(to_rgb(reference)),
            "metadata":    metadata
        }

    except Exception as e:
        logger.error(f"/analyze error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
