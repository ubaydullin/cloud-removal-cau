from datetime import date as dt_date
from typing import Optional
from pydantic import BaseModel, Field

class BaseRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    lon: float = Field(..., description="Longitude", json_schema_extra={"example": 69.24})
    lat: float = Field(..., description="Latitude", json_schema_extra={"example": 41.30})
    start_date: dt_date = Field(..., description="Start date (YYYY-MM-DD)", json_schema_extra={"example": "2024-01-01"})
    end_date: dt_date = Field(..., description="End date (YYYY-MM-DD)", json_schema_extra={"example": "2024-12-31"})

class SearchRequest(BaseRequest):
    pass

class AnalyzeRequest(BaseRequest):
    pass

class CandidateImage(BaseModel):
    model_config = {"protected_namespaces": ()}

    image_date: dt_date = Field(..., alias="date", description="Image date", json_schema_extra={"example": "2024-06-15"})
    cloud_percent: float = Field(..., description="Cloud coverage percentage", json_schema_extra={"example": 12.5})
    image_id: str = Field(..., description="Satellite image identifier", json_schema_extra={"example": "COPERNICUS_20240615_001"})
    thumbnail_url: Optional[str] = Field(
        default=None,
        description="Direct PNG thumbnail URL (RGB true color) for this image, or null if generation failed",
        json_schema_extra={"example": "https://earthengine.googleapis.com/v1/.../thumb.png"}
    )

class SearchResponse(BaseModel):
    status: str = Field(..., description="Request status", json_schema_extra={"example": "success"})
    candidates: list[CandidateImage]

class AnalyzeResponse(BaseModel):
    status: str = Field(..., description="Request status", json_schema_extra={"example": "success"})
    cloudy_img: str = Field(..., description="Base64 encoded original cloudy image")
    cleaned_img: str = Field(..., description="Base64 encoded cloud-removed image")
    sar_img: str = Field(..., description="Base64 encoded Sentinel-1 VV/VH visualization")
    ground_truth_img: str = Field(..., description="Base64 encoded low-cloud S2 reference image")
    prior_img: Optional[str] = Field(default=None, description="Last clear S2 image used as temporal model input")
    vegetation_img: Optional[str] = Field(default=None, description="Vegetation level map from NDVI of the restored image")
    water_img: Optional[str] = Field(default=None, description="Usual and new open water from radar change")
    metadata: dict = Field(..., description="Additional information", json_schema_extra={"example": {"image_id": "COPERNICUS_20240615_001"}})


class AnalyzeUploadResponse(BaseModel):
    status: str = Field(..., description="Request status")
    cloudy_img: str = Field(..., description="Base64 encoded RGB rendering of uploaded S2 input")
    cleaned_img: str = Field(..., description="Base64 encoded model prediction")
    sar_img: str = Field(..., description="Base64 encoded SAR visualization")
    ground_truth_img: Optional[str] = Field(default=None, description="Not available for user uploads")
    prior_img: Optional[str] = Field(default=None, description="Last clear S2 image used as temporal model input")
    vegetation_img: Optional[str] = Field(default=None, description="Vegetation level map from NDVI of the restored image")
    metadata: dict = Field(..., description="Upload mode and preprocessing diagnostics")


class NdviPoint(BaseModel):
    date: str = Field(..., description="Acquisition date (YYYY-MM-DD)")
    ndvi: Optional[float] = Field(None, description="Scene-mean NDVI (None if reconstruction failed)")
    cloud_percent: float = Field(..., description="Scene cloud coverage percentage")
    source: str = Field(..., description="observed | reconstructed_neural | reconstructed_demo_baseline | cloudy_skipped | error")
    s1_date: Optional[str] = Field(None, description="SAR acquisition date used for reconstruction")
    error: Optional[str] = Field(None, description="Error message when source == error")


class NdviSeriesResponse(BaseModel):
    status: str = Field(..., description="Request status")
    model_mode: str = Field(..., description="neural | demo_baseline")
    points: list[NdviPoint]
