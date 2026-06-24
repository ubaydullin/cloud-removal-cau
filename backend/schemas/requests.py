from datetime import date
from pydantic import BaseModel, Field


class BaseRequest(BaseModel):
    lon: float = Field(
        ...,
        description="Longitude",
        json_schema_extra={"example": 69.24},
    )

    lat: float = Field(
        ...,
        description="Latitude",
        json_schema_extra={"example": 41.30},
    )

    start_date: date = Field(
        ...,
        description="Start date (YYYY-MM-DD)",
        json_schema_extra={"example": "2024-01-01"},
    )

    end_date: date = Field(
        ...,
        description="End date (YYYY-MM-DD)",
        json_schema_extra={"example": "2024-12-31"},
    )


class SearchRequest(BaseRequest):
    pass


class AnalyzeRequest(BaseRequest):
    pass


class CandidateImage(BaseModel):
    date: date = Field(
        ...,
        description="Image date",
        json_schema_extra={"example": "2024-06-15"},
    )

    cloud_percent: float = Field(
        ...,
        description="Cloud coverage percentage",
        json_schema_extra={"example": 12.5},
    )

    image_id: str = Field(
        ...,
        description="Satellite image identifier",
        json_schema_extra={"example": "COPERNICUS_20240615_001"},
    )


class SearchResponse(BaseModel):
    status: str = Field(
        ...,
        description="Request status",
        json_schema_extra={"example": "success"},
    )

    candidates: list[CandidateImage]


class AnalyzeResponse(BaseModel):
    status: str = Field(
        ...,
        description="Request status",
        json_schema_extra={"example": "success"},
    )

    cloudy_img: str = Field(
        ...,
        description="Base64 encoded original cloudy image",
    )

    cleaned_img: str = Field(
        ...,
        description="Base64 encoded cloud-removed image",
    )

    metadata: dict = Field(
        ...,
        description="Additional information about the prediction",
        json_schema_extra={
            "example": {
                "image_id": "COPERNICUS_20240615_001",
                "cloud_percent": 12.5,
                "model": "UNet",
            }
        },
    )