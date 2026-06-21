from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    gee_key_path: str = "credentials/cloud-removal-project-3dbcb577b7d4.json"
    model_weights_path: str = "weights/best_model_13band.pth"


    # model
    model_in_ch: int = 15
    model_out_ch: int = 13
    patch_size: int = 128

    # normalization for s2
    s2_clip_min: float = 0.0
    s2_clip_max: float = 10000.0

    # normalization for s1
    s1_clip_min: float = -35.0
    s1_clip_max: float = 5.0

    # gee
    s1_date_window: int = 15
    max_candidates: int = 5

    # logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()

