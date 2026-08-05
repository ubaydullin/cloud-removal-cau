from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    gee_key_path: str
    model_weights_path: str = "backend/weights/best_model_13band.pth"

    model_config = {
        "protected_namespaces": (),
        "env_file": ".env"
    }

    # model
    model_in_ch: int = 15
    model_out_ch: int = 13
    patch_size: int = 256

    s1_max_window: int = 60

    # normalization for s2
    s2_clip_min: float = 0.0
    s2_clip_max: float = 10000.0

    # normalization for s1
    s1_clip_min: float = -35.0
    s1_clip_max: float = 5.0

    # gee
    s1_date_window: int = 15
    reference_date_window: int = 90
    cloud_probability_threshold: int = 60
    max_candidates: int = 5
    candidate_pool_size: int = 15

    # logging
    log_level: str = "INFO"


settings = Settings()
