from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    gee_key_path: str
    gee_project_id: str = ""
    model_weights_path: str = "weights/cloud_removal_v5_temporal.pth"

    model_config = {
        "protected_namespaces": (),
        "env_file": ".env"
    }

    model_in_ch: int = 15
    model_out_ch: int = 13
    patch_size: int = 256

    s1_max_window: int = 6

    s2_clip_min: float = 0.0
    s2_clip_max: float = 10000.0

    s1_clip_min: float = -35.0
    s1_clip_max: float = 5.0

    s1_date_window: int = 6
    reference_date_window: int = 30
    prior_date_window: int = 60
    cloud_probability_threshold: int = 60
    max_candidates: int = 5
    candidate_pool_size: int = 15

    log_level: str = "INFO"


settings = Settings()
