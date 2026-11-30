from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LiftLab API"
    app_env: str = "development"
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql+psycopg://liftlab:liftlab@localhost:5432/liftlab"

    # Storage & Uploads
    upload_dir: Path = Path("./data/uploads")
    max_upload_mb: int = 25
    max_model_artifact_mb: int = 50
    session_ttl_hours: int = 24

    # Security, Sessions & CORS
    session_secret_key: str = ""
    session_cookie_name: str = "liftlab_session"
    lifecycle_cleanup_interval_seconds: float = 300.0
    cors_origins: Annotated[List[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Worker & Job Queue
    # Run jobs on a thread inside the API process (one copy of the ML libraries in memory)
    embedded_worker: bool = False
    worker_poll_interval_seconds: float = 1.0
    worker_max_attempts: int = 3
    worker_lock_timeout_seconds: int = 600
    worker_retry_base_seconds: int = 2

    # LLM Experiment Analyst (Server-side only)
    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_api_base_url: str = "https://api.groq.com/openai/v1"
    llm_timeout_seconds: float = 20.0
    llm_rate_limit_requests: int = 30
    llm_rate_limit_window_seconds: int = 60
    llm_max_history_messages: int = 10

    # ML resource limits for small instances (0 / false = unlimited)
    ml_max_training_rows: int = 0
    ml_lean_models: bool = False
    ml_max_prediction_rows: int = 0

    # Public demo IP rate limiting & trusted proxies
    trusted_proxy_ips: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Header holding the real client IP (e.g. cf-connecting-ip); only read from trusted proxies
    client_ip_header: str = ""
    session_create_rate_limit_requests: int = 30
    session_create_rate_limit_window_seconds: int = 60
    upload_rate_limit_requests: int = 20
    upload_rate_limit_window_seconds: int = 60
    ml_train_rate_limit_requests: int = 10
    ml_train_rate_limit_window_seconds: int = 60
    analyst_ip_rate_limit_requests: int = 60
    analyst_ip_rate_limit_window_seconds: int = 60

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value):
        if isinstance(value, str):
            raw = value.strip()
            if raw.startswith("postgres://"):
                return "postgresql+psycopg://" + raw[len("postgres://") :]
            if raw.startswith("postgresql://") and not raw.startswith("postgresql+"):
                return "postgresql+psycopg://" + raw[len("postgresql://") :]
        return value

    @field_validator("upload_dir", mode="before")
    @classmethod
    def resolve_upload_dir(cls, value):
        path = Path(value)
        if not path.is_absolute():
            return (BACKEND_DIR / path).resolve()
        return path

    @field_validator("cors_origins", "trusted_proxy_ips", mode="before")
    @classmethod
    def parse_cors_origins(cls, value, info: ValidationInfo):
        if isinstance(value, str):
            items = (item.strip() for item in value.split(","))
            if info.field_name == "cors_origins":
                # Browsers send Origin without a trailing slash
                items = (item.rstrip("/") for item in items)
            return [item for item in items if item]
        return value

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_model_artifact_bytes(self) -> int:
        return self.max_model_artifact_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
