# config.py - Application configuration from environment variables

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application settings loaded from .env file.
    """
    
    # Application Settings
    app_env: str = "production"
    debug: bool = False
    log_level: str = "INFO"
    
    # Service Mode Configuration
    enable_fine_tuning: bool = True
    enable_inference: bool = True

    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000

    # GPU & System Configuration
    tf_xla_flags: str = "--tf_xla_enable_xla_devices=false"
    cuda_visible_devices: str = "0"
    pytorch_cuda_alloc_conf: str = "max_split_size_mb:512"

    gcs_bucket_name: str = "flamai"
    gcs_bucket_path: str = "team-data/arif/bare_metal_data_dinet/test_data"

    api_key: str = ""

    nats_host: str = "nats://0.0.0.0:4222"
    nats_stream_name: str = "LIPSYNC"
    nats_stream_subjects: str = "lipsync.job.>"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Create global settings instance
settings = Settings()
