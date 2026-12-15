from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    subq_api_key: str = ""
    subq_base_url: str = "https://api.subq.ai/v1"
    model_id: str = "subq-savant-1.4"


settings = Settings()
