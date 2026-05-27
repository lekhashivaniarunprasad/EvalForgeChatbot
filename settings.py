from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DB_NAME: str = ""
    DB_USER: str = ""
    DB_PASSWORD: str = ""
    DB_HOST: str = ""
    DB_PORT: int = 5432
    SECRET_KEY: str = ""
    SESSION_EXPIRE_HOURS: int = 24
    APP_NAME: str = "LLM Eval Platform"
    PWC_GENAI_API_KEY: str = ""
    PWC_GENAI_BASE_URL: str = "https://genai-sharedservice-americas.pwc.com"
    PWC_GENAI_MODEL: str = "vertex_ai.gemini-2.0-flash"
    EVALUATION_TIMEOUT_SECONDS: int = 60
    CORS_ALLOW_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174,http://localhost:3000,http://127.0.0.1:3000"
    OPIK_PROJECT_NAME: str = "Default Project"
    ARIZE_SPACE_ID: str = ""
    ARIZE_API_KEY: str = ""
    OPIK_API_KEY: str = ""
    OPIK_WORKSPACE: str = ""

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def SYNC_DATABASE_URL(self) -> str:
        return (
            f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def normalized_pwc_base_url(self) -> str:
        base_url = self.PWC_GENAI_BASE_URL.rstrip("/")
        if base_url.endswith("/v1"):
            return base_url
        return f"{base_url}/v1"

    @property
    def cors_allow_origins(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ALLOW_ORIGINS.split(",") if origin.strip()]


settings = Settings()
