import os

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()


def getenv_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore",
    )

    # DB_NAME: str = os.getenv("DB_NAME", "")
    # DB_USER: str = os.getenv("DB_USER", "")
    # DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    # DB_HOST: str = os.getenv("DB_HOST", "")
    # DB_PORT: int = getenv_int("DB_PORT", 5432)
    # SECRET_KEY: str = os.getenv("SECRET_KEY", "")
    SESSION_EXPIRE_HOURS: int = getenv_int("SESSION_EXPIRE_HOURS", 24)
    APP_NAME: str = os.getenv("APP_NAME", "LLM Eval Platform")
    PWC_GENAI_API_KEY: str = os.getenv("PWC_GENAI_API_KEY", "sk-SxXiWpNEB1MCA_yxD3eHiQ")
    PWC_GENAI_BASE_URL: str = os.getenv(
        "PWC_GENAI_BASE_URL",
        "https://genai-sharedservice-americas.pwc.com",
    )
    PWC_GENAI_MODEL: str = os.getenv("PWC_GENAI_MODEL", "vertex_ai.gemini-2.0-flash")
    EVALUATION_TIMEOUT_SECONDS: int = getenv_int("EVALUATION_TIMEOUT_SECONDS", 60)
    CORS_ALLOW_ORIGINS: str = os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174,http://localhost:3000,http://127.0.0.1:3000",
    )
    # OPIK_PROJECT_NAME: str = os.getenv("OPIK_PROJECT_NAME", "Default Project")
    # ARIZE_SPACE_ID: str = os.getenv("ARIZE_SPACE_ID", "")
    # ARIZE_API_KEY: str = os.getenv("ARIZE_API_KEY", "")
    # OPIK_API_KEY: str = os.getenv("OPIK_API_KEY", "")
    # OPIK_WORKSPACE: str = os.getenv("OPIK_WORKSPACE", "")

    # @property
    # def DATABASE_URL(self) -> str:
    #     return (
    #         f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}"
    #         f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
    #     )

    # @property
    # def SYNC_DATABASE_URL(self) -> str:
    #     return (
    #         f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}"
    #         f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
    #     )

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
