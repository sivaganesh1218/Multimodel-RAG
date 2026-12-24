from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# langchain-openai reads OPENAI_API_KEY from os.environ, but pydantic-settings
# does NOT export .env values to os.environ. load_dotenv() does, so we keep it.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str                      # required: app refuses to start without it
    llm_model: str = "gpt-4o-mini"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: str = "data"
    log_level: str = "INFO"
    max_upload_mb: int = 25

    @property
    def upload_dir(self) -> str:
        return f"{self.data_dir}/uploads"

    @property
    def image_dir(self) -> str:
        return f"{self.data_dir}/images"

    @property
    def chroma_dir(self) -> str:
        return f"{self.data_dir}/chroma"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()

for _d in (settings.upload_dir, settings.image_dir, settings.chroma_dir):
    Path(_d).mkdir(parents=True, exist_ok=True)

# ---- Backward-compatible names so existing modules keep working ----
LLM_MODEL = settings.llm_model
EMBED_MODEL = settings.embed_model
DATA_DIR = settings.data_dir
UPLOAD_DIR = settings.upload_dir
IMAGE_DIR = settings.image_dir
CHROMA_DIR = settings.chroma_dir