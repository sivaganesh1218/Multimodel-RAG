from pathlib import Path

from dotenv import load_dotenv
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    ollama_model: str = "qwen2.5:1.5b"
    ollama_base_url: str = "http://localhost:11434"
    vision_model: str = "moondream"
    llm_model: str = "gpt-4o-mini"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: str = "data"
    log_level: str = "INFO"
    max_upload_mb: int = 25

    # Chunking / retrieval (Stage 2)
    chunk_size: int = 1000
    chunk_overlap: int = 150
    default_top_k: int = 5
    max_top_k: int = 20
    min_similarity: float = 0.20

    @model_validator(mode="after")
    def _check_chunking(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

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

# Backward-compatible names
LLM_MODEL = settings.llm_model
EMBED_MODEL = settings.embed_model
DATA_DIR = settings.data_dir
UPLOAD_DIR = settings.upload_dir
IMAGE_DIR = settings.image_dir
CHROMA_DIR = settings.chroma_dir