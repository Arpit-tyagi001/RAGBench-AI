from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 100
    upload_dir: str = "data/uploads"
    retrieval_mode: str = "hybrid"
    fusion_strategy: str = "rrf"
    rrf_k: int = 60
    candidate_k: int = 20

settings = Settings()