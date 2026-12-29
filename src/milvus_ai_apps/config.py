"""Application configuration loaded from environment variables (prefix MILVUS_APP_)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the retrieval service.

    The default backend is ``memory`` so the service can run locally without any
    Milvus process. Production deployments set ``MILVUS_APP_STORE_BACKEND=milvus``.
    """

    model_config = SettingsConfigDict(
        env_prefix="MILVUS_APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "milvus-ai-internet-apps"
    store_backend: Literal["memory", "milvus"] = "memory"

    # Milvus connection and collection settings
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""
    milvus_user: str = ""
    milvus_password: str = Field(default="", repr=False)
    milvus_db: str = ""
    milvus_collection: str = "milvus_ai_chunks"
    milvus_index_type: str = "AUTOINDEX"
    milvus_metric_type: str = "COSINE"
    milvus_consistency_level: str = "Strong"

    # Chunking / embedding / retrieval defaults
    embedding_dim: int = Field(default=384, ge=8, le=4096)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    max_documents_per_request: int = Field(default=50, ge=1, le=500)
    upsert_batch_size: int = Field(default=64, ge=1, le=1000)
    default_top_k: int = Field(default=5, ge=1, le=50)
    default_candidate_k: int = Field(default=20, ge=1, le=200)
    default_alpha: float = Field(default=0.7, ge=0.0, le=1.0)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_must_be_smaller_than_chunk(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 800)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value