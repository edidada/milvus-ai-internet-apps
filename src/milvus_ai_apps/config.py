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
    milvus_hybrid_search: bool = True
    milvus_rrf_k: int = Field(default=60, ge=1, le=1000)

    # Chunking / embedding / retrieval defaults
    embedding_dim: int = Field(default=384, ge=8, le=4096)
    embedder_backend: Literal["hash", "openai_compatible"] = "hash"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = Field(default="", repr=False)
    embedding_model: str = "text-embedding-3-small"
    embedding_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)
    reranker_backend: Literal["lexical", "http"] = "lexical"
    reranker_url: str = ""
    reranker_api_key: str = Field(default="", repr=False)
    reranker_model: str = ""
    reranker_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    query_rewrite_backend: Literal["none", "openai_compatible"] = "none"
    query_rewrite_base_url: str = "https://api.openai.com/v1"
    query_rewrite_api_key: str = Field(default="", repr=False)
    query_rewrite_model: str = ""
    query_rewrite_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    query_rewrite_variants: int = Field(default=3, ge=1, le=5)
    max_filters: int = Field(default=8, ge=1, le=32)
    mmr_lambda: float = Field(default=1.0, ge=0.0, le=1.0)
    audit_log_path: str = ""
    rate_limit_requests_per_minute: int = Field(default=0, ge=0, le=1_000_000)
    job_max_workers: int = Field(default=2, ge=1, le=32)
    job_history_limit: int = Field(default=1000, ge=10, le=100_000)
    job_store_path: str = ""
    ocr_lang: str = Field(default="eng", max_length=64)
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