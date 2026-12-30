"""Pydantic request/response models shared by the service and HTTP API."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

TENANT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
DOC_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
JOB_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
ACL_GROUP_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
FILTER_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")


def _validate_acl_group_list(value: list[str] | None) -> list[str] | None:
    if value is None:
        return value
    for group in value:
        if not re.fullmatch(ACL_GROUP_PATTERN, group):
            raise ValueError(
                "acl group must match ^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
            )
    return value


class DocumentIn(BaseModel):
    """One source document submitted for ingestion."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=128, pattern=DOC_ID_PATTERN)
    title: str = Field(default="", max_length=512)
    source: str = Field(default="", max_length=1024)
    content: str = Field(min_length=1, max_length=2_000_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl_group: str | None = Field(
        default=None, max_length=128, pattern=ACL_GROUP_PATTERN
    )
    acl_groups: list[str] | None = Field(default=None, max_length=8)
    version: int | None = Field(default=None, ge=1)

    @field_validator("acl_groups")
    @classmethod
    def _validate_acl_groups(cls, value: list[str] | None) -> list[str] | None:
        return _validate_acl_group_list(value)

    @field_validator("content")
    @classmethod
    def _content_must_have_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value

    @field_validator("metadata")
    @classmethod
    def _metadata_must_be_json_serializable(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata must be JSON serializable: {exc}") from exc
        return value


class FileDocumentRequest(BaseModel):
    """Document upload encoded as base64, parsed by file extension server-side."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=128, pattern=DOC_ID_PATTERN)
    title: str = Field(default="", max_length=512)
    source: str = Field(default="", max_length=1024)
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    acl_group: str | None = Field(
        default=None, max_length=128, pattern=ACL_GROUP_PATTERN
    )
    acl_groups: list[str] | None = Field(default=None, max_length=8)
    version: int | None = Field(default=None, ge=1)

    @field_validator("acl_groups")
    @classmethod
    def _validate_acl_groups(cls, value: list[str] | None) -> list[str] | None:
        return _validate_acl_group_list(value)

    @field_validator("metadata")
    @classmethod
    def _metadata_must_be_json_serializable(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata must be JSON serializable: {exc}") from exc
        return value


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[DocumentIn] = Field(min_length=1, max_length=200)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4096)
    top_k: int | None = Field(default=None, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=200)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    filters: dict[str, str | int | float | bool] = Field(default_factory=dict, max_length=32)
    query_rewrite: bool | None = None
    acl_groups: list[str] | None = Field(default=None, min_length=1, max_length=16)
    doc_version: int | None = Field(default=None, ge=1)

    @field_validator("query")
    @classmethod
    def _query_must_have_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value

    @field_validator("filters")
    @classmethod
    def _validate_filters(
        cls, value: dict[str, str | int | float | bool]
    ) -> dict[str, str | int | float | bool]:
        for key, item in value.items():
            if not isinstance(key, str) or not FILTER_KEY_PATTERN.fullmatch(key):
                raise ValueError(
                    "filter key must match ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$"
                )
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError("filter values must be finite scalars")
        return value

    @field_validator("acl_groups")
    @classmethod
    def _validate_search_acl_groups(cls, value: list[str] | None) -> list[str] | None:
        return _validate_acl_group_list(value)


class IngestedDocument(BaseModel):
    doc_id: str
    chunks: int
    upserted: int


class IngestResponse(BaseModel):
    tenant_id: str
    documents: list[IngestedDocument]
    total_chunks: int
    total_upserted: int
    took_ms: float


class SearchHitModel(BaseModel):
    doc_id: str
    chunk_index: int
    title: str
    source: str
    content: str
    score: float
    vector_score: float
    lexical_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    tenant_id: str
    query: str
    hits: list[SearchHitModel]
    took_ms: float


class DeleteResponse(BaseModel):
    tenant_id: str
    doc_id: str
    deleted_chunks: int
    took_ms: float


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    details: dict[str, Any] = Field(default_factory=dict)


class IngestJobResponse(BaseModel):
    job_id: str
    tenant_id: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: IngestResponse | None = None
    error: str | None = None


class ExportRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pk: str = Field(min_length=1, max_length=128)
    doc_id: str = Field(min_length=1, max_length=128, pattern=DOC_ID_PATTERN)
    chunk_index: int = Field(ge=0)
    title: str = Field(default="", max_length=512)
    source: str = Field(default="", max_length=1024)
    content: str = Field(min_length=1)
    content_sha256: str = Field(min_length=1, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector: list[float] = Field(default_factory=list)

    @field_validator("metadata")
    @classmethod
    def _metadata_must_be_json_serializable(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"metadata must be JSON serializable: {exc}") from exc
        return value


class ExportResponse(BaseModel):
    tenant_id: str
    records: list[ExportRecord]
    total: int
    took_ms: float


class RestoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[ExportRecord] = Field(min_length=1, max_length=1000)
    replace: bool = False


class RestoreResponse(BaseModel):
    tenant_id: str
    records: int
    upserted: int
    removed: int = 0
    took_ms: float