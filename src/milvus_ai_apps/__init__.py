"""Milvus AI internet applications: multi-tenant knowledge-base retrieval service."""

from milvus_ai_apps._version import __version__
from milvus_ai_apps.config import Settings
from milvus_ai_apps.service import KnowledgeBaseService

__all__ = ["KnowledgeBaseService", "Settings", "__version__"]