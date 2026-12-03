"""Persistent cache for verified script normalization results."""
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import DateTime, Float, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.entities import utcnow


class ScriptParseCache(Base):
    """Stores verified Normalized Script snapshots keyed by full parser/model/schema hash."""

    __tablename__ = "script_parse_cache"
    __table_args__ = (UniqueConstraint("cache_key", name="uq_script_parse_cache_key"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: f"spc_{uuid4().hex}")
    cache_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    raw_script_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    parser_version: Mapped[str] = mapped_column(String(32), default="det-v2")
    segmenter_version: Mapped[str] = mapped_column(String(32), default="seg-v1")
    prompt_template_version: Mapped[str] = mapped_column(String(32), default="norm-prompt-v1")
    schema_version: Mapped[str] = mapped_column(String(32), default="norm-schema-v1")
    model_id: Mapped[str] = mapped_column(String(128), default="deterministic")
    parse_mode: Mapped[str] = mapped_column(String(32), default="deterministic")
    status: Mapped[str] = mapped_column(String(32), default="ready", index=True)
    shot_count: Mapped[int] = mapped_column(Integer, default=0)
    total_duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    normalized_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    warnings_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
