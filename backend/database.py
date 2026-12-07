import asyncio
import logging
import os
import re
from collections.abc import AsyncGenerator
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Annotated
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
from uuid import UUID, uuid4

import boto3
import httpx
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import Depends, HTTPException, status
from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from models import (
    Base,
    Conversation,
    ConversationCreate,
    ConversationFile,
    ConversationUpdate,
    Dataset,
    FileVersion,
    Message,
    ReportExport,
    User,
)

# =============================================================================
# Configuration & Logging
# =============================================================================

_BACKEND_ENV_FILE = Path(__file__).resolve().parent / ".env"
_ROOT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(str(_BACKEND_ENV_FILE), str(_ROOT_ENV_FILE)),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Multi-Source Chat Assistant"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/codemonk"
    restricted_sql_database_url: str = (
        "postgresql+asyncpg://analytics_reader:analytics_reader@localhost:5432/codemonk"
    )
    restricted_sql_role: str = "analytics_reader"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-lite-latest"
    decision_model: str = "gemini-decision-1"
    use_decision_planner: bool = True
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768
    embedding_batch_size: int = 32

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "codemonk-assistant"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    s3_endpoint_url: str = ""
    s3_region: str = "auto"
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    s3_bucket_name: str = ""
    s3_signed_url_ttl_seconds: int = 300

    max_upload_size_bytes: int = 25 * 1024 * 1024
    allowed_extensions: tuple[str, ...] = (".csv", ".pdf", ".docx", ".txt")
    max_pdf_pages: int = 200
    max_extracted_text_chars: int = 2_000_000
    chunk_size_chars: int = 1500
    chunk_overlap_chars: int = 200
    ocr_min_chars_per_page: int = 30
    stale_processing_timeout_seconds: int = 300

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(v) for v in value]
        return ["http://localhost:5173"]

    @property
    def s3_configured(self) -> bool:
        return bool(
            self.s3_endpoint_url
            and self.s3_access_key_id
            and self.s3_secret_access_key
            and self.s3_bucket_name
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.]+", re.IGNORECASE),
    re.compile(r"(postgresql(?:\+\w+)?://[^:]+:)([^@]+)(@)", re.IGNORECASE),
    re.compile(
        r"([?&](?:key|api_key|token|X-Amz-Signature|X-Amz-Credential)=)([^&\s'\"]+)",
        re.IGNORECASE,
    ),
    re.compile(r"\blsv2_[A-Za-z0-9_]+\b"),
]


def redact_secrets(message: str) -> str:
    sanitized = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", message)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]\3", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", sanitized)
    sanitized = _SECRET_PATTERNS[3].sub("[REDACTED_LS_KEY]", sanitized)
    return sanitized


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            try:
                formatted = record.getMessage()
                redacted = redact_secrets(formatted)
                if redacted != formatted:
                    record.msg = redacted.replace("%", "%%")
                    record.args = None
            except Exception:
                pass
        return True


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handler.addFilter(RedactingFilter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.addFilter(RedactingFilter())


def configure_langsmith(settings: Settings) -> bool:
    """Enable LangSmith tracing when LANGSMITH_API_KEY / LANGSMITH_TRACING is configured."""
    api_key = settings.langsmith_api_key or os.environ.get("LANGCHAIN_API_KEY", "")
    enabled = bool(api_key and (settings.langsmith_tracing or settings.langsmith_api_key))
    if enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return enabled


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


logger = get_logger("database")


# =============================================================================
# Async PostgreSQL Connection & Idempotent Initialization (Replaces Alembic)
# =============================================================================


def prepare_asyncpg_url(database_url: str) -> tuple[str, dict[str, Any]]:
    """Normalize PostgreSQL URL to asyncpg and convert libpq SSL params to connect_args."""
    url = database_url
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]
    elif "+psycopg" in url:
        url = url.replace("+psycopg", "+asyncpg", 1)

    parsed = urlparse(url)
    if not parsed.query:
        return url, {}

    query_params = parse_qs(parsed.query, keep_blank_values=True)
    connect_args: dict[str, Any] = {}
    ssl_modes = query_params.pop("sslmode", [])
    ssl_vals = query_params.pop("ssl", [])
    query_params.pop("channel_binding", None)

    if any(
        v.lower() in {"require", "verify-ca", "verify-full", "true", "1"}
        for v in (ssl_modes + ssl_vals)
    ):
        connect_args["ssl"] = "require"

    cleaned_url = urlunparse(
        parsed._replace(query=urlencode(query_params, doseq=True))
    )
    return cleaned_url, connect_args


def create_engine_and_sessionmaker(
    database_url: str | None = None,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    raw_url = database_url or get_settings().database_url
    cleaned_url, connect_args = prepare_asyncpg_url(raw_url)
    eng = create_async_engine(
        cleaned_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        future=True,
    )
    session_factory = async_sessionmaker(
        bind=eng,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    return eng, session_factory


engine, AsyncSessionLocal = create_engine_and_sessionmaker()

_RESTRICTED_SESSION_FACTORIES: dict[str, async_sessionmaker[AsyncSession]] = {}
_HTTP_CLIENTS: dict[tuple[int, float], httpx.AsyncClient] = {}


def get_restricted_session_factory(
    restricted_url: str,
) -> async_sessionmaker[AsyncSession]:
    """Return a cached async sessionmaker for the restricted analytics_reader role."""
    factory = _RESTRICTED_SESSION_FACTORIES.get(restricted_url)
    if factory is None:
        _, factory = create_engine_and_sessionmaker(restricted_url)
        _RESTRICTED_SESSION_FACTORIES[restricted_url] = factory
    return factory


def get_shared_http_client(timeout_seconds: float = 45.0) -> httpx.AsyncClient:
    """Return a pooled httpx.AsyncClient bound to the current running event loop."""
    loop = asyncio.get_running_loop()
    key = (id(loop), timeout_seconds)
    client = _HTTP_CLIENTS.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(timeout=timeout_seconds)
        _HTTP_CLIENTS[key] = client
    return client


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


async def check_database_health(session: AsyncSession) -> bool:
    result = await session.execute(text("SELECT 1"))
    return result.scalar_one() == 1


# Explicit additive-only future schema updates (idempotent SQL, never drops data).
# Format: (check_sql_returning_bool, apply_sql, description)
SCHEMA_UPDATES: list[tuple[str, str, str]] = [
    (
        "SELECT EXISTS (SELECT 1 FROM pg_indexes WHERE schemaname='public' AND indexname='ix_document_chunks_search_vector')",
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_search_vector ON document_chunks USING gin (search_vector)",
        "Ensure GIN index for hybrid full-text search",
    ),
    (
        "SELECT EXISTS (SELECT 1 FROM pg_indexes WHERE schemaname='public' AND indexname='ix_document_chunks_embedding')",
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding ON document_chunks USING hnsw (embedding vector_cosine_ops)",
        "Ensure HNSW index for pgvector cosine similarity",
    ),
]


async def init_database(target_engine: AsyncEngine | None = None) -> None:
    """Safely initialize extensions, schemas, restricted role, missing tables, and additive updates.

    Never drops, truncates, or overwrites existing tables or user data.
    """
    eng = target_engine or engine
    async with eng.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.execute(text("CREATE SCHEMA IF NOT EXISTS uploaded_data"))

        # Ensure restricted analytics_reader role exists without disturbing existing privileges
        try:
            await conn.execute(
                text(
                    """
                    DO $$
                    BEGIN
                        IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'analytics_reader') THEN
                            CREATE ROLE analytics_reader
                            WITH NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS
                            LOGIN PASSWORD 'analytics_reader';
                        END IF;
                    END
                    $$;
                    """
                )
            )
            await conn.execute(
                text("REVOKE ALL ON SCHEMA public FROM PUBLIC, analytics_reader")
            )
            await conn.execute(
                text("REVOKE CREATE ON SCHEMA uploaded_data FROM PUBLIC, analytics_reader")
            )
            await conn.execute(
                text("GRANT USAGE ON SCHEMA uploaded_data TO analytics_reader")
            )
        except Exception as exc:
            logger.warning("Role setup notice (continuing): %s", exc)

        # Inspect existing tables and create ONLY missing tables/indexes via checkfirst=True
        existing = set(
            (
                await conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            ).scalars().all()
        )
        missing = [t for t in Base.metadata.tables if t not in existing]
        if missing:
            logger.info("Creating missing tables: %s", ", ".join(missing))
            await conn.run_sync(lambda sync_conn: Base.metadata.create_all(sync_conn, checkfirst=True))

        # Apply explicit additive-only schema updates when missing
        for check_sql, apply_sql, desc in SCHEMA_UPDATES:
            already = bool((await conn.execute(text(check_sql))).scalar())
            if not already:
                logger.info("Applying schema update: %s", desc)
                await conn.execute(text(apply_sql))


# =============================================================================
# S3-Compatible Object Storage (Tigris)
# =============================================================================


def build_version_storage_key(
    conversation_id: UUID,
    file_id: UUID,
    version_number: int,
    original_filename: str,
) -> str:
    suffix = Path(original_filename).suffix.lower()
    safe_suffix = suffix if suffix.isascii() and len(suffix) <= 10 else ""
    return (
        f"conversations/{conversation_id}/files/{file_id}/"
        f"v{version_number}/{uuid4().hex}{safe_suffix}"
    )


class S3StorageAdapter:
    """Private S3-compatible object storage client (Tigris)."""

    def __init__(self, bucket_name: str, client: Any) -> None:
        self._bucket = bucket_name
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> "S3StorageAdapter":
        if not settings.s3_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="S3-compatible object storage is not configured",
            )
        client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region or "auto",
            config=Config(signature_version="s3v4"),
        )
        return cls(bucket_name=settings.s3_bucket_name, client=client)

    def put_object(self, key: str, data: bytes, content_type: str) -> None:
        try:
            self._client.put_object(
                Bucket=self._bucket, Key=key, Body=data, ContentType=content_type
            )
        except (BotoCoreError, ClientError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to store object in object storage",
            ) from exc

    def get_object_bytes(self, key: str) -> bytes:
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            return response["Body"].read()
        except (BotoCoreError, ClientError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to retrieve object from object storage",
            ) from exc

    def delete_object(self, key: str) -> None:
        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
        except (BotoCoreError, ClientError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to delete object from object storage",
            ) from exc


# =============================================================================
# Local Workspace User & Conversation Persistence Operations
# =============================================================================

_DEFAULT_WORKSPACE_SUBJECT = "workspace:default"
_DEFAULT_WORKSPACE_EMAIL = "workspace@local.app"


async def get_current_user(db: Annotated[AsyncSession, Depends(get_db)]) -> User:
    """Resolve or lazily create the persistent default local workspace user."""
    result = await db.execute(
        select(User).where(User.external_subject == _DEFAULT_WORKSPACE_SUBJECT)
    )
    user = result.scalar_one_or_none()
    if user is not None:
        return user

    user = User(
        external_subject=_DEFAULT_WORKSPACE_SUBJECT,
        email=_DEFAULT_WORKSPACE_EMAIL,
    )
    db.add(user)
    try:
        await db.commit()
        await db.refresh(user)
        return user
    except IntegrityError:
        await db.rollback()
        existing = (
            await db.execute(
                select(User).where(User.external_subject == _DEFAULT_WORKSPACE_SUBJECT)
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Workspace user initialization conflict",
        )


async def get_owned_conversation(
    db: AsyncSession,
    conversation_id: UUID,
    user_id: UUID,
) -> Conversation:
    """Return a conversation only if it belongs to the current user."""
    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    conversation = result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    return conversation


async def create_conversation(
    db: AsyncSession,
    user_id: UUID,
    payload: ConversationCreate,
) -> Conversation:
    conversation = Conversation(
        user_id=user_id,
        title=payload.title.strip(),
        web_search_enabled=payload.web_search_enabled,
    )
    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)
    return conversation


async def list_conversations(db: AsyncSession, user_id: UUID) -> list[Conversation]:
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
    )
    return list(result.scalars().all())


async def update_conversation(
    db: AsyncSession,
    conversation: Conversation,
    payload: ConversationUpdate,
) -> Conversation:
    if payload.title is not None:
        conversation.title = payload.title.strip()
    if payload.web_search_enabled is not None:
        conversation.web_search_enabled = payload.web_search_enabled
    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(conversation)
    return conversation


async def delete_conversation(
    db: AsyncSession,
    conversation: Conversation,
    storage: S3StorageAdapter | None = None,
) -> None:
    """Drop dynamic tables, clear deferred pointers, delete DB rows, and clean object storage."""
    keys_result = await db.execute(
        select(FileVersion.storage_key)
        .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
        .where(ConversationFile.conversation_id == conversation.id)
    )
    storage_keys = list(keys_result.scalars().all())

    export_keys_res = await db.execute(
        select(ReportExport.storage_key).where(
            ReportExport.conversation_id == conversation.id,
            ReportExport.storage_key.is_not(None),
        )
    )
    storage_keys.extend(str(k) for k in export_keys_res.scalars().all() if k)

    ds_result = await db.execute(
        select(Dataset.physical_schema, Dataset.physical_table).where(
            Dataset.conversation_id == conversation.id
        )
    )
    physical_tables = ds_result.all()

    preparer = db.bind.dialect.identifier_preparer  # type: ignore[union-attr]
    for schema_name, table_name in physical_tables:
        full_tbl = f"{preparer.quote(schema_name)}.{preparer.quote(table_name)}"
        await db.execute(text(f"DROP TABLE IF EXISTS {full_tbl}"))

    await db.execute(
        update(ConversationFile)
        .where(ConversationFile.conversation_id == conversation.id)
        .values(current_version_id=None)
    )
    await db.delete(conversation)
    await db.commit()

    if storage is not None:
        for key in storage_keys:
            try:
                storage.delete_object(key)
            except Exception:
                pass


async def list_messages(db: AsyncSession, conversation_id: UUID) -> list[Message]:
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
    )
    return list(result.scalars().all())
