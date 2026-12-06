import asyncio
import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import dateparser
import httpx
import pymupdf
import pytesseract
from docx import Document as DocxDocument
from fastapi import HTTPException, UploadFile, status
from langsmith.run_helpers import trace as ls_trace
from PIL import Image
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from database import (
    S3StorageAdapter,
    Settings,
    build_version_storage_key,
    get_logger,
    get_shared_http_client,
    redact_secrets,
)
from models import (
    Conversation,
    ConversationFile,
    Dataset,
    DatasetColumn,
    DatasetRelationship,
    DocumentChunk,
    FileVersion,
)

logger = get_logger("ingestion")

_MIME_BY_EXTENSION: dict[str, set[str]] = {
    ".csv": {"text/csv", "application/csv", "text/plain", "application/vnd.ms-excel"},
    ".pdf": {"application/pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    },
    ".txt": {"text/plain"},
}

_CANONICAL_MIME: dict[str, str] = {
    ".csv": "text/csv",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}

_SQL_RESERVED_WORDS = {
    "all", "analyse", "analyze", "and", "any", "array", "as", "asc", "asymmetric",
    "both", "case", "cast", "check", "collate", "column", "constraint", "create",
    "current_catalog", "current_date", "current_role", "current_time",
    "current_timestamp", "current_user", "default", "deferrable", "desc", "distinct",
    "do", "else", "end", "except", "false", "fetch", "for", "foreign", "from",
    "grant", "group", "having", "in", "initially", "intersect", "into", "leading",
    "limit", "localtime", "localtimestamp", "not", "null", "offset", "on", "only",
    "or", "order", "placing", "primary", "references", "returning", "select",
    "session_user", "some", "symmetric", "table", "then", "to", "trailing", "true",
    "union", "unique", "user", "using", "variadic", "when", "where", "window", "with",
    "conversation_id",
}

_GENERIC_NON_KEY_COLUMNS = {
    "status", "state", "city", "home_city", "region", "country", "date", "type",
    "category", "brand", "amount", "quantity", "qty", "notes", "description",
    "price", "discount", "channel", "payment_method", "reason", "tier", "name",
    "full_name", "title", "created_at", "updated_at",
}

_IDENTIFIER_HEADER_RE = re.compile(
    r"(?:\b(?:id|code|zip|postal|phone|mobile|sku|ref|account|pin)\b|_id$|_code$)"
)
_LEADING_ZERO_RE = re.compile(r"^0\d+$")
_PHONE_RE = re.compile(r"^\+?\d[\d\s\-()]{6,}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_AMBIGUOUS_SLASH_DATE_RE = re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")

_FILENAME_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_HEADER_DATE_RE = re.compile(
    r"(?:Document\s+Date|Effective\s+Date|Date)\s*:\s*([^\n\r]+)",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"(?:Version)\s*:\s*([^\n\r]+)", re.IGNORECASE)


# =============================================================================
# Gemini Embeddings Client
# =============================================================================


class GeminiEmbeddingProvider:
    """Gemini embedding REST API client."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
        batch_size: int = 32,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dimension = dimension
        self._batch_size = batch_size

    @classmethod
    def from_settings(cls, settings: Settings) -> "GeminiEmbeddingProvider":
        if not settings.gemini_api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GEMINI_API_KEY is not configured for embeddings",
            )
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
        )

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:batchEmbedContents"
        )
        client = get_shared_http_client(30.0)
        with ls_trace(
            name=f"gemini_embed:{self._model}",
            run_type="embedding",
            inputs={"text_count": len(texts), "dimension": self._dimension},
            metadata={"ls_provider": "google_genai", "ls_model_name": self._model},
        ) as ls_run:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                requests_payload = [
                    {
                        "model": f"models/{self._model}",
                        "content": {"parts": [{"text": t}]},
                        "outputDimensionality": self._dimension,
                    }
                    for t in batch
                ]
                try:
                    resp = await client.post(
                        url, params={"key": self._api_key}, json={"requests": requests_payload}
                    )
                except httpx.RequestError as exc:
                    safe_err = redact_secrets(str(exc)) or "Embedding network request failed"
                    ls_run.end(error=safe_err)
                    raise RuntimeError("Embedding network request failed") from exc
                if resp.status_code >= 400:
                    err = RuntimeError(
                        f"Embedding provider returned HTTP {resp.status_code}"
                    )
                    ls_run.end(error=str(err))
                    raise err
                for item in resp.json().get("embeddings", []):
                    vectors.append([float(x) for x in item["values"]])
            if len(vectors) != len(texts):
                err = RuntimeError("Embedding count mismatch from provider")
                ls_run.end(error=str(err))
                raise err
            ls_run.set(outputs={"embedded_count": len(vectors)})
        return vectors

    async def embed_query(self, text_value: str) -> list[float]:
        return (await self.embed_texts([text_value]))[0]


# =============================================================================
# File Upload, Versioning & VoltKart Sample Loader
# =============================================================================


async def _read_and_validate_upload(
    upload: UploadFile, settings: Settings
) -> tuple[str, str, bytes, str]:
    raw_name = (upload.filename or "").strip()
    display_name = Path(raw_name).name
    if not display_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename",
        )

    ext = Path(display_name).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(settings.allowed_extensions)}",
        )

    data = await upload.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    if len(data) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_bytes} bytes",
        )

    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    allowed_mimes = _MIME_BY_EXTENSION[ext]
    if (
        content_type
        and content_type != "application/octet-stream"
        and content_type not in allowed_mimes
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MIME type '{content_type}' does not match extension '{ext}'",
        )

    canonical_mime = _CANONICAL_MIME[ext]
    checksum = hashlib.sha256(data).hexdigest()
    return display_name, canonical_mime, data, checksum


async def _find_duplicate_checksum(
    db: AsyncSession, conversation_id: UUID, checksum: str
) -> FileVersion | None:
    result = await db.execute(
        select(FileVersion)
        .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
        .where(
            ConversationFile.conversation_id == conversation_id,
            FileVersion.checksum_sha256 == checksum,
        )
        .order_by(FileVersion.created_at.asc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def get_file_with_versions(
    db: AsyncSession, conversation_id: UUID, file_id: UUID
) -> ConversationFile:
    result = await db.execute(
        select(ConversationFile)
        .options(selectinload(ConversationFile.versions))
        .where(
            ConversationFile.id == file_id,
            ConversationFile.conversation_id == conversation_id,
        )
    )
    conv_file = result.scalar_one_or_none()
    if conv_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in this conversation",
        )
    return conv_file


async def upload_new_file(
    db: AsyncSession,
    storage: S3StorageAdapter,
    conversation: Conversation,
    upload: UploadFile,
    settings: Settings,
) -> tuple[ConversationFile, FileVersion, FileVersion | None]:
    display_name, mime_type, data, checksum = await _read_and_validate_upload(
        upload, settings
    )
    existing_dup = await _find_duplicate_checksum(db, conversation.id, checksum)

    file_id = uuid4()
    version_id = uuid4()
    storage_key = build_version_storage_key(
        conversation.id, file_id, 1, display_name
    )
    storage.put_object(storage_key, data, mime_type)

    conv_file = ConversationFile(
        id=file_id,
        conversation_id=conversation.id,
        original_filename=display_name,
        current_version_id=None,
    )
    version = FileVersion(
        id=version_id,
        conversation_file_id=file_id,
        version_number=1,
        storage_key=storage_key,
        checksum_sha256=checksum,
        mime_type=mime_type,
        file_size=len(data),
        ingestion_status="UPLOADED",
        ingestion_step="STORED",
    )
    db.add(conv_file)
    db.add(version)
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        try:
            storage.delete_object(storage_key)
        except HTTPException:
            pass
        raise

    loaded = await get_file_with_versions(db, conversation.id, file_id)
    loaded_version = next(v for v in loaded.versions if v.id == version_id)
    return loaded, loaded_version, existing_dup


async def upload_replacement_version(
    db: AsyncSession,
    storage: S3StorageAdapter,
    conversation: Conversation,
    file_id: UUID,
    upload: UploadFile,
    settings: Settings,
) -> tuple[ConversationFile, FileVersion, FileVersion | None]:
    result = await db.execute(
        select(ConversationFile)
        .where(
            ConversationFile.id == file_id,
            ConversationFile.conversation_id == conversation.id,
        )
        .with_for_update()
    )
    conv_file = result.scalar_one_or_none()
    if conv_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in this conversation",
        )

    display_name, mime_type, data, checksum = await _read_and_validate_upload(
        upload, settings
    )
    existing_dup = await _find_duplicate_checksum(db, conversation.id, checksum)

    max_ver = int(
        (
            await db.execute(
                select(func.coalesce(func.max(FileVersion.version_number), 0)).where(
                    FileVersion.conversation_file_id == file_id
                )
            )
        ).scalar_one()
    )
    next_version = max_ver + 1
    version_id = uuid4()
    storage_key = build_version_storage_key(
        conversation.id, file_id, next_version, display_name
    )
    storage.put_object(storage_key, data, mime_type)

    version = FileVersion(
        id=version_id,
        conversation_file_id=file_id,
        version_number=next_version,
        storage_key=storage_key,
        checksum_sha256=checksum,
        mime_type=mime_type,
        file_size=len(data),
        ingestion_status="UPLOADED",
        ingestion_step="STORED",
    )
    db.add(version)
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        try:
            storage.delete_object(storage_key)
        except HTTPException:
            pass
        raise

    loaded = await get_file_with_versions(db, conversation.id, file_id)
    loaded_version = next(v for v in loaded.versions if v.id == version_id)
    return loaded, loaded_version, existing_dup


def resolve_sample_bundle_dir() -> Path:
    base = Path(__file__).resolve()
    for parent in base.parents:
        candidate = parent / "assignment" / "VoltKart_Sample_Bundle"
        if candidate.is_dir():
            return candidate
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Sample VoltKart dataset bundle not found on server",
    )


async def load_sample_files_into_conversation(
    db: AsyncSession,
    storage: S3StorageAdapter,
    conversation: Conversation,
    settings: Settings,
) -> list[tuple[ConversationFile, FileVersion, FileVersion | None]]:
    """Upload all VoltKart CSV tables and documents idempotently into one conversation."""
    bundle_dir = resolve_sample_bundle_dir()
    sample_paths = sorted((bundle_dir / "tables").glob("*.csv")) + [
        p
        for p in sorted((bundle_dir / "documents").iterdir())
        if p.is_file() and p.suffix.lower() in settings.allowed_extensions
    ]

    existing_checksums = set(
        (
            await db.execute(
                select(FileVersion.checksum_sha256)
                .join(
                    ConversationFile,
                    FileVersion.conversation_file_id == ConversationFile.id,
                )
                .where(ConversationFile.conversation_id == conversation.id)
            )
        )
        .scalars()
        .all()
    )

    staged: list[tuple[UUID, UUID, str, str, bytes, str, str]] = []
    for path in sample_paths:
        mime = _CANONICAL_MIME.get(path.suffix.lower())
        if not mime:
            continue
        data = path.read_bytes()
        if not data or len(data) > settings.max_upload_size_bytes:
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in existing_checksums:
            continue
        existing_checksums.add(digest)
        file_id = uuid4()
        version_id = uuid4()
        storage_key = build_version_storage_key(
            conversation.id, file_id, 1, path.name
        )
        staged.append((file_id, version_id, path.name, mime, data, digest, storage_key))

    if not staged:
        return []

    uploaded_keys: list[str] = []
    try:
        await asyncio.gather(
            *(
                asyncio.to_thread(storage.put_object, key, data, mime)
                for _, _, _, mime, data, _, key in staged
            )
        )
        uploaded_keys = [key for *_, key in staged]

        for file_id, version_id, name, mime, data, digest, storage_key in staged:
            db.add(
                ConversationFile(
                    id=file_id,
                    conversation_id=conversation.id,
                    original_filename=name,
                    current_version_id=None,
                )
            )
            db.add(
                FileVersion(
                    id=version_id,
                    conversation_file_id=file_id,
                    version_number=1,
                    storage_key=storage_key,
                    checksum_sha256=digest,
                    mime_type=mime,
                    file_size=len(data),
                    ingestion_status="UPLOADED",
                    ingestion_step="STORED",
                )
            )
        await db.commit()
    except Exception:
        await db.rollback()
        for key in uploaded_keys:
            try:
                storage.delete_object(key)
            except HTTPException:
                pass
        raise

    created: list[tuple[ConversationFile, FileVersion, FileVersion | None]] = []
    for file_id, version_id, *_ in staged:
        loaded = await get_file_with_versions(db, conversation.id, file_id)
        loaded_version = next(v for v in loaded.versions if v.id == version_id)
        created.append((loaded, loaded_version, None))
    return created


async def list_files(
    db: AsyncSession, conversation_id: UUID
) -> list[ConversationFile]:
    result = await db.execute(
        select(ConversationFile)
        .options(selectinload(ConversationFile.versions))
        .where(ConversationFile.conversation_id == conversation_id)
        .order_by(ConversationFile.created_at.asc())
    )
    return list(result.scalars().all())


async def download_owned_version_bytes(
    db: AsyncSession,
    storage: S3StorageAdapter,
    conversation_id: UUID,
    file_id: UUID,
    version_id: UUID,
) -> tuple[ConversationFile, FileVersion, bytes]:
    conv_file = await get_file_with_versions(db, conversation_id, file_id)
    version = next((v for v in conv_file.versions if v.id == version_id), None)
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File version not found",
        )
    content = storage.get_object_bytes(version.storage_key)
    return conv_file, version, content


# =============================================================================
# CSV Parsing, Type Profiling, Dynamic RLS Table Ingestion & FK Discovery
# =============================================================================


@dataclass
class ColumnProfile:
    ordinal_position: int
    original_name: str
    physical_name: str
    postgres_type: str
    semantic_type: str | None
    description: str | None
    nullable: bool
    null_percentage: Decimal
    distinct_count: int
    sample_values: list[Any]
    inference_confidence: Decimal


def _detect_encoding_and_delimiter(raw_bytes: bytes) -> tuple[str, str]:
    decoded = None
    chosen_encoding = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes[:65536].decode(enc)
            chosen_encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        decoded = raw_bytes[:65536].decode("latin-1", errors="replace")
        chosen_encoding = "latin-1"

    delimiter = ","
    sample_lines = "\n".join(decoded.splitlines()[:20])
    if sample_lines.strip():
        try:
            delimiter = csv.Sniffer().sniff(sample_lines, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    return chosen_encoding, delimiter


def _normalize_column_names(raw_headers: list[str]) -> list[tuple[str, str]]:
    used: set[str] = set()
    mappings: list[tuple[str, str]] = []
    for idx, raw in enumerate(raw_headers):
        original = "" if raw is None else str(raw)
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", original.strip().lower()).strip("_")
        if not cleaned:
            cleaned = f"col_{idx + 1}"
        if cleaned[0].isdigit():
            cleaned = f"col_{cleaned}"
        if cleaned in _SQL_RESERVED_WORDS:
            cleaned = f"{cleaned}_col"

        candidate = cleaned[:55]
        suffix = 2
        while candidate in used:
            candidate = f"{cleaned[:50]}_{suffix}"
            suffix += 1
        used.add(candidate)
        mappings.append((original, candidate))
    return mappings


def _infer_single_column(
    values: list[str | None],
    ordinal: int,
    original_name: str,
    physical_name: str,
) -> tuple[ColumnProfile, list[Any]]:
    total = len(values)
    non_null = [v.strip() for v in values if v is not None and v.strip() != ""]
    null_count = total - len(non_null)
    nullable = null_count > 0
    null_pct = (
        Decimal(str(round((null_count / total) * 100, 2))) if total > 0 else Decimal("0.00")
    )
    distinct_count = len(set(non_null))
    samples = list(dict.fromkeys(non_null))[:5]

    if not non_null:
        return (
            ColumnProfile(ordinal, original_name, physical_name, "TEXT", "text", "All values null or empty", True, null_pct, 0, [], Decimal("1.000")),
            [None] * total,
        )

    header_lower = original_name.lower()
    has_leading_zeros = any(_LEADING_ZERO_RE.match(v) for v in non_null)
    is_iso_date_col = all(_ISO_DATE_RE.match(v) for v in non_null)
    is_ambiguous_date_col = (
        not is_iso_date_col
        and sum(1 for v in non_null if _AMBIGUOUS_SLASH_DATE_RE.match(v))
        >= max(1, int(0.8 * len(non_null)))
    )
    looks_like_phone = (
        not is_iso_date_col
        and not is_ambiguous_date_col
        and sum(
            1
            for v in non_null
            if _PHONE_RE.match(v) and ("+" in v or "-" in v or " " in v)
        )
        >= max(1, int(0.8 * len(non_null)))
    )
    header_suggests_id = bool(_IDENTIFIER_HEADER_RE.search(header_lower))

    if has_leading_zeros or looks_like_phone or (
        header_suggests_id and any(not v.lstrip("-").isdigit() for v in non_null)
    ) or any(k in header_lower for k in ("phone", "mobile", "zip", "postal", "pin_code", "pincode", "account")):
        return (
            ColumnProfile(ordinal, original_name, physical_name, "TEXT", "identifier", "Preserved as string identifier", nullable, null_pct, distinct_count, samples, Decimal("0.970")),
            [v.strip() if v is not None and v.strip() != "" else None for v in values],
        )

    if is_iso_date_col:
        try:
            parsed_dates = [
                None if (v is None or v.strip() == "") else date.fromisoformat(v.strip())
                for v in values
            ]
            return (
                ColumnProfile(ordinal, original_name, physical_name, "DATE", "date", "ISO YYYY-MM-DD date", nullable, null_pct, distinct_count, samples, Decimal("0.990")),
                parsed_dates,
            )
        except ValueError:
            pass

    if is_ambiguous_date_col:
        return (
            ColumnProfile(ordinal, original_name, physical_name, "TEXT", "ambiguous_date", "Ambiguous date format preserved as TEXT", nullable, null_pct, distinct_count, samples, Decimal("0.550")),
            [v.strip() if v is not None and v.strip() != "" else None for v in values],
        )

    if all(v.lower() in {"true", "false", "yes", "no"} for v in non_null):
        parsed_bools = [
            None if (v is None or v.strip() == "") else v.strip().lower() in {"true", "yes"}
            for v in values
        ]
        return (
            ColumnProfile(ordinal, original_name, physical_name, "BOOLEAN", "boolean", None, nullable, null_pct, distinct_count, samples, Decimal("0.970")),
            parsed_bools,
        )

    if all(re.match(r"^-?\d+$", v) for v in non_null):
        try:
            parsed_ints = [
                None if (v is None or v.strip() == "") else int(v.strip())
                for v in values
            ]
            if all(p is None or (-9223372036854775808 <= p <= 9223372036854775807) for p in parsed_ints):
                return (
                    ColumnProfile(ordinal, original_name, physical_name, "BIGINT", "numeric", None, nullable, null_pct, distinct_count, samples, Decimal("0.980")),
                    parsed_ints,
                )
        except ValueError:
            pass

    parsed_decimals: list[Decimal | None] = []
    decimal_ok = True
    for v in values:
        if v is None or v.strip() == "":
            parsed_decimals.append(None)
        else:
            try:
                d = Decimal(v.strip())
                if not d.is_finite():
                    decimal_ok = False
                    break
                parsed_decimals.append(d)
            except InvalidOperation:
                decimal_ok = False
                break
    if decimal_ok:
        sem = "currency" if any(k in header_lower for k in ("price", "amount", "cost", "revenue", "refund")) else "numeric"
        return (
            ColumnProfile(ordinal, original_name, physical_name, "NUMERIC", sem, None, nullable, null_pct, distinct_count, samples, Decimal("0.960")),
            parsed_decimals,
        )

    return (
        ColumnProfile(ordinal, original_name, physical_name, "TEXT", "text", "String or mixed-type column", nullable, null_pct, distinct_count, samples, Decimal("0.850")),
        [v.strip() if v is not None and v.strip() != "" else None for v in values],
    )


def parse_and_profile_csv(
    raw_bytes: bytes,
) -> tuple[list[ColumnProfile], list[dict[str, Any]], int]:
    encoding, delimiter = _detect_encoding_and_delimiter(raw_bytes)
    rows_raw = list(
        csv.reader(io.StringIO(raw_bytes.decode(encoding, errors="replace")), delimiter=delimiter)
    )
    if not rows_raw:
        raise ValueError("CSV file has no header row")

    raw_headers = rows_raw[0]
    data_rows = rows_raw[1:]
    while data_rows and all((c is None or c.strip() == "") for c in data_rows[-1]):
        data_rows.pop()

    header_pairs = _normalize_column_names(raw_headers)
    num_cols = len(header_pairs)
    normalized_rows = [
        list(r[:num_cols]) + [None] * max(0, num_cols - len(r)) for r in data_rows
    ]

    profiles: list[ColumnProfile] = []
    typed_columns: list[list[Any]] = []
    for col_idx, (orig_name, phys_name) in enumerate(header_pairs):
        col_values = [row[col_idx] for row in normalized_rows]
        prof, typed_vals = _infer_single_column(
            col_values, col_idx + 1, orig_name, phys_name
        )
        profiles.append(prof)
        typed_columns.append(typed_vals)

    row_dicts = [
        {
            profiles[col_idx].physical_name: typed_columns[col_idx][row_idx]
            for col_idx in range(num_cols)
        }
        for row_idx in range(len(normalized_rows))
    ]
    return profiles, row_dicts, len(normalized_rows)


async def ingest_csv_dataset(
    db: AsyncSession,
    conversation_id: UUID,
    file_version_id: UUID,
    profiles: list[ColumnProfile],
    row_dicts: list[dict[str, Any]],
    row_count: int,
    settings: Settings,
) -> Dataset:
    physical_table = f"ds_{uuid4().hex[:16]}"
    preparer = db.bind.dialect.identifier_preparer 
    full_table_sql = f"{preparer.quote('uploaded_data')}.{preparer.quote(physical_table)}"

    col_defs = ['"conversation_id" UUID NOT NULL'] + [
        f"{preparer.quote(p.physical_name)} {p.postgres_type}" for p in profiles
    ]
    await db.execute(text(f"CREATE TABLE {full_table_sql} ({', '.join(col_defs)})"))
    await db.execute(text(f"ALTER TABLE {full_table_sql} ENABLE ROW LEVEL SECURITY"))
    await db.execute(text(f"ALTER TABLE {full_table_sql} FORCE ROW LEVEL SECURITY"))
    await db.execute(
        text(
            f"CREATE POLICY tenant_isolation ON {full_table_sql} "
            "USING (conversation_id = NULLIF(current_setting('app.conversation_id', true), '')::uuid)"
        )
    )
    quoted_role = preparer.quote(settings.restricted_sql_role)
    await db.execute(text(f"REVOKE ALL ON TABLE {full_table_sql} FROM PUBLIC, {quoted_role}"))
    await db.execute(text(f"GRANT SELECT ON TABLE {full_table_sql} TO {quoted_role}"))

    if row_dicts:
        phys_cols = ["conversation_id"] + [p.physical_name for p in profiles]
        quoted_cols = ", ".join(preparer.quote(c) for c in phys_cols)
        bind_cols = ", ".join(f":{c}" for c in phys_cols)
        insert_sql = text(
            f"INSERT INTO {full_table_sql} ({quoted_cols}) VALUES ({bind_cols})"
        )
        for start in range(0, len(row_dicts), 500):
            batch = [
                {"conversation_id": str(conversation_id), **row}
                for row in row_dicts[start : start + 500]
            ]
            await db.execute(insert_sql, batch)

    dataset = Dataset(
        conversation_id=conversation_id,
        file_version_id=file_version_id,
        physical_schema="uploaded_data",
        physical_table=physical_table,
        row_count=row_count,
        ingestion_status="COMPLETED",
        created_at=datetime.now(timezone.utc),
    )
    db.add(dataset)
    await db.flush()

    for p in profiles:
        db.add(
            DatasetColumn(
                dataset_id=dataset.id,
                ordinal_position=p.ordinal_position,
                original_name=p.original_name,
                physical_name=p.physical_name,
                postgres_type=p.postgres_type,
                semantic_type=p.semantic_type,
                description=p.description,
                nullable=p.nullable,
                null_percentage=p.null_percentage,
                distinct_count=p.distinct_count,
                sample_values=p.sample_values,
                inference_confidence=p.inference_confidence,
            )
        )
    await db.flush()
    return dataset


def _is_unique_pk_candidate(ds: Dataset, col: DatasetColumn) -> bool:
    if ds.row_count <= 0 or col.nullable or col.distinct_count != ds.row_count:
        return False
    return col.postgres_type not in {"NUMERIC", "BOOLEAN"} and col.physical_name not in _GENERIC_NON_KEY_COLUMNS


def _name_affinity(src_col: str, tgt_col: str, tgt_filename: str) -> float:
    if src_col == tgt_col and (src_col.endswith("_id") or src_col.endswith("_code") or src_col == "id"):
        return 1.0
    stem = re.sub(r"\.csv$", "", tgt_filename.lower())
    singular = stem[:-1] if stem.endswith("s") else stem
    if src_col in {f"{singular}_id", f"{stem}_id"}:
        return 0.95
    return 0.70 if src_col == tgt_col else 0.0


async def discover_relationships_for_conversation(
    db: AsyncSession,
    conversation_id: UUID,
) -> list[DatasetRelationship]:
    ds_rows = (
        await db.execute(
            select(Dataset, ConversationFile.original_filename)
            .join(FileVersion, Dataset.file_version_id == FileVersion.id)
            .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
            .where(
                Dataset.conversation_id == conversation_id,
                Dataset.ingestion_status == "COMPLETED",
                ConversationFile.current_version_id == FileVersion.id,
            )
        )
    ).all()
    if len(ds_rows) < 2:
        return []

    datasets_info: list[tuple[Dataset, str, list[DatasetColumn]]] = []
    for ds, fname in ds_rows:
        cols = list(
            (await db.execute(select(DatasetColumn).where(DatasetColumn.dataset_id == ds.id)))
            .scalars()
            .all()
        )
        datasets_info.append((ds, fname, cols))

    preparer = db.bind.dialect.identifier_preparer  # type: ignore[union-attr]
    for src_ds, _src_name, src_cols in datasets_info:
        if src_ds.row_count <= 0:
            continue
        for src_col in src_cols:
            if (
                src_col.physical_name in _GENERIC_NON_KEY_COLUMNS
                or src_col.postgres_type in {"NUMERIC", "BOOLEAN"}
                or (src_col.distinct_count or 0) == 0
            ):
                continue

            for tgt_ds, tgt_name, tgt_cols in datasets_info:
                if tgt_ds.id == src_ds.id:
                    continue
                for tgt_col in tgt_cols:
                    if not _is_unique_pk_candidate(tgt_ds, tgt_col):
                        continue
                    if src_col.postgres_type != tgt_col.postgres_type:
                        continue
                    affinity = _name_affinity(
                        src_col.physical_name, tgt_col.physical_name, tgt_name
                    )
                    if affinity < 0.70:
                        continue

                    s_tbl = f"{preparer.quote(src_ds.physical_schema)}.{preparer.quote(src_ds.physical_table)}"
                    t_tbl = f"{preparer.quote(tgt_ds.physical_schema)}.{preparer.quote(tgt_ds.physical_table)}"
                    s_col_q = preparer.quote(src_col.physical_name)
                    t_col_q = preparer.quote(tgt_col.physical_name)

                    counts = (
                        await db.execute(
                            text(
                                f"""
                                SELECT
                                    COUNT(DISTINCT s.{s_col_q}) AS src_distinct,
                                    COUNT(DISTINCT CASE WHEN t.{t_col_q} IS NOT NULL THEN s.{s_col_q} END) AS matched_distinct
                                FROM {s_tbl} s
                                LEFT JOIN {t_tbl} t
                                    ON s.{s_col_q} = t.{t_col_q}
                                    AND t.conversation_id = :cid
                                WHERE s.conversation_id = :cid
                                  AND s.{s_col_q} IS NOT NULL
                                """
                            ),
                            {"cid": str(conversation_id)},
                        )
                    ).one()
                    src_distinct, matched_distinct = counts[0] or 0, counts[1] or 0
                    if src_distinct == 0 or (matched_distinct / src_distinct) < 0.95:
                        continue

                    conf = round(0.45 * affinity + 0.55 * (matched_distinct / src_distinct), 3)
                    rel_type = (
                        "one-to-one"
                        if (not src_col.nullable and src_col.distinct_count == src_ds.row_count)
                        else "many-to-one"
                    )
                    await db.execute(
                        pg_insert(DatasetRelationship)
                        .values(
                            id=uuid4(),
                            conversation_id=conversation_id,
                            source_dataset_id=src_ds.id,
                            source_column_id=src_col.id,
                            target_dataset_id=tgt_ds.id,
                            target_column_id=tgt_col.id,
                            relationship_type=rel_type,
                            confidence=Decimal(str(conf)),
                            status="confirmed",
                            created_at=datetime.now(timezone.utc),
                        )
                        .on_conflict_do_nothing(constraint="uq_dataset_relationships_edge")
                    )

    await db.flush()
    return list(
        (
            await db.execute(
                select(DatasetRelationship).where(
                    DatasetRelationship.conversation_id == conversation_id
                )
            )
        )
        .scalars()
        .all()
    )


# =============================================================================
# Document Extraction (PDF/OCR, DOCX, TXT), Metadata, Chunking & Embedding Storage
# =============================================================================


@dataclass
class TextBlock:
    text: str
    page_number: int | None
    section_title: str | None
    ocr_used: bool = False


@dataclass
class PreparedChunk:
    chunk_index: int
    text_content: str
    page_number: int | None
    section_title: str | None
    metadata: dict[str, Any]


def extract_document_metadata(filename: str, head_text: str) -> dict[str, Any]:
    doc_date: str | None = None
    header_match = _HEADER_DATE_RE.search(head_text[:2000])
    if header_match:
        parsed = dateparser.parse(header_match.group(1).strip())
        if parsed is not None:
            doc_date = parsed.date().isoformat()

    if doc_date is None:
        fname_match = _FILENAME_DATE_RE.search(filename)
        if fname_match:
            doc_date = fname_match.group(1)

    version_label: str | None = None
    ver_match = _VERSION_RE.search(head_text[:2000])
    if ver_match:
        version_label = ver_match.group(1).strip()

    stem = re.sub(r"\.[^.]+$", "", filename)
    stem = re.sub(r"[_\-\s]*\d{4}-\d{2}-\d{2}", "", stem)
    stem = re.sub(r"[_\-\s]+v\d+(?:\.\d+)?$", "", stem, flags=re.IGNORECASE)
    doc_family = re.sub(r"[_\-]+", " ", stem).strip()

    return {
        "original_filename": filename,
        "document_date": doc_date,
        "version_label": version_label,
        "doc_family": doc_family,
    }


def _parse_pdf_blocks(raw_bytes: bytes, settings: Settings) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        if doc.page_count == 0:
            raise ValueError("PDF file contains zero pages")
        if doc.page_count > settings.max_pdf_pages:
            raise ValueError(
                f"PDF exceeds maximum allowed page limit ({settings.max_pdf_pages})"
            )
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            extracted = (page.get_text("text") or "").strip()
            ocr_used = False
            if len(extracted) < settings.ocr_min_chars_per_page:
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = (pytesseract.image_to_string(img) or "").strip()
                if ocr_text:
                    extracted = ocr_text
                    ocr_used = True
            if extracted:
                blocks.append(
                    TextBlock(extracted, idx + 1, None, ocr_used=ocr_used)
                )
    if not blocks:
        raise ValueError("No extractable text found in PDF")
    return blocks


def _parse_docx_blocks(raw_bytes: bytes) -> list[TextBlock]:
    doc = DocxDocument(io.BytesIO(raw_bytes))
    blocks: list[TextBlock] = []
    current_section: str | None = None

    for child in doc.element.body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = next((p for p in doc.paragraphs if p._p is child), None)
            if para is None or not para.text.strip():
                continue
            txt = para.text.strip()
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                current_section = txt
            blocks.append(TextBlock(txt, None, current_section))
        elif tag == "tbl":
            tbl = next((t for t in doc.tables if t._tbl is child), None)
            if tbl is None:
                continue
            row_lines = [
                " | ".join(c.text.strip().replace("\n", " ") for c in row.cells)
                for row in tbl.rows
                if any(c.text.strip() for c in row.cells)
            ]
            if row_lines:
                blocks.append(TextBlock("\n".join(row_lines), None, current_section))
    if not blocks:
        raise ValueError("DOCX file contains no extractable text")
    return blocks


def _parse_txt_blocks(raw_bytes: bytes) -> list[TextBlock]:
    decoded = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        decoded = raw_bytes.decode("latin-1", errors="replace")

    lines = decoded.splitlines()
    blocks: list[TextBlock] = []
    current_section: str | None = None
    buffer: list[str] = []

    def _flush() -> None:
        txt = "\n".join(buffer).strip()
        if txt:
            blocks.append(TextBlock(txt, None, current_section))
        buffer.clear()

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            _flush()
            current_section = stripped.lstrip("#").strip()
            buffer.append(stripped)
        elif i + 1 < len(lines) and re.match(r"^[=\-]{3,}$", lines[i + 1].strip()) and stripped:
            _flush()
            current_section = stripped
            buffer.append(stripped)
        elif re.match(r"^[=\-]{3,}$", stripped):
            continue
        else:
            buffer.append(line)
    _flush()

    if not blocks:
        raise ValueError("TXT file contains no extractable text")
    return blocks


def _split_text_with_overlap(text_str: str, max_chars: int, overlap: int) -> list[str]:
    if len(text_str) <= max_chars:
        return [text_str]
    chunks: list[str] = []
    start = 0
    while start < len(text_str):
        end = min(len(text_str), start + max_chars)
        if end < len(text_str):
            split_at = text_str.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = text_str.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at
        piece = text_str[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text_str):
            break
        start = max(end - overlap, start + 1)
    return chunks


def parse_and_chunk_document(
    raw_bytes: bytes,
    filename: str,
    mime_type: str,
    settings: Settings,
) -> list[PreparedChunk]:
    lower = filename.lower()
    if lower.endswith(".pdf") or mime_type == "application/pdf":
        blocks = _parse_pdf_blocks(raw_bytes, settings)
    elif lower.endswith(".docx") or "wordprocessingml" in mime_type:
        blocks = _parse_docx_blocks(raw_bytes)
    else:
        blocks = _parse_txt_blocks(raw_bytes)

    total_chars = sum(len(b.text) for b in blocks)
    if total_chars > settings.max_extracted_text_chars:
        raise ValueError(
            f"Extracted text exceeds limit ({settings.max_extracted_text_chars} chars)"
        )

    base_meta = extract_document_metadata(filename, "\n".join(b.text for b in blocks[:5]))
    grouped: list[TextBlock] = []
    for blk in blocks:
        if (
            grouped
            and grouped[-1].page_number == blk.page_number
            and grouped[-1].section_title == blk.section_title
            and len(grouped[-1].text) + len(blk.text) + 1 <= settings.chunk_size_chars
        ):
            grouped[-1] = TextBlock(
                f"{grouped[-1].text}\n{blk.text}",
                blk.page_number,
                blk.section_title,
                ocr_used=grouped[-1].ocr_used or blk.ocr_used,
            )
        else:
            grouped.append(blk)

    prepared: list[PreparedChunk] = []
    chunk_idx = 0
    for grp in grouped:
        for piece in _split_text_with_overlap(
            grp.text, settings.chunk_size_chars, settings.chunk_overlap_chars
        ):
            prepared.append(
                PreparedChunk(
                    chunk_idx,
                    piece,
                    grp.page_number,
                    grp.section_title,
                    {**base_meta, "ocr_used": grp.ocr_used},
                )
            )
            chunk_idx += 1
    return prepared


async def store_document_chunks(
    db: AsyncSession,
    conversation_id: UUID,
    file_version_id: UUID,
    chunks: list[PreparedChunk],
    embedding_provider: GeminiEmbeddingProvider,
) -> int:
    vectors = await embedding_provider.embed_texts([c.text_content for c in chunks])
    for chunk, vec in zip(chunks, vectors, strict=True):
        db.add(
            DocumentChunk(
                id=uuid4(),
                conversation_id=conversation_id,
                file_version_id=file_version_id,
                chunk_index=chunk.chunk_index,
                text_content=chunk.text_content,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                metadata_json=chunk.metadata,
                search_vector=func.to_tsvector("english", chunk.text_content),
                embedding=vec,
            )
        )
    await db.flush()
    return len(chunks)


# =============================================================================
# Background Ingestion Pipeline
# =============================================================================


async def cleanup_version_artifacts(db: AsyncSession, version_id: UUID) -> None:
    datasets = list(
        (await db.execute(select(Dataset).where(Dataset.file_version_id == version_id)))
        .scalars()
        .all()
    )
    preparer = db.bind.dialect.identifier_preparer  # type: ignore[union-attr]
    for ds in datasets:
        full_tbl = f"{preparer.quote(ds.physical_schema)}.{preparer.quote(ds.physical_table)}"
        await db.execute(text(f"DROP TABLE IF EXISTS {full_tbl}"))
        await db.delete(ds)

    await db.execute(
        delete(DocumentChunk).where(DocumentChunk.file_version_id == version_id)
    )
    await db.flush()


async def process_file_version(
    version_id: UUID,
    storage: S3StorageAdapter,
    embedding_provider: GeminiEmbeddingProvider | None,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> None:
    async with session_factory() as db:
        row = (
            await db.execute(
                select(FileVersion, ConversationFile)
                .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
                .where(FileVersion.id == version_id)
            )
        ).one_or_none()
        if row is None:
            return
        version, conv_file = row
        if version.ingestion_status == "COMPLETED":
            return

        version.ingestion_status = "PROCESSING"
        version.ingestion_step = "VALIDATED"
        version.error_message = None
        await db.commit()

        conversation_id = conv_file.conversation_id
        conv_file_id = conv_file.id
        original_filename = conv_file.original_filename
        mime_type = version.mime_type
        storage_key = version.storage_key

    with ls_trace(
        name="file_ingestion",
        run_type="chain",
        inputs={
            "conversation_id": str(conversation_id),
            "file_version_id": str(version_id),
            "filename": original_filename,
            "mime_type": mime_type,
        },
        metadata={"session_id": str(conversation_id)},
    ) as ls_ingest:
        try:
            raw_bytes = await asyncio.to_thread(storage.get_object_bytes, storage_key)
            is_csv = original_filename.lower().endswith(".csv") or mime_type == "text/csv"

            if is_csv:
                profiles, row_dicts, row_count = await asyncio.to_thread(
                    parse_and_profile_csv, raw_bytes
                )
                async with session_factory() as db:
                    await cleanup_version_artifacts(db, version_id)
                    await db.execute(
                        update(FileVersion)
                        .where(FileVersion.id == version_id)
                        .values(ingestion_step="PARSED")
                    )
                    await ingest_csv_dataset(
                        db=db,
                        conversation_id=conversation_id,
                        file_version_id=version_id,
                        profiles=profiles,
                        row_dicts=row_dicts,
                        row_count=row_count,
                        settings=settings,
                    )
                    await db.execute(
                        update(FileVersion)
                        .where(FileVersion.id == version_id)
                        .values(
                            ingestion_status="COMPLETED",
                            ingestion_step="COMPLETED",
                            completed_at=datetime.now(timezone.utc),
                        )
                    )
                    await db.execute(
                        update(ConversationFile)
                        .where(ConversationFile.id == conv_file_id)
                        .values(current_version_id=version_id)
                    )
                    await discover_relationships_for_conversation(db, conversation_id)
                    await db.commit()
                ls_ingest.set(
                    outputs={
                        "kind": "csv",
                        "row_count": row_count,
                        "column_count": len(profiles),
                        "status": "COMPLETED",
                    }
                )
            else:
                if embedding_provider is None:
                    raise RuntimeError("Embedding provider is required for document ingestion")
                chunks = await asyncio.to_thread(
                    parse_and_chunk_document,
                    raw_bytes,
                    original_filename,
                    mime_type,
                    settings,
                )
                async with session_factory() as db:
                    await cleanup_version_artifacts(db, version_id)
                    await db.execute(
                        update(FileVersion)
                        .where(FileVersion.id == version_id)
                        .values(ingestion_step="PARSED")
                    )
                    await store_document_chunks(
                        db=db,
                        conversation_id=conversation_id,
                        file_version_id=version_id,
                        chunks=chunks,
                        embedding_provider=embedding_provider,
                    )
                    await db.execute(
                        update(FileVersion)
                        .where(FileVersion.id == version_id)
                        .values(
                            ingestion_status="COMPLETED",
                            ingestion_step="COMPLETED",
                            completed_at=datetime.now(timezone.utc),
                        )
                    )
                    await db.execute(
                        update(ConversationFile)
                        .where(ConversationFile.id == conv_file_id)
                        .values(current_version_id=version_id)
                    )
                    await db.commit()
                ls_ingest.set(
                    outputs={
                        "kind": "document",
                        "chunk_count": len(chunks),
                        "status": "COMPLETED",
                    }
                )
        except Exception as exc:
            logger.warning("Ingestion failed for version %s: %s", version_id, str(exc))
            safe_msg = redact_secrets(str(exc))[:400] or "File processing failed"
            ls_ingest.end(outputs={"status": "FAILED"}, error=safe_msg)
            async with session_factory() as db:
                await cleanup_version_artifacts(db, version_id)
                await db.execute(
                    update(FileVersion)
                    .where(FileVersion.id == version_id)
                    .values(ingestion_status="FAILED", error_message=safe_msg)
                )
                await db.commit()


async def mark_stale_processing_interrupted(
    session_factory: async_sessionmaker[AsyncSession],
    stale_after_seconds: int = 0,
) -> int:
    async with session_factory() as db:
        stmt = update(FileVersion).where(FileVersion.ingestion_status == "PROCESSING")
        if stale_after_seconds > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)
            stmt = stmt.where(FileVersion.created_at <= cutoff)
        stmt = stmt.values(
            ingestion_status="INTERRUPTED",
            error_message="Processing was interrupted by server restart; retry to resume.",
        )
        res = await db.execute(stmt)
        await db.commit()
        return int(res.rowcount or 0)


async def process_sample_versions_and_confirm_joins(
    conversation_id: UUID,
    version_ids: list[UUID],
    storage: S3StorageAdapter,
    embedding_provider: GeminiEmbeddingProvider | None,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> None:
    for vid in version_ids:
        await process_file_version(
            version_id=vid,
            storage=storage,
            embedding_provider=embedding_provider,
            session_factory=session_factory,
            settings=settings,
        )

    async with session_factory() as db:
        await db.execute(
            update(DatasetRelationship)
            .where(
                DatasetRelationship.conversation_id == conversation_id,
                DatasetRelationship.status == "suggested",
            )
            .values(status="confirmed")
        )
        await db.commit()
