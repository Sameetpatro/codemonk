import json
import math
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Literal

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# =============================================================================
# SQLAlchemy ORM Models
# =============================================================================


class Base(DeclarativeBase):
    """Base SQLAlchemy declarative class."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    email: Mapped[str | None] = mapped_column(Text, unique=True, nullable=True)
    external_subject: Mapped[str | None] = mapped_column(
        Text, unique=True, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    conversations = relationship(
        "Conversation", back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_user_updated", "user_id", "updated_at"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(Text, nullable=False, default="New conversation")
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    web_search_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    user = relationship("User", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )
    files = relationship(
        "ConversationFile",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ConversationFile.created_at",
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="completed")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        "metadata", JSONB, nullable=True
    )

    conversation = relationship("Conversation", back_populates="messages")


class ConversationFile(Base):
    __tablename__ = "conversation_files"
    __table_args__ = (
        ForeignKeyConstraint(
            ["current_version_id", "id"],
            ["file_versions.id", "file_versions.conversation_file_id"],
            name="fk_conversation_files_current_version_same_file",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        Index("ix_conversation_files_conversation_id", "conversation_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    current_version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    conversation = relationship("Conversation", back_populates="files")
    versions = relationship(
        "FileVersion",
        back_populates="conversation_file",
        foreign_keys="FileVersion.conversation_file_id",
        cascade="all, delete-orphan",
        order_by="FileVersion.version_number",
    )


class FileVersion(Base):
    __tablename__ = "file_versions"
    __table_args__ = (
        UniqueConstraint(
            "conversation_file_id",
            "version_number",
            name="uq_file_versions_file_version",
        ),
        UniqueConstraint(
            "id",
            "conversation_file_id",
            name="uq_file_versions_id_file",
        ),
        Index("ix_file_versions_file_id", "conversation_file_id"),
        Index("ix_file_versions_checksum", "checksum_sha256"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_file_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversation_files.id", ondelete="CASCADE"),
        nullable=False,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    checksum_sha256: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(Text, nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    ingestion_status: Mapped[str] = mapped_column(
        Text, nullable=False, default="UPLOADED"
    )
    ingestion_step: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    conversation_file = relationship(
        "ConversationFile",
        back_populates="versions",
        foreign_keys=[conversation_file_id],
    )


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (Index("ix_datasets_conversation_id", "conversation_id"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    file_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("file_versions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    physical_schema: Mapped[str] = mapped_column(
        Text, nullable=False, default="uploaded_data"
    )
    physical_table: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    row_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    ingestion_status: Mapped[str] = mapped_column(
        Text, nullable=False, default="PROCESSING"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    columns = relationship(
        "DatasetColumn",
        back_populates="dataset",
        cascade="all, delete-orphan",
        order_by="DatasetColumn.ordinal_position",
    )


class DatasetColumn(Base):
    __tablename__ = "dataset_columns"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "ordinal_position", name="uq_dataset_columns_ordinal"
        ),
        UniqueConstraint(
            "dataset_id", "physical_name", name="uq_dataset_columns_physical_name"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    ordinal_position: Mapped[int] = mapped_column(Integer, nullable=False)
    original_name: Mapped[str] = mapped_column(Text, nullable=False)
    physical_name: Mapped[str] = mapped_column(Text, nullable=False)
    postgres_type: Mapped[str] = mapped_column(Text, nullable=False)
    semantic_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    nullable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    null_percentage: Mapped[Decimal | None] = mapped_column(
        Numeric(5, 2), nullable=True
    )
    distinct_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    sample_values: Mapped[list[Any] | None] = mapped_column(JSONB, nullable=True)
    inference_confidence: Mapped[Decimal | None] = mapped_column(
        Numeric(4, 3), nullable=True
    )

    dataset = relationship("Dataset", back_populates="columns")


class DatasetRelationship(Base):
    __tablename__ = "dataset_relationships"
    __table_args__ = (
        UniqueConstraint(
            "source_dataset_id",
            "source_column_id",
            "target_dataset_id",
            "target_column_id",
            name="uq_dataset_relationships_edge",
        ),
        Index("ix_dataset_relationships_conversation", "conversation_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_column_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("dataset_columns.id", ondelete="CASCADE"),
        nullable=False,
    )
    target_dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    target_column_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("dataset_columns.id", ondelete="CASCADE"),
        nullable=False,
    )
    relationship_type: Mapped[str] = mapped_column(
        Text, nullable=False, default="many-to-one"
    )
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(4, 3), nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="suggested")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "file_version_id",
            "chunk_index",
            name="uq_document_chunks_version_index",
        ),
        Index(
            "ix_document_chunks_conv_version",
            "conversation_id",
            "file_version_id",
        ),
        Index(
            "ix_document_chunks_search_vector",
            "search_vector",
            postgresql_using="gin",
        ),
        Index(
            "ix_document_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    file_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("file_versions.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text_content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    search_vector: Mapped[Any] = mapped_column(TSVECTOR, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(768), nullable=False)


class AgentRun(Base):
    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("ix_agent_runs_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, default="CREATED")
    planner_decision: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB, nullable=True
    )
    timings: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    model_call_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    token_usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class Evidence(Base):
    __tablename__ = "evidence"
    __table_args__ = (
        UniqueConstraint("run_id", "evidence_key", name="uq_evidence_run_key"),
        Index("ix_evidence_conversation_run", "conversation_id", "run_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    evidence_key: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    source_reference: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    content: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ChartArtifact(Base):
    __tablename__ = "chart_artifacts"
    __table_args__ = (
        Index("ix_chart_artifacts_conversation_id", "conversation_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    specification: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evidence_ids: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ReportExport(Base):
    __tablename__ = "report_exports"
    __table_args__ = (
        Index("ix_report_exports_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    storage_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="PENDING")
    snapshot_created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


# =============================================================================
# Pydantic Request, Response & Orchestration Schemas
# =============================================================================

SourceType = Literal["sql", "document", "web"]
RunStatus = Literal[
    "CREATED",
    "PLANNING",
    "EXECUTING",
    "PARTIAL_SUCCESS",
    "EVIDENCE_READY",
    "GENERATING",
    "VALIDATING",
    "COMPLETED",
    "FAILED",
]
ChartType = Literal["bar", "line", "pie", "scatter"]
_UNSAFE_PATTERN_TOKENS = ("<script", "javascript:", "onerror=", "onload=", "eval(")


def _check_safe_string(val: str) -> str:
    lower = val.lower()
    if any(tok in lower for tok in _UNSAFE_PATTERN_TOKENS):
        raise ValueError("Unsafe executable markup detected in chart specification")
    return val


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=200)
    web_search_enabled: bool = False


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    web_search_enabled: bool | None = None


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    title: str
    summary: str | None
    web_search_enabled: bool
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    role: str
    content: str
    status: str
    created_at: datetime
    metadata_json: dict[str, Any] | None = None


class FileVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_file_id: uuid.UUID
    version_number: int
    storage_key: str
    checksum_sha256: str
    mime_type: str
    file_size: int
    ingestion_status: str
    ingestion_step: str | None
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None


class ConversationFileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    original_filename: str
    current_version_id: uuid.UUID | None
    created_at: datetime
    versions: list[FileVersionOut] = []


class FileUploadResponse(BaseModel):
    file: ConversationFileOut
    uploaded_version: FileVersionOut
    is_duplicate: bool = False
    duplicate_of_file_id: uuid.UUID | None = None
    duplicate_of_version_id: uuid.UUID | None = None


class FileStatusOut(BaseModel):
    file_id: uuid.UUID
    original_filename: str
    current_version_id: uuid.UUID | None
    latest_version: FileVersionOut


class DatasetColumnOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ordinal_position: int
    original_name: str
    physical_name: str
    postgres_type: str
    semantic_type: str | None
    description: str | None
    nullable: bool
    null_percentage: Decimal | None
    distinct_count: int | None
    sample_values: list[Any] | None
    inference_confidence: Decimal | None


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    file_version_id: uuid.UUID
    physical_schema: str
    physical_table: str
    row_count: int
    ingestion_status: str
    created_at: datetime
    columns: list[DatasetColumnOut] = []


class DatasetRelationshipOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    source_dataset_id: uuid.UUID
    source_column_id: uuid.UUID
    target_dataset_id: uuid.UUID
    target_column_id: uuid.UUID
    relationship_type: str
    confidence: Decimal | None
    status: str
    created_at: datetime


class RelationshipDecisionRequest(BaseModel):
    status: Literal["confirmed", "rejected", "suggested"]


class SchemaColumn(BaseModel):
    original_name: str
    physical_name: str
    postgres_type: str
    semantic_type: str | None = None
    description: str | None = None
    nullable: bool
    distinct_count: int | None = None
    sample_values: list[Any] = []


class SchemaTable(BaseModel):
    dataset_id: uuid.UUID
    file_version_id: uuid.UUID
    source_file: str
    table: str
    row_count: int
    columns: list[SchemaColumn]


class SchemaRelationship(BaseModel):
    relationship_id: uuid.UUID
    source_table: str
    source_column: str
    target_table: str
    target_column: str
    relationship_type: str
    confidence: float | None
    status: str


class SchemaContext(BaseModel):
    conversation_id: uuid.UUID
    datasets: list[SchemaTable]
    confirmed_relationships: list[SchemaRelationship]
    suggested_relationships: list[SchemaRelationship]


class ChunkSearchHit(BaseModel):
    chunk_id: uuid.UUID
    file_version_id: uuid.UUID
    original_filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    text_content: str
    metadata: dict[str, Any] = {}
    rrf_score: float


class ChartPlanHint(BaseModel):
    required: bool = False
    requested_type: ChartType | None = None


class PlannerTask(BaseModel):
    task_id: str = Field(..., min_length=1)
    source: SourceType
    objective: str = Field(..., min_length=1)
    depends_on: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    intent: str = Field(..., min_length=1)
    bypass_sources: bool = False
    tasks: list[PlannerTask] = Field(default_factory=list)
    web_search: bool = False
    chart: ChartPlanHint = Field(default_factory=ChartPlanHint)
    web_blocked: bool = False


class RawModuleEvidence(BaseModel):
    source_type: SourceType
    source_reference: dict[str, Any] = Field(default_factory=dict)
    content: dict[str, Any] = Field(default_factory=dict)
    fingerprint: str | None = None


class ModuleExecutionResult(BaseModel):
    task_id: str
    source_type: SourceType
    status: Literal["succeeded", "failed"]
    items: list[RawModuleEvidence] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0
    retry_count: int = 0
    model_calls: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModuleExecutionTrace(BaseModel):
    module_name: SourceType
    task_id: str | None = None
    wave_index: int | None = None
    status: Literal["succeeded", "failed", "skipped"]
    started_at: datetime | None = None
    duration_ms: float = 0.0
    retry_count: int = 0
    evidence_count: int = 0
    failure_reason: str | None = None
    skip_reason: str | None = None


class WaveTimingTrace(BaseModel):
    wave_index: int
    execution_mode: Literal["parallel", "sequential"]
    task_ids: list[str] = Field(default_factory=list)
    started_at: datetime
    duration_ms: float


class ExecutionTrace(BaseModel):
    run_id: uuid.UUID
    conversation_id: uuid.UUID
    overall_status: RunStatus
    started_at: datetime
    completed_at: datetime
    total_duration_ms: float
    planner_duration_ms: float = 0.0
    execution_duration_ms: float = 0.0
    waves: list[WaveTimingTrace] = Field(default_factory=list)
    modules: list[ModuleExecutionTrace] = Field(default_factory=list)
    total_evidence_count: int = 0
    preserved_evidence_on_partial_failure: bool = False


class EvidenceEnvelope(BaseModel):
    evidence_id: str
    conversation_id: uuid.UUID
    run_id: uuid.UUID
    task_id: str | None = None
    source_type: SourceType
    source_reference: dict[str, Any]
    content: dict[str, Any]
    created_at: datetime


class EvidenceConflict(BaseModel):
    topic: str
    evidence_ids: list[str]
    reason: str


class EvidenceCollectionResult(BaseModel):
    envelopes: list[EvidenceEnvelope] = Field(default_factory=list)
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    partial_failure: bool = False
    failed_tasks: list[dict[str, str]] = Field(default_factory=list)
    grouped_by_source: dict[str, list[str]] = Field(default_factory=dict)


class ModuleInput(BaseModel):
    conversation_id: uuid.UUID
    user_id: uuid.UUID
    run_id: uuid.UUID
    task_id: str
    objective: str
    user_question: str
    permitted_file_version_ids: list[uuid.UUID] = Field(default_factory=list)
    prior_evidence: list[EvidenceEnvelope] = Field(default_factory=list)
    conversation_context: dict[str, Any] = Field(default_factory=dict)


class OrchestratorRunOutput(BaseModel):
    run_id: uuid.UUID
    conversation_id: uuid.UUID
    status: RunStatus
    plan: ExecutionPlan
    evidence_collection: EvidenceCollectionResult
    execution_trace: ExecutionTrace
    timings: dict[str, Any] = Field(default_factory=dict)
    model_call_count: int = 0


class ChartSpec(BaseModel):
    chart_id: uuid.UUID
    type: ChartType
    title: str = Field(..., min_length=1, max_length=200)
    x_axis: str = Field(..., min_length=1, max_length=100)
    y_axis: str = Field(..., min_length=1, max_length=100)
    data: list[dict[str, Any]] = Field(..., min_length=1, max_length=100)
    evidence_ids: list[str] = Field(..., min_length=1)
    annotations: list[str] = Field(default_factory=list)

    @field_validator("title", "x_axis", "y_axis")
    @classmethod
    def _validate_safe_labels(cls, v: str) -> str:
        return _check_safe_string(v.strip())

    @model_validator(mode="after")
    def _validate_data_series(self) -> "ChartSpec":
        for row in self.data:
            if self.x_axis not in row or self.y_axis not in row:
                raise ValueError(
                    f"Chart row missing required keys '{self.x_axis}' or '{self.y_axis}'"
                )
            x_val = row[self.x_axis]
            if x_val is None:
                raise ValueError("Chart x_axis value cannot be null")
            if isinstance(x_val, str):
                _check_safe_string(x_val)

            y_val = row[self.y_axis]
            if isinstance(y_val, bool) or not isinstance(y_val, (int, float)):
                raise ValueError(
                    f"Chart y_axis value must be numeric, got {type(y_val).__name__}"
                )
            if not math.isfinite(float(y_val)):
                raise ValueError("Chart y_axis value must be finite")
            if self.type == "pie" and float(y_val) < 0:
                raise ValueError("Pie chart values cannot be negative")

        if len(json.dumps(self.data).encode("utf-8")) > 200_000:
            raise ValueError("Chart payload exceeds 200KB limit")
        return self


class ChartArtifactOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    message_id: uuid.UUID | None
    specification: dict[str, Any]
    evidence_ids: list[str]
    created_at: datetime


class ReportExportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    storage_key: str | None
    status: str
    snapshot_created_at: datetime
    created_at: datetime
    error_message: str | None


class ChatMessageCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=10000)
    web_search_enabled: bool | None = None
    selected_file_version_ids: list[uuid.UUID] | None = None


class HydratedCitation(BaseModel):
    evidence_id: str
    source_type: SourceType
    title: str
    source_reference: dict[str, Any] = Field(default_factory=dict)
    excerpt: str | None = None


class AnswerDraft(BaseModel):
    answer: str = Field(..., min_length=1)
    citations: list[str] = Field(default_factory=list)
    chart_id: uuid.UUID | None = None
    status: Literal["completed", "partial_success", "insufficient_evidence"] = "completed"


class ChatTurnResponse(BaseModel):
    user_message: MessageOut
    assistant_message: MessageOut
    citations: list[HydratedCitation] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    execution_trace: ExecutionTrace
    web_search_enabled: bool
    run_id: uuid.UUID
