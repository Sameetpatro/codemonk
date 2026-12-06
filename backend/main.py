from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database import (
    AsyncSessionLocal,
    S3StorageAdapter,
    Settings,
    check_database_health,
    configure_langsmith,
    configure_logging,
    create_conversation,
    delete_conversation,
    get_current_user,
    get_db,
    get_logger,
    get_owned_conversation,
    get_settings,
    init_database,
    list_conversations,
    list_messages,
    update_conversation,
)
from ingestion import (
    GeminiEmbeddingProvider,
    cleanup_version_artifacts,
    download_owned_version_bytes,
    get_file_with_versions,
    list_files,
    load_sample_files_into_conversation,
    mark_stale_processing_interrupted,
    process_file_version,
    process_sample_versions_and_confirm_joins,
    upload_new_file,
    upload_replacement_version,
)
from langgraph_main import process_user_message
from models import (
    ChartArtifact,
    ChartArtifactOut,
    ChatMessageCreate,
    ChatTurnResponse,
    ConversationCreate,
    ConversationFileOut,
    ConversationOut,
    ConversationUpdate,
    Dataset,
    DatasetOut,
    DatasetRelationship,
    DatasetRelationshipOut,
    FileStatusOut,
    FileUploadResponse,
    FileVersionOut,
    MessageOut,
    RelationshipDecisionRequest,
    ReportExport,
    ReportExportOut,
    SchemaContext,
    User,
)
from pdf_export import process_pdf_export
from sql_agent import get_conversation_schema


# =============================================================================
# FastAPI Lifespan & App Setup
# =============================================================================


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    ls_on = configure_langsmith(settings)
    logger = get_logger("main")
    logger.info("Starting %s (%s) | langsmith=%s", settings.app_name, settings.environment, ls_on)

    await init_database()

    try:
        interrupted = await mark_stale_processing_interrupted(AsyncSessionLocal)
        if interrupted:
            logger.warning("Marked %d stale PROCESSING version(s) as INTERRUPTED", interrupted)
    except Exception as exc:
        logger.warning("Skipped startup stale-processing sweep: %s", exc)

    yield
    logger.info("Shutting down %s", settings.app_name)


_settings = get_settings()
app = FastAPI(title=_settings.app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_storage(settings: Annotated[Settings, Depends(get_settings)]) -> S3StorageAdapter:
    return S3StorageAdapter.from_settings(settings)


def _get_optional_storage(
    settings: Annotated[Settings, Depends(get_settings)],
) -> S3StorageAdapter | None:
    return S3StorageAdapter.from_settings(settings) if settings.s3_configured else None


def _get_optional_embeddings(
    settings: Annotated[Settings, Depends(get_settings)],
) -> GeminiEmbeddingProvider | None:
    return (
        GeminiEmbeddingProvider.from_settings(settings)
        if settings.gemini_api_key
        else None
    )


# =============================================================================
# Health
# =============================================================================


@app.get("/health", tags=["health"])
async def health_check(db: Annotated[AsyncSession, Depends(get_db)]) -> dict[str, str]:
    try:
        ok = await check_database_health(db)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        ) from exc
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database health check failed",
        )
    return {"status": "ok", "database": "ok"}


# =============================================================================
# Conversations & Messages
# =============================================================================


@app.post(
    "/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
    tags=["conversations"],
)
async def create_conversation_route(
    payload: ConversationCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ConversationOut:
    conv = await create_conversation(db, current_user.id, payload)
    return ConversationOut.model_validate(conv)


@app.get("/conversations", response_model=list[ConversationOut], tags=["conversations"])
async def list_conversations_route(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ConversationOut]:
    return [ConversationOut.model_validate(c) for c in await list_conversations(db, current_user.id)]


@app.get(
    "/conversations/{conversation_id}",
    response_model=ConversationOut,
    tags=["conversations"],
)
async def get_conversation_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ConversationOut:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    return ConversationOut.model_validate(conv)


@app.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationOut,
    tags=["conversations"],
)
async def update_conversation_route(
    conversation_id: UUID,
    payload: ConversationUpdate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ConversationOut:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    updated = await update_conversation(db, conv, payload)
    return ConversationOut.model_validate(updated)


@app.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["conversations"],
)
async def delete_conversation_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter | None, Depends(_get_optional_storage)],
) -> Response:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    await delete_conversation(db, conv, storage=storage)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageOut],
    tags=["conversations"],
)
async def list_messages_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[MessageOut]:
    await get_owned_conversation(db, conversation_id, current_user.id)
    return [MessageOut.model_validate(m) for m in await list_messages(db, conversation_id)]


@app.post(
    "/conversations/{conversation_id}/messages",
    response_model=ChatTurnResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["conversations"],
)
async def submit_message_route(
    conversation_id: UUID,
    payload: ChatMessageCreate,
    background_tasks: BackgroundTasks,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatTurnResponse:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    return await process_user_message(
        db=db,
        conversation=conv,
        user_id=current_user.id,
        payload=payload,
        settings=settings,
        session_factory=AsyncSessionLocal,
        background_tasks=background_tasks,
    )


# =============================================================================
# Files, Sample Dataset & Versioning
# =============================================================================


@app.post(
    "/conversations/{conversation_id}/files",
    response_model=FileUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["files"],
)
async def upload_file_route(
    conversation_id: UUID,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
    embeddings: Annotated[GeminiEmbeddingProvider | None, Depends(_get_optional_embeddings)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FileUploadResponse:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    conv_file, version, duplicate = await upload_new_file(
        db=db, storage=storage, conversation=conv, upload=file, settings=settings
    )
    background_tasks.add_task(
        process_file_version,
        version.id,
        storage,
        embeddings,
        AsyncSessionLocal,
        settings,
    )
    return FileUploadResponse(
        file=ConversationFileOut.model_validate(conv_file),
        uploaded_version=FileVersionOut.model_validate(version),
        is_duplicate=duplicate is not None,
        duplicate_of_file_id=duplicate.conversation_file_id if duplicate else None,
        duplicate_of_version_id=duplicate.id if duplicate else None,
    )


@app.post(
    "/conversations/{conversation_id}/files/load-sample",
    response_model=list[FileUploadResponse],
    status_code=status.HTTP_201_CREATED,
    tags=["files"],
)
async def load_sample_dataset_route(
    conversation_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
    embeddings: Annotated[GeminiEmbeddingProvider | None, Depends(_get_optional_embeddings)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[FileUploadResponse]:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    items = await load_sample_files_into_conversation(
        db=db, storage=storage, conversation=conv, settings=settings
    )
    if items:
        background_tasks.add_task(
            process_sample_versions_and_confirm_joins,
            conv.id,
            [version.id for _, version, _ in items],
            storage,
            embeddings,
            AsyncSessionLocal,
            settings,
        )
    return [
        FileUploadResponse(
            file=ConversationFileOut.model_validate(conv_file),
            uploaded_version=FileVersionOut.model_validate(version),
            is_duplicate=duplicate is not None,
            duplicate_of_file_id=duplicate.conversation_file_id if duplicate else None,
            duplicate_of_version_id=duplicate.id if duplicate else None,
        )
        for conv_file, version, duplicate in items
    ]


@app.post(
    "/conversations/{conversation_id}/files/{file_id}/versions",
    response_model=FileUploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["files"],
)
async def replace_file_version_route(
    conversation_id: UUID,
    file_id: UUID,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
    embeddings: Annotated[GeminiEmbeddingProvider | None, Depends(_get_optional_embeddings)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FileUploadResponse:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    conv_file, version, duplicate = await upload_replacement_version(
        db=db,
        storage=storage,
        conversation=conv,
        file_id=file_id,
        upload=file,
        settings=settings,
    )
    background_tasks.add_task(
        process_file_version,
        version.id,
        storage,
        embeddings,
        AsyncSessionLocal,
        settings,
    )
    return FileUploadResponse(
        file=ConversationFileOut.model_validate(conv_file),
        uploaded_version=FileVersionOut.model_validate(version),
        is_duplicate=duplicate is not None,
        duplicate_of_file_id=duplicate.conversation_file_id if duplicate else None,
        duplicate_of_version_id=duplicate.id if duplicate else None,
    )


@app.post(
    "/conversations/{conversation_id}/files/{file_id}/versions/{version_id}/retry",
    response_model=FileVersionOut,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["files"],
)
async def retry_file_version_route(
    conversation_id: UUID,
    file_id: UUID,
    version_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
    embeddings: Annotated[GeminiEmbeddingProvider | None, Depends(_get_optional_embeddings)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FileVersionOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    conv_file = await get_file_with_versions(db, conversation_id, file_id)
    version = next((v for v in conv_file.versions if v.id == version_id), None)
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="File version not found"
        )
    if version.ingestion_status in {"COMPLETED", "PROCESSING"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot retry version in '{version.ingestion_status}' state",
        )

    await cleanup_version_artifacts(db, version.id)
    version.ingestion_status = "UPLOADED"
    version.ingestion_step = "STORED"
    version.error_message = None
    await db.commit()
    await db.refresh(version)

    background_tasks.add_task(
        process_file_version,
        version.id,
        storage,
        embeddings,
        AsyncSessionLocal,
        settings,
    )
    return FileVersionOut.model_validate(version)


@app.get(
    "/conversations/{conversation_id}/files",
    response_model=list[ConversationFileOut],
    tags=["files"],
)
async def list_files_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ConversationFileOut]:
    await get_owned_conversation(db, conversation_id, current_user.id)
    return [
        ConversationFileOut.model_validate(f)
        for f in await list_files(db, conversation_id)
    ]


@app.get(
    "/conversations/{conversation_id}/files/{file_id}/status",
    response_model=FileStatusOut,
    tags=["files"],
)
async def get_file_status_route(
    conversation_id: UUID,
    file_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> FileStatusOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    conv_file = await get_file_with_versions(db, conversation_id, file_id)
    return FileStatusOut(
        file_id=conv_file.id,
        original_filename=conv_file.original_filename,
        current_version_id=conv_file.current_version_id,
        latest_version=FileVersionOut.model_validate(conv_file.versions[-1]),
    )


@app.get(
    "/conversations/{conversation_id}/files/{file_id}/versions/{version_id}/download",
    tags=["files"],
)
async def download_file_version_route(
    conversation_id: UUID,
    file_id: UUID,
    version_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
) -> Response:
    await get_owned_conversation(db, conversation_id, current_user.id)
    conv_file, version, data = await download_owned_version_bytes(
        db=db,
        storage=storage,
        conversation_id=conversation_id,
        file_id=file_id,
        version_id=version_id,
    )
    safe_name = conv_file.original_filename.replace('"', "")
    return Response(
        content=data,
        media_type=version.mime_type,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}"',
            "X-Checksum-Sha256": version.checksum_sha256,
        },
    )


# =============================================================================
# Datasets, Schema & CSV Join Relationships
# =============================================================================


@app.get(
    "/conversations/{conversation_id}/datasets",
    response_model=list[DatasetOut],
    tags=["datasets"],
)
async def list_datasets_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[DatasetOut]:
    await get_owned_conversation(db, conversation_id, current_user.id)
    res = await db.execute(
        select(Dataset)
        .options(selectinload(Dataset.columns))
        .where(Dataset.conversation_id == conversation_id)
        .order_by(Dataset.created_at.asc())
    )
    return [DatasetOut.model_validate(d) for d in res.scalars().all()]


@app.get(
    "/conversations/{conversation_id}/schema",
    response_model=SchemaContext,
    tags=["datasets"],
)
async def get_schema_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    file_version_ids: Annotated[list[UUID] | None, Query()] = None,
) -> SchemaContext:
    return await get_conversation_schema(
        db=db,
        conversation_id=conversation_id,
        user_id=current_user.id,
        selected_file_version_ids=file_version_ids,
    )


@app.get(
    "/conversations/{conversation_id}/relationships",
    response_model=list[DatasetRelationshipOut],
    tags=["datasets"],
)
async def list_relationships_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[DatasetRelationshipOut]:
    await get_owned_conversation(db, conversation_id, current_user.id)
    res = await db.execute(
        select(DatasetRelationship)
        .where(DatasetRelationship.conversation_id == conversation_id)
        .order_by(DatasetRelationship.created_at.asc())
    )
    return [DatasetRelationshipOut.model_validate(r) for r in res.scalars().all()]


@app.patch(
    "/conversations/{conversation_id}/relationships/{relationship_id}",
    response_model=DatasetRelationshipOut,
    tags=["datasets"],
)
async def update_relationship_route(
    conversation_id: UUID,
    relationship_id: UUID,
    payload: RelationshipDecisionRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> DatasetRelationshipOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    rel = (
        await db.execute(
            select(DatasetRelationship).where(
                DatasetRelationship.id == relationship_id,
                DatasetRelationship.conversation_id == conversation_id,
            )
        )
    ).scalar_one_or_none()
    if rel is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Relationship not found"
        )
    rel.status = payload.status
    await db.commit()
    await db.refresh(rel)
    return DatasetRelationshipOut.model_validate(rel)


# =============================================================================
# Charts & Conversation PDF Export
# =============================================================================


@app.get(
    "/conversations/{conversation_id}/charts/{chart_id}",
    response_model=ChartArtifactOut,
    tags=["artifacts"],
)
async def get_chart_artifact_route(
    conversation_id: UUID,
    chart_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ChartArtifactOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    artifact = (
        await db.execute(
            select(ChartArtifact).where(
                ChartArtifact.id == chart_id,
                ChartArtifact.conversation_id == conversation_id,
            )
        )
    ).scalar_one_or_none()
    if artifact is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Chart artifact not found"
        )
    return ChartArtifactOut.model_validate(artifact)


@app.post(
    "/conversations/{conversation_id}/exports",
    response_model=ReportExportOut,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["artifacts"],
)
async def start_pdf_export_route(
    conversation_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
) -> ReportExportOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    now = datetime.now(timezone.utc)
    export = ReportExport(
        id=uuid4(),
        conversation_id=conversation_id,
        storage_key=None,
        status="PENDING",
        snapshot_created_at=now,
        created_at=now,
    )
    db.add(export)
    await db.commit()
    await db.refresh(export)

    background_tasks.add_task(process_pdf_export, export.id, storage, AsyncSessionLocal)
    return ReportExportOut.model_validate(export)


@app.get(
    "/conversations/{conversation_id}/exports",
    response_model=list[ReportExportOut],
    tags=["artifacts"],
)
async def list_exports_route(
    conversation_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[ReportExportOut]:
    await get_owned_conversation(db, conversation_id, current_user.id)
    res = await db.execute(
        select(ReportExport)
        .where(ReportExport.conversation_id == conversation_id)
        .order_by(ReportExport.created_at.desc())
    )
    return [ReportExportOut.model_validate(e) for e in res.scalars().all()]


@app.get(
    "/conversations/{conversation_id}/exports/{export_id}",
    response_model=ReportExportOut,
    tags=["artifacts"],
)
async def get_export_status_route(
    conversation_id: UUID,
    export_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ReportExportOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    export = (
        await db.execute(
            select(ReportExport).where(
                ReportExport.id == export_id,
                ReportExport.conversation_id == conversation_id,
            )
        )
    ).scalar_one_or_none()
    if export is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Export record not found"
        )
    return ReportExportOut.model_validate(export)


@app.post(
    "/conversations/{conversation_id}/exports/{export_id}/retry",
    response_model=ReportExportOut,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["artifacts"],
)
async def retry_pdf_export_route(
    conversation_id: UUID,
    export_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
) -> ReportExportOut:
    await get_owned_conversation(db, conversation_id, current_user.id)
    export = (
        await db.execute(
            select(ReportExport).where(
                ReportExport.id == export_id,
                ReportExport.conversation_id == conversation_id,
            )
        )
    ).scalar_one_or_none()
    if export is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Export record not found"
        )
    if export.status in {"COMPLETED", "PROCESSING"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot retry export in '{export.status}' state",
        )
    export.status = "PENDING"
    export.error_message = None
    await db.commit()
    await db.refresh(export)

    background_tasks.add_task(process_pdf_export, export.id, storage, AsyncSessionLocal)
    return ReportExportOut.model_validate(export)


@app.get(
    "/conversations/{conversation_id}/exports/{export_id}/download",
    tags=["artifacts"],
)
async def download_pdf_export_route(
    conversation_id: UUID,
    export_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    storage: Annotated[S3StorageAdapter, Depends(_get_storage)],
) -> Response:
    conv = await get_owned_conversation(db, conversation_id, current_user.id)
    export = (
        await db.execute(
            select(ReportExport).where(
                ReportExport.id == export_id,
                ReportExport.conversation_id == conversation_id,
            )
        )
    ).scalar_one_or_none()
    if export is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Export record not found"
        )
    if export.status != "COMPLETED" or not export.storage_key:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Export is not ready (status: {export.status})",
        )

    pdf_bytes = storage.get_object_bytes(export.storage_key)
    safe_title = (
        "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in conv.title)[:50]
        or "conversation"
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_title}_{export.id}.pdf"'
        },
    )
