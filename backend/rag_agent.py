import time
from typing import Any, TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from langsmith.run_helpers import trace as ls_trace
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from citations import GeminiLLMClient
from database import get_owned_conversation
from ingestion import GeminiEmbeddingProvider
from models import (
    ChunkSearchHit,
    ConversationFile,
    DocumentChunk,
    FileVersion,
    ModuleExecutionResult,
    ModuleInput,
    RawModuleEvidence,
)

_REWRITE_SYSTEM_PROMPT = (
    "Rewrite the user objective into 3-6 concise search keywords suitable for "
    'hybrid vector and full-text document search. Return JSON: {"rewritten_query": "..."}'
)


async def hybrid_chunk_search(
    db: AsyncSession,
    embedding_provider: GeminiEmbeddingProvider,
    conversation_id: UUID,
    user_id: UUID,
    query_text: str,
    file_version_ids: list[UUID] | None = None,
    top_k: int = 8,
    rrf_k: int = 60,
    verify_ownership: bool = True,
) -> list[ChunkSearchHit]:
    """Deterministic hybrid pgvector + PostgreSQL FTS search merged with RRF."""
    if verify_ownership:
        await get_owned_conversation(db, conversation_id, user_id)

    ver_stmt = (
        select(FileVersion.id, ConversationFile.original_filename)
        .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
        .where(
            ConversationFile.conversation_id == conversation_id,
            FileVersion.ingestion_status == "COMPLETED",
        )
    )
    if file_version_ids is not None:
        if not file_version_ids:
            return []
        ver_stmt = ver_stmt.where(FileVersion.id.in_(file_version_ids))
    else:
        ver_stmt = ver_stmt.where(ConversationFile.current_version_id == FileVersion.id)

    allowed_versions = (await db.execute(ver_stmt)).all()
    if not allowed_versions:
        return []

    allowed_ids = [row[0] for row in allowed_versions]
    filename_by_version = {row[0]: row[1] for row in allowed_versions}

    with ls_trace(
        name="hybrid_chunk_search",
        run_type="retriever",
        inputs={"query_text": query_text, "top_k": top_k, "rrf_k": rrf_k},
    ) as ls_ret:
        candidate_limit = max(top_k * 3, 20)
        query_vec = await embedding_provider.embed_query(query_text)

        vec_dist = DocumentChunk.embedding.cosine_distance(query_vec)
        vec_chunks = list(
            (
                await db.execute(
                    select(DocumentChunk)
                    .where(
                        DocumentChunk.conversation_id == conversation_id,
                        DocumentChunk.file_version_id.in_(allowed_ids),
                    )
                    .order_by(vec_dist.asc())
                    .limit(candidate_limit)
                )
            )
            .scalars()
            .all()
        )

        ts_query = func.websearch_to_tsquery("english", query_text)
        fts_rank = func.ts_rank_cd(DocumentChunk.search_vector, ts_query)
        fts_chunks = list(
            (
                await db.execute(
                    select(DocumentChunk)
                    .where(
                        DocumentChunk.conversation_id == conversation_id,
                        DocumentChunk.file_version_id.in_(allowed_ids),
                        DocumentChunk.search_vector.op("@@")(ts_query),
                    )
                    .order_by(fts_rank.desc())
                    .limit(candidate_limit)
                )
            )
            .scalars()
            .all()
        )

        scores: dict[UUID, float] = {}
        chunks_by_id: dict[UUID, DocumentChunk] = {}
        for rank, chunk in enumerate(vec_chunks, start=1):
            chunks_by_id[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, chunk in enumerate(fts_chunks, start=1):
            chunks_by_id[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)

        ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
        hits = [
            ChunkSearchHit(
                chunk_id=chunks_by_id[cid].id,
                file_version_id=chunks_by_id[cid].file_version_id,
                original_filename=filename_by_version[chunks_by_id[cid].file_version_id],
                chunk_index=chunks_by_id[cid].chunk_index,
                page_number=chunks_by_id[cid].page_number,
                section_title=chunks_by_id[cid].section_title,
                text_content=chunks_by_id[cid].text_content,
                metadata=chunks_by_id[cid].metadata_json,
                rrf_score=round(scores[cid], 6),
            )
            for cid in ranked_ids
        ]
        ls_ret.set(
            outputs={
                "documents": [
                    {
                        "page_content": h.text_content[:400],
                        "metadata": {
                            "filename": h.original_filename,
                            "document_date": (h.metadata or {}).get("document_date"),
                            "page": h.page_number,
                            "rrf_score": h.rrf_score,
                        },
                    }
                    for h in hits
                ],
                "chunk_count": len(hits),
                "top_rrf_score": hits[0].rrf_score if hits else 0.0,
            }
        )
    return hits


async def _compute_latest_dates_by_family(
    db: AsyncSession, conversation_id: UUID
) -> dict[str, str]:
    res = await db.execute(
        select(DocumentChunk.metadata_json)
        .join(FileVersion, DocumentChunk.file_version_id == FileVersion.id)
        .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
        .where(
            DocumentChunk.conversation_id == conversation_id,
            FileVersion.ingestion_status == "COMPLETED",
            ConversationFile.current_version_id == FileVersion.id,
        )
    )
    latest_by_family: dict[str, str] = {}
    for (meta,) in res.all():
        if not isinstance(meta, dict):
            continue
        family = meta.get("doc_family")
        doc_date = meta.get("document_date")
        if family and doc_date:
            fam_key = str(family).lower()
            date_str = str(doc_date)
            if fam_key not in latest_by_family or date_str > latest_by_family[fam_key]:
                latest_by_family[fam_key] = date_str
    return latest_by_family


class RAGSubgraphState(TypedDict, total=False):
    task_input: ModuleInput
    t0: float
    query_text: str
    hits: list[ChunkSearchHit]
    model_calls: int
    retry_count: int
    result: ModuleExecutionResult


class RAGAgent:
    """Specialized RAG agent: hybrid vector+FTS retrieval with date/version awareness."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedding_provider: GeminiEmbeddingProvider,
        llm_client: GeminiLLMClient | None = None,
        top_k: int = 8,
    ) -> None:
        self._session_factory = session_factory
        self._embedding_provider = embedding_provider
        self._llm = llm_client
        self._top_k = top_k
        self._subgraph = self._build_subgraph()

    def _build_subgraph(self) -> Any:
        graph = StateGraph(RAGSubgraphState)
        graph.add_node("hybrid_search", self._node_hybrid_search)
        graph.add_node("query_rewrite", self._node_query_rewrite)
        graph.add_node("rank_and_format", self._node_rank_and_format)

        graph.add_edge(START, "hybrid_search")
        graph.add_conditional_edges(
            "hybrid_search",
            lambda s: (
                "rewrite"
                if (
                    (not s.get("hits") or s["hits"][0].rrf_score < 0.012)
                    and self._llm is not None
                )
                else "rank"
            ),
            {"rewrite": "query_rewrite", "rank": "rank_and_format"},
        )
        graph.add_edge("query_rewrite", "rank_and_format")
        graph.add_edge("rank_and_format", END)
        return graph.compile()

    async def _node_hybrid_search(self, state: RAGSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        query_text = task_input.objective.strip() or task_input.user_question.strip()
        async with self._session_factory() as db:
            hits = await hybrid_chunk_search(
                db=db,
                embedding_provider=self._embedding_provider,
                conversation_id=task_input.conversation_id,
                user_id=task_input.user_id,
                query_text=query_text,
                file_version_ids=task_input.permitted_file_version_ids or None,
                top_k=self._top_k,
                verify_ownership=False,
            )
        return {"query_text": query_text, "hits": hits, "model_calls": 0, "retry_count": 0}

    async def _node_query_rewrite(self, state: RAGSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        query_text = state["query_text"]
        hits = list(state.get("hits", []))
        model_calls = state.get("model_calls", 0)
        retry_count = state.get("retry_count", 0)

        if self._llm is None:
            return {}
        try:
            ctx = task_input.conversation_context or {}
            rewrite_input = {
                "objective": query_text,
                "question": task_input.user_question,
                "summary": ctx.get("summary"),
                "recent_messages": (ctx.get("recent_messages") or [])[-4:],
            }
            rewritten, _ = await self._llm.generate_json(
                _REWRITE_SYSTEM_PROMPT,
                f"Resolve any follow-up references and extract keywords:\n{rewrite_input}",
            )
            model_calls += 1
            retry_count += 1
            alt_query = str(rewritten.get("rewritten_query") or "").strip()
            if alt_query and alt_query.lower() != query_text.lower():
                async with self._session_factory() as db:
                    extra_hits = await hybrid_chunk_search(
                        db=db,
                        embedding_provider=self._embedding_provider,
                        conversation_id=task_input.conversation_id,
                        user_id=task_input.user_id,
                        query_text=alt_query,
                        file_version_ids=task_input.permitted_file_version_ids or None,
                        top_k=self._top_k,
                        verify_ownership=False,
                    )
                seen = {h.chunk_id: h for h in hits}
                for eh in extra_hits:
                    if eh.chunk_id not in seen or eh.rrf_score > seen[eh.chunk_id].rrf_score:
                        seen[eh.chunk_id] = eh
                hits = sorted(seen.values(), key=lambda x: x.rrf_score, reverse=True)[
                    : self._top_k
                ]
        except Exception:
            pass

        return {"hits": hits, "model_calls": model_calls, "retry_count": retry_count}

    async def _node_rank_and_format(self, state: RAGSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        t0 = state["t0"]
        hits = state.get("hits", [])
        async with self._session_factory() as db:
            latest_by_family = await _compute_latest_dates_by_family(
                db, task_input.conversation_id
            )

        def _sort_key(hit: ChunkSearchHit) -> tuple[int, str, float]:
            fam = str(hit.metadata.get("doc_family") or "").lower()
            doc_date = str(hit.metadata.get("document_date") or "")
            is_latest = (
                1 if (fam and doc_date and latest_by_family.get(fam) == doc_date) else 0
            )
            return (is_latest, doc_date, hit.rrf_score)

        items: list[RawModuleEvidence] = []
        for hit in sorted(hits, key=_sort_key, reverse=True):
            fam = str(hit.metadata.get("doc_family") or "").lower()
            doc_date = hit.metadata.get("document_date")
            is_latest = bool(
                fam and doc_date and latest_by_family.get(fam) == str(doc_date)
            )
            src_ref: dict[str, Any] = {
                "file_version_id": str(hit.file_version_id),
                "original_filename": hit.original_filename,
                "chunk_id": str(hit.chunk_id),
                "chunk_index": hit.chunk_index,
                "page": hit.page_number,
                "section": hit.section_title,
                "document_date": doc_date,
                "doc_family": hit.metadata.get("doc_family"),
                "version_label": hit.metadata.get("version_label"),
                "is_latest_in_family": is_latest,
            }
            items.append(
                RawModuleEvidence(
                    source_type="document",
                    source_reference=src_ref,
                    content={"text": hit.text_content, "rrf_score": hit.rrf_score},
                )
            )

        return {
            "result": ModuleExecutionResult(
                task_id=task_input.task_id,
                source_type="document",
                status="succeeded",
                items=items,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                retry_count=state.get("retry_count", 0),
                model_calls=state.get("model_calls", 0),
                metadata={"chunk_count": len(items)},
            )
        }

    async def run(self, task_input: ModuleInput) -> ModuleExecutionResult:
        t0 = time.perf_counter()
        final_state = await self._subgraph.ainvoke(
            {"task_input": task_input, "t0": t0},
            config={"run_name": "rag_subagent"},
        )
        return final_state["result"]
