import asyncio
import json
import operator
import re
import time
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict
from uuid import UUID, uuid4

from fastapi import BackgroundTasks
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from langsmith.run_helpers import trace as ls_trace
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from citations import (
    AnswerGenerator,
    GeminiDecisionClient,
    GeminiLLMClient,
    collect_and_normalize_evidence,
    load_bounded_context,
    maybe_update_summary,
    maybe_update_summary_in_background,
    persist_evidence_envelopes,
    start_turn_usage_tracker,
    stop_turn_usage_tracker,
    validate_and_hydrate_citations,
)
from database import Settings, get_owned_conversation
from ingestion import GeminiEmbeddingProvider
from models import (
    AgentRun,
    ChartArtifact,
    ChartPlanHint,
    ChatMessageCreate,
    ChatTurnResponse,
    Conversation,
    ConversationFile,
    Dataset,
    Evidence,
    EvidenceCollectionResult,
    EvidenceEnvelope,
    ExecutionPlan,
    ExecutionTrace,
    FileVersion,
    Message,
    MessageOut,
    ModuleExecutionResult,
    ModuleExecutionTrace,
    ModuleInput,
    OrchestratorRunOutput,
    PlannerTask,
    SourceType,
    WaveTimingTrace,
)
from pdf_export import build_chart_spec_from_evidence, create_chart_artifact
from rag_agent import RAGAgent
from sql_agent import RestrictedSQLExecutor, SQLAgent
from web_agent import WebAgent

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|ok|okay)[!.\s]*$",
    re.IGNORECASE,
)
_ALL_SOURCES: tuple[SourceType, ...] = ("sql", "document", "web")


class GeminiPlannerLLM:
    """Structured planner converting a user question into an ExecutionPlan."""

    _SYSTEM_PROMPT = (
        "You are an execution planner for a multi-source assistant.\n"
        "Select only the minimal sources needed:\n"
        "- 'sql': structured tables/CSVs, numbers, counts, totals, rankings, filtering.\n"
        "- 'document': uploaded PDFs/DOCXs/TXTs, policies, rules, notices, terms.\n"
        "- 'web': external public information (ONLY when web_search_enabled is true; always include a 'web' task when web_search_enabled is true and the question asks about external/public sources or live info).\n"
        "FOLLOW-UP CONTEXT RESOLUTION (CRITICAL):\n"
        "- If the current question uses an UNRESOLVED pronoun or implicit reference ('their', 'them', 'those customers', 'that store', 'these products', 'it', 'that order', 'same period') whose antecedent is NOT in the current sentence itself, resolve it against `recent_context` (`summary`, `recent_messages`, and `prior_evidence_highlights`).\n"
        "- Even if unrelated questions occurred in between, match unresolved entity pronouns (e.g. 'Create a chart comparing their purchase values') to the most recent matching cohort in `recent_context`.\n"
        "- IMPORTANT: Do NOT carry forward earlier customer/store/product filters when the current question introduces a fresh standalone scope (for example, in 'Identify returned products and check whether their return reasons qualify...', 'their' refers to 'returned products' in the SAME sentence—NOT a customer from an earlier turn!).\n"
        "- Write EVERY task `objective` as a 100% self-contained specification with exact resolved names, IDs, tiers, cities, categories, and date filters ONLY when applicable.\n"
        "Set depends_on only when a later task truly requires output from an earlier task.\n"
        "Independent tasks should have empty depends_on so they execute in parallel.\n"
        "CHART SELECTION RULES:\n"
        "- Whenever the user asks for a chart/plot/graph/visualization, set `chart.required = true`.\n"
        "- Respect explicit chart types ('bar', 'line', 'pie', 'scatter').\n"
        "- For monthly, quarterly, daily, or over-time trends (e.g. 'monthly revenue trend', 'sales over time'), ALWAYS set `chart.requested_type = \"line\"` unless the user explicitly says 'bar chart' or 'pie chart'.\n"
        "Return strict JSON matching:\n"
        "{\n"
        '  "intent": "string",\n'
        '  "bypass_sources": false,\n'
        '  "tasks": [{"task_id": "t1", "source": "sql|document|web", "objective": "string", "depends_on": []}],\n'
        '  "web_search": false,\n'
        '  "chart": {"required": false, "requested_type": null}\n'
        "}"
    )

    def __init__(
        self,
        llm_client: GeminiLLMClient,
        decision_client: GeminiDecisionClient | None = None,
    ) -> None:
        self._llm = llm_client
        self._decision_client = decision_client

    @staticmethod
    def _decision_bool(answers: dict[str, Any], key: str, default: bool = False) -> bool:
        val = (answers.get(key) or {}).get("value")
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in {"true", "yes", "1"}
        return default

    async def _plan_with_decision_model(
        self,
        user_question: str,
        has_datasets: bool,
        has_documents: bool,
        web_search_enabled: bool,
        conversation_context: dict[str, Any],
    ) -> ExecutionPlan | None:
        assert self._decision_client is not None
        input_payload = json.dumps(
            {
                "question": user_question,
                "available_sources": {
                    "has_datasets": has_datasets,
                    "has_documents": has_documents,
                    "web_search_enabled": web_search_enabled,
                },
                "recent_context": conversation_context,
            }
        )
        questions: dict[str, dict[str, Any]] = {
            "bypass_sources": {
                "type": "noul",
                "instructions": "Should this question bypass all data sources (e.g. a greeting, meta-question, or general chitchat that needs no SQL, documents, or web search)?",
            },
            "use_sql": {
                "type": "noul",
                "instructions": "Does answering this question require querying structured tables/CSVs (numbers, counts, totals, rankings, filtering) AND is has_datasets true?",
            },
            "use_document": {
                "type": "noul",
                "instructions": "Does answering this question require searching uploaded documents (PDFs/DOCXs/TXTs, policies, rules, notices, terms) AND is has_documents true?",
            },
            "use_web": {
                "type": "noul",
                "instructions": "Does answering this question require external/public or live web information AND is web_search_enabled true?",
            },
            "dependency_mode": {
                "type": "choice",
                "options": ["parallel", "sql_then_document", "document_then_sql"],
                "instructions": "If both SQL and document tasks are needed, should they run in parallel, or does one depend on the other's output?",
            },
            "chart_required": {
                "type": "noul",
                "instructions": "Did the user ask for a chart, plot, graph, or visualization?",
            },
            "chart_type": {
                "type": "choice",
                "options": ["none", "bar", "line", "pie", "scatter"],
                "instructions": "If a chart is requested, pick the best chart type ('line' for over-time/monthly/quarterly/daily trends unless bar/pie is explicitly requested; 'none' if no chart is needed).",
            },
            "needs_context_rewrite": {
                "type": "noul",
                "instructions": "Does the question contain an unresolved pronoun or implicit follow-up reference ('their', 'them', 'those', 'that store', 'it', 'same period') whose antecedent is NOT in the question itself and must be rewritten from recent_context?",
            },
        }
        answers = await self._decision_client.decide(input_payload, questions)
        if self._decision_bool(answers, "needs_context_rewrite"):
            return None

        bypass = self._decision_bool(answers, "bypass_sources")
        if bypass:
            return ExecutionPlan(
                intent="general_response",
                bypass_sources=True,
                tasks=[],
                web_search=False,
                chart=ChartPlanHint(required=False, requested_type=None),
            )

        use_sql = has_datasets and self._decision_bool(answers, "use_sql")
        use_doc = has_documents and self._decision_bool(answers, "use_document")
        use_web = web_search_enabled and self._decision_bool(answers, "use_web")
        dep_mode = str((answers.get("dependency_mode") or {}).get("value") or "parallel")

        tasks: list[PlannerTask] = []
        sql_id = "t1" if use_sql else None
        doc_id = f"t{len(tasks) + 2}" if (use_sql and use_doc) else ("t1" if use_doc else None)

        if use_sql and sql_id:
            deps = [doc_id] if (use_doc and doc_id and dep_mode == "document_then_sql") else []
            tasks.append(PlannerTask(task_id=sql_id, source="sql", objective=user_question, depends_on=deps))
        if use_doc and doc_id:
            deps = [sql_id] if (use_sql and sql_id and dep_mode == "sql_then_document") else []
            tasks.append(PlannerTask(task_id=doc_id, source="document", objective=user_question, depends_on=deps))
        if use_web:
            tasks.append(
                PlannerTask(
                    task_id=f"t{len(tasks) + 1}",
                    source="web",
                    objective=user_question,
                    depends_on=[],
                )
            )

        chart_req = self._decision_bool(answers, "chart_required")
        raw_chart_type = str((answers.get("chart_type") or {}).get("value") or "none").lower()
        chart_type = raw_chart_type if (chart_req and raw_chart_type in {"bar", "line", "pie", "scatter"}) else None

        return ExecutionPlan(
            intent="multi_source_query" if len(tasks) > 1 else (f"{tasks[0].source}_query" if tasks else "direct_answer"),
            bypass_sources=not tasks,
            tasks=tasks,
            web_search=use_web,
            chart=ChartPlanHint(required=chart_req, requested_type=chart_type),  # type: ignore[arg-type]
        )

    async def plan(
        self,
        user_question: str,
        has_datasets: bool,
        has_documents: bool,
        web_search_enabled: bool,
        conversation_context: dict[str, Any],
    ) -> ExecutionPlan:
        if self._decision_client is not None:
            try:
                decided_plan = await self._plan_with_decision_model(
                    user_question=user_question,
                    has_datasets=has_datasets,
                    has_documents=has_documents,
                    web_search_enabled=web_search_enabled,
                    conversation_context=conversation_context,
                )
                if decided_plan is not None:
                    return decided_plan
            except Exception:
                # Fall back to generative planner if Decisions API fails or is unavailable
                pass

        user_prompt = json.dumps(
            {
                "question": user_question,
                "available_sources": {
                    "has_datasets": has_datasets,
                    "has_documents": has_documents,
                    "web_search_enabled": web_search_enabled,
                },
                "recent_context": conversation_context,
            }
        )
        raw_plan, _ = await self._llm.generate_json(self._SYSTEM_PROMPT, user_prompt)
        return ExecutionPlan.model_validate(raw_plan)


class OrchestratorState(TypedDict, total=False):
    db: AsyncSession
    run_id: UUID
    conversation_id: UUID
    user_id: UUID
    user_question: str
    web_search_enabled: bool
    permitted_file_version_ids: list[UUID]
    has_datasets: bool
    has_documents: bool
    conversation_context: dict[str, Any]
    guardrail_passed: bool
    guardrail_reason: str | None
    run_started_at: datetime
    run_t0: float
    plan: ExecutionPlan
    waves: list[list[PlannerTask]]
    current_wave_index: int
    current_task: PlannerTask
    prior_envelopes: list[EvidenceEnvelope]
    module_results: Annotated[list[ModuleExecutionResult], operator.add]
    wave_traces: Annotated[list[WaveTimingTrace], operator.add]
    module_traces: Annotated[list[ModuleExecutionTrace], operator.add]
    evidence_collection: EvidenceCollectionResult
    execution_trace: ExecutionTrace
    timings: dict[str, Any]
    model_call_count: Annotated[int, operator.add]
    status: str
    chart_id: UUID | None
    chart_spec_dict: dict[str, Any] | None
    answer_draft: Any
    draft_usage: dict[str, int]
    validated_answer: str
    hydrated_citations: list[Any]


def is_trivial_greeting(text: str) -> bool:
    return bool(_GREETING_RE.match(text or ""))


def _apply_server_web_gate(
    plan: ExecutionPlan, web_search_enabled: bool
) -> ExecutionPlan:
    if web_search_enabled:
        return plan

    had_web = plan.web_search or any(t.source == "web" for t in plan.tasks)
    filtered_tasks = [t for t in plan.tasks if t.source != "web"]
    valid_ids = {t.task_id for t in filtered_tasks}
    cleaned_tasks = [
        t.model_copy(
            update={"depends_on": [d for d in t.depends_on if d in valid_ids]}
        )
        for t in filtered_tasks
    ]
    return plan.model_copy(
        update={
            "tasks": cleaned_tasks,
            "web_search": False,
            "web_blocked": had_web,
        }
    )


def _split_execution_waves(tasks: list[PlannerTask]) -> list[list[PlannerTask]]:
    if not tasks:
        return []
    remaining = {t.task_id: t for t in tasks}
    completed: set[str] = set()
    waves: list[list[PlannerTask]] = []

    while remaining:
        ready = [
            t
            for t in remaining.values()
            if all(dep in completed for dep in t.depends_on)
        ]
        if not ready:
            ready = [next(iter(remaining.values()))]
        waves.append(ready)
        for t in ready:
            completed.add(t.task_id)
            remaining.pop(t.task_id, None)
    return waves


class LangGraphOrchestrator:
    """Main LangGraph workflow orchestrating guardrails, planner, SQL/RAG/Web agents, synthesis, and validation."""

    def __init__(
        self,
        sql_agent: SQLAgent,
        rag_agent: RAGAgent,
        web_agent: WebAgent,
        planner_llm: GeminiPlannerLLM,
        llm_client: GeminiLLMClient,
    ) -> None:
        self._sql_agent = sql_agent
        self._rag_agent = rag_agent
        self._web_agent = web_agent
        self._planner_llm = planner_llm
        self._llm = llm_client
        self._graph = self._build_graph()

    @staticmethod
    def _node_for_source(source: SourceType) -> str:
        if source == "sql":
            return "sql_agent"
        if source == "document":
            return "rag_agent"
        return "web_agent"

    def _build_graph(self) -> Any:
        graph = StateGraph(OrchestratorState)
        graph.add_node("input_guardrails", self._node_input_guardrails)
        graph.add_node("greeting_check", self._node_greeting_check)
        graph.add_node("planner", self._node_planner)
        graph.add_node("sql_agent", self._node_sql_agent)
        graph.add_node("rag_agent", self._node_rag_agent)
        graph.add_node("web_agent", self._node_web_agent)
        graph.add_node("collect_evidence", self._node_collect_evidence)
        graph.add_node("answer_generation", self._node_answer_generation)
        graph.add_node("output_validation", self._node_output_validation)

        graph.add_edge(START, "input_guardrails")
        graph.add_conditional_edges(
            "input_guardrails",
            lambda s: "ok" if s.get("guardrail_passed", True) else "blocked",
            {"ok": "greeting_check", "blocked": "output_validation"},
        )
        graph.add_conditional_edges(
            "greeting_check",
            lambda s: "bypass" if (s.get("plan") and s["plan"].bypass_sources) else "plan",
            {"bypass": "collect_evidence", "plan": "planner"},
        )
        graph.add_conditional_edges(
            "planner",
            self._route_after_planner,
            ["sql_agent", "rag_agent", "web_agent", "collect_evidence"],
        )
        graph.add_edge("sql_agent", "collect_evidence")
        graph.add_edge("rag_agent", "collect_evidence")
        graph.add_edge("web_agent", "collect_evidence")
        graph.add_conditional_edges(
            "collect_evidence",
            self._route_after_collect,
            ["sql_agent", "rag_agent", "web_agent", "answer_generation"],
        )
        graph.add_edge("answer_generation", "output_validation")
        graph.add_edge("output_validation", END)
        return graph.compile()

    async def _node_input_guardrails(self, state: OrchestratorState) -> dict[str, Any]:
        from models import AnswerDraft

        question = (state.get("user_question") or "").strip()
        if not question:
            reason = "Please enter a non-empty question."
            return {
                "guardrail_passed": False,
                "guardrail_reason": reason,
                "plan": ExecutionPlan(intent="blocked_empty_input", bypass_sources=True, tasks=[]),
                "evidence_collection": EvidenceCollectionResult(),
                "execution_trace": ExecutionTrace(
                    run_id=state["run_id"],
                    conversation_id=state["conversation_id"],
                    overall_status="FAILED",
                    started_at=state["run_started_at"],
                    completed_at=datetime.now(timezone.utc),
                ),
                "answer_draft": AnswerDraft(
                    answer=reason, citations=[], status="insufficient_evidence"
                ),
                "draft_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "status": "FAILED",
            }
        if len(question) > 12000:
            reason = "Question exceeds maximum allowed length (12,000 characters)."
            return {
                "guardrail_passed": False,
                "guardrail_reason": reason,
                "plan": ExecutionPlan(intent="blocked_length_limit", bypass_sources=True, tasks=[]),
                "evidence_collection": EvidenceCollectionResult(),
                "execution_trace": ExecutionTrace(
                    run_id=state["run_id"],
                    conversation_id=state["conversation_id"],
                    overall_status="FAILED",
                    started_at=state["run_started_at"],
                    completed_at=datetime.now(timezone.utc),
                ),
                "answer_draft": AnswerDraft(
                    answer=reason, citations=[], status="insufficient_evidence"
                ),
                "draft_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "status": "FAILED",
            }
        return {
            "user_question": question,
            "guardrail_passed": True,
            "guardrail_reason": None,
            "status": "VALIDATED",
        }

    async def _node_greeting_check(self, state: OrchestratorState) -> dict[str, Any]:
        if is_trivial_greeting(state["user_question"]):
            return {
                "plan": ExecutionPlan(intent="greeting", bypass_sources=True, tasks=[]),
                "waves": [],
                "current_wave_index": 0,
                "status": "EVIDENCE_READY",
            }
        return {"status": "PLANNING"}

    async def _node_planner(self, state: OrchestratorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        with ls_trace(
            name="planner",
            run_type="chain",
            inputs={
                "question": state["user_question"],
                "has_datasets": state["has_datasets"],
                "has_documents": state["has_documents"],
                "web_search_enabled": state["web_search_enabled"],
            },
        ) as ls_run:
            raw_plan = await self._planner_llm.plan(
                user_question=state["user_question"],
                has_datasets=state["has_datasets"],
                has_documents=state["has_documents"],
                web_search_enabled=state["web_search_enabled"],
                conversation_context=state.get("conversation_context", {}),
            )
            gated_plan = _apply_server_web_gate(raw_plan, state["web_search_enabled"])
            ls_run.set(outputs=gated_plan.model_dump(mode="json"))
        waves = _split_execution_waves(gated_plan.tasks)
        timings = dict(state.get("timings", {}))
        timings["planner_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "plan": gated_plan,
            "waves": waves,
            "current_wave_index": 0,
            "timings": timings,
            "model_call_count": 1,
            "status": "EXECUTING" if gated_plan.tasks else "EVIDENCE_READY",
        }

    def _route_after_planner(self, state: OrchestratorState) -> Any:
        plan = state["plan"]
        waves = state.get("waves", [])
        if plan.bypass_sources or not waves:
            return "collect_evidence"
        wave0 = waves[0]
        return [
            Send(
                self._node_for_source(task.source),
                {
                    **state,
                    "current_task": task,
                    "current_wave_index": 0,
                },
            )
            for task in wave0
        ]

    async def _execute_agent_task(
        self,
        source: SourceType,
        state: OrchestratorState,
    ) -> dict[str, Any]:
        task = state["current_task"]
        wave_index = state.get("current_wave_index", 0)
        res, trace = await self._run_single_task(
            task=task,
            wave_index=wave_index,
            state=state,
            prior_evidence=state.get("prior_envelopes", []),
        )
        return {
            "module_results": [res],
            "module_traces": [trace],
            "model_call_count": res.model_calls,
        }

    async def _node_sql_agent(self, state: OrchestratorState) -> dict[str, Any]:
        return await self._execute_agent_task("sql", state)

    async def _node_rag_agent(self, state: OrchestratorState) -> dict[str, Any]:
        return await self._execute_agent_task("document", state)

    async def _node_web_agent(self, state: OrchestratorState) -> dict[str, Any]:
        return await self._execute_agent_task("web", state)

    async def _run_single_task(
        self,
        task: PlannerTask,
        wave_index: int,
        state: OrchestratorState,
        prior_evidence: list[EvidenceEnvelope],
    ) -> tuple[ModuleExecutionResult, ModuleExecutionTrace]:
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        if task.source == "web" and not state["web_search_enabled"]:
            return (
                ModuleExecutionResult(
                    task_id=task.task_id,
                    source_type="web",
                    status="failed",
                    error="Web search is disabled for this request",
                ),
                ModuleExecutionTrace(
                    module_name="web",
                    task_id=task.task_id,
                    wave_index=wave_index,
                    status="skipped",
                    started_at=started_at,
                    duration_ms=0.0,
                    skip_reason="Web search disabled by user toggle",
                ),
            )

        task_input = ModuleInput(
            conversation_id=state["conversation_id"],
            user_id=state["user_id"],
            run_id=state["run_id"],
            task_id=task.task_id,
            objective=task.objective,
            user_question=state["user_question"],
            permitted_file_version_ids=state.get("permitted_file_version_ids", []),
            prior_evidence=prior_evidence,
            conversation_context=state.get("conversation_context", {}),
        )

        with ls_trace(
            name=f"{task.source}_agent",
            run_type="tool",
            inputs={"task_id": task.task_id, "objective": task.objective},
            metadata={"wave_index": wave_index},
        ) as ls_run:
            try:
                if task.source == "sql":
                    res = await self._sql_agent.run(task_input)
                elif task.source == "document":
                    res = await self._rag_agent.run(task_input)
                else:
                    res = await self._web_agent.run(task_input)
                if res.duration_ms == 0.0:
                    res.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
            except Exception as exc:
                res = ModuleExecutionResult(
                    task_id=task.task_id,
                    source_type=task.source,
                    status="failed",
                    error=str(exc) or f"{task.source} agent error",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
            ls_run.set(
                outputs={
                    "status": res.status,
                    "duration_ms": res.duration_ms,
                    "retry_count": res.retry_count,
                    "evidence_count": len(res.items) if res.status == "succeeded" else 0,
                    "metadata": res.metadata,
                    "error": res.error,
                }
            )
            if res.status == "failed" and res.error:
                ls_run.end(error=res.error)

        return (
            res,
            ModuleExecutionTrace(
                module_name=task.source,
                task_id=task.task_id,
                wave_index=wave_index,
                status=res.status,
                started_at=started_at,
                duration_ms=res.duration_ms,
                retry_count=res.retry_count,
                evidence_count=len(res.items) if res.status == "succeeded" else 0,
                failure_reason=res.error if res.status == "failed" else None,
            ),
        )

    async def _node_collect_evidence(self, state: OrchestratorState) -> dict[str, Any]:
        results = list(state.get("module_results", []))
        waves = state.get("waves", [])
        wave_idx = state.get("current_wave_index", 0)
        collection = collect_and_normalize_evidence(
            results, state["conversation_id"], state["run_id"]
        )

        # Record timing for the just-completed wave if tasks ran
        new_wave_traces: list[WaveTimingTrace] = []
        if wave_idx < len(waves):
            wave_tasks = waves[wave_idx]
            wave_task_ids = {t.task_id for t in wave_tasks}
            wave_mod_traces = [
                mt
                for mt in state.get("module_traces", [])
                if mt.wave_index == wave_idx and mt.task_id in wave_task_ids
            ]
            max_dur = max((mt.duration_ms for mt in wave_mod_traces), default=0.0)
            new_wave_traces.append(
                WaveTimingTrace(
                    wave_index=wave_idx,
                    execution_mode="parallel" if len(wave_tasks) > 1 else "sequential",
                    task_ids=[t.task_id for t in wave_tasks],
                    started_at=state.get("run_started_at", datetime.now(timezone.utc)),
                    duration_ms=round(max_dur, 2),
                )
            )

        # Check if there is a subsequent dependency wave to dispatch
        next_wave_idx = wave_idx + 1
        skipped_next_traces: list[ModuleExecutionTrace] = []
        failed_ids = {r.task_id for r in results if r.status == "failed"}
        while next_wave_idx < len(waves):
            next_wave = waves[next_wave_idx]
            runnable = []
            for task in next_wave:
                broken = [d for d in task.depends_on if d in failed_ids]
                if broken:
                    failed_ids.add(task.task_id)
                    skipped_next_traces.append(
                        ModuleExecutionTrace(
                            module_name=task.source,
                            task_id=task.task_id,
                            wave_index=next_wave_idx,
                            status="skipped",
                            skip_reason=f"Upstream dependency failed: {', '.join(broken)}",
                        )
                    )
                else:
                    runnable.append(task)
            if runnable:
                return {
                    "wave_traces": new_wave_traces,
                    "module_traces": skipped_next_traces,
                    "prior_envelopes": collection.envelopes,
                    "current_wave_index": next_wave_idx,
                }
            next_wave_idx += 1

        # All waves finished: finalize collection, trace, DB evidence, and optional chart
        if not results:
            final_status = "EVIDENCE_READY"
        elif collection.partial_failure and collection.envelopes:
            final_status = "PARTIAL_SUCCESS"
        elif collection.partial_failure and not collection.envelopes:
            final_status = "FAILED"
        else:
            final_status = "EVIDENCE_READY"

        dedup_count_by_task: dict[str, int] = {}
        for env in collection.envelopes:
            if env.task_id:
                dedup_count_by_task[env.task_id] = (
                    dedup_count_by_task.get(env.task_id, 0) + 1
                )

        plan = state["plan"]
        all_module_traces = list(state.get("module_traces", [])) + skipped_next_traces
        for trace in all_module_traces:
            if trace.status == "succeeded" and trace.task_id:
                trace.evidence_count = dedup_count_by_task.get(trace.task_id, 0)

        traced_sources = {t.module_name for t in all_module_traces}
        final_skipped_traces: list[ModuleExecutionTrace] = []
        for src in _ALL_SOURCES:
            if src in traced_sources:
                continue
            if plan.bypass_sources:
                reason = "Bypassed for trivial greeting"
            elif src == "web" and not state["web_search_enabled"]:
                reason = "Web search disabled by user toggle"
            elif src == "sql" and not state.get("has_datasets", False):
                reason = "No completed CSV datasets in conversation"
            elif src == "document" and not state.get("has_documents", False):
                reason = "No completed documents in conversation"
            else:
                reason = "Not selected by planner"
            final_skipped_traces.append(
                ModuleExecutionTrace(
                    module_name=src,
                    task_id=None,
                    wave_index=None,
                    status="skipped",
                    skip_reason=reason,
                )
            )

        all_traces_combined = all_module_traces + final_skipped_traces
        all_wave_traces = list(state.get("wave_traces", [])) + new_wave_traces
        completed_at = datetime.now(timezone.utc)
        run_t0 = state.get("run_t0")
        timings = dict(state.get("timings", {}))
        exec_ms = round(sum(w.duration_ms for w in all_wave_traces), 2)
        timings["execution_ms"] = exec_ms

        exec_trace = ExecutionTrace(
            run_id=state["run_id"],
            conversation_id=state["conversation_id"],
            overall_status=final_status,  # type: ignore[arg-type]
            started_at=state.get("run_started_at", completed_at),
            completed_at=completed_at,
            total_duration_ms=(
                round((time.perf_counter() - run_t0) * 1000, 2)
                if run_t0 is not None
                else 0.0
            ),
            planner_duration_ms=float(timings.get("planner_ms", 0.0)),
            execution_duration_ms=exec_ms,
            waves=all_wave_traces,
            modules=all_traces_combined,
            total_evidence_count=len(collection.envelopes),
            preserved_evidence_on_partial_failure=(
                collection.partial_failure and len(collection.envelopes) > 0
            ),
        )
        timings["trace"] = exec_trace.model_dump(mode="json")

        db = state["db"]
        await persist_evidence_envelopes(db, collection.envelopes)

        chart_id = None
        chart_spec_dict = None
        try:
            chart_spec = build_chart_spec_from_evidence(
                user_question=state["user_question"],
                collection=collection,
                plan_hint=plan.chart,
            )
            if chart_spec is not None:
                artifact = await create_chart_artifact(
                    db=db, conversation_id=state["conversation_id"], spec=chart_spec
                )
                chart_id = artifact.id
                chart_spec_dict = artifact.specification
        except Exception:
            chart_id = None
            chart_spec_dict = None

        return {
            "wave_traces": new_wave_traces,
            "module_traces": skipped_next_traces + final_skipped_traces,
            "current_wave_index": next_wave_idx,
            "evidence_collection": collection,
            "execution_trace": exec_trace,
            "timings": timings,
            "status": final_status,
            "chart_id": chart_id,
            "chart_spec_dict": chart_spec_dict,
        }

    def _route_after_collect(self, state: OrchestratorState) -> Any:
        waves = state.get("waves", [])
        wave_idx = state.get("current_wave_index", 0)
        if state.get("evidence_collection") is None and wave_idx < len(waves):
            failed_ids = {
                r.task_id for r in state.get("module_results", []) if r.status == "failed"
            }
            runnable = [
                t
                for t in waves[wave_idx]
                if not any(d in failed_ids for d in t.depends_on)
            ]
            if runnable:
                return [
                    Send(
                        self._node_for_source(task.source),
                        {
                            **state,
                            "current_task": task,
                            "current_wave_index": wave_idx,
                        },
                    )
                    for task in runnable
                ]
        return "answer_generation"

    async def _node_answer_generation(self, state: OrchestratorState) -> dict[str, Any]:
        run_out = OrchestratorRunOutput(
            run_id=state["run_id"],
            conversation_id=state["conversation_id"],
            status=state["status"],  # type: ignore[arg-type]
            plan=state["plan"],
            evidence_collection=state["evidence_collection"],
            execution_trace=state["execution_trace"],
            timings=state.get("timings", {}),
            model_call_count=state.get("model_call_count", 0),
        )
        draft, draft_usage = await AnswerGenerator(self._llm).generate(
            user_question=state["user_question"],
            run_output=run_out,
            conversation_context=state.get("conversation_context", {}),
            chart_id=state.get("chart_id"),
        )
        return {"answer_draft": draft, "draft_usage": draft_usage}

    async def _node_output_validation(self, state: OrchestratorState) -> dict[str, Any]:
        validated_answer, hydrated_citations = await validate_and_hydrate_citations(
            db=state["db"],
            draft=state["answer_draft"],
            collection=state["evidence_collection"],
            conversation_id=state["conversation_id"],
            run_id=state["run_id"],
        )
        return {
            "validated_answer": validated_answer,
            "hydrated_citations": hydrated_citations,
        }

    async def run_turn(
        self,
        db: AsyncSession,
        conversation_id: UUID,
        user_id: UUID,
        user_question: str,
        web_search_enabled: bool,
        conversation_context: dict[str, Any] | None = None,
        selected_file_version_ids: list[UUID] | None = None,
        verify_ownership: bool = True,
        commit_run: bool = True,
    ) -> dict[str, Any]:
        if verify_ownership:
            await get_owned_conversation(db, conversation_id, user_id)

        ver_stmt = (
            select(FileVersion.id)
            .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
            .where(
                ConversationFile.conversation_id == conversation_id,
                FileVersion.ingestion_status == "COMPLETED",
            )
        )
        if selected_file_version_ids is not None:
            ver_stmt = (
                ver_stmt.where(FileVersion.id.in_(selected_file_version_ids))
                if selected_file_version_ids
                else ver_stmt.where(FileVersion.id.is_(None))
            )
        else:
            ver_stmt = ver_stmt.where(ConversationFile.current_version_id == FileVersion.id)
        permitted_version_ids = list((await db.execute(ver_stmt)).scalars().all())

        ds_count = len(
            (
                await db.execute(
                    select(Dataset.id).where(
                        Dataset.conversation_id == conversation_id,
                        Dataset.ingestion_status == "COMPLETED",
                    )
                )
            ).all()
        )

        run_id = uuid4()
        run_started_at = datetime.now(timezone.utc)
        run_row = AgentRun(
            id=run_id,
            conversation_id=conversation_id,
            status="CREATED",
            created_at=run_started_at,
        )
        db.add(run_row)
        await db.flush()

        final_state = await self._graph.ainvoke(
            {
                "db": db,
                "run_id": run_id,
                "conversation_id": conversation_id,
                "user_id": user_id,
                "user_question": user_question,
                "web_search_enabled": web_search_enabled,
                "permitted_file_version_ids": permitted_version_ids,
                "has_datasets": ds_count > 0,
                "has_documents": len(permitted_version_ids) > ds_count,
                "conversation_context": conversation_context or {},
                "run_started_at": run_started_at,
                "run_t0": time.perf_counter(),
                "timings": {},
                "module_results": [],
                "wave_traces": [],
                "module_traces": [],
                "model_call_count": 0,
                "status": "CREATED",
            }
        )

        plan: ExecutionPlan = final_state["plan"]
        collection: EvidenceCollectionResult = final_state["evidence_collection"]
        exec_trace: ExecutionTrace = final_state["execution_trace"]
        final_status: str = final_state["status"]
        timings: dict[str, Any] = final_state.get("timings", {})
        model_calls: int = final_state.get("model_call_count", 0)

        run_row.status = final_status
        run_row.planner_decision = plan.model_dump(mode="json")
        run_row.timings = timings
        run_row.model_call_count = model_calls
        if collection.failed_tasks:
            run_row.error_summary = "; ".join(
                f"{ft['source_type']}({ft['task_id']}): {ft['error']}"
                for ft in collection.failed_tasks
            )
        run_row.completed_at = exec_trace.completed_at
        if commit_run:
            await db.commit()
        else:
            await db.flush()

        run_out = OrchestratorRunOutput(
            run_id=run_id,
            conversation_id=conversation_id,
            status=final_status,  # type: ignore[arg-type]
            plan=plan,
            evidence_collection=collection,
            execution_trace=exec_trace,
            timings=timings,
            model_call_count=model_calls,
        )
        return {
            "run_out": run_out,
            "chart_id": final_state.get("chart_id"),
            "chart_spec_dict": final_state.get("chart_spec_dict"),
            "validated_answer": final_state["validated_answer"],
            "hydrated_citations": final_state["hydrated_citations"],
            "draft_usage": final_state.get(
                "draft_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            ),
        }


_ORCHESTRATOR_CACHE: dict[tuple[int, str, str, str, str], tuple[LangGraphOrchestrator, GeminiLLMClient]] = {}


def build_orchestrator(
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[LangGraphOrchestrator, GeminiLLMClient]:
    key = (
        id(session_factory),
        settings.gemini_model,
        settings.decision_model,
        settings.use_decision_planner,
        settings.embedding_model,
        settings.gemini_api_key,
        settings.restricted_sql_database_url,
    )
    cached = _ORCHESTRATOR_CACHE.get(key)
    if cached is not None:
        return cached

    llm = GeminiLLMClient.from_settings(settings)
    decision_client = (
        GeminiDecisionClient.from_settings(settings)
        if settings.use_decision_planner
        else None
    )
    embeddings = GeminiEmbeddingProvider.from_settings(settings)
    executor = RestrictedSQLExecutor.from_settings(settings)
    orchestrator = LangGraphOrchestrator(
        sql_agent=SQLAgent(llm_client=llm, session_factory=session_factory, executor=executor),
        rag_agent=RAGAgent(session_factory=session_factory, embedding_provider=embeddings, llm_client=llm),
        web_agent=WebAgent(llm_client=llm),
        planner_llm=GeminiPlannerLLM(llm_client=llm, decision_client=decision_client),
        llm_client=llm,
    )
    _ORCHESTRATOR_CACHE[key] = (orchestrator, llm)
    return orchestrator, llm


async def process_user_message(
    db: AsyncSession,
    conversation: Conversation,
    user_id: UUID,
    payload: ChatMessageCreate,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    background_tasks: BackgroundTasks | None = None,
) -> ChatTurnResponse:
    """Complete chat turn: persist user msg -> orchestrate -> chart -> synthesis -> citations."""
    effective_web = (
        payload.web_search_enabled
        if payload.web_search_enabled is not None
        else conversation.web_search_enabled
    )

    user_msg = Message(
        conversation_id=conversation.id,
        role="user",
        content=payload.content.strip(),
        status="completed",
        metadata_json={"web_search_enabled": effective_web},
    )
    db.add(user_msg)
    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(user_msg)

    bounded_context = await load_bounded_context(db, conversation)
    orchestrator, llm = build_orchestrator(settings, session_factory)

    usage_acc, usage_tok = start_turn_usage_tracker()
    turn_t0 = time.perf_counter()
    try:
        with ls_trace(
            name="chat_turn",
            run_type="chain",
            inputs={
                "conversation_id": str(conversation.id),
                "question": user_msg.content,
                "web_search_enabled": effective_web,
            },
            metadata={
                "session_id": str(conversation.id),
                "conversation_id": str(conversation.id),
                "user_id": str(user_id),
            },
        ) as ls_turn:
            turn_res = await orchestrator.run_turn(
                db=db,
                conversation_id=conversation.id,
                user_id=user_id,
                user_question=user_msg.content,
                web_search_enabled=effective_web,
                conversation_context=bounded_context,
                selected_file_version_ids=payload.selected_file_version_ids,
                verify_ownership=False,
                commit_run=False,
            )
            run_out = turn_res["run_out"]
            chart_id = turn_res["chart_id"]
            chart_spec_dict = turn_res["chart_spec_dict"]
            validated_answer = turn_res["validated_answer"]
            hydrated_citations = turn_res["hydrated_citations"]
            draft_usage = turn_res["draft_usage"]
            usage = (
                {
                    "prompt_tokens": usage_acc["prompt_tokens"],
                    "completion_tokens": usage_acc["completion_tokens"],
                    "total_tokens": usage_acc["total_tokens"],
                    "llm_calls": usage_acc["llm_calls"],
                }
                if usage_acc["llm_calls"] > 0
                else draft_usage
            )
            ls_turn.set(
                outputs={
                    "run_id": str(run_out.run_id),
                    "status": run_out.status,
                    "intent": run_out.plan.intent,
                    "duration_ms": round((time.perf_counter() - turn_t0) * 1000, 2),
                    "evidence_count": len(run_out.evidence_collection.envelopes),
                    "failed_tasks": run_out.evidence_collection.failed_tasks,
                    "citations": [c.evidence_id for c in hydrated_citations],
                    "chart_id": str(chart_id) if chart_id else None,
                    "token_usage": usage,
                }
            )
    finally:
        stop_turn_usage_tracker(usage_tok)

    assistant_msg = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=validated_answer,
        status="completed",
        metadata_json={
            "run_id": str(run_out.run_id),
            "web_search_enabled": effective_web,
            "citations": [c.model_dump(mode="json") for c in hydrated_citations],
            "chart_id": str(chart_id) if chart_id else None,
            "execution_trace": run_out.execution_trace.model_dump(mode="json"),
            "token_usage": usage,
        },
    )
    db.add(assistant_msg)
    await db.flush()

    await db.execute(
        update(Evidence)
        .where(Evidence.run_id == run_out.run_id)
        .values(message_id=assistant_msg.id)
    )
    if chart_id is not None:
        await db.execute(
            update(ChartArtifact)
            .where(ChartArtifact.id == chart_id)
            .values(message_id=assistant_msg.id)
        )
    await db.execute(
        update(AgentRun)
        .where(AgentRun.id == run_out.run_id)
        .values(
            message_id=assistant_msg.id,
            status=(
                "PARTIAL_SUCCESS"
                if run_out.evidence_collection.partial_failure
                else "COMPLETED"
            ),
            token_usage=usage,
        )
    )
    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(assistant_msg)

    if background_tasks is not None:
        background_tasks.add_task(
            maybe_update_summary_in_background,
            conversation.id,
            settings,
            session_factory,
        )
    else:
        await maybe_update_summary(db, conversation, llm)

    return ChatTurnResponse(
        user_message=MessageOut.model_validate(user_msg),
        assistant_message=MessageOut.model_validate(assistant_msg),
        citations=hydrated_citations,
        chart=chart_spec_dict,
        execution_trace=run_out.execution_trace,
        web_search_enabled=effective_web,
        run_id=run_out.run_id,
    )
