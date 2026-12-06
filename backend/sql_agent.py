import json
import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, TypedDict
from uuid import UUID, uuid4

import sqlglot
from langgraph.graph import END, START, StateGraph
from langsmith.run_helpers import trace as ls_trace
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlglot import exp

from citations import GeminiLLMClient
from database import (
    Settings,
    get_owned_conversation,
    get_restricted_session_factory,
)
from models import (
    ConversationFile,
    Dataset,
    DatasetColumn,
    DatasetRelationship,
    FileVersion,
    ModuleExecutionResult,
    ModuleInput,
    RawModuleEvidence,
    SchemaColumn,
    SchemaContext,
    SchemaRelationship,
    SchemaTable,
)

# =============================================================================
# Schema Registry
# =============================================================================


async def get_conversation_schema(
    db: AsyncSession,
    conversation_id: UUID,
    user_id: UUID,
    selected_file_version_ids: list[UUID] | None = None,
    verify_ownership: bool = True,
) -> SchemaContext:
    """Return authorized COMPLETED datasets, columns, and join relationships."""
    if verify_ownership:
        await get_owned_conversation(db, conversation_id, user_id)

    stmt = (
        select(Dataset, ConversationFile.original_filename)
        .join(FileVersion, Dataset.file_version_id == FileVersion.id)
        .join(ConversationFile, FileVersion.conversation_file_id == ConversationFile.id)
        .where(
            Dataset.conversation_id == conversation_id,
            Dataset.ingestion_status == "COMPLETED",
            FileVersion.ingestion_status == "COMPLETED",
        )
    )
    if selected_file_version_ids is not None:
        if not selected_file_version_ids:
            return SchemaContext(
                conversation_id=conversation_id,
                datasets=[],
                confirmed_relationships=[],
                suggested_relationships=[],
            )
        stmt = stmt.where(FileVersion.id.in_(selected_file_version_ids))
    else:
        stmt = stmt.where(ConversationFile.current_version_id == FileVersion.id)

    ds_rows = (await db.execute(stmt.order_by(Dataset.created_at.asc()))).all()
    if not ds_rows:
        return SchemaContext(
            conversation_id=conversation_id,
            datasets=[],
            confirmed_relationships=[],
            suggested_relationships=[],
        )

    dataset_ids = [ds.id for ds, _ in ds_rows]
    cols_res = await db.execute(
        select(DatasetColumn)
        .where(DatasetColumn.dataset_id.in_(dataset_ids))
        .order_by(DatasetColumn.dataset_id, DatasetColumn.ordinal_position)
    )
    cols_by_ds: dict[UUID, list[DatasetColumn]] = {did: [] for did in dataset_ids}
    col_by_id: dict[UUID, DatasetColumn] = {}
    for col in cols_res.scalars().all():
        if col.physical_name == "conversation_id":
            continue
        cols_by_ds[col.dataset_id].append(col)
        col_by_id[col.id] = col

    table_name_by_ds: dict[UUID, str] = {}
    schema_tables: list[SchemaTable] = []
    for ds, orig_filename in ds_rows:
        qualified = f"{ds.physical_schema}.{ds.physical_table}"
        table_name_by_ds[ds.id] = qualified
        schema_tables.append(
            SchemaTable(
                dataset_id=ds.id,
                file_version_id=ds.file_version_id,
                source_file=orig_filename,
                table=qualified,
                row_count=ds.row_count,
                columns=[
                    SchemaColumn(
                        original_name=c.original_name,
                        physical_name=c.physical_name,
                        postgres_type=c.postgres_type,
                        semantic_type=c.semantic_type,
                        description=c.description,
                        nullable=c.nullable,
                        distinct_count=c.distinct_count,
                        sample_values=c.sample_values or [],
                    )
                    for c in cols_by_ds[ds.id]
                ],
            )
        )

    rels_res = await db.execute(
        select(DatasetRelationship).where(
            DatasetRelationship.conversation_id == conversation_id,
            DatasetRelationship.source_dataset_id.in_(dataset_ids),
            DatasetRelationship.target_dataset_id.in_(dataset_ids),
        )
    )
    confirmed: list[SchemaRelationship] = []
    suggested: list[SchemaRelationship] = []
    for rel in rels_res.scalars().all():
        if rel.status == "rejected":
            continue
        src_col = col_by_id.get(rel.source_column_id)
        tgt_col = col_by_id.get(rel.target_column_id)
        if src_col is None or tgt_col is None:
            continue
        item = SchemaRelationship(
            relationship_id=rel.id,
            source_table=table_name_by_ds[rel.source_dataset_id],
            source_column=src_col.physical_name,
            target_table=table_name_by_ds[rel.target_dataset_id],
            target_column=tgt_col.physical_name,
            relationship_type=rel.relationship_type,
            confidence=float(rel.confidence) if rel.confidence is not None else None,
            status="confirmed",
        )
        confirmed.append(item)

    return SchemaContext(
        conversation_id=conversation_id,
        datasets=schema_tables,
        confirmed_relationships=confirmed,
        suggested_relationships=suggested,
    )


# =============================================================================
# SQLGlot AST Validator
# =============================================================================

_DISALLOWED_SCHEMAS = {"pg_catalog", "information_schema", "public", "pg_temp", "pg_toast"}
_DISALLOWED_NODE_TYPES: tuple[type[exp.Expr], ...] = tuple(
    cls
    for cls in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Create", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Drop", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Command", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Set", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Lock", None),
        getattr(exp, "Into", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Use", None),
        getattr(exp, "Explain", None),
        getattr(exp, "Execute", None),
        getattr(exp, "Prepare", None),
    )
    if cls is not None
)
_ALLOWED_SQL_FUNCTIONS = {
    "sum", "count", "avg", "min", "max", "array_agg", "string_agg", "group_concat",
    "row_number", "rank", "dense_rank", "lag", "lead",
    "round", "abs", "ceil", "ceiling", "floor", "mod", "power", "pow", "sqrt",
    "greatest", "least", "coalesce", "nullif", "cast", "try_cast", "case", "if",
    "lower", "upper", "trim", "ltrim", "rtrim", "length", "char_length",
    "substr", "substring", "split_part", "replace", "concat", "concat_ws", "left", "right",
    "extract", "date_trunc", "timestamp_trunc", "date_part", "date_diff", "to_char",
    "to_date", "str_to_date", "time_to_str", "year", "month", "day", "quarter", "age",
    "current_date", "current_timestamp", "now", "interval", "date",
}


class SQLValidationError(ValueError):
    """Raised when generated SQL violates safety, schema, or AST rules."""


@dataclass
class ValidatedSQL:
    sql: str
    tables_used: list[str]
    dataset_ids: list[str]
    file_version_ids: list[str]


def validate_postgres_sql(
    sql_text: str,
    schema_ctx: SchemaContext,
    max_length: int = 8000,
    max_joins: int = 8,
    max_rows: int = 1000,
) -> ValidatedSQL:
    raw_sql = (sql_text or "").strip()
    if not raw_sql:
        raise SQLValidationError("SQL query is empty")
    if len(raw_sql) > max_length:
        raise SQLValidationError(f"SQL query exceeds max length ({max_length} chars)")

    try:
        statements = sqlglot.parse(raw_sql, read="postgres")
    except sqlglot.errors.ParseError as exc:
        raise SQLValidationError(f"SQL syntax parse error: {exc}") from exc

    non_empty = [s for s in statements if s is not None]
    if len(non_empty) != 1:
        raise SQLValidationError("Exactly one SQL statement is permitted")

    root = non_empty[0]
    if not isinstance(root, (exp.Select, exp.Union)):
        raise SQLValidationError("Only read-only SELECT / WITH queries are permitted")

    for node in root.walk():
        if isinstance(node, _DISALLOWED_NODE_TYPES):
            raise SQLValidationError(f"Disallowed SQL construct: {type(node).__name__}")
        if isinstance(node, exp.Select):
            if node.args.get("into") is not None:
                raise SQLValidationError("SELECT INTO is not permitted")
            if node.args.get("locks"):
                raise SQLValidationError("Row locking clauses (FOR UPDATE/SHARE) are not permitted")

    allowed_tables: dict[str, set[str]] = {}
    meta_by_table: dict[str, tuple[str, str]] = {}
    all_allowed_columns: set[str] = set()
    for tbl in schema_ctx.datasets:
        fqn = tbl.table.lower()
        cols = {c.physical_name.lower() for c in tbl.columns}
        allowed_tables[fqn] = cols
        meta_by_table[fqn] = (str(tbl.dataset_id), str(tbl.file_version_id))
        all_allowed_columns.update(cols)

    cte_names = {
        cte.alias_or_name.lower() for cte in root.find_all(exp.CTE) if cte.alias_or_name
    }
    select_aliases = {
        a.alias.lower() for a in root.find_all(exp.Alias) if a.alias
    }

    if len(list(root.find_all(exp.Join))) > max_joins:
        raise SQLValidationError(f"Query exceeds maximum joins ({max_joins})")

    alias_to_table: dict[str, str] = {}
    tables_used: list[str] = []
    dataset_ids: list[str] = []
    file_version_ids: list[str] = []

    for tbl_node in root.find_all(exp.Table):
        catalog = (tbl_node.catalog or "").lower()
        schema = (tbl_node.db or "").lower()
        name = (tbl_node.name or "").lower()
        if catalog:
            raise SQLValidationError("Cross-database catalog references are not permitted")
        if schema in _DISALLOWED_SCHEMAS:
            raise SQLValidationError(f"Access to schema '{schema}' is not permitted")

        if not schema and name in cte_names:
            alias_to_table[(tbl_node.alias_or_name or name).lower()] = f"__cte__.{name}"
            continue

        fqn = f"{schema}.{name}" if schema else f"uploaded_data.{name}"
        if fqn not in allowed_tables:
            raise SQLValidationError(f"Table '{fqn}' is not authorized or does not exist")

        if not schema:
            tbl_node.set("db", exp.to_identifier("uploaded_data"))

        alias_to_table[(tbl_node.alias_or_name or name).lower()] = fqn
        if fqn not in tables_used:
            tables_used.append(fqn)
            ds_id, fv_id = meta_by_table[fqn]
            dataset_ids.append(ds_id)
            file_version_ids.append(fv_id)

    if not tables_used:
        raise SQLValidationError("Query must reference at least one authorized dataset table")

    for col_node in root.find_all(exp.Column):
        col_name = (col_node.name or "").lower()
        if not col_name:
            continue
        if col_name == "conversation_id" and col_name not in all_allowed_columns:
            raise SQLValidationError("Internal column 'conversation_id' cannot be queried")

        tbl_ref = (col_node.table or "").lower()
        if tbl_ref:
            mapped = alias_to_table.get(tbl_ref)
            if mapped and not mapped.startswith("__cte__."):
                if col_name not in allowed_tables[mapped]:
                    raise SQLValidationError(
                        f"Column '{col_name}' does not exist on '{mapped}'"
                    )
        else:
            if col_name not in all_allowed_columns and col_name not in select_aliases:
                raise SQLValidationError(f"Unknown or unauthorized column '{col_name}'")

    for func_node in root.find_all(exp.Func):
        if isinstance(func_node, (exp.Binary, exp.Unary)):
            continue
        fn_name = (
            (func_node.name or "").lower()
            if isinstance(func_node, exp.Anonymous)
            else (func_node.sql_name() or "").lower()
        )
        if fn_name not in _ALLOWED_SQL_FUNCTIONS:
            raise SQLValidationError(
                f"SQL function '{fn_name}' is not in the read-only allowlist"
            )

    rendered = root.sql(dialect="postgres")
    existing_limit = root.args.get("limit") if isinstance(root, exp.Select) else None
    needs_wrap = True
    if existing_limit is not None and isinstance(existing_limit.expression, exp.Literal):
        try:
            lim_val = int(existing_limit.expression.this)
            if 0 < lim_val <= max_rows:
                needs_wrap = False
        except ValueError:
            pass
    if needs_wrap:
        rendered = f"SELECT * FROM ({rendered}) AS _limited_result LIMIT {max_rows}"

    return ValidatedSQL(
        sql=rendered,
        tables_used=tables_used,
        dataset_ids=dataset_ids,
        file_version_ids=file_version_ids,
    )


# =============================================================================
# Restricted Read-Only RLS Execution & SQLAgent
# =============================================================================

_SQL_SYSTEM_PROMPT = """You are a PostgreSQL analytical query generator.
Given the authorized schema context (physical table names, physical column names, original CSV header names, types, sample values, and discovered foreign-key join relationships), generate ONE accurate read-only PostgreSQL SELECT or WITH query to answer the objective.

Rules:
1. Use ONLY the exact physical table names (e.g. uploaded_data.ds_...) and physical column names from the provided schema.
2. Automatic multi-table joins & grain safety:
   - Automatically identify and join all required tables using the foreign-key relationships in `confirmed_relationships` (or matching ID/key columns in the schema if an edge is missing). Never block on manual confirmation; only set `"ambiguous_join": true` if tables are completely unrelated with no valid join key.
   - Prevent duplicate rows and fan-out inflation: ALWAYS aggregate at the right grain before joining sibling child tables (for example, never join `returns` directly into a flat `SUM(...)` over `order_items` without pre-aggregating or using a CTE). Use `COUNT(DISTINCT ...)` when counting parent entities (`orders`, `customers`) across line-item joins (`order_items`).
   - For store/region/customer/product revenue queries, join `orders` -> `order_items` (plus `stores`, `customers`, `products` as needed) on exact foreign keys (`oi.order_id = o.order_id`, `o.store_id = s.store_id`, `o.customer_id = c.customer_id`, `oi.product_id = p.product_id`).
3. Follow-up & context continuity: Treat `objective` as the authoritative scope for this query. Only carry forward customer/store/date filters from `conversation_context` when `objective` explicitly asks for them OR `user_question` clearly refers to an entity from a prior turn (`those customers`, `their purchase values`, `that store`). Never inject filters from an unrelated earlier turn into a standalone question (e.g. `Identify returned products...`).
4. Revenue & status consistency: Whenever calculating revenue, sales, or active purchase value from tables that have a status column (`order_status`), ALWAYS exclude cancelled orders (e.g., `WHERE o.order_status = 'Delivered'` or `LOWER(o.order_status) <> 'cancelled'`) unless the user explicitly asks about cancelled orders. Use the exact net line formula `SUM(oi.quantity * oi.unit_price_inr * (1.0 - oi.discount_pct / 100.0))` when discount columns exist.
5. Distinguish zero from missing data: Whenever computing filtered totals/averages (`SUM`, `AVG`) for a time period, year, city, or filter, ALWAYS ALSO include `COUNT(*) AS matching_row_count` in the SELECT list so missing data (`matching_row_count = 0`) can be distinguished from actual zero revenue (`matching_row_count > 0` summing to 0).
6. Return-policy queries: When analyzing returned items or policy qualification, join `returns`, `order_items`, `orders`, `products`, AND `customers` so `loyalty_tier`, `product_name`, `category`, `order_date`, `return_date`, `(r.return_date - o.order_date) AS days_since_order`, `return_reason`, and `refund_amount_inr` are all returned.
7. Time-series ordering: For monthly or date-based trends, format periods cleanly (e.g. `TO_CHAR(DATE_TRUNC('month', o.order_date), 'YYYY-MM') AS month`) and `ORDER BY month ASC`.
8. Never reference conversation_id, pg_catalog, or information_schema.
9. Use PostgreSQL SQL syntax. Use aggregations (SUM, COUNT, GROUP BY, ORDER BY, LIMIT) where appropriate for exact numerical answers.
10. Do not invent values or perform mental math.
11. Return strict JSON:
{
  "sql": "SELECT ...",
  "explanation": "brief explanation",
  "ambiguous_join": false,
  "clarification_question": null
}"""


@dataclass
class SQLExecutionResult:
    executed_sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool = False


def _json_safe_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, Decimal):
        return int(val) if val == val.to_integral_value() else float(val)
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, UUID):
        return str(val)
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    return val


class RestrictedSQLExecutor:
    """Executes AST-validated SQL using the restricted read-only RLS role."""

    def __init__(
        self,
        restricted_database_url: str,
        statement_timeout_ms: int = 15000,
        max_rows: int = 1000,
        max_serialized_bytes: int = 1_500_000,
    ) -> None:
        self._restricted_url = restricted_database_url
        self._timeout_ms = statement_timeout_ms
        self._max_rows = max_rows
        self._max_serialized_bytes = max_serialized_bytes

    @classmethod
    def from_settings(cls, settings: Settings) -> "RestrictedSQLExecutor":
        return cls(restricted_database_url=settings.restricted_sql_database_url)

    async def execute(
        self, conversation_id: UUID, validated_sql: str
    ) -> SQLExecutionResult:
        session_factory = get_restricted_session_factory(self._restricted_url)
        async with session_factory() as rdb:
            await rdb.execute(text("SET TRANSACTION READ ONLY"))
            await rdb.execute(
                text(f"SET LOCAL statement_timeout = '{int(self._timeout_ms)}'")
            )
            await rdb.execute(
                text("SELECT set_config('app.conversation_id', :cid, true)"),
                {"cid": str(conversation_id)},
            )

            result = await rdb.execute(text(validated_sql))
            columns = list(result.keys())
            raw_rows = result.fetchmany(self._max_rows + 1)
            truncated = len(raw_rows) > self._max_rows
            if truncated:
                raw_rows = raw_rows[: self._max_rows]

            rows = [
                {
                    col: _json_safe_value(val)
                    for col, val in zip(columns, row, strict=True)
                }
                for row in raw_rows
            ]
            if len(json.dumps(rows).encode("utf-8")) > self._max_serialized_bytes:
                raise ValueError(
                    "Query result exceeds maximum serialized size limit; aggregate or filter your query."
                )

            return SQLExecutionResult(
                executed_sql=validated_sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
            )


def _format_schema_prompt(
    task_input: ModuleInput,
    schema_ctx: SchemaContext,
    prior_error: str | None = None,
) -> str:
    ctx = task_input.conversation_context or {}
    compact_context = {
        "summary": ctx.get("summary"),
        "recent_messages": (ctx.get("recent_messages") or [])[-8:],
        "prior_sql_highlights": [
            h for h in (ctx.get("prior_evidence_highlights") or []) if h.get("source_type") == "sql"
        ][:5],
    }
    payload: dict[str, Any] = {
        "objective": task_input.objective,
        "user_question": task_input.user_question,
        "conversation_context": compact_context,
        "schema": schema_ctx.model_dump(mode="json"),
        "prior_evidence_summary": [
            {
                "evidence_id": ev.evidence_id,
                "source_type": ev.source_type,
                "content": ev.content,
            }
            for ev in task_input.prior_evidence
        ],
    }
    if prior_error:
        payload["previous_sql_error_fix_this"] = prior_error
    return json.dumps(payload, default=str)


class SQLSubgraphState(TypedDict, total=False):
    task_input: ModuleInput
    t0: float
    schema_ctx: SchemaContext
    file_ver_by_dataset: dict[str, str]
    source_file_by_table: dict[str, str]
    attempt: int
    model_calls: int
    last_error: str | None
    raw_sql: str
    explanation: str
    result: ModuleExecutionResult


class SQLAgent:
    """Specialized SQL agent: Schema Registry -> LLM SQL -> SQLGlot AST -> Restricted RLS Exec."""

    def __init__(
        self,
        llm_client: GeminiLLMClient,
        session_factory: async_sessionmaker[AsyncSession],
        executor: RestrictedSQLExecutor,
        max_repair_attempts: int = 1,
    ) -> None:
        self._llm = llm_client
        self._session_factory = session_factory
        self._executor = executor
        self._max_repair_attempts = max_repair_attempts
        self._subgraph = self._build_subgraph()

    def _build_subgraph(self) -> Any:
        graph = StateGraph(SQLSubgraphState)
        graph.add_node("load_schema", self._node_load_schema)
        graph.add_node("generate_sql", self._node_generate_sql)
        graph.add_node("validate_and_execute_sql", self._node_validate_and_execute_sql)

        graph.add_edge(START, "load_schema")
        graph.add_conditional_edges(
            "load_schema",
            lambda s: "done" if s.get("result") is not None else "generate",
            {"done": END, "generate": "generate_sql"},
        )
        graph.add_conditional_edges(
            "generate_sql",
            lambda s: "done" if s.get("result") is not None else "execute",
            {"done": END, "execute": "validate_and_execute_sql"},
        )
        graph.add_conditional_edges(
            "validate_and_execute_sql",
            lambda s: "done" if s.get("result") is not None else "repair",
            {"done": END, "repair": "generate_sql"},
        )
        return graph.compile()

    async def _node_load_schema(self, state: SQLSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        t0 = state["t0"]
        async with self._session_factory() as db:
            schema_ctx = await get_conversation_schema(
                db=db,
                conversation_id=task_input.conversation_id,
                user_id=task_input.user_id,
                selected_file_version_ids=task_input.permitted_file_version_ids or None,
                verify_ownership=False,
            )

        if not schema_ctx.datasets:
            return {
                "result": ModuleExecutionResult(
                    task_id=task_input.task_id,
                    source_type="sql",
                    status="failed",
                    error="No completed CSV datasets are available in this conversation.",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                )
            }

        return {
            "schema_ctx": schema_ctx,
            "file_ver_by_dataset": {
                str(t.dataset_id): str(t.file_version_id) for t in schema_ctx.datasets
            },
            "source_file_by_table": {
                t.table.lower(): t.source_file for t in schema_ctx.datasets
            },
            "attempt": 0,
            "model_calls": 0,
            "last_error": None,
        }

    async def _node_generate_sql(self, state: SQLSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        t0 = state["t0"]
        model_calls = state.get("model_calls", 0)
        prompt = _format_schema_prompt(
            task_input, state["schema_ctx"], prior_error=state.get("last_error")
        )
        try:
            generated, _ = await self._llm.generate_json(_SQL_SYSTEM_PROMPT, prompt)
            model_calls += 1
        except Exception as exc:
            return {
                "model_calls": model_calls,
                "result": ModuleExecutionResult(
                    task_id=task_input.task_id,
                    source_type="sql",
                    status="failed",
                    error=f"SQL generation failed: {exc}",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    model_calls=model_calls,
                ),
            }

        if generated.get("ambiguous_join"):
            clarification = (
                generated.get("clarification_question")
                or "Table join relationship is ambiguous or unconfirmed; please confirm the join relationship."
            )
            return {
                "model_calls": model_calls,
                "result": ModuleExecutionResult(
                    task_id=task_input.task_id,
                    source_type="sql",
                    status="failed",
                    error=f"Ambiguous or unconfirmed table relationship: {clarification}",
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    model_calls=model_calls,
                    metadata={"ambiguous_join": True},
                ),
            }

        return {
            "model_calls": model_calls,
            "raw_sql": str(generated.get("sql") or "").strip(),
            "explanation": str(generated.get("explanation") or "").strip(),
        }

    async def _node_validate_and_execute_sql(
        self, state: SQLSubgraphState
    ) -> dict[str, Any]:
        task_input = state["task_input"]
        t0 = state["t0"]
        schema_ctx = state["schema_ctx"]
        file_ver_by_dataset = state["file_ver_by_dataset"]
        source_file_by_table = state["source_file_by_table"]
        attempt = state.get("attempt", 0)
        model_calls = state.get("model_calls", 0)
        raw_sql = state.get("raw_sql", "")
        explanation = state.get("explanation", "")

        try:
            with ls_trace(
                name="sql_validate_and_execute",
                run_type="tool",
                inputs={
                    "attempt": attempt,
                    "raw_sql": raw_sql[:1500],
                    "available_tables": [t.table for t in schema_ctx.datasets],
                },
            ) as ls_sql:
                validated = validate_postgres_sql(raw_sql, schema_ctx)
                exec_res = await self._executor.execute(
                    conversation_id=task_input.conversation_id,
                    validated_sql=validated.sql,
                )
                ls_sql.set(
                    outputs={
                        "executed_sql": exec_res.executed_sql,
                        "tables_used": validated.tables_used,
                        "row_count": exec_res.row_count,
                        "columns": exec_res.columns,
                        "truncated": exec_res.truncated,
                    }
                )
            return {
                "result": ModuleExecutionResult(
                    task_id=task_input.task_id,
                    source_type="sql",
                    status="succeeded",
                    items=[
                        RawModuleEvidence(
                            source_type="sql",
                            source_reference={
                                "dataset_ids": validated.dataset_ids,
                                "file_version_ids": [
                                    file_ver_by_dataset[did]
                                    for did in validated.dataset_ids
                                    if did in file_ver_by_dataset
                                ],
                                "tables": validated.tables_used,
                                "source_files": [
                                    source_file_by_table[t]
                                    for t in validated.tables_used
                                    if t in source_file_by_table
                                ],
                                "query_id": f"q_{uuid4().hex[:12]}",
                            },
                            content={
                                "executed_sql": exec_res.executed_sql,
                                "explanation": explanation,
                                "columns": exec_res.columns,
                                "rows": exec_res.rows,
                                "row_count": exec_res.row_count,
                                "truncated": exec_res.truncated,
                            },
                        )
                    ],
                    duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                    retry_count=attempt,
                    model_calls=model_calls,
                )
            }
        except (SQLValidationError, Exception) as exc:
            last_error = str(exc)
            if attempt >= self._max_repair_attempts:
                return {
                    "result": ModuleExecutionResult(
                        task_id=task_input.task_id,
                        source_type="sql",
                        status="failed",
                        error=f"SQL validation/execution failed: {last_error}",
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                        retry_count=attempt,
                        model_calls=model_calls,
                    )
                }
            return {"attempt": attempt + 1, "last_error": last_error}

    async def run(self, task_input: ModuleInput) -> ModuleExecutionResult:
        t0 = time.perf_counter()
        final_state = await self._subgraph.ainvoke(
            {"task_input": task_input, "t0": t0},
            config={"run_name": "sql_subagent"},
        )
        res = final_state.get("result")
        if res is not None:
            return res
        return ModuleExecutionResult(
            task_id=task_input.task_id,
            source_type="sql",
            status="failed",
            error="SQL execution exhausted retries",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            model_calls=final_state.get("model_calls", 0),
        )
