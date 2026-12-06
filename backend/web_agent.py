import asyncio
import ipaddress
import socket
import time
from datetime import datetime, timezone
from typing import Any, TypedDict
from urllib.parse import urljoin, urlparse

import httpx
from ddgs import DDGS
from langgraph.graph import END, START, StateGraph
from langsmith.run_helpers import trace as ls_trace
from lxml import html as lxml_html

from citations import GeminiLLMClient
from models import ModuleExecutionResult, ModuleInput, RawModuleEvidence

_QUERY_SYSTEM_PROMPT = (
    "Formulate a concise web search query for the user's objective. "
    'Return JSON: {"search_query": "..."}'
)


class UnsafeURLError(ValueError):
    """Raised when a URL fails SSRF / private network validation."""


def _is_public_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def validate_safe_public_url(
    url: str,
    resolver: Any = socket.getaddrinfo,
) -> str:
    """Validate HTTP(S) URL and confirm every resolved IP is public (SSRF protection)."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsafeURLError(f"Disallowed URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise UnsafeURLError("URL missing hostname")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".localhost")
    ):
        raise UnsafeURLError(f"Blocked internal hostname: {host}")

    try:
        if not _is_public_ip(host):
            raise UnsafeURLError(f"Blocked non-public IP address: {host}")
        return parsed.geturl()
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = resolver(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise UnsafeURLError(f"DNS resolution failed for {host}") from exc

    if not infos:
        raise UnsafeURLError(f"No IP addresses resolved for {host}")
    for info in infos:
        ip_clean = info[4][0].split("%", 1)[0]
        if not _is_public_ip(ip_clean):
            raise UnsafeURLError(f"Blocked resolved non-public IP {ip_clean} for {host}")
    return parsed.geturl()


def _extract_visible_text(raw_html: str, max_chars: int = 3500) -> str:
    if not raw_html.strip():
        return ""
    try:
        doc = lxml_html.fromstring(raw_html)
        for bad in doc.xpath("//script|//style|//noscript|//svg"):
            bad.drop_tree()
        return " ".join(doc.text_content().split())[:max_chars]
    except Exception:
        return " ".join(raw_html.split())[:max_chars]


async def safe_fetch_url(
    url: str,
    timeout_seconds: float = 8.0,
    max_bytes: int = 500_000,
    max_redirects: int = 3,
) -> str:
    current_url = validate_safe_public_url(url)
    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            resp = await client.get(
                current_url,
                headers={"User-Agent": "MultiSourceAssistant/1.0"},
            )
            if resp.status_code in {301, 302, 303, 307, 308}:
                loc = resp.headers.get("location")
                if not loc:
                    raise UnsafeURLError("Redirect missing Location header")
                current_url = validate_safe_public_url(urljoin(current_url, loc))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code} fetching {current_url}")
            raw_bytes = resp.content[:max_bytes]
            content_type = (resp.headers.get("content-type") or "").lower()
            text_body = raw_bytes.decode("utf-8", errors="replace")
            if "html" in content_type or "<html" in text_body[:500].lower():
                return _extract_visible_text(text_body)
            return " ".join(text_body.split())[:3500]
    raise UnsafeURLError("Exceeded maximum safe redirects")


async def _duckduckgo_search(query: str, max_results: int = 4) -> list[dict[str, str]]:
    def _run_sync() -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        with DDGS(timeout=6) as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": str(item.get("title") or ""),
                        "url": str(item.get("href") or item.get("link") or ""),
                        "snippet": str(item.get("body") or item.get("snippet") or ""),
                    }
                )
        return results

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            res = await asyncio.to_thread(_run_sync)
            if res or attempt == 1:
                return res
        except Exception as exc:
            last_exc = exc
        await asyncio.sleep(0.3)
    if last_exc is not None:
        raise last_exc
    return []


class WebSubgraphState(TypedDict, total=False):
    task_input: ModuleInput
    t0: float
    search_query: str
    model_calls: int
    result: ModuleExecutionResult


class WebAgent:
    """Specialized Web search agent with SSRF-safe public URL fetching."""

    def __init__(
        self,
        llm_client: GeminiLLMClient | None = None,
        max_results: int = 4,
        fetch_pages: bool = True,
    ) -> None:
        self._llm = llm_client
        self._max_results = max_results
        self._fetch_pages = fetch_pages
        self._subgraph = self._build_subgraph()

    def _build_subgraph(self) -> Any:
        graph = StateGraph(WebSubgraphState)
        graph.add_node("formulate_query", self._node_formulate_query)
        graph.add_node("search_and_fetch", self._node_search_and_fetch)
        graph.add_edge(START, "formulate_query")
        graph.add_edge("formulate_query", "search_and_fetch")
        graph.add_edge("search_and_fetch", END)
        return graph.compile()

    async def _node_formulate_query(self, state: WebSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        search_query = task_input.objective.strip() or task_input.user_question.strip()
        model_calls = 0

        if self._llm is not None and (
            len(search_query.split()) > 12
            or any(
                p in search_query.lower().split()
                for p in ("their", "those", "that", "it", "them")
            )
        ):
            try:
                ctx = task_input.conversation_context or {}
                q_prompt = (
                    f"Objective: {search_query}\n"
                    f"Recent context: {(ctx.get('recent_messages') or [])[-4:]}"
                )
                q_json, _ = await self._llm.generate_json(
                    _QUERY_SYSTEM_PROMPT, q_prompt
                )
                model_calls += 1
                candidate = str(q_json.get("search_query") or "").strip()
                if candidate:
                    search_query = candidate
            except Exception:
                pass

        return {"search_query": search_query, "model_calls": model_calls}

    async def _node_search_and_fetch(self, state: WebSubgraphState) -> dict[str, Any]:
        task_input = state["task_input"]
        t0 = state["t0"]
        search_query = state["search_query"]
        model_calls = state.get("model_calls", 0)

        with ls_trace(
            name="web_search_and_fetch",
            run_type="tool",
            inputs={"search_query": search_query, "max_results": self._max_results},
        ) as ls_web:
            try:
                hits = await _duckduckgo_search(
                    search_query, max_results=self._max_results
                )
            except Exception as exc:
                ls_web.end(error=str(exc))
                return {
                    "result": ModuleExecutionResult(
                        task_id=task_input.task_id,
                        source_type="web",
                        status="failed",
                        error=f"Web search failed: {exc}",
                        duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                        model_calls=model_calls,
                    )
                }

            candidates: list[tuple[dict[str, str], str]] = []
            for hit in hits:
                raw_url = hit.get("url", "").strip()
                if not raw_url:
                    continue
                try:
                    safe_url = validate_safe_public_url(raw_url)
                    candidates.append((hit, safe_url))
                except UnsafeURLError:
                    continue

            def _authority_rank(item: tuple[dict[str, str], str]) -> int:
                host = (urlparse(item[1]).hostname or "").lower()
                if host.endswith((".gov", ".gov.in", ".edu", ".org")):
                    return 0
                if host.startswith(("docs.", "support.", "help.")):
                    return 1
                return 2

            candidates.sort(key=_authority_rank)

            fetched_pages: list[Any] = []
            if self._fetch_pages and candidates:
                fetched_pages = await asyncio.gather(
                    *(
                        safe_fetch_url(safe_url, timeout_seconds=4.0)
                        for _, safe_url in candidates
                    ),
                    return_exceptions=True,
                )

            items: list[RawModuleEvidence] = []
            now_iso = datetime.now(timezone.utc).isoformat()
            for idx, (hit, safe_url) in enumerate(candidates):
                snippet = hit.get("snippet", "").strip()
                extracted_text = snippet
                if self._fetch_pages and idx < len(fetched_pages):
                    fetched = fetched_pages[idx]
                    if isinstance(fetched, str) and fetched:
                        extracted_text = (
                            f"{snippet}\n\n{fetched}".strip() if snippet else fetched
                        )

                if not extracted_text:
                    continue

                items.append(
                    RawModuleEvidence(
                        source_type="web",
                        source_reference={
                            "url": safe_url,
                            "title": hit.get("title", "").strip() or safe_url,
                            "retrieved_at": now_iso,
                            "published_at": None,
                        },
                        content={"text": extracted_text},
                    )
                )

            ls_web.set(
                outputs={
                    "raw_hit_count": len(hits),
                    "safe_candidate_count": len(candidates),
                    "evidence_count": len(items),
                    "urls": [safe_url for _, safe_url in candidates],
                }
            )

        return {
            "result": ModuleExecutionResult(
                task_id=task_input.task_id,
                source_type="web",
                status="succeeded",
                items=items,
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                model_calls=model_calls,
            )
        }

    async def run(self, task_input: ModuleInput) -> ModuleExecutionResult:
        t0 = time.perf_counter()
        final_state = await self._subgraph.ainvoke(
            {"task_input": task_input, "t0": t0},
            config={"run_name": "web_subagent"},
        )
        return final_state["result"]
