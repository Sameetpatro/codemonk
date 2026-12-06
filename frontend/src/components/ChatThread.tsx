import { FormEvent, KeyboardEvent, memo, useEffect, useId, useRef, useState } from "react";
import {
  Bot,
  ChevronDown,
  ChevronUp,
  Database,
  ExternalLink,
  FileText,
  Globe,
  Loader2,
  Send,
  User as UserIcon,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChartSpec, HydratedCitation, MessageOut } from "../api";
import { ChartRenderer } from "./ChartRenderer";

interface ChatThreadProps {
  messages: MessageOut[];
  chartsById: Record<string, ChartSpec>;
  webSearchEnabled: boolean;
  sending: boolean;
  hasPendingFiles: boolean;
  fileCount: number;
  loadingSample: boolean;
  error: string | null;
  onToggleWebSearch: (next: boolean) => void;
  onSendMessage: (content: string) => Promise<void>;
  onLoadSampleData: () => Promise<void>;
}

function isSafeHttpUrl(url: unknown): url is string {
  if (typeof url !== "string") return false;
  try {
    const parsed = new URL(url, window.location.origin);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function MarkdownContent({ content }: { content: string }) {
  return (
    <div className="space-y-3 text-sm leading-relaxed text-slate-800">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => (
            <h3 className="mt-3 text-base font-bold text-slate-900">{children}</h3>
          ),
          h2: ({ children }) => (
            <h4 className="mt-3 text-sm font-bold text-slate-900">{children}</h4>
          ),
          h3: ({ children }) => (
            <h5 className="mt-2 text-sm font-semibold text-slate-900">{children}</h5>
          ),
          p: ({ children }) => <p className="whitespace-pre-wrap">{children}</p>,
          ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5">{children}</ol>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-4 border-slate-300 pl-3 italic text-slate-600">
              {children}
            </blockquote>
          ),
          a: ({ href, children }) =>
            isSafeHttpUrl(href) ? (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="font-medium text-blue-600 underline hover:text-blue-800"
              >
                {children}
              </a>
            ) : (
              <span className="text-slate-600">{children}</span>
            ),
          table: ({ children }) => (
            <div
              tabIndex={0}
              role="region"
              aria-label="Formatted response table"
              className="table-wrapper my-2 bg-white"
            >
              <table>{children}</table>
            </div>
          ),
          pre: ({ children }) => (
            <pre className="overflow-x-auto rounded-lg bg-slate-900 p-3 text-xs text-slate-100">
              {children}
            </pre>
          ),
          code: ({ className, children }) =>
            className?.includes("language-") ? (
              <code className={className}>{children}</code>
            ) : (
              <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-900">
                {children}
              </code>
            ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

const CHIP_COLORS = {
  sql: "border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100",
  document: "border-blue-200 bg-blue-50 text-blue-800 hover:bg-blue-100",
  web: "border-purple-200 bg-purple-50 text-purple-800 hover:bg-purple-100",
};

function CitationList({ citations }: { citations: HydratedCitation[] }) {
  const [expandedId, setExpandedId] = useState<string | null>(null);
  if (!citations.length) return null;

  const active = citations.find((c) => c.evidence_id === expandedId) ?? null;

  return (
    <div className="mt-3 border-t border-slate-200 pt-2.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
          Citations:
        </span>
        {citations.map((c) => {
          const isOpen = expandedId === c.evidence_id;
          const Icon =
            c.source_type === "sql"
              ? Database
              : c.source_type === "web"
                ? Globe
                : FileText;
          return (
            <button
              key={c.evidence_id}
              type="button"
              aria-expanded={isOpen}
              onClick={() => setExpandedId(isOpen ? null : c.evidence_id)}
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                CHIP_COLORS[c.source_type]
              }`}
            >
              <Icon className="h-3 w-3" aria-hidden="true" />
              <span className="font-mono">[{c.evidence_id}]</span>
              <span className="max-w-36 truncate">{c.title}</span>
              {isOpen ? (
                <ChevronUp className="h-3 w-3" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3 w-3" aria-hidden="true" />
              )}
            </button>
          );
        })}
      </div>

      {active && (
        <div
          role="region"
          aria-label={`Citation details for ${active.evidence_id}`}
          className="mt-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="font-semibold text-slate-900">
              [{active.evidence_id}] {active.title}
            </p>
            <span className="rounded bg-slate-200 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
              {active.source_type}
            </span>
          </div>

          {active.source_type === "document" && (
            <div className="mt-2 space-y-1.5">
              <div className="flex flex-wrap gap-3 text-[11px] text-slate-600">
                {active.source_reference.original_filename != null && (
                  <span>
                    <strong>File:</strong>{" "}
                    {String(active.source_reference.original_filename)}
                  </span>
                )}
                {active.source_reference.document_date != null && (
                  <span>
                    <strong>Date:</strong>{" "}
                    {String(active.source_reference.document_date)}
                  </span>
                )}
                {(active.source_reference.page ?? active.source_reference.page_number) != null && (
                  <span>
                    <strong>Page:</strong>{" "}
                    {String(active.source_reference.page ?? active.source_reference.page_number)}
                  </span>
                )}
                {(active.source_reference.section ?? active.source_reference.section_title) != null && (
                  <span>
                    <strong>Section:</strong>{" "}
                    {String(active.source_reference.section ?? active.source_reference.section_title)}
                  </span>
                )}
              </div>
              {active.excerpt && (
                <blockquote className="rounded-lg border border-slate-200 bg-white p-2.5 text-slate-700">
                  {active.excerpt}
                </blockquote>
              )}
            </div>
          )}

          {active.source_type === "sql" && (
            <div className="mt-2 space-y-2">
              {Array.isArray(active.source_reference.source_files) && (
                <p className="text-[11px] text-slate-600">
                  <strong>Source tables:</strong>{" "}
                  {(active.source_reference.source_files as unknown[]).map(String).join(", ")}
                </p>
              )}
              {typeof active.source_reference.sql === "string" ? (
                <pre className="overflow-x-auto rounded-lg bg-slate-900 p-2.5 font-mono text-[11px] text-slate-100">
                  <code>{active.source_reference.sql}</code>
                </pre>
              ) : (
                active.excerpt && (
                  <p className="rounded-lg border border-slate-200 bg-white p-2.5 text-slate-700">
                    {active.excerpt}
                  </p>
                )
              )}
              {Array.isArray(active.source_reference.rows_preview) &&
                active.source_reference.rows_preview.length > 0 && (
                  <div className="table-wrapper bg-white">
                    <table>
                      <thead>
                        <tr>
                          {Object.keys(
                            (active.source_reference.rows_preview as Array<Record<string, unknown>>)[0] || {},
                          ).map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(active.source_reference.rows_preview as Array<Record<string, unknown>>)
                          .slice(0, 10)
                          .map((row, idx) => (
                            <tr key={idx}>
                              {Object.keys(
                                (active.source_reference.rows_preview as Array<Record<string, unknown>>)[0] || {},
                              ).map((col) => (
                                <td key={col}>
                                  {row[col] == null ? "—" : String(row[col])}
                                </td>
                              ))}
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                )}
            </div>
          )}

          {active.source_type === "web" && (
            <div className="mt-2 space-y-1.5">
              {isSafeHttpUrl(active.source_reference.url) && (
                <a
                  href={active.source_reference.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 font-medium text-blue-600 underline hover:text-blue-800"
                >
                  {active.source_reference.url}
                  <ExternalLink className="h-3 w-3" aria-hidden="true" />
                </a>
              )}
              {active.excerpt && (
                <p className="rounded-lg border border-slate-200 bg-white p-2.5 text-slate-700">
                  {active.excerpt}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

const MessageBubble = memo(function MessageBubble({
  msg,
  chartSpec,
}: {
  msg: MessageOut;
  chartSpec?: ChartSpec;
}) {
  const isUser = msg.role === "user";
  const meta = msg.metadata_json || {};
  const citations = meta.citations ?? [];
  const msgWebOn = meta.web_search_enabled;

  return (
    <article
      className={`flex gap-3 ${isUser ? "justify-end" : "justify-start"}`}
    >
      {!isUser && (
        <div
          aria-hidden="true"
          className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-blue-600 text-white"
        >
          <Bot className="h-4 w-4" />
        </div>
      )}

      <div
        className={`max-w-[85%] rounded-2xl px-4 py-3 ${
          isUser
            ? "bg-slate-900 text-white"
            : "w-full border border-slate-200 bg-white text-slate-900"
        }`}
      >
        <div className="mb-1.5 flex items-center gap-2 text-[11px]">
          <span
            className={`font-semibold ${
              isUser ? "text-slate-200" : "text-slate-700"
            }`}
          >
            {isUser ? "You" : "Assistant"}
          </span>
          <time dateTime={msg.created_at} className="text-slate-400">
            {new Date(msg.created_at).toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            })}
          </time>
          {typeof msgWebOn === "boolean" && (
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                msgWebOn
                  ? "bg-purple-100 text-purple-800"
                  : isUser
                    ? "bg-slate-800 text-slate-300"
                    : "bg-slate-100 text-slate-600"
              }`}
            >
              <Globe className="h-2.5 w-2.5" aria-hidden="true" />
              Web {msgWebOn ? "ON" : "OFF"}
            </span>
          )}
        </div>

        {isUser ? (
          <p className="whitespace-pre-wrap text-sm leading-relaxed">
            {msg.content}
          </p>
        ) : (
          <>
            <MarkdownContent content={msg.content} />
            {chartSpec && <ChartRenderer spec={chartSpec} />}
            <CitationList citations={citations} />
          </>
        )}
      </div>

      {isUser && (
        <div
          aria-hidden="true"
          className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-slate-200 text-slate-700"
        >
          <UserIcon className="h-4 w-4" />
        </div>
      )}
    </article>
  );
});

export function ChatThread({
  messages,
  chartsById,
  webSearchEnabled,
  sending,
  hasPendingFiles,
  fileCount,
  loadingSample,
  error,
  onToggleWebSearch,
  onSendMessage,
  onLoadSampleData,
}: ChatThreadProps) {
  const [draft, setDraft] = useState("");
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputId = useId();
  const webToggleId = useId();

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, sending]);

  async function submitDraft() {
    const trimmed = draft.trim();
    if (!trimmed || sending) return;
    setDraft("");
    await onSendMessage(trimmed);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    await submitDraft();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitDraft();
    }
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-slate-50">
      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto max-w-3xl space-y-5">
          {messages.length === 0 ? (
            <div className="rounded-xl border border-slate-200 bg-white p-6 text-center">
              <h3 className="text-sm font-semibold text-slate-900">
                Ask questions across your CSVs, documents, and optional web search
              </h3>
              <p className="mt-1.5 text-xs text-slate-500">
                Upload files in the Sources panel on the right or load the VoltKart sample bundle. Once files reach{" "}
                <span className="font-semibold text-emerald-700">COMPLETED</span>
                , ask SQL, document, hybrid, or chart questions below.
              </p>
              {fileCount === 0 && (
                <button
                  type="button"
                  disabled={loadingSample}
                  onClick={onLoadSampleData}
                  className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
                >
                  <Database className="h-3.5 w-3.5" aria-hidden="true" />
                  {loadingSample
                    ? "Loading VoltKart Sample Data..."
                    : "Load VoltKart Sample Data (6 CSVs + 8 Docs)"}
                </button>
              )}
            </div>
          ) : (
            messages.map((msg) => {
              const chartSpec = msg.metadata_json?.chart_id
                ? chartsById[msg.metadata_json.chart_id]
                : undefined;
              return (
                <MessageBubble key={msg.id} msg={msg} chartSpec={chartSpec} />
              );
            })
          )}

          {sending && (
            <div
              role="status"
              aria-live="polite"
              className="flex items-center gap-2 rounded-xl border border-blue-200 bg-blue-50 px-4 py-3 text-xs text-blue-800"
            >
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              Running query, checking sources, and validating citations...
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </div>

      <div className="border-t border-slate-200 bg-white px-4 py-3 sm:px-6">
        <form onSubmit={handleSubmit} className="mx-auto max-w-3xl space-y-2">
          {hasPendingFiles && (
            <p className="text-[11px] text-amber-700">
              Files are still ingesting — wait for <strong>COMPLETED</strong> before querying them.
            </p>
          )}
          {error && (
            <div
              role="alert"
              aria-live="polite"
              className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
            >
              {error}
            </div>
          )}

          <div className="flex items-end gap-2">
            <label htmlFor={inputId} className="sr-only">
              Ask a question
            </label>
            <textarea
              id={inputId}
              name="message"
              rows={2}
              required
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question across your tables, documents, or web..."
              className="flex-1 resize-y rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400"
            />
            <button
              type="submit"
              disabled={sending || !draft.trim()}
              aria-label="Send message"
              className="inline-flex h-11 items-center gap-1.5 rounded-xl bg-blue-600 px-4 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            >
              <Send className="h-4 w-4" aria-hidden="true" />
              Send
            </button>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-600">
            <input
              id={webToggleId}
              name="web_search_enabled"
              type="checkbox"
              checked={webSearchEnabled}
              onChange={(e) => onToggleWebSearch(e.target.checked)}
              className="h-4 w-4 accent-purple-600"
            />
            <label
              htmlFor={webToggleId}
              className="inline-flex cursor-pointer items-center gap-1 font-medium"
            >
              <Globe className="h-3.5 w-3.5 text-purple-600" aria-hidden="true" />
              Enable Web Search
            </label>
          </div>
        </form>
      </div>
    </div>
  );
}
