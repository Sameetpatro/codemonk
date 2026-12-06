import { ChangeEvent, DragEvent, useRef, useState } from "react";
import {
  CheckCircle2,
  Database,
  Download,
  FileSpreadsheet,
  FileText,
  GitBranch,
  Loader2,
  RefreshCw,
  RotateCcw,
  Upload,
  X,
} from "lucide-react";
import type {
  ConversationFileOut,
  FileVersionOut,
  SchemaContext,
} from "../api";

interface FileDrawerProps {
  files: ConversationFileOut[];
  schemaContext: SchemaContext | null;
  uploading: boolean;
  loadingSample: boolean;
  notice: string | null;
  error: string | null;
  onUploadFiles: (files: File[]) => Promise<void>;
  onLoadSampleData: () => Promise<void>;
  onReplaceFile: (fileId: string, file: File) => Promise<void>;
  onRetryVersion: (fileId: string, versionId: string) => Promise<void>;
  onDownloadVersion: (fileId: string, versionId: string) => Promise<void>;
  onClose?: () => void;
}

const ALLOWED_EXTS = [".csv", ".pdf", ".docx", ".txt"];

const STATUS_BADGE: Record<string, string> = {
  COMPLETED: "bg-emerald-100 text-emerald-800 border-emerald-200",
  PROCESSING: "bg-amber-100 text-amber-800 border-amber-200",
  UPLOADED: "bg-sky-100 text-sky-800 border-sky-200",
  FAILED: "bg-red-100 text-red-800 border-red-200",
  INTERRUPTED: "bg-orange-100 text-orange-800 border-orange-200",
};

function getLatestVersion(f: ConversationFileOut): FileVersionOut | undefined {
  return f.versions.length ? f.versions[f.versions.length - 1] : undefined;
}

function getActiveVersion(f: ConversationFileOut): FileVersionOut | undefined {
  if (f.current_version_id) {
    const active = f.versions.find((v) => v.id === f.current_version_id);
    if (active) return active;
  }
  return getLatestVersion(f);
}

export function FileDrawer({
  files,
  schemaContext,
  uploading,
  loadingSample,
  notice,
  error,
  onUploadFiles,
  onLoadSampleData,
  onReplaceFile,
  onRetryVersion,
  onDownloadVersion,
  onClose,
}: FileDrawerProps) {
  const newUploadRef = useRef<HTMLInputElement>(null);
  const replaceInputRef = useRef<HTMLInputElement>(null);
  const [replaceTargetId, setReplaceTargetId] = useState<string | null>(null);
  const [draggingOver, setDraggingOver] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  async function processSelectedFiles(pickedList: FileList | File[]) {
    setValidationError(null);
    const valid: File[] = [];
    const rejected: string[] = [];

    for (const file of Array.from(pickedList)) {
      const lower = file.name.toLowerCase();
      const hasValidExt = ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
      if (!hasValidExt) {
        rejected.push(`${file.name} (unsupported format; use CSV, PDF, DOCX, or TXT)`);
      } else if (file.size === 0) {
        rejected.push(`${file.name} (empty file)`);
      } else {
        valid.push(file);
      }
    }

    if (rejected.length > 0) {
      setValidationError(rejected.join("; "));
    }
    if (valid.length > 0) {
      await onUploadFiles(valid);
    }
  }

  async function handleNewFileChange(e: ChangeEvent<HTMLInputElement>) {
    if (e.target.files && e.target.files.length > 0) {
      await processSelectedFiles(e.target.files);
      e.target.value = "";
    }
  }

  async function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDraggingOver(false);
    if (uploading || !e.dataTransfer.files?.length) return;
    await processSelectedFiles(e.dataTransfer.files);
  }

  async function handleReplaceFileChange(e: ChangeEvent<HTMLInputElement>) {
    const picked = e.target.files?.[0];
    if (picked && replaceTargetId) {
      await onReplaceFile(replaceTargetId, picked);
    }
    setReplaceTargetId(null);
    e.target.value = "";
  }

  const activeRels = [
    ...(schemaContext?.confirmed_relationships ?? []),
    ...(schemaContext?.suggested_relationships ?? []),
  ];
  const tableDisplayName = new Map(
    (schemaContext?.datasets ?? []).map((d) => [d.table, d.source_file]),
  );
  const formatTableCol = (table: string, col: string) =>
    `${tableDisplayName.get(table) || table.split(".").pop()}.${col}`;

  return (
    <aside
      aria-label="Conversation sources"
      className="flex h-full w-80 shrink-0 flex-col border-l border-slate-200 bg-white"
    >
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Sources</h2>
          <p className="text-[11px] text-slate-500">
            {files.length} file{files.length === 1 ? "" : "s"} · CSV, PDF, DOCX, TXT
          </p>
        </div>
        {onClose && (
          <button
            type="button"
            aria-label="Close sources panel"
            onClick={onClose}
            className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
        <input
          ref={newUploadRef}
          type="file"
          multiple
          accept=".csv,.pdf,.docx,.txt"
          className="hidden"
          onChange={handleNewFileChange}
        />
        <input
          ref={replaceInputRef}
          type="file"
          accept=".csv,.pdf,.docx,.txt"
          className="hidden"
          onChange={handleReplaceFileChange}
        />
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDraggingOver(true);
          }}
          onDragLeave={() => setDraggingOver(false)}
          onDrop={handleDrop}
          className={`rounded-xl border border-dashed p-3 text-center transition ${
            draggingOver
              ? "border-blue-500 bg-blue-50"
              : "border-slate-300 bg-slate-50"
          }`}
        >
          <button
            type="button"
            disabled={uploading}
            onClick={() => newUploadRef.current?.click()}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {uploading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            {uploading ? "Uploading files..." : "Upload CSV, PDF, DOCX, TXT"}
          </button>
          <p className="mt-1.5 text-[11px] text-slate-500">
            Drop one or multiple files here anytime
          </p>

          <button
            type="button"
            disabled={loadingSample || uploading}
            onClick={onLoadSampleData}
            className="mt-2 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-3 py-1.5 text-[11px] font-medium text-blue-700 hover:bg-blue-100 disabled:opacity-50"
          >
            <Database className="h-3 w-3" aria-hidden="true" />
            {loadingSample
              ? "Loading VoltKart Sample..."
              : "Load VoltKart Sample Bundle"}
          </button>
        </div>

        {notice && (
          <div
            role="status"
            aria-live="polite"
            className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800"
          >
            {notice}
          </div>
        )}
        {(validationError || error) && (
          <div
            role="alert"
            aria-live="polite"
            className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
          >
            {validationError || error}
          </div>
        )}

        {files.length === 0 ? (
          <p className="text-center text-xs text-slate-500">
            No files in this conversation yet.
          </p>
        ) : (
          <ul className="space-y-2.5">
            {files.map((file) => {
              const latest = getLatestVersion(file);
              const active = getActiveVersion(file);
              const isCsv = file.original_filename.toLowerCase().endsWith(".csv");
              const latestStatus = latest?.ingestion_status ?? "UPLOADED";
              const badgeCls =
                STATUS_BADGE[latestStatus] ??
                "bg-slate-100 text-slate-700 border-slate-200";
              const hasActiveFallback =
                Boolean(file.current_version_id) &&
                latest &&
                file.current_version_id !== latest.id;

              return (
                <li
                  key={file.id}
                  className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-2">
                      {isCsv ? (
                        <FileSpreadsheet className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
                      ) : (
                        <FileText className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" aria-hidden="true" />
                      )}
                      <div className="min-w-0">
                        <p className="truncate font-medium text-slate-900" title={file.original_filename}>
                          {file.original_filename}
                        </p>
                        <p className="mt-0.5 text-[11px] text-slate-500">
                          {latest ? `v${latest.version_number}` : "v1"}
                          {active && active.id !== latest?.id
                            ? ` (active v${active.version_number})`
                            : ""}
                          {latest?.ingestion_step ? ` · ${latest.ingestion_step}` : ""}
                        </p>
                      </div>
                    </div>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${badgeCls}`}
                    >
                      {latestStatus}
                    </span>
                  </div>

                  {latest?.error_message && (
                    <p className="mt-2 rounded bg-red-50 px-2 py-1 text-[11px] text-red-700">
                      {latest.error_message}
                    </p>
                  )}
                  {hasActiveFallback && (
                    <p className="mt-1.5 text-[11px] text-slate-600">
                      Previous completed version remains active until this upload completes.
                    </p>
                  )}

                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setReplaceTargetId(file.id);
                        replaceInputRef.current?.click();
                      }}
                      className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                    >
                      <RefreshCw className="h-3 w-3" aria-hidden="true" />
                      Replace
                    </button>

                    {latest &&
                      (latest.ingestion_status === "FAILED" ||
                        latest.ingestion_status === "INTERRUPTED") && (
                        <button
                          type="button"
                          onClick={() => onRetryVersion(file.id, latest.id)}
                          className="inline-flex items-center gap-1 rounded border border-red-200 bg-red-50 px-2 py-1 text-[11px] font-medium text-red-700 hover:bg-red-100"
                        >
                          <RotateCcw className="h-3 w-3" aria-hidden="true" />
                          Retry
                        </button>
                      )}

                    {active && (
                      <button
                        type="button"
                        aria-label={`Download ${file.original_filename}`}
                        onClick={() => onDownloadVersion(file.id, active.id)}
                        className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] text-slate-700 hover:bg-slate-100"
                      >
                        <Download className="h-3 w-3" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}

        {activeRels.length > 0 && (
          <section aria-label="CSV relationships" className="border-t border-slate-200 pt-3">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
              <GitBranch className="h-3.5 w-3.5 text-blue-600" aria-hidden="true" />
              CSV Join Relationships
            </h3>
            <div className="mt-2 space-y-1.5">
              {activeRels.map((rel) => (
                <div
                  key={rel.relationship_id}
                  className="flex items-center gap-1.5 rounded border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 font-mono text-[11px] text-emerald-900"
                >
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" aria-hidden="true" />
                  <span className="truncate">
                    {formatTableCol(rel.source_table, rel.source_column)} →{" "}
                    {formatTableCol(rel.target_table, rel.target_column)}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </aside>
  );
}
