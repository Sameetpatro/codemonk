import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Database,
  Download,
  FileDown,
  FolderOpen,
  Loader2,
  Menu,
  Plus,
  RotateCcw,
} from "lucide-react";
import {
  ApiClient,
  ApiError,
  type ChartSpec,
  type ConversationFileOut,
  type ConversationOut,
  type MessageOut,
  type ReportExportOut,
  type SchemaContext,
} from "./api";
import { ChatThread } from "./components/ChatThread";
import { ConversationSidebar } from "./components/ConversationSidebar";
import { FileDrawer } from "./components/FileDrawer";

const ACTIVE_CONV_STORAGE_KEY = "codemonk.activeConvId";

interface ConversationBundle {
  messages: MessageOut[];
  chartsById: Record<string, ChartSpec>;
  files: ConversationFileOut[];
  schemaContext: SchemaContext | null;
  activeExport: ReportExportOut | null;
}

function getInitialSavedConvId(): string | null {
  try {
    const params = new URLSearchParams(window.location.search);
    const fromUrl = params.get("c");
    if (fromUrl) return fromUrl;
    return window.localStorage.getItem(ACTIVE_CONV_STORAGE_KEY);
  } catch {
    return null;
  }
}

function persistActiveConvId(convId: string | null) {
  try {
    const url = new URL(window.location.href);
    if (convId) {
      window.localStorage.setItem(ACTIVE_CONV_STORAGE_KEY, convId);
      url.searchParams.set("c", convId);
    } else {
      window.localStorage.removeItem(ACTIVE_CONV_STORAGE_KEY);
      url.searchParams.delete("c");
    }
    window.history.replaceState(null, "", url.toString());
  } catch {
    // Ignore storage/history errors in restricted contexts
  }
}

function triggerBrowserBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function App() {
  const client = useMemo(() => new ApiClient(), []);

  const [conversations, setConversations] = useState<ConversationOut[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(
    getInitialSavedConvId,
  );
  const [convsLoading, setConvsLoading] = useState(true);
  const bundleCacheRef = useRef<Record<string, ConversationBundle>>({});

  const [messages, setMessages] = useState<MessageOut[]>([]);
  const [chartsById, setChartsById] = useState<Record<string, ChartSpec>>({});
  const [files, setFiles] = useState<ConversationFileOut[]>([]);
  const [schemaContext, setSchemaContext] = useState<SchemaContext | null>(null);
  const [activeExport, setActiveExport] = useState<ReportExportOut | null>(null);

  const [webSearchEnabled, setWebSearchEnabled] = useState(false);
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);
  const [fileNotice, setFileNotice] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [exportStarting, setExportStarting] = useState(false);

  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [mobileFilesOpen, setMobileFilesOpen] = useState(false);

  const activeConv = useMemo(
    () => conversations.find((c) => c.id === activeConvId) ?? null,
    [conversations, activeConvId],
  );

  const refreshConversations = useCallback(async () => {
    setConvsLoading(true);
    try {
      const list = await client.listConversations();
      setConversations(list);
      setActiveConvId((prev) => {
        if (prev && list.some((c) => c.id === prev)) return prev;
        const saved = getInitialSavedConvId();
        if (saved && list.some((c) => c.id === saved)) return saved;
        return list[0]?.id ?? null;
      });
    } catch (err) {
      setChatError(
        err instanceof Error ? err.message : "Failed to load conversations.",
      );
    } finally {
      setConvsLoading(false);
    }
  }, [client]);

  useEffect(() => {
    void refreshConversations();
  }, [refreshConversations]);

  const loadConversationBundle = useCallback(
    async (convId: string, isCancelled?: () => boolean) => {
      const [msgs, fileList, schema, exports] = await Promise.all([
        client.listMessages(convId),
        client.listFiles(convId),
        client.getSchemaContext(convId),
        client.listExports(convId),
      ]);
      if (isCancelled?.()) return;

      const chartIds = Array.from(
        new Set(
          msgs
            .map((m) => m.metadata_json?.chart_id)
            .filter((id): id is string => Boolean(id)),
        ),
      );
      let nextCharts: Record<string, ChartSpec> = {};
      if (chartIds.length > 0) {
        const artifacts = await Promise.all(
          chartIds.map((cid) =>
            client.getChartArtifact(convId, cid).catch(() => null),
          ),
        );
        if (isCancelled?.()) return;
        for (const art of artifacts) {
          if (art) nextCharts[art.id] = art.specification;
        }
      }

      const nextExport = exports[0] ?? null;
      bundleCacheRef.current[convId] = {
        messages: msgs,
        chartsById: nextCharts,
        files: fileList,
        schemaContext: schema,
        activeExport: nextExport,
      };
      setMessages(msgs);
      setFiles(fileList);
      setSchemaContext(schema);
      setActiveExport(nextExport);
      setChartsById(nextCharts);
    },
    [client],
  );

  useEffect(() => {
    persistActiveConvId(activeConvId);
    setChatError(null);
    setFileNotice(null);
    setFileError(null);

    if (!activeConvId) {
      setMessages([]);
      setChartsById({});
      setFiles([]);
      setSchemaContext(null);
      setActiveExport(null);
      return;
    }

    const cached = bundleCacheRef.current[activeConvId];
    if (cached) {
      setMessages(cached.messages);
      setChartsById(cached.chartsById);
      setFiles(cached.files);
      setSchemaContext(cached.schemaContext);
      setActiveExport(cached.activeExport);
    } else {
      setMessages([]);
      setChartsById({});
      setFiles([]);
      setSchemaContext(null);
      setActiveExport(null);
    }

    const conv = conversations.find((c) => c.id === activeConvId);
    if (conv) setWebSearchEnabled(conv.web_search_enabled);

    let cancelled = false;
    loadConversationBundle(activeConvId, () => cancelled).catch((err) => {
      if (!cancelled && !cached) {
        setChatError(
          err instanceof Error ? err.message : "Failed to load conversation.",
        );
      }
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeConvId]);

  // Keep in-memory cache synchronized for instant switching back to recent chats
  useEffect(() => {
    if (!activeConvId) return;
    bundleCacheRef.current[activeConvId] = {
      messages,
      chartsById,
      files,
      schemaContext,
      activeExport,
    };
  }, [activeConvId, messages, chartsById, files, schemaContext, activeExport]);

  const pendingFiles = useMemo(
    () =>
      files.filter((f) => {
        const latest = f.versions[f.versions.length - 1];
        return (
          latest?.ingestion_status === "UPLOADED" ||
          latest?.ingestion_status === "PROCESSING"
        );
      }),
    [files],
  );
  const hasPendingFiles = pendingFiles.length > 0;

  const hadPendingFilesRef = useRef(false);
  useEffect(() => {
    if (!activeConvId) return;
    if (!hasPendingFiles) {
      if (hadPendingFilesRef.current) {
        hadPendingFilesRef.current = false;
        void client
          .getSchemaContext(activeConvId)
          .then(setSchemaContext)
          .catch(() => {});
      }
      return;
    }
    hadPendingFilesRef.current = true;
    let cancelled = false;
    let timerId: number | undefined;

    const pollOnce = async () => {
      try {
        const updatedFiles = await client.listFiles(activeConvId);
        if (cancelled) return;
        setFiles(updatedFiles);
      } catch {
        // Retry on next tick
      }
      if (!cancelled) {
        timerId = window.setTimeout(pollOnce, 2000);
      }
    };

    timerId = window.setTimeout(pollOnce, 2000);
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [activeConvId, hasPendingFiles, client]);

  useEffect(() => {
    if (
      !activeConvId ||
      !activeExport ||
      (activeExport.status !== "PENDING" && activeExport.status !== "PROCESSING")
    ) {
      return;
    }
    const exportId = activeExport.id;
    const timer = window.setInterval(async () => {
      try {
        const next = await client.getExportStatus(activeConvId, exportId);
        setActiveExport(next);
      } catch {
        // Retry on next tick
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [activeConvId, activeExport, client]);

  async function handleCreateConversation(
    customTitle?: string,
  ): Promise<ConversationOut> {
    const conv = await client.createConversation(
      customTitle || `Analysis ${conversations.length + 1}`,
      false,
    );
    setConversations((prev) => [
      conv,
      ...prev.filter((c) => c.id !== conv.id),
    ]);
    setActiveConvId(conv.id);
    setMobileSidebarOpen(false);
    return conv;
  }

  async function handleRenameConversation(id: string, title: string) {
    const updated = await client.updateConversation(id, { title });
    setConversations((prev) => prev.map((c) => (c.id === id ? updated : c)));
  }

  async function handleDeleteConversation(id: string) {
    await client.deleteConversation(id);
    delete bundleCacheRef.current[id];
    setConversations((prev) => {
      const remaining = prev.filter((c) => c.id !== id);
      if (activeConvId === id) {
        setActiveConvId(remaining[0]?.id ?? null);
      }
      return remaining;
    });
  }

  async function handleUploadFiles(selectedFiles: File[]) {
    if (!activeConvId) return;
    setUploading(true);
    setFileError(null);
    setFileNotice(null);

    const notices: string[] = [];
    const errors: string[] = [];
    try {
      for (const file of selectedFiles) {
        try {
          const res = await client.uploadFile(activeConvId, file);
          if (res.is_duplicate) {
            notices.push(
              `Duplicate content for "${res.file.original_filename}" matched an existing attachment.`,
            );
          }
        } catch (err) {
          const msg =
            err instanceof ApiError || err instanceof Error
              ? err.message
              : "Upload failed";
          errors.push(`${file.name}: ${msg}`);
        }
      }
      if (notices.length > 0) setFileNotice(notices.join(" "));
      if (errors.length > 0) setFileError(errors.join(" | "));

      const [updatedFiles, updatedSchema] = await Promise.all([
        client.listFiles(activeConvId),
        client.getSchemaContext(activeConvId),
      ]);
      setFiles(updatedFiles);
      setSchemaContext(updatedSchema);
    } finally {
      setUploading(false);
    }
  }

  async function handleLoadSampleData() {
    setLoadingSample(true);
    setFileError(null);
    setFileNotice(null);
    setChatError(null);
    try {
      let targetConvId = activeConvId;
      let createdConv: ConversationOut | null = null;
      if (!targetConvId) {
        createdConv = await client.createConversation(
          "VoltKart Sample Analysis",
          false,
        );
        targetConvId = createdConv.id;
      }

      const loaded = await client.loadSampleData(targetConvId);

      if (createdConv) {
        setConversations((prev) => [
          createdConv!,
          ...prev.filter((c) => c.id !== createdConv!.id),
        ]);
        setActiveConvId(createdConv.id);
        setMobileSidebarOpen(false);
      }

      const [updatedFiles, updatedSchema] = await Promise.all([
        client.listFiles(targetConvId),
        client.getSchemaContext(targetConvId),
      ]);
      setFiles(updatedFiles);
      setSchemaContext(updatedSchema);
      if (loaded.length > 0) {
        setFileNotice(
          `Loaded ${loaded.length} VoltKart sample files. Processing tables and documents...`,
        );
      } else {
        setFileNotice(
          "All VoltKart sample files are already attached to this conversation.",
        );
      }
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to load sample dataset";
      setFileError(msg);
      setChatError(msg);
    } finally {
      setLoadingSample(false);
    }
  }

  async function handleReplaceFile(fileId: string, file: File) {
    if (!activeConvId) return;
    setUploading(true);
    setFileError(null);
    setFileNotice(null);
    try {
      const res = await client.uploadReplacementVersion(
        activeConvId,
        fileId,
        file,
      );
      if (res.is_duplicate) {
        setFileNotice(
          `Replacement upload for "${res.file.original_filename}" matches an existing checksum.`,
        );
      }
      const updatedFiles = await client.listFiles(activeConvId);
      setFiles(updatedFiles);
    } catch (err) {
      setFileError(
        err instanceof Error ? err.message : "Replacement upload failed",
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleRetryVersion(fileId: string, versionId: string) {
    if (!activeConvId) return;
    setFileError(null);
    try {
      await client.retryFileVersion(activeConvId, fileId, versionId);
      const updatedFiles = await client.listFiles(activeConvId);
      setFiles(updatedFiles);
    } catch (err) {
      setFileError(err instanceof Error ? err.message : "Retry failed");
    }
  }

  async function handleDownloadVersion(fileId: string, versionId: string) {
    if (!activeConvId) return;
    try {
      const { blob, filename } = await client.downloadFileVersionBlob(
        activeConvId,
        fileId,
        versionId,
      );
      triggerBrowserBlobDownload(blob, filename);
    } catch (err) {
      setFileError(
        err instanceof Error ? err.message : "File download failed",
      );
    }
  }

  async function handleSendMessage(content: string) {
    if (!activeConvId) return;
    setSending(true);
    setChatError(null);
    try {
      const turn = await client.sendMessage(
        activeConvId,
        content,
        webSearchEnabled,
      );
      setMessages((prev) => [
        ...prev,
        turn.user_message,
        turn.assistant_message,
      ]);
      if (turn.chart) {
        const spec = turn.chart;
        setChartsById((prev) => ({ ...prev, [spec.chart_id]: spec }));
      }
      void refreshConversations();
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Message failed.");
    } finally {
      setSending(false);
    }
  }

  async function handleStartExport() {
    if (!activeConvId) return;
    setExportStarting(true);
    try {
      const exp = await client.startPdfExport(activeConvId);
      setActiveExport(exp);
    } catch (err) {
      setChatError(
        err instanceof Error ? err.message : "Failed to start PDF export.",
      );
    } finally {
      setExportStarting(false);
    }
  }

  async function handleRetryExport(exportId: string) {
    if (!activeConvId) return;
    const exp = await client.retryExport(activeConvId, exportId);
    setActiveExport(exp);
  }

  async function handleDownloadExport(exportId: string) {
    if (!activeConvId) return;
    const { blob, filename } = await client.downloadExportPdf(
      activeConvId,
      exportId,
    );
    triggerBrowserBlobDownload(blob, filename);
  }

  const exportRunning =
    activeExport?.status === "PENDING" || activeExport?.status === "PROCESSING";

  return (
    <div className="flex h-dvh overflow-hidden bg-slate-50">
      <div className="hidden md:flex">
        <ConversationSidebar
          conversations={conversations}
          activeId={activeConvId}
          loading={convsLoading}
          onSelect={(id) => setActiveConvId(id)}
          onCreate={async () => {
            await handleCreateConversation();
          }}
          onRename={handleRenameConversation}
          onDelete={handleDeleteConversation}
        />
      </div>

      {mobileSidebarOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <ConversationSidebar
            conversations={conversations}
            activeId={activeConvId}
            loading={convsLoading}
            onSelect={(id) => {
              setActiveConvId(id);
              setMobileSidebarOpen(false);
            }}
            onCreate={async () => {
              await handleCreateConversation();
            }}
            onRename={handleRenameConversation}
            onDelete={handleDeleteConversation}
          />
          <button
            type="button"
            aria-label="Close navigation sidebar"
            onClick={() => setMobileSidebarOpen(false)}
            className="flex-1 bg-slate-900/40"
          />
        </div>
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-3">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              aria-label="Open conversations menu"
              aria-expanded={mobileSidebarOpen}
              onClick={() => setMobileSidebarOpen(true)}
              className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 md:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>
            <h1 className="truncate text-sm font-semibold text-slate-900 sm:text-base">
              {activeConv ? activeConv.title : "Multi-Source Analyst"}
            </h1>
          </div>

          {activeConv && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={exportStarting || exportRunning}
                onClick={handleStartExport}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
              >
                {exportStarting || exportRunning ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" aria-hidden="true" />
                ) : (
                  <FileDown className="h-3.5 w-3.5 text-slate-600" aria-hidden="true" />
                )}
                {exportRunning ? `Exporting (${activeExport?.status})...` : "Export PDF"}
              </button>

              {activeExport?.status === "COMPLETED" && (
                <button
                  type="button"
                  onClick={() => handleDownloadExport(activeExport.id)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  Download PDF
                </button>
              )}

              {activeExport?.status === "FAILED" && (
                <button
                  type="button"
                  onClick={() => handleRetryExport(activeExport.id)}
                  className="inline-flex items-center gap-1 rounded-lg border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs font-medium text-red-700 hover:bg-red-100"
                >
                  <RotateCcw className="h-3 w-3" aria-hidden="true" />
                  Retry Export
                </button>
              )}

              <button
                type="button"
                aria-label="Toggle sources drawer"
                aria-expanded={mobileFilesOpen}
                onClick={() => setMobileFilesOpen((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 lg:hidden"
              >
                <FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />
                Sources ({files.length})
              </button>
            </div>
          )}
        </header>

        {activeConv ? (
          <ChatThread
            messages={messages}
            chartsById={chartsById}
            webSearchEnabled={webSearchEnabled}
            sending={sending}
            hasPendingFiles={pendingFiles.length > 0}
            fileCount={files.length}
            loadingSample={loadingSample}
            error={chatError}
            onToggleWebSearch={setWebSearchEnabled}
            onSendMessage={handleSendMessage}
            onLoadSampleData={handleLoadSampleData}
          />
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
            <div className="max-w-md rounded-2xl border border-slate-200 bg-white p-8">
              <h2 className="text-lg font-semibold text-slate-900">
                Start Analyzing Your Data
              </h2>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">
                Create an empty conversation to upload your own CSV, PDF, DOCX, or TXT files, or load the VoltKart sample bundle in one click.
              </p>
              {chatError && (
                <div
                  role="alert"
                  className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
                >
                  {chatError}
                </div>
              )}
              <div className="mt-6 flex flex-col gap-2.5 sm:flex-row sm:justify-center">
                <button
                  type="button"
                  disabled={loadingSample}
                  onClick={handleLoadSampleData}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
                >
                  <Database className="h-4 w-4" aria-hidden="true" />
                  {loadingSample
                    ? "Loading Sample Data..."
                    : "Load VoltKart Sample Data"}
                </button>
                <button
                  type="button"
                  onClick={() => handleCreateConversation()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
                >
                  <Plus className="h-4 w-4" aria-hidden="true" />
                  Create Empty Chat
                </button>
              </div>
            </div>
          </div>
        )}
      </main>

      {activeConv && (
        <div className="hidden lg:flex">
          <FileDrawer
            files={files}
            schemaContext={schemaContext}
            uploading={uploading}
            loadingSample={loadingSample}
            notice={fileNotice}
            error={fileError}
            onUploadFiles={handleUploadFiles}
            onLoadSampleData={handleLoadSampleData}
            onReplaceFile={handleReplaceFile}
            onRetryVersion={handleRetryVersion}
            onDownloadVersion={handleDownloadVersion}
          />
        </div>
      )}

      {activeConv && mobileFilesOpen && (
        <div className="fixed inset-0 z-40 flex justify-end lg:hidden">
          <button
            type="button"
            aria-label="Close sources drawer"
            onClick={() => setMobileFilesOpen(false)}
            className="flex-1 bg-slate-900/40"
          />
          <div className="relative flex h-full bg-white">
            <FileDrawer
              files={files}
              schemaContext={schemaContext}
              uploading={uploading}
              loadingSample={loadingSample}
              notice={fileNotice}
              error={fileError}
              onUploadFiles={handleUploadFiles}
              onLoadSampleData={handleLoadSampleData}
              onReplaceFile={handleReplaceFile}
              onRetryVersion={handleRetryVersion}
              onDownloadVersion={handleDownloadVersion}
              onClose={() => setMobileFilesOpen(false)}
            />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
