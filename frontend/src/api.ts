export type SourceType = "sql" | "document" | "web";

export type ChartType = "bar" | "line" | "pie" | "scatter";

export interface ConversationOut {
  id: string;
  user_id: string;
  title: string;
  summary: string | null;
  web_search_enabled: boolean;
  created_at: string;
  updated_at: string;
}

export interface HydratedCitation {
  evidence_id: string;
  source_type: SourceType;
  title: string;
  source_reference: Record<string, unknown>;
  excerpt: string | null;
}

export interface ChartSpec {
  chart_id: string;
  type: ChartType;
  title: string;
  x_axis: string;
  y_axis: string;
  data: Array<Record<string, unknown>>;
  evidence_ids: string[];
  annotations: string[];
}

export interface ChartArtifactOut {
  id: string;
  conversation_id: string;
  message_id: string | null;
  specification: ChartSpec;
  evidence_ids: string[];
  created_at: string;
}

export interface MessageMetadata {
  run_id?: string;
  web_search_enabled?: boolean;
  citations?: HydratedCitation[];
  chart_id?: string | null;
}

export interface MessageOut {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | string;
  content: string;
  status: string;
  created_at: string;
  metadata_json: MessageMetadata | null;
}

export interface ChatTurnResponse {
  user_message: MessageOut;
  assistant_message: MessageOut;
  citations: HydratedCitation[];
  chart: ChartSpec | null;
  web_search_enabled: boolean;
  run_id: string;
}

export type IngestionStatus =
  | "UPLOADED"
  | "PROCESSING"
  | "COMPLETED"
  | "FAILED"
  | "INTERRUPTED";

export interface FileVersionOut {
  id: string;
  conversation_file_id: string;
  version_number: number;
  storage_key: string;
  checksum_sha256: string;
  mime_type: string;
  file_size: number;
  ingestion_status: IngestionStatus | string;
  ingestion_step: string | null;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface ConversationFileOut {
  id: string;
  conversation_id: string;
  original_filename: string;
  current_version_id: string | null;
  created_at: string;
  versions: FileVersionOut[];
}

export interface FileUploadResponse {
  file: ConversationFileOut;
  uploaded_version: FileVersionOut;
  is_duplicate: boolean;
  duplicate_of_file_id: string | null;
  duplicate_of_version_id: string | null;
}

export interface FileStatusOut {
  file_id: string;
  original_filename: string;
  current_version_id: string | null;
  latest_version: FileVersionOut;
}

export interface SchemaRelationship {
  relationship_id: string;
  source_table: string;
  source_column: string;
  target_table: string;
  target_column: string;
  relationship_type: string;
  confidence: number | null;
  status: "suggested" | "confirmed" | "rejected" | string;
}

export interface SchemaContext {
  conversation_id: string;
  datasets: Array<{
    dataset_id: string;
    file_version_id: string;
    source_file: string;
    table: string;
    row_count: number;
  }>;
  confirmed_relationships: SchemaRelationship[];
  suggested_relationships: SchemaRelationship[];
}

export interface DatasetRelationshipOut {
  id: string;
  conversation_id: string;
  status: "suggested" | "confirmed" | "rejected" | string;
}

export type ExportStatus = "PENDING" | "PROCESSING" | "COMPLETED" | "FAILED";

export interface ReportExportOut {
  id: string;
  conversation_id: string;
  storage_key: string | null;
  status: ExportStatus | string;
  snapshot_created_at: string;
  created_at: string;
  error_message: string | null;
}

const DEFAULT_API_BASE = "http://localhost:8000";

export const API_BASE_URL = (
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || DEFAULT_API_BASE
).replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function parseError(res: Response): Promise<ApiError> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    if (typeof data.detail === "string") {
      return new ApiError(res.status, data.detail);
    }
    if (Array.isArray(data.detail)) {
      const msg = data.detail
        .map((item) =>
          typeof item === "object" && item && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item),
        )
        .join("; ");
      return new ApiError(res.status, msg || `Request failed (${res.status})`);
    }
  } catch {
    // fallback below
  }
  return new ApiError(res.status, res.statusText || `HTTP ${res.status}`);
}

export class ApiClient {
  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    if (
      init.body &&
      !(init.body instanceof FormData) &&
      !headers.has("Content-Type")
    ) {
      headers.set("Content-Type", "application/json");
    }

    const res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
    });
    if (!res.ok) {
      throw await parseError(res);
    }
    if (res.status === 204) {
      return undefined as T;
    }
    return (await res.json()) as T;
  }

  async listConversations(): Promise<ConversationOut[]> {
    return this.request<ConversationOut[]>("/conversations");
  }

  async createConversation(
    title = "New Conversation",
    webSearchEnabled = false,
  ): Promise<ConversationOut> {
    return this.request<ConversationOut>("/conversations", {
      method: "POST",
      body: JSON.stringify({ title, web_search_enabled: webSearchEnabled }),
    });
  }

  async updateConversation(
    conversationId: string,
    payload: { title?: string; web_search_enabled?: boolean },
  ): Promise<ConversationOut> {
    return this.request<ConversationOut>(`/conversations/${conversationId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  }

  async deleteConversation(conversationId: string): Promise<void> {
    return this.request<void>(`/conversations/${conversationId}`, {
      method: "DELETE",
    });
  }

  async listMessages(conversationId: string): Promise<MessageOut[]> {
    return this.request<MessageOut[]>(
      `/conversations/${conversationId}/messages`,
    );
  }

  async sendMessage(
    conversationId: string,
    content: string,
    webSearchEnabled: boolean,
  ): Promise<ChatTurnResponse> {
    return this.request<ChatTurnResponse>(
      `/conversations/${conversationId}/messages`,
      {
        method: "POST",
        body: JSON.stringify({
          content,
          web_search_enabled: webSearchEnabled,
        }),
      },
    );
  }

  async listFiles(conversationId: string): Promise<ConversationFileOut[]> {
    return this.request<ConversationFileOut[]>(
      `/conversations/${conversationId}/files`,
    );
  }

  async uploadFile(
    conversationId: string,
    file: File,
  ): Promise<FileUploadResponse> {
    const formData = new FormData();
    formData.append("file", file);
    return this.request<FileUploadResponse>(
      `/conversations/${conversationId}/files`,
      {
        method: "POST",
        body: formData,
      },
    );
  }

  async loadSampleData(
    conversationId: string,
  ): Promise<FileUploadResponse[]> {
    return this.request<FileUploadResponse[]>(
      `/conversations/${conversationId}/files/load-sample`,
      { method: "POST" },
    );
  }

  async uploadReplacementVersion(
    conversationId: string,
    fileId: string,
    file: File,
  ): Promise<FileUploadResponse> {
    const formData = new FormData();
    formData.append("file", file);
    return this.request<FileUploadResponse>(
      `/conversations/${conversationId}/files/${fileId}/versions`,
      {
        method: "POST",
        body: formData,
      },
    );
  }

  async getFileStatus(
    conversationId: string,
    fileId: string,
  ): Promise<FileStatusOut> {
    return this.request<FileStatusOut>(
      `/conversations/${conversationId}/files/${fileId}/status`,
    );
  }

  async retryFileVersion(
    conversationId: string,
    fileId: string,
    versionId: string,
  ): Promise<FileVersionOut> {
    return this.request<FileVersionOut>(
      `/conversations/${conversationId}/files/${fileId}/versions/${versionId}/retry`,
      { method: "POST" },
    );
  }

  async downloadFileVersionBlob(
    conversationId: string,
    fileId: string,
    versionId: string,
  ): Promise<{ blob: Blob; filename: string }> {
    const res = await fetch(
      `${API_BASE_URL}/conversations/${conversationId}/files/${fileId}/versions/${versionId}/download`,
    );
    if (!res.ok) {
      throw await parseError(res);
    }
    const cd = res.headers.get("Content-Disposition") || "";
    const match = /filename="([^"]+)"/.exec(cd);
    return {
      blob: await res.blob(),
      filename: match?.[1] || `file_${versionId}`,
    };
  }

  async getSchemaContext(conversationId: string): Promise<SchemaContext> {
    return this.request<SchemaContext>(
      `/conversations/${conversationId}/schema`,
    );
  }

  async updateRelationshipStatus(
    conversationId: string,
    relationshipId: string,
    status: "confirmed" | "rejected",
  ): Promise<DatasetRelationshipOut> {
    return this.request<DatasetRelationshipOut>(
      `/conversations/${conversationId}/relationships/${relationshipId}`,
      {
        method: "PATCH",
        body: JSON.stringify({ status }),
      },
    );
  }

  async getChartArtifact(
    conversationId: string,
    chartId: string,
  ): Promise<ChartArtifactOut> {
    return this.request<ChartArtifactOut>(
      `/conversations/${conversationId}/charts/${chartId}`,
    );
  }

  async listExports(conversationId: string): Promise<ReportExportOut[]> {
    return this.request<ReportExportOut[]>(
      `/conversations/${conversationId}/exports`,
    );
  }

  async startPdfExport(conversationId: string): Promise<ReportExportOut> {
    return this.request<ReportExportOut>(
      `/conversations/${conversationId}/exports`,
      { method: "POST" },
    );
  }

  async getExportStatus(
    conversationId: string,
    exportId: string,
  ): Promise<ReportExportOut> {
    return this.request<ReportExportOut>(
      `/conversations/${conversationId}/exports/${exportId}`,
    );
  }

  async retryExport(
    conversationId: string,
    exportId: string,
  ): Promise<ReportExportOut> {
    return this.request<ReportExportOut>(
      `/conversations/${conversationId}/exports/${exportId}/retry`,
      { method: "POST" },
    );
  }

  async downloadExportPdf(
    conversationId: string,
    exportId: string,
  ): Promise<{ blob: Blob; filename: string }> {
    const res = await fetch(
      `${API_BASE_URL}/conversations/${conversationId}/exports/${exportId}/download`,
    );
    if (!res.ok) {
      throw await parseError(res);
    }
    const cd = res.headers.get("Content-Disposition") || "";
    const match = /filename="([^"]+)"/.exec(cd);
    return {
      blob: await res.blob(),
      filename: match?.[1] || `conversation_${exportId}.pdf`,
    };
  }
}
