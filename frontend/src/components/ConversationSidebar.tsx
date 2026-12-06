import { FormEvent, useState } from "react";
import {
  Check,
  MessageSquare,
  Pencil,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import type { ConversationOut } from "../api";

interface ConversationSidebarProps {
  conversations: ConversationOut[];
  activeId: string | null;
  loading: boolean;
  onSelect: (id: string) => void;
  onCreate: () => Promise<void>;
  onRename: (id: string, title: string) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}

export function ConversationSidebar({
  conversations,
  activeId,
  loading,
  onSelect,
  onCreate,
  onRename,
  onDelete,
}: ConversationSidebarProps) {
  const [creating, setCreating] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  async function handleCreate() {
    setCreating(true);
    try {
      await onCreate();
    } finally {
      setCreating(false);
    }
  }

  async function handleRenameSubmit(e: FormEvent, id: string) {
    e.preventDefault();
    const trimmed = editTitle.trim();
    if (!trimmed) return;
    await onRename(id, trimmed);
    setEditingId(null);
  }

  async function handleDelete(id: string) {
    setDeleting(true);
    try {
      await onDelete(id);
      setConfirmDeleteId(null);
    } finally {
      setDeleting(false);
    }
  }

  return (
    <aside
      aria-label="Conversations"
      className="flex h-full w-68 shrink-0 flex-col border-r border-slate-200 bg-slate-900 text-slate-100"
    >
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3.5">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-white">
            VoltKart Analyst
          </p>
          <p className="truncate text-[11px] text-slate-400">
            {conversations.length} conversation
            {conversations.length === 1 ? "" : "s"}
          </p>
        </div>
        <button
          type="button"
          disabled={creating}
          onClick={handleCreate}
          className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-blue-500 disabled:opacity-50"
        >
          <Plus className="h-3.5 w-3.5" aria-hidden="true" />
          New Chat
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 py-3" aria-label="Conversation history">
        {loading && conversations.length === 0 ? (
          <p className="px-3 py-4 text-xs text-slate-400">Loading conversations...</p>
        ) : conversations.length === 0 ? (
          <div className="rounded-lg border border-slate-800 bg-slate-800/40 p-3 text-xs text-slate-400">
            No conversations yet. Click <strong>New Chat</strong> to get started.
          </div>
        ) : (
          <ul className="space-y-1">
            {conversations.map((conv) => {
              const isActive = conv.id === activeId;
              const isEditing = editingId === conv.id;
              const isConfirmingDelete = confirmDeleteId === conv.id;

              if (isEditing) {
                return (
                  <li key={conv.id} className="rounded-lg bg-slate-800 p-1.5">
                    <form
                      onSubmit={(e) => handleRenameSubmit(e, conv.id)}
                      className="flex items-center gap-1"
                    >
                      <input
                        aria-label="Conversation title"
                        type="text"
                        required
                        maxLength={200}
                        autoFocus
                        value={editTitle}
                        onChange={(e) => setEditTitle(e.target.value)}
                        className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-white"
                      />
                      <button
                        type="submit"
                        aria-label="Save conversation title"
                        className="rounded p-1 text-emerald-400 hover:bg-slate-700"
                      >
                        <Check className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        aria-label="Cancel rename"
                        onClick={() => setEditingId(null)}
                        className="rounded p-1 text-slate-400 hover:bg-slate-700"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </form>
                  </li>
                );
              }

              if (isConfirmingDelete) {
                return (
                  <li
                    key={conv.id}
                    className="rounded-lg border border-red-900/60 bg-slate-800 p-2 text-xs"
                  >
                    <p className="truncate font-medium text-red-300">
                      Delete &ldquo;{conv.title}&rdquo;?
                    </p>
                    <div className="mt-2 flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={deleting}
                        onClick={() => handleDelete(conv.id)}
                        className="rounded bg-red-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-red-700 disabled:opacity-50"
                      >
                        {deleting ? "Deleting..." : "Delete"}
                      </button>
                      <button
                        type="button"
                        disabled={deleting}
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded bg-slate-700 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-600"
                      >
                        Cancel
                      </button>
                    </div>
                  </li>
                );
              }

              return (
                <li
                  key={conv.id}
                  className={`group flex items-center gap-1 rounded-lg px-2 py-2 ${
                    isActive
                      ? "bg-slate-800 text-white"
                      : "text-slate-300 hover:bg-slate-800/60 hover:text-white"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelect(conv.id)}
                    aria-current={isActive ? "page" : undefined}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  >
                    <MessageSquare
                      className={`h-3.5 w-3.5 shrink-0 ${
                        isActive ? "text-blue-400" : "text-slate-500"
                      }`}
                      aria-hidden="true"
                    />
                    <span className="truncate text-xs font-medium">{conv.title}</span>
                  </button>
                  <div className="flex shrink-0 items-center gap-0.5 opacity-75 group-hover:opacity-100">
                    <button
                      type="button"
                      aria-label={`Rename ${conv.title}`}
                      onClick={() => {
                        setConfirmDeleteId(null);
                        setEditingId(conv.id);
                        setEditTitle(conv.title);
                      }}
                      className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-white"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete ${conv.title}`}
                      onClick={() => {
                        setEditingId(null);
                        setConfirmDeleteId(conv.id);
                      }}
                      className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-red-400"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </nav>
    </aside>
  );
}
