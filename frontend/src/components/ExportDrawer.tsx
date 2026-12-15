import { useCallback, useEffect, useRef, useState } from "react";

import { downloadExportText, fetchExportText } from "../api";
import type { ExportKind } from "../api";

type ExportTab = "protocol" | "arduino" | "waveform";

const TABS: {
  id: ExportTab;
  label: string;
  kind: ExportKind;
  downloadLabel: string;
}[] = [
  {
    id: "protocol",
    label: "Wet-Lab Protocol (.md)",
    kind: "protocol.md",
    downloadLabel: "Download .md",
  },
  {
    id: "arduino",
    label: "Arduino Driver (.ino)",
    kind: "driver.ino",
    downloadLabel: "Download .ino",
  },
  {
    id: "waveform",
    label: "Waveform CSV (.csv)",
    kind: "waveform.csv",
    downloadLabel: "Download .csv",
  },
];

interface ExportDrawerProps {
  open: boolean;
  runId: string;
  iteration: number;
  onClose: () => void;
}

export default function ExportDrawer({
  open,
  runId,
  iteration,
  onClose,
}: ExportDrawerProps) {
  const [activeTab, setActiveTab] = useState<ExportTab>("protocol");
  const [contents, setContents] = useState<
    Partial<Record<ExportKind, string>>
  >({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedKind, setCopiedKind] = useState<ExportKind | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setContents({});
    Promise.all(
      TABS.map(
        async (tab) =>
          [tab.kind, await fetchExportText(runId, iteration, tab.kind)] as const,
      ),
    )
      .then((entries) => {
        if (!cancelled) {
          setContents(Object.fromEntries(entries) as Record<ExportKind, string>);
        }
      })
      .catch((reason: unknown) => {
        if (!cancelled) {
          setError(reason instanceof Error ? reason.message : String(reason));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, runId, iteration]);

  useEffect(() => {
    if (!open) return;
    restoreFocusRef.current = document.activeElement as HTMLElement | null;
    closeButtonRef.current?.focus();
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", handleKey);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", handleKey);
      document.body.style.overflow = previousOverflow;
      restoreFocusRef.current?.focus();
    };
  }, [open, onClose]);

  const activeKind =
    TABS.find((tab) => tab.id === activeTab)?.kind ?? "protocol.md";
  const activeContent = contents[activeKind] ?? "";

  const handleCopy = useCallback(async () => {
    if (!activeContent) return;
    try {
      await navigator.clipboard.writeText(activeContent);
      setCopiedKind(activeKind);
      window.setTimeout(() => setCopiedKind(null), 1500);
    } catch {
      setError("Clipboard unavailable - select the text and copy manually.");
    }
  }, [activeContent, activeKind]);

  const handleDownload = useCallback(
    async (kind: ExportKind) => {
      try {
        await downloadExportText(runId, iteration, kind);
      } catch (reason: unknown) {
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    },
    [iteration, runId],
  );

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        aria-hidden="true"
        onClick={onClose}
        className="absolute inset-0 bg-black/60 backdrop-blur-sm"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Export real-life protocol"
        className="relative flex h-full w-full flex-col border-l border-hairline bg-panel shadow-2xl sm:max-w-[680px]"
      >
        <div className="flex items-start justify-between gap-3 border-b border-hairline px-4 py-3">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold tracking-tight">
              Export Real-Life Protocol
            </h2>
            <p className="truncate font-mono text-[10px] text-muted">
              {runId} · iteration {String(iteration).padStart(2, "0")}
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Close export drawer"
            className="grid size-7 shrink-0 place-items-center rounded-md border border-hairline text-muted transition-colors hover:border-crimson/50 hover:text-crimson"
          >
            <svg
              viewBox="0 0 24 24"
              className="size-3.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <path d="M6 6l12 12M18 6 6 18" />
            </svg>
          </button>
        </div>

        <div
          role="tablist"
          aria-label="Export artifacts"
          className="flex gap-1 overflow-x-auto border-b border-hairline px-3 pt-2"
        >
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`shrink-0 rounded-t-md border-b-2 px-3 py-2 text-xs transition-colors ${
                activeTab === tab.id
                  ? "border-optic text-foreground"
                  : "border-transparent text-muted hover:text-foreground"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex min-h-0 flex-1 flex-col gap-2 p-3">
          <pre className="min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words rounded-md border border-hairline bg-background p-3 font-mono text-[11px] leading-relaxed text-muted">
            {loading
              ? "Loading artifacts…"
              : error
                ? error
                : activeContent || "No content available."}
          </pre>
          {error && !loading && (
            <p className="text-[10px] text-crimson">{error}</p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 border-t border-hairline p-3">
          <button
            type="button"
            onClick={() => void handleCopy()}
            disabled={!activeContent}
            className="rounded-md border border-optic/50 bg-optic/10 px-2.5 py-1.5 text-xs text-optic transition-colors hover:bg-optic/20 disabled:cursor-not-allowed disabled:border-hairline disabled:bg-background disabled:text-muted"
          >
            {copiedKind === activeKind ? "Copied!" : "Copy"}
          </button>
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => void handleDownload(tab.kind)}
              disabled={loading}
              className="rounded-md border border-hairline bg-background px-2.5 py-1.5 text-xs text-muted transition-colors hover:border-optic/50 hover:text-optic disabled:cursor-not-allowed disabled:opacity-50"
            >
              {tab.downloadLabel}
            </button>
          ))}
        </div>
      </aside>
    </div>
  );
}
