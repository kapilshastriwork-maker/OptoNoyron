import type {
  CorpusStatus,
  HealthResponse,
  HypothesisReadyEvent,
  IterationStartEvent,
  LoopErrorEvent,
  LoopStartResponse,
  LoopStatusEvent,
  LoopStopResponse,
  LoopStreamEvent,
  RunCompleteEvent,
  RunDetail,
  RunSummary,
  SimCompleteEvent,
  SimulationResult,
} from "./types";

const API_BASE: string =
  import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      // keep the status-based message
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/api/health", { signal });
}

export function getCorpusStatus(): Promise<CorpusStatus> {
  return request<CorpusStatus>("/api/corpus/status");
}

export function getBaseline(): Promise<SimulationResult> {
  return request<SimulationResult>("/api/sandbox/baseline");
}

export async function getRuns(): Promise<RunSummary[]> {
  const payload = await request<{ runs: RunSummary[] }>("/api/runs");
  return payload.runs;
}

export function getRun(runId: string): Promise<RunDetail> {
  return request<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`);
}

export function startLoop(
  iterations: number,
  targetGoal: string,
  robustnessMode: boolean,
): Promise<LoopStartResponse> {
  return request<LoopStartResponse>("/api/loop/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      iterations,
      target_goal: targetGoal,
      robustness_mode: robustnessMode,
    }),
  });
}

export function stopLoop(runId: string): Promise<LoopStopResponse> {
  return request<LoopStopResponse>(
    `/api/loop/stop/${encodeURIComponent(runId)}`,
    { method: "POST" },
  );
}

export interface LoopStreamHandlers {
  onEvent: (event: LoopStreamEvent) => void;
  onError?: () => void;
  onOpen?: () => void;
}

function parseStreamEvent(name: string, payload: string): LoopStreamEvent | null {
  const data: unknown = JSON.parse(payload);
  switch (name) {
    case "status":
      return { event: "status", data: data as LoopStatusEvent };
    case "iteration_start":
      return { event: "iteration_start", data: data as IterationStartEvent };
    case "hypothesis_ready":
      return { event: "hypothesis_ready", data: data as HypothesisReadyEvent };
    case "sim_complete":
      return { event: "sim_complete", data: data as SimCompleteEvent };
    case "run_complete":
      return { event: "run_complete", data: data as RunCompleteEvent };
    case "error":
      return { event: "error", data: data as LoopErrorEvent };
    default:
      return null;
  }
}

const STREAM_EVENTS = [
  "status",
  "iteration_start",
  "hypothesis_ready",
  "sim_complete",
  "run_complete",
  "error",
] as const;

export function openLoopStream(
  runId: string,
  handlers: LoopStreamHandlers,
): EventSource {
  const source = new EventSource(
    `${API_BASE}/api/loop/stream/${encodeURIComponent(runId)}`,
  );
  source.onopen = () => handlers.onOpen?.();
  source.onerror = () => handlers.onError?.();
  for (const name of STREAM_EVENTS) {
    source.addEventListener(name, (raw: Event) => {
      const message = raw as MessageEvent<string>;
      try {
        const parsed = parseStreamEvent(name, message.data);
        if (parsed) handlers.onEvent(parsed);
      } catch {
        // malformed SSE payload: ignore
      }
      if (name === "run_complete") {
        source.close();
      }
    });
  }
  return source;
}

export type ExportKind = "protocol.md" | "waveform.csv" | "driver.ino";

export function exportUrl(
  runId: string,
  iteration: number,
  kind: ExportKind,
): string {
  return `${API_BASE}/api/runs/${encodeURIComponent(runId)}/export/${iteration}/${kind}`;
}

export async function fetchExportText(
  runId: string,
  iteration: number,
  kind: ExportKind,
): Promise<string> {
  const response = await fetch(exportUrl(runId, iteration, kind));
  if (!response.ok) {
    throw new ApiError(
      response.status,
      `Could not load ${kind} (HTTP ${response.status})`,
    );
  }
  return response.text();
}

export async function downloadExportText(
  runId: string,
  iteration: number,
  kind: ExportKind,
): Promise<void> {
  const text = await fetchExportText(runId, iteration, kind);
  const mime =
    kind === "protocol.md"
      ? "text/markdown"
      : kind === "waveform.csv"
        ? "text/csv"
        : "text/plain";
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${runId}_iter_${String(iteration).padStart(2, "0")}_${kind}`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
