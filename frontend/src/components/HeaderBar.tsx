import type { HealthState, RunSummary } from "../types";

export interface TargetChallenge {
  id: string;
  label: string;
  goal: string;
}

export const TARGET_CHALLENGES: TargetChallenge[] = [
  {
    id: "l5-excitatory",
    label: "Deep Layer V Excitatory Control (Minimize Heat & Desensitization)",
    goal: "Deep Layer V Excitatory Control (Minimize Heat & Desensitization)",
  },
  {
    id: "pv-seizure",
    label: "PV+ Interneuron Seizure Suppression",
    goal: "PV+ Interneuron Seizure Suppression",
  },
  {
    id: "low-power",
    label: "Low-Power Transcranial Entrainment",
    goal: "Low-Power Transcranial Entrainment",
  },
];

const ITERATION_OPTIONS = [5, 10, 15, 25];

const healthMeta: Record<
  HealthState,
  { dot: string; text: string; label: string }
> = {
  loading: { dot: "bg-amber", text: "text-amber", label: "Checking backend" },
  connected: { dot: "bg-emerald", text: "text-emerald", label: "Connected" },
  error: { dot: "bg-crimson", text: "text-crimson", label: "Backend offline" },
};

const selectClass =
  "min-w-0 max-w-full rounded-md border border-hairline bg-background px-2 py-1.5 text-xs text-foreground outline-none transition-colors focus:border-optic/60";

function OpticMark() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="size-5"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="3" />
      <path d="M12 4v5M12 15v5M4 12h5M15 12h5" />
    </svg>
  );
}

function RefreshIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="size-3"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M21 12a9 9 0 1 1-2.64-6.36M21 3v6h-6" />
    </svg>
  );
}

function KeyIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="size-3"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle cx="8" cy="15" r="4" />
      <path d="m10.85 12.15 7.4-7.4M15 8l2 2M18 5l2 2" />
    </svg>
  );
}

function DownloadIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="size-3"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M12 3v12m0 0 4-4m-4 4-4-4M4 17v3h16v-3" />
    </svg>
  );
}

interface HeaderBarProps {
  health: HealthState;
  model: string;
  hasApiKey: boolean;
  runs: RunSummary[];
  selectedRunId: string | null;
  challengeId: string;
  iterations: number;
  robustnessMode: boolean;
  running: boolean;
  activeStep: string | null;
  onChallengeChange: (id: string) => void;
  onIterationsChange: (iterations: number) => void;
  onRobustnessChange: (value: boolean) => void;
  onRunSelect: (runId: string | null) => void;
  onStart: () => void;
  onStop: () => void;
  onExport: () => void;
  exportDisabled: boolean;
  onRetryHealth: () => void;
}

export default function HeaderBar({
  health,
  model,
  hasApiKey,
  runs,
  selectedRunId,
  challengeId,
  iterations,
  robustnessMode,
  running,
  activeStep,
  onChallengeChange,
  onIterationsChange,
  onRobustnessChange,
  onRunSelect,
  onStart,
  onStop,
  onExport,
  exportDisabled,
  onRetryHealth,
}: HeaderBarProps) {
  const meta = healthMeta[health];
  const startDisabled = running || !hasApiKey || health !== "connected";
  const startTitle = !hasApiKey
    ? "SUBQ_API_KEY is not configured - add it to backend/.env to start a loop (baseline and saved runs remain inspectable)"
    : health !== "connected"
      ? "Backend is offline"
      : running
        ? "A discovery loop is already running"
        : undefined;

  return (
    <header className="sticky top-0 z-20 flex flex-col gap-3 border-b border-hairline bg-panel/80 px-4 py-3 backdrop-blur md:px-6">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="flex min-w-0 items-center gap-3">
          <span className="grid size-9 shrink-0 place-items-center rounded-md border border-hairline bg-background text-optic">
            <OpticMark />
          </span>
          <div className="min-w-0 leading-tight">
            <h1 className="truncate text-sm font-semibold tracking-tight">
              OptoNoyron
            </h1>
            <p className="truncate text-xs text-muted">
              Autonomous Human Optogenetics Lab
            </p>
          </div>
        </div>

        <div className="ml-auto flex flex-wrap items-center gap-2">
          <span className="rounded-full border border-hairline bg-background px-2.5 py-1 font-mono text-xs text-muted">
            {model}
          </span>

          {health === "connected" && (
            <span
              className={`grid size-6 place-items-center rounded-full border border-hairline bg-background ${
                hasApiKey ? "text-emerald" : "text-muted"
              }`}
              title={
                hasApiKey ? "SUBQ_API_KEY configured" : "SUBQ_API_KEY not set"
              }
            >
              <KeyIcon />
            </span>
          )}

          <div
            className="flex items-center gap-2 rounded-full border border-hairline bg-background px-2.5 py-1 text-xs"
            role="status"
            aria-live="polite"
          >
            <span
              className={`size-1.5 rounded-full ${meta.dot} ${
                health === "loading" || running ? "animate-pulse" : ""
              }`}
            />
            <span className={meta.text}>{meta.label}</span>
          </div>

          {health === "error" && (
            <button
              type="button"
              onClick={onRetryHealth}
              className="flex items-center gap-1.5 rounded-full border border-hairline bg-background px-2.5 py-1 text-xs text-muted transition-colors hover:border-crimson/60 hover:text-foreground"
            >
              <RefreshIcon />
              Retry
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="flex min-w-0 flex-1 basis-56 flex-col gap-1 text-[10px] uppercase tracking-[0.14em] text-muted sm:flex-none sm:basis-auto">
          Target Challenge
          <select
            value={challengeId}
            onChange={(event) => onChallengeChange(event.target.value)}
            className={`${selectClass} w-full sm:w-[26rem]`}
            title={
              TARGET_CHALLENGES.find((challenge) => challenge.id === challengeId)
                ?.label
            }
            disabled={running}
          >
            {TARGET_CHALLENGES.map((challenge) => (
              <option key={challenge.id} value={challenge.id}>
                {challenge.label}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-1 text-[10px] uppercase tracking-[0.14em] text-muted">
          Iterations
          <select
            value={iterations}
            onChange={(event) => onIterationsChange(Number(event.target.value))}
            className={`${selectClass} w-20`}
            disabled={running}
          >
            {ITERATION_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        </label>

        <label
          className="flex h-[30px] cursor-pointer items-center gap-1.5 rounded-md border border-hairline bg-background px-2.5 text-[11px] text-muted"
          title="Rank branches by worst-case cohort robustness instead of the reference head"
        >
          <input
            type="checkbox"
            checked={robustnessMode}
            onChange={(event) => onRobustnessChange(event.target.checked)}
            className="accent-optic"
            disabled={running}
          />
          Worst-case cohort
        </label>

        <label className="flex min-w-0 flex-1 basis-56 flex-col gap-1 text-[10px] uppercase tracking-[0.14em] text-muted">
          Saved Runs
          <select
            value={selectedRunId ?? ""}
            onChange={(event) => onRunSelect(event.target.value || null)}
            className={`${selectClass} w-full sm:w-64`}
          >
            <option value="">Baseline (live)</option>
            {runs.map(
              (run) =>
                run.run_id && (
                  <option key={run.run_id} value={run.run_id}>
                    {run.run_id} · {run.status} ·{" "}
                    {run.best_score === null ? "-" : run.best_score.toFixed(2)}
                  </option>
                ),
            )}
          </select>
        </label>

        <button
          type="button"
          onClick={onExport}
          disabled={exportDisabled}
          title={
            exportDisabled
              ? "Select a non-error iteration to export"
              : "Export the selected iteration as wet-lab artifacts"
          }
          className="flex h-[30px] items-center gap-1.5 rounded-md border border-hairline bg-background px-3 text-xs text-muted transition-colors hover:border-optic/50 hover:text-optic disabled:cursor-not-allowed disabled:opacity-50"
        >
          <DownloadIcon />
          Export Run
        </button>

        <button
          type="button"
          onClick={running ? onStop : onStart}
          disabled={!running && startDisabled}
          title={startTitle}
          className={`ml-auto flex h-[30px] items-center gap-2 rounded-md border px-3 text-xs font-medium transition-colors ${
            running
              ? "border-crimson/60 bg-crimson/10 text-crimson hover:bg-crimson/20"
              : "border-optic/50 bg-optic/10 text-optic hover:bg-optic/20 disabled:cursor-not-allowed disabled:border-hairline disabled:bg-background disabled:text-muted"
          }`}
        >
          {running ? (
            <>
              <span className="size-1.5 rounded-full bg-crimson" />
              Stop Discovery Loop
            </>
          ) : (
            <>
              <span className="size-1.5 rounded-full bg-optic" />
              Start Discovery Loop
            </>
          )}
        </button>

        {running && (
          <span
            className="flex min-w-0 basis-full items-center gap-1.5 rounded-full border border-hairline bg-background px-2.5 py-1 text-[10px] text-muted xl:max-w-[18rem] xl:basis-auto"
            title={activeStep ?? "Discovery loop running"}
          >
            <span className="size-1.5 shrink-0 animate-pulse rounded-full bg-optic" />
            <span className="truncate">
              {activeStep ?? "Discovery loop running"}
            </span>
          </span>
        )}

        {!hasApiKey && !running && (
          <span className="text-[11px] text-amber">
            No SUBQ_API_KEY - loop disabled, inspection enabled
          </span>
        )}
      </div>
    </header>
  );
}
