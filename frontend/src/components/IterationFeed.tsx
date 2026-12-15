import type { KeyboardEvent, ReactElement } from "react";

import type { IterationRecord, Metrics } from "../types";
import { WAVELENGTH_COLORS } from "../types";

interface IterationFeedProps {
  iterations: IterationRecord[];
  selectedIteration: number;
  onSelect: (iteration: number) => void;
  activeStep: string | null;
  onExport: (iteration: number) => void;
}

function formatDelta(value: number, digits = 3): string {
  const rounded = Number(value.toFixed(digits));
  return `${rounded >= 0 ? "+" : ""}${rounded}`;
}

function MetricBadge({
  label,
  value,
  delta,
  tone,
}: {
  label: string;
  value: string;
  delta?: string;
  tone?: string;
}) {
  return (
    <span className="flex items-center gap-1 rounded border border-hairline bg-background px-1.5 py-0.5 font-mono text-[10px] tabular-nums">
      <span className="text-muted">{label}</span>
      <span className="text-foreground">{value}</span>
      {delta && (
        <span className={tone ?? "text-muted"}>{delta}</span>
      )}
    </span>
  );
}

function metricBadges(
  metrics: Metrics,
  baseline: Metrics | null,
): ReactElement[] {
  const delta = (current: number, reference: number | undefined) =>
    reference === undefined ? undefined : formatDelta(current - reference);
  const toneFor = (value: number | undefined, betterWhenHigher: boolean) => {
    if (value === undefined || value === 0) return "text-muted";
    const positive = value > 0;
    const good = betterWhenHigher ? positive : !positive;
    return good ? "text-emerald" : "text-crimson";
  };
  const fidelityDelta = delta(metrics.target_fidelity, baseline?.target_fidelity);
  const thermalDelta = delta(metrics.peak_delta_t_c, baseline?.peak_delta_t_c);
  const desensDelta = delta(
    metrics.desensitization_ratio,
    baseline?.desensitization_ratio,
  );
  const offTargetDelta = delta(
    metrics.off_target_ratio,
    baseline?.off_target_ratio,
  );
  const scoreDelta = delta(metrics.composite_score, baseline?.composite_score);

  return [
    <MetricBadge
      key="fidelity"
      label="Fid"
      value={`${(metrics.target_fidelity * 100).toFixed(1)}%`}
      delta={fidelityDelta}
      tone={toneFor(fidelityDelta ? Number(fidelityDelta) : undefined, true)}
    />,
    <MetricBadge
      key="thermal"
      label="ΔT"
      value={`${metrics.peak_delta_t_c.toFixed(2)}°C`}
      delta={thermalDelta}
      tone={toneFor(thermalDelta ? Number(thermalDelta) : undefined, false)}
    />,
    <MetricBadge
      key="desens"
      label="Desens"
      value={metrics.desensitization_ratio.toFixed(2)}
      delta={desensDelta}
      tone={toneFor(desensDelta ? Number(desensDelta) : undefined, false)}
    />,
    <MetricBadge
      key="offtarget"
      label="Off-T"
      value={metrics.off_target_ratio.toFixed(2)}
      delta={offTargetDelta}
      tone={toneFor(offTargetDelta ? Number(offTargetDelta) : undefined, false)}
    />,
    <MetricBadge
      key="score"
      label="Score Δ"
      value={formatDelta(Number(scoreDelta ?? 0), 2)}
      tone={
        scoreDelta === undefined
          ? "text-muted"
          : Number(scoreDelta) >= 0
            ? "text-emerald"
            : "text-crimson"
      }
    />,
  ];
}

export default function IterationFeed({
  iterations,
  selectedIteration,
  onSelect,
  activeStep,
  onExport,
}: IterationFeedProps) {
  const baselineMetrics =
    iterations.find((record) => record.iteration === 0)?.metrics ?? null;

  return (
    <section className="flex min-w-0 flex-col gap-3 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Discovery Log
        </h2>
        <span className="flex min-h-4 min-w-0 items-center gap-1.5 text-[11px] text-muted">
          {activeStep ? (
            <>
              <span className="size-1.5 shrink-0 animate-pulse rounded-full bg-optic" />
              <span className="truncate">{activeStep}</span>
            </>
          ) : (
            <span>
              {iterations.length} iteration
              {iterations.length === 1 ? "" : "s"} loaded
            </span>
          )}
        </span>
      </div>

      {iterations.length === 0 ? (
        <div className="grid h-40 place-items-center rounded-md border border-dashed border-hairline text-xs text-muted">
          No iterations yet - baseline loads on connect
        </div>
      ) : (
        <div className="flex max-h-[560px] flex-col gap-2 overflow-y-auto pr-1">
          {iterations.map((record) => {
            const selected = record.iteration === selectedIteration;
            const isError = record.status === "error";
            const proposal = record.proposal;
            const metrics = record.metrics;
            const wavelengthColor = proposal
              ? (WAVELENGTH_COLORS[proposal.wavelength_nm] ?? "#8B9BB4")
              : "#8B9BB4";
            const cachedPct =
              record.usage.prompt_tokens > 0
                ? (record.usage.cached_tokens / record.usage.prompt_tokens) * 100
                : null;

            const handleKey = (event: KeyboardEvent<HTMLDivElement>) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelect(record.iteration);
              }
            };

            return (
              <div
                key={record.iteration}
                role="button"
                tabIndex={0}
                aria-pressed={selected}
                onClick={() => onSelect(record.iteration)}
                onKeyDown={handleKey}
                className={`flex min-w-0 cursor-pointer flex-col gap-2 rounded-md border p-3 transition-colors ${
                  selected
                    ? "border-optic/60 bg-optic/5"
                    : "border-hairline bg-background/40 hover:bg-background"
                }`}
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                      selected
                        ? "bg-optic/15 text-optic"
                        : "bg-hairline/60 text-muted"
                    }`}
                  >
                    Iter {String(record.iteration).padStart(2, "0")}
                  </span>
                  <span
                    className={`size-1.5 rounded-full ${
                      isError ? "bg-crimson" : "bg-emerald"
                    }`}
                  />
                  <h3 className="min-w-0 flex-1 truncate text-xs font-medium text-foreground">
                    {proposal?.hypothesis_title ??
                      (isError ? "Iteration failed" : "Untitled hypothesis")}
                  </h3>
                  {proposal && (
                    <span
                      className="shrink-0 rounded-full border border-hairline px-2 py-0.5 font-mono text-[10px]"
                      style={{ color: wavelengthColor }}
                    >
                      {proposal.opsin} · {proposal.wavelength_nm} nm ·{" "}
                      {proposal.pulse_pattern}
                    </span>
                  )}
                  {record.repair_used && (
                    <span className="shrink-0 rounded-full border border-amber/40 bg-amber/10 px-2 py-0.5 font-mono text-[10px] text-amber">
                      repaired
                    </span>
                  )}
                </div>

                {proposal?.hypothesis_rationale && (
                  <p className="line-clamp-3 text-[11px] leading-relaxed text-muted">
                    {proposal.hypothesis_rationale}
                  </p>
                )}

                {isError && record.error && (
                  <p className="rounded border border-crimson/40 bg-crimson/5 px-2 py-1 font-mono text-[10px] text-crimson">
                    {record.error}
                  </p>
                )}

                {(metrics || !isError) && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    {metrics && metricBadges(metrics, baselineMetrics)}
                    {!isError && (
                      <button
                        type="button"
                        onClick={(event) => {
                          event.stopPropagation();
                          onExport(record.iteration);
                        }}
                        className="ml-auto flex shrink-0 items-center gap-1 rounded border border-hairline bg-background px-1.5 py-0.5 font-mono text-[10px] text-muted transition-colors hover:border-optic/50 hover:text-optic"
                      >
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
                        Export Real-Life Protocol
                      </button>
                    )}
                  </div>
                )}

                {record.clamped_fields.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {record.clamped_fields.map((field) => (
                      <span
                        key={field}
                        className="rounded-full border border-amber/40 bg-amber/10 px-2 py-0.5 font-mono text-[10px] text-amber"
                        title="Value was clamped to a safe range"
                      >
                        {field}
                      </span>
                    ))}
                  </div>
                )}

                {record.reasoning && (
                  <details
                    className="group"
                    onClick={(event) => event.stopPropagation()}
                  >
                    <summary className="cursor-pointer list-none font-mono text-[10px] text-muted transition-colors hover:text-foreground">
                      <span className="group-open:hidden">
                        ▸ Savant reasoning
                      </span>
                      <span className="hidden group-open:inline">
                        ▾ Savant reasoning
                      </span>
                    </summary>
                    <pre className="mt-1.5 max-h-40 overflow-y-auto whitespace-pre-wrap rounded border border-hairline bg-background p-2 font-mono text-[10px] leading-relaxed text-muted">
                      {record.reasoning}
                    </pre>
                  </details>
                )}

                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[9px] tabular-nums text-muted">
                  <span>{record.model}</span>
                  {record.usage.prompt_tokens > 0 && (
                    <>
                      <span>
                        {record.usage.prompt_tokens.toLocaleString()} prompt
                      </span>
                      <span>
                        {cachedPct === null ? "-" : `${cachedPct.toFixed(0)}%`}{" "}
                        cached
                      </span>
                      <span>
                        {record.usage.completion_tokens.toLocaleString()}{" "}
                        completion
                      </span>
                    </>
                  )}
                  <span className="ml-auto">
                    {record.timestamp.slice(0, 19).replace("T", " ")}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
