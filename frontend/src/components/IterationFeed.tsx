import { useEffect, useRef } from "react";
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

function percent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

function formatCompact(value: number): string {
  return Number.isInteger(value) ? value.toFixed(0) : value.toFixed(1);
}

function fidelityTone(percentValue: number): string {
  if (percentValue >= 80) return "text-emerald";
  if (percentValue >= 50) return "text-amber";
  return "text-crimson";
}

function ratioTone(percentValue: number): string {
  if (percentValue <= 20) return "text-emerald";
  if (percentValue <= 50) return "text-amber";
  return "text-crimson";
}

function thermalTone(value: number): string {
  return value > 1.0 ? "text-crimson" : "text-emerald";
}

function MetricBadge({ label, value, tone }: { label: string; value: string; tone: string }) {
  return (
    <span className="flex items-center gap-1 rounded border border-hairline bg-background px-1.5 py-0.5 font-mono text-[10px] tabular-nums">
      <span className="text-muted">{label}</span>
      <span className={tone}>{value}</span>
    </span>
  );
}

function metricBadges(metrics: Metrics): ReactElement[] {
  const fidelity = metrics.target_fidelity * 100;
  const desens = metrics.desensitization_ratio * 100;
  const offTarget = metrics.off_target_ratio * 100;
  return [
    <MetricBadge
      key="fidelity"
      label="Fid"
      value={percent(metrics.target_fidelity)}
      tone={fidelityTone(fidelity)}
    />,
    <MetricBadge
      key="thermal"
      label="ΔT"
      value={`${metrics.peak_delta_t_c.toFixed(2)}°C`}
      tone={thermalTone(metrics.peak_delta_t_c)}
    />,
    <MetricBadge
      key="desens"
      label="Desens"
      value={percent(metrics.desensitization_ratio, 0)}
      tone={ratioTone(desens)}
    />,
    <MetricBadge
      key="offtarget"
      label="Off-T"
      value={percent(metrics.off_target_ratio, 0)}
      tone={ratioTone(offTarget)}
    />,
  ];
}

function mutationChips(
  record: IterationRecord,
  reference: IterationRecord | null,
): string[] {
  const current = record.proposal;
  const base = reference?.proposal;
  if (!current || !base) return [];
  const chips: string[] = [];
  if (base.opsin !== current.opsin) {
    chips.push(`Opsin ${base.opsin}→${current.opsin}`);
  }
  if (base.wavelength_nm !== current.wavelength_nm) {
    chips.push(`λ ${base.wavelength_nm}→${current.wavelength_nm}`);
  }
  if (base.pulse_pattern !== current.pulse_pattern) {
    chips.push(`Waveform ${base.pulse_pattern}→${current.pulse_pattern}`);
  }
  if (base.fiber_radius_mm !== current.fiber_radius_mm) {
    chips.push(
      `Beam ${base.fiber_radius_mm.toFixed(2)}→${current.fiber_radius_mm.toFixed(2)} mm`,
    );
  }
  if (base.power_mw !== current.power_mw) {
    chips.push(
      `Power ${base.power_mw.toFixed(0)}→${current.power_mw.toFixed(0)} mW`,
    );
  }
  if (base.frequency_hz !== current.frequency_hz) {
    chips.push(
      `${formatCompact(base.frequency_hz)}→${formatCompact(current.frequency_hz)} Hz`,
    );
  }
  if (base.duty_cycle !== current.duty_cycle) {
    chips.push(
      `Duty ${formatCompact(base.duty_cycle * 100)}→${formatCompact(current.duty_cycle * 100)}%`,
    );
  }
  if (base.target_cell_type !== current.target_cell_type) {
    chips.push(`Target ${base.target_cell_type}→${current.target_cell_type}`);
  }
  return chips;
}

function scoreDeltaTone(delta: number): string {
  if (delta > 0) return "border-emerald/40 bg-emerald/10 text-emerald";
  if (delta < 0) return "border-crimson/40 bg-crimson/10 text-crimson";
  return "border-hairline bg-background text-muted";
}

export default function IterationFeed({
  iterations,
  selectedIteration,
  onSelect,
  activeStep,
  onExport,
}: IterationFeedProps) {
  const cardRefs = useRef(new Map<number, HTMLDivElement>());
  const lastSelectionRef = useRef(selectedIteration);

  useEffect(() => {
    if (lastSelectionRef.current === selectedIteration) return;
    lastSelectionRef.current = selectedIteration;
    cardRefs.current
      .get(selectedIteration)
      ?.scrollIntoView({ block: "nearest" });
  }, [selectedIteration]);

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
          {iterations.map((record, index) => {
            const selected = record.iteration === selectedIteration;
            const isError = record.status === "error";
            const isBaseline = record.iteration === 0;
            const proposal = record.proposal;
            const metrics = record.metrics;
            const reference =
              iterations
                .slice(0, index)
                .reverse()
                .find((item) => item.metrics !== null) ??
              iterations.find((item) => item.iteration === 0) ??
              null;
            const mutations = mutationChips(record, reference);
            const scoreDelta =
              metrics && reference?.metrics
                ? metrics.composite_score - reference.metrics.composite_score
                : null;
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
                ref={(element) => {
                  if (element) {
                    cardRefs.current.set(record.iteration, element);
                  } else {
                    cardRefs.current.delete(record.iteration);
                  }
                }}
                role="button"
                tabIndex={0}
                aria-pressed={selected}
                onClick={() => onSelect(record.iteration)}
                onKeyDown={handleKey}
                className={`flex min-w-0 cursor-pointer flex-col gap-2 rounded-md border p-3 transition-colors ${
                  selected
                    ? "border-optic/70 bg-optic/10 ring-1 ring-optic/30"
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
                  {selected && (
                    <span className="shrink-0 rounded-full border border-optic/50 bg-optic/10 px-2 py-0.5 font-mono text-[9px] uppercase tracking-widest text-optic">
                      Inspecting
                    </span>
                  )}
                  {proposal && (
                    <span
                      className="shrink-0 rounded-full border border-hairline px-2 py-0.5 font-mono text-[10px]"
                      style={{ color: wavelengthColor }}
                    >
                      {proposal.opsin} · {proposal.wavelength_nm} nm
                    </span>
                  )}
                  {(record.branches?.length ?? 0) > 1 && (
                    <span
                      className="shrink-0 rounded-full border border-hairline bg-background px-2 py-0.5 font-mono text-[9px] text-muted"
                      title="Savant explored multiple branches; the highest-scoring branch is shown"
                    >
                      {record.branches?.length} branches tested
                    </span>
                  )}
                  {metrics && (
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] tabular-nums ${scoreDeltaTone(
                        scoreDelta ?? 0,
                      )}`}
                      title={
                        scoreDelta === null
                          ? "Composite score"
                          : "Composite score delta vs previous scored iteration"
                      }
                    >
                      {metrics.composite_score.toFixed(2)}
                      {scoreDelta !== null &&
                        ` (${scoreDelta >= 0 ? "+" : ""}${scoreDelta.toFixed(2)})`}
                    </span>
                  )}
                  {record.repair_used && (
                    <span className="shrink-0 rounded-full border border-amber/40 bg-amber/10 px-2 py-0.5 font-mono text-[10px] text-amber">
                      repaired
                    </span>
                  )}
                </div>

                {proposal?.hypothesis_rationale && (
                  <p className="line-clamp-2 text-[11px] leading-relaxed text-muted">
                    {proposal.hypothesis_rationale}
                  </p>
                )}

                {!isBaseline && mutations.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1">
                    {mutations.slice(0, 5).map((chip) => (
                      <span
                        key={chip}
                        className="rounded-full border border-hairline bg-background px-2 py-0.5 font-mono text-[9px] tabular-nums text-muted"
                      >
                        {chip}
                      </span>
                    ))}
                    {mutations.length > 5 && (
                      <span className="font-mono text-[9px] text-muted">
                        +{mutations.length - 5} more
                      </span>
                    )}
                  </div>
                )}

                {isError && record.error && (
                  <p className="rounded border border-crimson/40 bg-crimson/5 px-2 py-1 font-mono text-[10px] text-crimson">
                    {record.error}
                  </p>
                )}

                {(metrics || !isError) && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    {metrics && metricBadges(metrics)}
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
