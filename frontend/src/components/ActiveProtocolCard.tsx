import { useState } from "react";

import type { IterationRecord } from "../types";
import { WAVELENGTH_COLORS } from "../types";

interface ActiveProtocolCardProps {
  iteration: IterationRecord | null;
  baseline: IterationRecord | null;
  previous: IterationRecord | null;
}

type Tone = "safe" | "warn" | "danger" | "muted";

const TONE_STYLES: Record<
  Tone,
  { text: string; border: string; bg: string; dot: string }
> = {
  safe: {
    text: "text-emerald",
    border: "border-emerald/35",
    bg: "bg-emerald/5",
    dot: "bg-emerald",
  },
  warn: {
    text: "text-amber",
    border: "border-amber/35",
    bg: "bg-amber/5",
    dot: "bg-amber",
  },
  danger: {
    text: "text-crimson",
    border: "border-crimson/35",
    bg: "bg-crimson/5",
    dot: "bg-crimson",
  },
  muted: {
    text: "text-muted",
    border: "border-hairline",
    bg: "bg-background",
    dot: "bg-muted",
  },
};

const THERMAL_LIMIT_C = 1.0;

const COHORT_SHORT_LABELS: Record<string, string> = {
  reference: "Ref",
  thick_skull: "Skull+",
  high_melanin: "Melanin",
  deep_target: "Deep",
  misaligned_thin_skull: "Misalign",
};

function asPercent(fraction: number): number {
  return fraction * 100;
}

function formatPercent(fraction: number, digits = 1): string {
  return `${asPercent(fraction).toFixed(digits)}%`;
}

function formatCompact(value: number): string {
  return Number.isInteger(value) ? value.toFixed(0) : value.toFixed(1);
}

function fidelityTone(percent: number): Tone {
  if (percent >= 80) return "safe";
  if (percent >= 50) return "warn";
  return "danger";
}

function ratioTone(percent: number): Tone {
  if (percent <= 20) return "safe";
  if (percent <= 50) return "warn";
  return "danger";
}

function thermalTone(delta: number): Tone {
  if (delta > THERMAL_LIMIT_C) return "danger";
  if (delta > THERMAL_LIMIT_C / 2) return "warn";
  return "safe";
}

function SpecCell({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: string;
}) {
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <span className="text-[9px] uppercase tracking-[0.14em] text-muted">
        {label}
      </span>
      <span
        className="truncate font-mono text-[11px] tabular-nums text-foreground"
        style={accent ? { color: accent } : undefined}
        title={value}
      >
        {value}
      </span>
    </div>
  );
}

function ScoreTile({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: string;
  sub?: string;
  tone: Tone;
}) {
  const styles = TONE_STYLES[tone];
  return (
    <div
      className={`flex min-w-0 flex-col gap-1 rounded-md border px-2.5 py-2 ${styles.border} ${styles.bg}`}
    >
      <div className="flex items-center gap-1.5">
        <span className={`size-1.5 rounded-full ${styles.dot}`} />
        <span className="truncate text-[9px] uppercase tracking-[0.14em] text-muted">
          {label}
        </span>
      </div>
      <span className={`font-mono text-base tabular-nums ${styles.text}`}>
        {value}
      </span>
      {sub && <span className="font-mono text-[9px] text-muted">{sub}</span>}
    </div>
  );
}

export default function ActiveProtocolCard({
  iteration,
  baseline,
  previous,
}: ActiveProtocolCardProps) {
  const [compareMode, setCompareMode] = useState<"baseline" | "previous">(
    "baseline",
  );
  const proposal = iteration?.proposal ?? null;
  const metrics = iteration?.metrics ?? null;
  const irradiance =
    iteration?.diagnostics?.target_irradiance_mw_mm2 ?? 0;
  const cohort = iteration?.cohort ?? null;
  const hardware = iteration?.hardware_safety ?? null;

  const wavelength = proposal?.wavelength_nm ?? null;
  const wavelengthColor =
    wavelength === null
      ? "#8B9BB4"
      : (WAVELENGTH_COLORS[wavelength] ?? "#8B9BB4");

  const fidelityPct = metrics ? asPercent(metrics.target_fidelity) : null;
  const desensPct = metrics ? asPercent(metrics.desensitization_ratio) : null;
  const offTargetPct = metrics ? asPercent(metrics.off_target_ratio) : null;
  const thermal = metrics?.peak_delta_t_c ?? null;
  const safetyTone: Tone =
    thermal === null ? "muted" : thermal > THERMAL_LIMIT_C ? "danger" : "safe";
  const safetyStyles = TONE_STYLES[safetyTone];

  const chips: string[] = [];
  const reference =
    compareMode === "baseline" ? baseline : (previous ?? baseline);
  const referenceProposal = reference?.proposal ?? null;
  const referenceMetrics = reference?.metrics ?? null;
  const referenceLabel =
    compareMode === "baseline"
      ? "Baseline"
      : `Iter ${String(reference?.iteration ?? 0).padStart(2, "0")}`;
  if (iteration && iteration.iteration > 0 && referenceProposal && proposal) {
    if (referenceProposal.opsin !== proposal.opsin) {
      chips.push(`Opsin ${referenceProposal.opsin} → ${proposal.opsin}`);
    }
    if (referenceProposal.wavelength_nm !== proposal.wavelength_nm) {
      chips.push(
        `λ ${referenceProposal.wavelength_nm} → ${proposal.wavelength_nm} nm`,
      );
    }
    if (referenceProposal.power_mw !== proposal.power_mw) {
      chips.push(
        `Power ${referenceProposal.power_mw.toFixed(0)} → ${proposal.power_mw.toFixed(0)} mW`,
      );
    }
    if (referenceProposal.fiber_radius_mm !== proposal.fiber_radius_mm) {
      chips.push(
        `Fiber ${referenceProposal.fiber_radius_mm.toFixed(2)} → ${proposal.fiber_radius_mm.toFixed(2)} mm`,
      );
    }
    if (referenceProposal.pulse_pattern !== proposal.pulse_pattern) {
      chips.push(
        `${referenceProposal.pulse_pattern} → ${proposal.pulse_pattern}`,
      );
    }
    if (referenceProposal.frequency_hz !== proposal.frequency_hz) {
      chips.push(
        `${formatCompact(referenceProposal.frequency_hz)} → ${formatCompact(proposal.frequency_hz)} Hz`,
      );
    }
    if (referenceProposal.duty_cycle !== proposal.duty_cycle) {
      chips.push(
        `Duty ${formatCompact(referenceProposal.duty_cycle * 100)} → ${formatCompact(proposal.duty_cycle * 100)}%`,
      );
    }
    if (referenceProposal.target_depth_mm !== proposal.target_depth_mm) {
      chips.push(
        `Depth ${referenceProposal.target_depth_mm.toFixed(2)} → ${proposal.target_depth_mm.toFixed(2)} mm`,
      );
    }
    if (referenceProposal.target_cell_type !== proposal.target_cell_type) {
      chips.push(
        `Target ${referenceProposal.target_cell_type} → ${proposal.target_cell_type}`,
      );
    }
  }
  if (referenceMetrics && metrics) {
    if (referenceMetrics.peak_delta_t_c !== metrics.peak_delta_t_c) {
      chips.push(
        `ΔT ${referenceMetrics.peak_delta_t_c.toFixed(2)} → ${metrics.peak_delta_t_c.toFixed(2)} °C`,
      );
    }
    if (referenceMetrics.target_fidelity !== metrics.target_fidelity) {
      chips.push(
        `Fid ${formatPercent(referenceMetrics.target_fidelity)} → ${formatPercent(metrics.target_fidelity)}`,
      );
    }
    if (referenceMetrics.composite_score !== metrics.composite_score) {
      const delta = metrics.composite_score - referenceMetrics.composite_score;
      chips.push(
        `Score ${referenceMetrics.composite_score.toFixed(2)} → ${metrics.composite_score.toFixed(2)} (${delta >= 0 ? "+" : ""}${delta.toFixed(2)})`,
      );
    }
  }

  return (
    <section className="flex min-w-0 shrink-0 flex-col gap-3 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Active Protocol &amp; Safety Envelope
        </h2>
        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-muted">
          <div className="flex items-center gap-0.5 rounded-md border border-hairline bg-background p-0.5">
            <button
              type="button"
              onClick={() => setCompareMode("baseline")}
              className={`rounded px-1.5 py-0.5 text-[9px] transition-colors ${
                compareMode === "baseline"
                  ? "bg-hairline/70 text-foreground"
                  : "text-muted hover:text-foreground"
              }`}
            >
              vs Base
            </button>
            <button
              type="button"
              onClick={() => setCompareMode("previous")}
              disabled={!previous}
              className={`rounded px-1.5 py-0.5 text-[9px] transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                compareMode === "previous"
                  ? "bg-hairline/70 text-foreground"
                  : "text-muted hover:text-foreground"
              }`}
            >
              vs Prev
            </button>
          </div>
          <span className="rounded border border-hairline px-1.5 py-0.5 tabular-nums">
            Iter {String(iteration?.iteration ?? 0).padStart(2, "0")}
          </span>
          <span
            className={`flex items-center gap-1 rounded-full border px-2 py-0.5 ${safetyStyles.border} ${safetyStyles.bg} ${safetyStyles.text}`}
            title={
              thermal === null
                ? "No thermal data"
                : `Peak ΔT ${thermal.toFixed(2)} °C vs +${THERMAL_LIMIT_C.toFixed(1)} °C limit`
            }
          >
            <span className={`size-1.5 rounded-full ${safetyStyles.dot}`} />
            {thermal === null
              ? "NO DATA"
              : thermal > THERMAL_LIMIT_C
                ? "ΔT EXCEEDED"
                : "SAFE"}
          </span>
        </div>
      </div>

      {proposal ? (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-5">
          <SpecCell label="Opsin" value={proposal.opsin} />
          <SpecCell
            label="Wavelength"
            value={`${proposal.wavelength_nm} nm`}
            accent={wavelengthColor}
          />
          <SpecCell
            label="Beam / Focus"
            value={`${proposal.fiber_radius_mm.toFixed(2)} mm · ${proposal.target_depth_mm.toFixed(2)} mm`}
          />
          <SpecCell
            label="Pulse"
            value={`${proposal.pulse_pattern} · ${formatCompact(proposal.frequency_hz)} Hz · ${formatCompact(proposal.duty_cycle * 100)}%`}
          />
          <SpecCell
            label="Power / Fluence"
            value={`${proposal.power_mw.toFixed(0)} mW · ${irradiance.toExponential(2)}`}
          />
        </div>
      ) : (
        <p className="text-[11px] text-muted">
          No protocol available for this iteration.
        </p>
      )}

      <div className="grid grid-cols-2 gap-2">
        <ScoreTile
          label="Target Fidelity"
          value={metrics ? formatPercent(metrics.target_fidelity) : "–"}
          sub="≥ 80% nominal"
          tone={fidelityPct === null ? "muted" : fidelityTone(fidelityPct)}
        />
        <ScoreTile
          label="Thermal Safety"
          value={thermal === null ? "–" : `${thermal.toFixed(2)} °C`}
          sub={`limit +${THERMAL_LIMIT_C.toFixed(1)} °C`}
          tone={thermal === null ? "muted" : thermalTone(thermal)}
        />
        <ScoreTile
          label="Desensitization"
          value={
            metrics ? formatPercent(metrics.desensitization_ratio) : "–"
          }
          sub="≤ 20% nominal"
          tone={desensPct === null ? "muted" : ratioTone(desensPct)}
        />
        <ScoreTile
          label="Off-Target Spill"
          value={metrics ? formatPercent(metrics.off_target_ratio) : "–"}
          sub="≤ 20% nominal"
          tone={offTargetPct === null ? "muted" : ratioTone(offTargetPct)}
        />
      </div>

      <div className="flex flex-wrap items-center gap-1.5 font-mono text-[9px]">
        {hardware && (
          <span
            className={`flex items-center gap-1 rounded-full border px-2 py-0.5 ${
              hardware.status === "pass"
                ? "border-emerald/40 bg-emerald/10 text-emerald"
                : hardware.status === "warn"
                  ? "border-amber/40 bg-amber/10 text-amber"
                  : "border-crimson/40 bg-crimson/10 text-crimson"
            }`}
            title={hardware.standard}
          >
            ANSI skin {hardware.status.toUpperCase()} ·{" "}
            {hardware.worst_exposure_ratio.toFixed(2)}× MPE
          </span>
        )}
        {hardware && (
          <span className="rounded-full border border-hairline bg-background px-2 py-0.5 text-muted">
            {hardware.commercial_wavelength_nm} nm diode
            {hardware.commercial_wavelength_exact ? "" : " (nearest)"}
          </span>
        )}
        {cohort && (
          <span
            className={`rounded-full border px-2 py-0.5 ${
              cohort.pass_count >= 4
                ? "border-emerald/40 bg-emerald/10 text-emerald"
                : "border-crimson/40 bg-crimson/10 text-crimson"
            }`}
            title={`Worst ΔT ${cohort.worst_case_delta_t_c.toFixed(2)} °C · min fidelity ${(cohort.min_fidelity * 100).toFixed(1)}% · fidelity basis: ${cohort.fidelity_basis}`}
          >
            Cohort {cohort.pass_rate} · worst ΔT{" "}
            {cohort.worst_case_delta_t_c.toFixed(2)} °C · min Fid{" "}
            {(cohort.min_fidelity * 100).toFixed(0)}%
          </span>
        )}
      </div>

      {cohort && (
        <div className="grid grid-cols-5 gap-1">
          {cohort.patients.map((patient) => {
            const passed = patient.status === "pass";
            return (
              <div
                key={patient.id}
                title={`${patient.label}\nFidelity ${(patient.fidelity * 100).toFixed(1)}% · ΔT ${patient.peak_delta_t_c.toFixed(2)} °C · ${patient.status.toUpperCase()}`}
                className={`flex min-w-0 flex-col items-center gap-0.5 rounded border px-1 py-1 ${
                  passed
                    ? "border-emerald/30 bg-emerald/5"
                    : "border-crimson/30 bg-crimson/5"
                }`}
              >
                <span
                  className={`h-0.5 w-full rounded-full ${passed ? "bg-emerald" : "bg-crimson"}`}
                />
                <span className="max-w-full truncate text-center font-mono text-[8px] text-muted">
                  {COHORT_SHORT_LABELS[patient.id] ?? patient.id}
                </span>
                <span className="font-mono text-[8px] tabular-nums text-foreground">
                  {(patient.fidelity * 100).toFixed(0)}%
                </span>
              </div>
            );
          })}
        </div>
      )}

      {iteration && iteration.iteration > 0 && (
        <div className="flex flex-col gap-1.5 rounded-md border border-hairline bg-background/50 px-2.5 py-2">
          <span className="text-[9px] uppercase tracking-[0.14em] text-muted">
            vs. {referenceLabel}
          </span>
          <div className="flex flex-wrap gap-1">
            {chips.length > 0 ? (
              chips.map((chip) => (
                <span
                  key={chip}
                  className="rounded-full border border-hairline bg-background px-2 py-0.5 font-mono text-[9px] tabular-nums text-muted"
                >
                  {chip}
                </span>
              ))
            ) : (
              <span className="font-mono text-[9px] text-muted">
                Protocol unchanged from baseline
              </span>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
