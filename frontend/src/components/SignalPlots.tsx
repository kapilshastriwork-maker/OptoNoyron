import { useRef, useState } from "react";
import type { ReactNode } from "react";

import type { IterationRecord } from "../types";
import {
  POPULATION_COLORS,
  POPULATION_LABELS,
  populationForNeuron,
} from "../types";

const VIEW_WIDTH = 1000;
const LIGHT_HEIGHT = 78;
const CURRENT_HEIGHT = 128;
const RASTER_HEIGHT = 112;
const PAD_Y = 8;

interface SignalPlotsProps {
  iteration: IterationRecord | null;
}

function extent(values: number[]): [number, number] {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (max - min < 1e-9) return [min - 1, max + 1];
  return [min, max];
}

function TracePanel({
  title,
  legend,
  height,
  children,
}: {
  title: string;
  legend: ReactNode;
  height: number;
  children: ReactNode;
}) {
  return (
    <div className="rounded-md border border-hairline bg-background/60">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-hairline px-3 py-1.5">
        <span className="text-[10px] font-medium uppercase tracking-[0.16em] text-muted">
          {title}
        </span>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[10px] tabular-nums text-muted">
          {legend}
        </div>
      </div>
      <div className="px-3 py-2" style={{ height }}>
        {children}
      </div>
    </div>
  );
}

function LegendDot({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="size-1.5 rounded-full" style={{ backgroundColor: color }} />
      {label}
    </span>
  );
}

export default function SignalPlots({ iteration }: SignalPlotsProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [cursorFraction, setCursorFraction] = useState<number | null>(null);
  const visualization = iteration?.visualization ?? null;

  const times = visualization?.time_ms ?? [];
  const t0 = times.length ? times[0] : 0;
  const t1 = times.length ? times[times.length - 1] : 1;
  const span = t1 - t0 || 1;
  const xFor = (time: number) => ((time - t0) / span) * VIEW_WIDTH;

  const linePath = (
    values: number[],
    toY: (value: number) => number,
  ): string =>
    values
      .map((value, index) => {
        const x = xFor(times[index] ?? t0);
        const y = toY(value);
        return `${index === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(" ");

  const areaPath = (
    values: number[],
    toY: (value: number) => number,
    bottom: number,
  ): string => {
    const line = linePath(values, toY);
    if (!line) return "";
    return `${line} L${VIEW_WIDTH},${bottom} L0,${bottom} Z`;
  };

  const lightValues = visualization?.light_mw_mm2 ?? [];
  const recoveryValues = visualization?.recovery_light_mw_mm2 ?? [];
  const hasRecovery = recoveryValues.some((value) => value > 0);
  const lightMax = Math.max(1e-9, ...lightValues, ...recoveryValues);
  const toLightY = (value: number) =>
    LIGHT_HEIGHT - PAD_Y - (value / lightMax) * (LIGHT_HEIGHT - 2 * PAD_Y);

  const photocurrentValues = visualization?.photocurrent_pa ?? [];
  const membraneValues = visualization?.membrane_mv ?? [];
  const [currentMin, currentMax] = extent(photocurrentValues);
  const [membraneMin, membraneMax] = extent(membraneValues);
  const toCurrentY = (value: number) =>
    CURRENT_HEIGHT -
    PAD_Y -
    ((value - currentMin) / (currentMax - currentMin)) *
      (CURRENT_HEIGHT - 2 * PAD_Y);
  const toMembraneY = (value: number) =>
    CURRENT_HEIGHT -
    PAD_Y -
    ((value - membraneMin) / (membraneMax - membraneMin)) *
      (CURRENT_HEIGHT - 2 * PAD_Y);

  const raster = visualization?.spike_raster;
  const cursorX = cursorFraction === null ? null : cursorFraction * VIEW_WIDTH;

  const handlePointer = (clientX: number) => {
    const element = containerRef.current;
    if (!element) return;
    const rect = element.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    setCursorFraction(fraction);
  };

  const cursorTime =
    cursorFraction === null ? null : t0 + cursorFraction * span;

  return (
    <section className="flex min-w-0 flex-col gap-3 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Signal Traces
        </h2>
        <span className="font-mono text-[10px] tabular-nums text-muted">
          Iter {iteration?.iteration ?? "-"} ·{" "}
          {cursorTime === null
            ? "hover to inspect"
            : `t = ${cursorTime.toFixed(1)} ms`}
        </span>
      </div>

      {!visualization ? (
        <div className="grid h-40 place-items-center rounded-md border border-dashed border-hairline text-xs text-muted">
          No signal data loaded
        </div>
      ) : (
        <div
          ref={containerRef}
          className="flex flex-col gap-2"
          onMouseMove={(event) => handlePointer(event.clientX)}
          onMouseLeave={() => setCursorFraction(null)}
        >
          <TracePanel
            title="Optical Pulse Train"
            height={LIGHT_HEIGHT}
            legend={
              <>
                <LegendDot color="#38BDF8" label="Primary" />
                {hasRecovery && <LegendDot color="#F59E0B" label="Recovery" />}
                <span>max {lightMax.toExponential(2)} mW/mm²</span>
              </>
            }
          >
            <svg
              width="100%"
              height={LIGHT_HEIGHT}
              viewBox={`0 0 ${VIEW_WIDTH} ${LIGHT_HEIGHT}`}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              <path
                d={areaPath(lightValues, toLightY, LIGHT_HEIGHT - PAD_Y)}
                fill="#38BDF8"
                opacity={0.16}
              />
              <path
                d={linePath(lightValues, toLightY)}
                fill="none"
                stroke="#38BDF8"
                strokeWidth={1.5}
                vectorEffect="non-scaling-stroke"
              />
              {hasRecovery && (
                <path
                  d={linePath(recoveryValues, toLightY)}
                  fill="none"
                  stroke="#F59E0B"
                  strokeWidth={1.5}
                  vectorEffect="non-scaling-stroke"
                />
              )}
              {cursorX !== null && (
                <line
                  x1={cursorX}
                  x2={cursorX}
                  y1={0}
                  y2={LIGHT_HEIGHT}
                  stroke="#8B9BB4"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </svg>
          </TracePanel>

          <TracePanel
            title="Opsin Photocurrent & Membrane"
            height={CURRENT_HEIGHT}
            legend={
              <>
                <LegendDot color="#F43F5E" label="I_opsin" />
                <LegendDot color="#10B981" label="V_m" />
                <span>
                  {currentMin.toFixed(1)}…{currentMax.toFixed(1)} pA
                </span>
                <span>
                  {membraneMin.toFixed(1)}…{membraneMax.toFixed(1)} mV
                </span>
              </>
            }
          >
            <svg
              width="100%"
              height={CURRENT_HEIGHT}
              viewBox={`0 0 ${VIEW_WIDTH} ${CURRENT_HEIGHT}`}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {[0.25, 0.5, 0.75].map((fraction) => (
                <line
                  key={fraction}
                  x1={0}
                  x2={VIEW_WIDTH}
                  y1={CURRENT_HEIGHT * fraction}
                  y2={CURRENT_HEIGHT * fraction}
                  stroke="#1C2536"
                  strokeWidth={1}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              <path
                d={areaPath(
                  photocurrentValues,
                  toCurrentY,
                  CURRENT_HEIGHT - PAD_Y,
                )}
                fill="#F43F5E"
                opacity={0.14}
              />
              <path
                d={linePath(photocurrentValues, toCurrentY)}
                fill="none"
                stroke="#F43F5E"
                strokeWidth={1.5}
                vectorEffect="non-scaling-stroke"
              />
              <path
                d={linePath(membraneValues, toMembraneY)}
                fill="none"
                stroke="#10B981"
                strokeWidth={1.2}
                vectorEffect="non-scaling-stroke"
              />
              {cursorX !== null && (
                <line
                  x1={cursorX}
                  x2={cursorX}
                  y1={0}
                  y2={CURRENT_HEIGHT}
                  stroke="#8B9BB4"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </svg>
          </TracePanel>

          <TracePanel
            title="Neural Spike Raster"
            height={RASTER_HEIGHT}
            legend={
              <>
                {(Object.keys(POPULATION_LABELS) as Array<keyof typeof POPULATION_LABELS>).map(
                  (population) => (
                    <LegendDot
                      key={population}
                      color={POPULATION_COLORS[population]}
                      label={POPULATION_LABELS[population]}
                    />
                  ),
                )}
                <span>{raster?.times_ms.length ?? 0} spikes</span>
              </>
            }
          >
            <svg
              width="100%"
              height={RASTER_HEIGHT}
              viewBox={`0 0 ${VIEW_WIDTH} ${RASTER_HEIGHT}`}
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {raster?.times_ms.map((time, index) => {
                const neuron = raster.neuron_ids[index] ?? 0;
                const y =
                  (Math.min(neuron, 199) / 200) * (RASTER_HEIGHT - PAD_Y * 2) +
                  PAD_Y;
                return (
                  <line
                    key={`${index}-${time}`}
                    x1={xFor(time)}
                    x2={xFor(time)}
                    y1={y - 2}
                    y2={y + 2}
                    stroke={POPULATION_COLORS[populationForNeuron(neuron)]}
                    strokeWidth={1}
                    opacity={0.8}
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
              {cursorX !== null && (
                <line
                  x1={cursorX}
                  x2={cursorX}
                  y1={0}
                  y2={RASTER_HEIGHT}
                  stroke="#8B9BB4"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </svg>
          </TracePanel>

          <div className="flex justify-between px-1 font-mono text-[9px] tabular-nums text-muted">
            {[0, 0.25, 0.5, 0.75, 1].map((fraction) => (
              <span key={fraction}>{(t0 + fraction * span).toFixed(0)} ms</span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
