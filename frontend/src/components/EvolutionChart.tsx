import { useEffect, useId, useRef, useState } from "react";

import type { IterationRecord } from "../types";

const MARGIN = { top: 14, right: 14, bottom: 24, left: 34 };
const CHART_HEIGHT = 260;
const THERMAL_LIMIT_C = 1.0;

interface EvolutionChartProps {
  iterations: IterationRecord[];
  selectedIteration: number;
  onSelect: (iteration: number) => void;
}

export default function EvolutionChart({
  iterations,
  selectedIteration,
  onSelect,
}: EvolutionChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0 });
  const [hoveredIteration, setHoveredIteration] = useState<number | null>(null);
  const gradientId = useId().replace(/:/g, "");

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const width = Math.floor(entry.contentRect.width);
      setSize((previous) => (previous.width === width ? previous : { width }));
    });
    observer.observe(element);
    setSize({ width: Math.floor(element.clientWidth) });
    return () => observer.disconnect();
  }, []);

  const width = size.width;
  const height = CHART_HEIGHT;

  const points = iterations.filter(
    (record): record is IterationRecord & {
      metrics: NonNullable<IterationRecord["metrics"]>;
    } => record.metrics !== null,
  );
  const baselineScore =
    iterations.find((record) => record.iteration === 0)?.metrics
      ?.composite_score ?? 0;
  const bestPoint = points.reduce<IterationRecord | null>(
    (best, record) =>
      best === null ||
      (record.metrics?.composite_score ?? -Infinity) >
        (best.metrics?.composite_score ?? -Infinity)
        ? record
        : best,
    null,
  );
  const maxIteration = iterations.reduce(
    (maximum, record) => Math.max(maximum, record.iteration),
    1,
  );
  const hasUnsafe = points.some(
    (record) => record.metrics.peak_delta_t_c > THERMAL_LIMIT_C,
  );

  const plotWidth = Math.max(width - MARGIN.left - MARGIN.right, 0);
  const plotHeight = Math.max(height - MARGIN.top - MARGIN.bottom, 0);
  const xFor = (iteration: number) =>
    MARGIN.left + (iteration / Math.max(maxIteration, 1)) * plotWidth;
  const yFor = (score: number) =>
    MARGIN.top + (1 - Math.min(Math.max(score, 0), 100) / 100) * plotHeight;

  const linePoints = points
    .map(
      (record) =>
        `${xFor(record.iteration).toFixed(1)},${yFor(record.metrics.composite_score).toFixed(1)}`,
    )
    .join(" ");
  const areaPath =
    points.length > 0
      ? `M${xFor(points[0].iteration)},${MARGIN.top + plotHeight} L${linePoints
          .split(" ")
          .join(" L")} L${xFor(points[points.length - 1].iteration)},${MARGIN.top + plotHeight} Z`
      : "";

  const xLabelStride = Math.max(1, Math.ceil((maxIteration + 1) / 8));
  const hoveredRecord =
    hoveredIteration === null
      ? null
      : (points.find((record) => record.iteration === hoveredIteration) ??
        null);
  const tooltipWidth = 150;

  return (
    <section className="flex min-w-0 flex-col gap-3 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Score Evolution
        </h2>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[10px] tabular-nums text-muted">
          <span className="flex items-center gap-1.5">
            <span className="h-px w-4 border-t border-dashed border-muted" />
            Baseline {baselineScore.toFixed(2)}
          </span>
          {hasUnsafe && (
            <span className="flex items-center gap-1.5">
              <span className="size-2 rounded-full border border-crimson" />
              ΔT &gt; {THERMAL_LIMIT_C.toFixed(1)} °C
            </span>
          )}
          {bestPoint?.metrics && iterations.length > 1 && (
            <button
              type="button"
              onClick={() => onSelect(bestPoint.iteration)}
              aria-label={`Jump to best iteration ${bestPoint.iteration}`}
              className="flex items-center gap-1.5 rounded-full border border-emerald/40 bg-emerald/10 px-2 py-0.5 text-emerald transition-colors hover:bg-emerald/20"
            >
              <span className="size-1.5 rounded-full bg-emerald" />
              Jump to Best · {bestPoint.metrics.composite_score.toFixed(2)} ·
              Iter {bestPoint.iteration}
            </button>
          )}
        </div>
      </div>

      <div
        ref={containerRef}
        className="relative h-[260px] w-full"
      >
        {width > 0 && (
          <svg
            className="absolute inset-0 block"
            width={width}
            height={height}
            viewBox={`0 0 ${width} ${height}`}
            aria-label="Composite score by iteration"
          >
            <defs>
              <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#38BDF8" stopOpacity={0.28} />
                <stop offset="100%" stopColor="#38BDF8" stopOpacity={0} />
              </linearGradient>
            </defs>

            {[0, 25, 50, 75, 100].map((score) => (
              <g key={score}>
                <line
                  x1={MARGIN.left}
                  x2={width - MARGIN.right}
                  y1={yFor(score)}
                  y2={yFor(score)}
                  stroke="#1C2536"
                  strokeWidth={1}
                />
                <text
                  x={MARGIN.left - 6}
                  y={yFor(score) + 3}
                  textAnchor="end"
                  fill="#8B9BB4"
                  fontSize={9}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {score}
                </text>
              </g>
            ))}

            <line
              x1={MARGIN.left}
              x2={width - MARGIN.right}
              y1={yFor(baselineScore)}
              y2={yFor(baselineScore)}
              stroke="#8B9BB4"
              strokeWidth={1}
              strokeDasharray="4 4"
              opacity={0.7}
            />

            {points.length > 1 && (
              <path d={areaPath} fill={`url(#${gradientId})`} />
            )}
            {points.length > 1 && (
              <polyline
                points={linePoints}
                fill="none"
                stroke="#38BDF8"
                strokeWidth={1.5}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}

            {points.map((record) => {
              const score = record.metrics.composite_score;
              const isSelected = record.iteration === selectedIteration;
              const isBest = bestPoint?.iteration === record.iteration;
              const isHovered = record.iteration === hoveredIteration;
              const unsafe =
                record.metrics.peak_delta_t_c > THERMAL_LIMIT_C;
              const color = isBest ? "#10B981" : "#38BDF8";
              return (
                <g
                  key={record.iteration}
                  role="button"
                  tabIndex={0}
                  className="cursor-pointer"
                  onClick={() => onSelect(record.iteration)}
                  onMouseEnter={() => setHoveredIteration(record.iteration)}
                  onMouseLeave={() => setHoveredIteration(null)}
                  onFocus={() => setHoveredIteration(record.iteration)}
                  onBlur={() => setHoveredIteration(null)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      onSelect(record.iteration);
                    }
                  }}
                >
                  <circle
                    cx={xFor(record.iteration)}
                    cy={yFor(score)}
                    r={10}
                    fill="transparent"
                  />
                  {isSelected && (
                    <circle
                      cx={xFor(record.iteration)}
                      cy={yFor(score)}
                      r={7}
                      fill="none"
                      stroke="#F1F5F9"
                      strokeWidth={1}
                      opacity={0.8}
                    />
                  )}
                  {isHovered && (
                    <circle
                      cx={xFor(record.iteration)}
                      cy={yFor(score)}
                      r={8}
                      fill="none"
                      stroke="#8B9BB4"
                      strokeWidth={1}
                      opacity={0.6}
                    />
                  )}
                  <circle
                    cx={xFor(record.iteration)}
                    cy={yFor(score)}
                    r={isBest ? 4 : 3.5}
                    fill={unsafe ? "#07090E" : color}
                    stroke={unsafe ? "#F43F5E" : "#07090E"}
                    strokeWidth={unsafe ? 1.5 : 1}
                  />
                </g>
              );
            })}

            {iterations
              .filter((record) => record.iteration % xLabelStride === 0)
              .map((record) => (
                <text
                  key={record.iteration}
                  x={xFor(record.iteration)}
                  y={height - 8}
                  textAnchor="middle"
                  fill="#8B9BB4"
                  fontSize={9}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {record.iteration}
                </text>
              ))}
          </svg>
        )}

        {hoveredRecord?.metrics && (
          <div
            className="pointer-events-none absolute z-10 flex w-[150px] flex-col gap-0.5 rounded-md border border-hairline bg-panel/95 px-2 py-1.5 font-mono text-[10px] tabular-nums shadow-xl backdrop-blur"
            style={{
              left: Math.min(
                Math.max(
                  xFor(hoveredRecord.iteration),
                  tooltipWidth / 2 + 4,
                ),
                width - tooltipWidth / 2 - 4,
              ),
              top: Math.max(yFor(hoveredRecord.metrics.composite_score) - 10, 52),
              transform: "translate(-50%, -100%)",
            }}
          >
            <span className="text-foreground">
              Iter {String(hoveredRecord.iteration).padStart(2, "0")} ·{" "}
              {hoveredRecord.metrics.composite_score.toFixed(2)}
            </span>
            <span className="text-muted">
              Fid {(hoveredRecord.metrics.target_fidelity * 100).toFixed(1)}% ·
              ΔT {hoveredRecord.metrics.peak_delta_t_c.toFixed(2)} °C
            </span>
          </div>
        )}

        {points.length === 0 && (
          <div className="grid h-40 place-items-center text-xs text-muted">
            No scored iterations yet
          </div>
        )}
      </div>
    </section>
  );
}
