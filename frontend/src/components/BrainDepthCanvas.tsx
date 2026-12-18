import { useEffect, useRef, useState } from "react";

import type { FluenceGrid, IterationRecord } from "../types";
import { WAVELENGTH_COLORS } from "../types";

const CANVAS_HEIGHT = 340;
const MAX_DEPTH_MM = 20;
const RULER_WIDTH = 26;
const PROFILE_RATIO = 0.18;
const PROFILE_MIN_WIDTH = 64;
const THERMAL_LIMIT_C = 1.0;
const FLUENCE_FLOOR = 1e-4;

const LAYERS = [
  { name: "Scalp", start: 0, end: 3, fill: "rgba(56, 189, 248, 0.05)" },
  { name: "Skull", start: 3, end: 10, fill: "rgba(241, 245, 249, 0.045)" },
  { name: "CSF", start: 10, end: 11, fill: "rgba(139, 155, 180, 0.1)" },
  {
    name: "Gray Matter L1-L6",
    start: 11,
    end: 13.5,
    fill: "rgba(16, 185, 129, 0.07)",
  },
  {
    name: "White Matter",
    start: 13.5,
    end: 20,
    fill: "rgba(139, 155, 180, 0.035)",
  },
];

interface BrainDepthCanvasProps {
  iteration: IterationRecord | null;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

function hexToRgb(hex: string): [number, number, number] {
  const value = hex.replace("#", "");
  const parsed = Number.parseInt(value, 16);
  return [(parsed >> 16) & 255, (parsed >> 8) & 255, parsed & 255];
}

function wavelengthColor(wavelength: number | undefined | null): string {
  if (!wavelength) return WAVELENGTH_COLORS[470];
  const nearest = Object.keys(WAVELENGTH_COLORS)
    .map(Number)
    .reduce(
      (best, candidate) =>
        Math.abs(candidate - wavelength) < Math.abs(best - wavelength)
          ? candidate
          : best,
      470,
    );
  return WAVELENGTH_COLORS[nearest];
}

function radialExtent(fluence: FluenceGrid): number {
  let maxValue = 0;
  for (const row of fluence.matrix_mw_mm2) {
    for (const value of row) {
      if (value > maxValue) maxValue = value;
    }
  }
  const firstStep = fluence.radial_mm[1] ?? 1;
  if (maxValue <= 0) return firstStep;
  const cutoff = maxValue * 0.005;
  let extent = fluence.radial_mm[0] ?? 0;
  for (let column = 0; column < fluence.radial_mm.length; column += 1) {
    if (fluence.matrix_mw_mm2.some((row) => (row[column] ?? 0) > cutoff)) {
      extent = fluence.radial_mm[column];
    }
  }
  return Math.max(extent, firstStep);
}

function contourPoints(
  matrix: number[][],
  radial: number[],
  depth: number[],
  threshold: number,
  radialMax: number,
): Array<[number, number]> {
  if (threshold <= 0) return [];
  const points: Array<[number, number]> = [];
  for (let column = 0; column < radial.length; column += 1) {
    const radius = radial[column];
    if (radius > radialMax) continue;
    for (let row = 1; row < matrix.length; row += 1) {
      const previous = matrix[row - 1]?.[column] ?? 0;
      const current = matrix[row]?.[column] ?? 0;
      if (previous >= threshold && current < threshold) {
        const fraction =
          (previous - threshold) / Math.max(previous - current, 1e-12);
        points.push([
          radius,
          (depth[row - 1] ?? 0) +
            fraction * ((depth[row] ?? 0) - (depth[row - 1] ?? 0)),
        ]);
        break;
      }
    }
  }
  return points;
}

function contourPath(
  points: Array<[number, number]>,
  center: number,
  halfWidth: number,
  radialMax: number,
): string {
  if (points.length < 2) return "";
  const sorted = [...points].sort((a, b) => a[0] - b[0]);
  const pixels = sorted.map(
    ([radius, depth]) =>
      [
        center + (radius / radialMax) * halfWidth,
        (depth / MAX_DEPTH_MM) * CANVAS_HEIGHT,
      ] as const,
  );
  const right = pixels.map(
    ([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`,
  );
  const left = [...pixels]
    .reverse()
    .map(([x, y]) => `${(2 * center - x).toFixed(1)},${y.toFixed(1)}`);
  return `M${left[0]} L${[...left.slice(1), ...right].join(" L")}`;
}

function profilePath(
  values: number[],
  depths: number[],
  xFor: (value: number) => number,
): string {
  return values
    .map(
      (value, index) =>
        `${index === 0 ? "M" : "L"}${xFor(value).toFixed(2)},${(
          ((depths[index] ?? 0) / MAX_DEPTH_MM) *
          CANVAS_HEIGHT
        ).toFixed(2)}`,
    )
    .join(" ");
}

export default function BrainDepthCanvas({ iteration }: BrainDepthCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) setWidth(Math.floor(entry.contentRect.width));
    });
    observer.observe(element);
    setWidth(Math.floor(element.clientWidth));
    return () => observer.disconnect();
  }, []);

  const profileWidth =
    width > 0 ? Math.max(PROFILE_MIN_WIDTH, Math.round(width * PROFILE_RATIO)) : 0;
  const mainWidth = width > 0 ? Math.max(width - profileWidth, 0) : 0;
  const halfWidth = mainWidth / 2;
  const compact = mainWidth < 380;

  const visualization = iteration?.visualization ?? null;
  const depthProfile = visualization?.depth_profile ?? null;
  const fluence = visualization?.fluence ?? null;
  const targetDepth = iteration?.proposal?.target_depth_mm ?? 12.65;
  const targetY = (targetDepth / MAX_DEPTH_MM) * CANVAS_HEIGHT;
  const targetIrradiance =
    iteration?.diagnostics?.target_irradiance_mw_mm2 ?? 0;
  const peakTemperature = iteration?.metrics?.peak_delta_t_c ?? 0;
  const beamColor = wavelengthColor(iteration?.proposal?.wavelength_nm);
  const surfaceFluence = depthProfile?.fluence_mw_mm2[0] ?? 0;

  const thresholdFromBackend = depthProfile?.activation_threshold_mw_mm2;
  const opticalOnePercent = surfaceFluence > 0 ? surfaceFluence * 0.01 : 0;
  const primaryThreshold =
    thresholdFromBackend ?? opticalOnePercent;
  const primaryLabel =
    thresholdFromBackend !== undefined ? "I₅₀ activation" : "1% optical";

  const radialMax = fluence ? radialExtent(fluence) : 1;
  const primaryContour =
    fluence && primaryThreshold > 0
      ? contourPath(
          contourPoints(
            fluence.matrix_mw_mm2,
            fluence.radial_mm,
            fluence.depth_mm,
            primaryThreshold,
            radialMax,
          ),
          halfWidth,
          halfWidth,
          radialMax,
        )
      : "";
  const secondaryContour =
    fluence && thresholdFromBackend !== undefined && opticalOnePercent > 0
      ? contourPath(
          contourPoints(
            fluence.matrix_mw_mm2,
            fluence.radial_mm,
            fluence.depth_mm,
            opticalOnePercent,
            radialMax,
          ),
          halfWidth,
          halfWidth,
          radialMax,
        )
      : "";

  const profileDepths = depthProfile?.depth_mm ?? [];
  const profileFluence = depthProfile?.fluence_mw_mm2 ?? [];
  const thermalEstimated = depthProfile?.delta_t_c === undefined;
  const profileThermal =
    depthProfile?.delta_t_c ??
    profileDepths.map(
      (depth) => peakTemperature * Math.exp(-depth / 4.0),
    );

  const logMax = Math.log10(Math.max(surfaceFluence, 1e-3));
  const logMin = Math.log10(FLUENCE_FLOOR);
  const logSpan = Math.max(logMax - logMin, 1e-6);
  const xForFluence = (value: number) =>
    clamp(
      (Math.log10(Math.max(value, FLUENCE_FLOOR)) - logMin) / logSpan,
      0,
      1,
    ) * 100;
  const thermalScale =
    Math.max(peakTemperature, THERMAL_LIMIT_C) * 1.2;
  const xForThermal = (value: number) =>
    clamp(value / thermalScale, 0, 1) * 100;
  const fluenceMarkerX = xForFluence(targetIrradiance);
  const thermalMarkerX = xForThermal(THERMAL_LIMIT_C);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || mainWidth <= 0) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(mainWidth * dpr);
    canvas.height = Math.floor(CANVAS_HEIGHT * dpr);
    canvas.style.width = `${mainWidth}px`;
    canvas.style.height = `${CANVAS_HEIGHT}px`;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, mainWidth, CANVAS_HEIGHT);

    const yForDepth = (depth: number) =>
      (depth / MAX_DEPTH_MM) * CANVAS_HEIGHT;

    for (const layer of LAYERS) {
      const top = yForDepth(layer.start);
      context.fillStyle = layer.fill;
      context.fillRect(0, top, mainWidth, yForDepth(layer.end) - top);
    }

    const activeVisualization = iteration?.visualization;
    if (!activeVisualization) return;

    const activeFluence = activeVisualization.fluence;
    const extent = radialExtent(activeFluence);
    const [red, green, blue] = hexToRgb(
      wavelengthColor(iteration?.proposal?.wavelength_nm),
    );
    const rows = activeFluence.matrix_mw_mm2.length;
    const columns = activeFluence.radial_mm.length;
    let visibleColumns = columns;
    for (let index = 0; index < columns; index += 1) {
      if (activeFluence.radial_mm[index] > extent) {
        visibleColumns = Math.max(index, 2);
        break;
      }
    }
    let maxValue = 0;
    for (const row of activeFluence.matrix_mw_mm2) {
      for (
        let index = 0;
        index < Math.min(visibleColumns, row.length);
        index += 1
      ) {
        if (row[index] > maxValue) maxValue = row[index];
      }
    }
    if (maxValue <= 0) return;

    const offscreen = document.createElement("canvas");
    offscreen.width = visibleColumns;
    offscreen.height = rows;
    const offscreenContext = offscreen.getContext("2d");
    if (!offscreenContext) return;
    const image = offscreenContext.createImageData(visibleColumns, rows);
    for (let rowIndex = 0; rowIndex < rows; rowIndex += 1) {
      for (let column = 0; column < visibleColumns; column += 1) {
        const value = activeFluence.matrix_mw_mm2[rowIndex]?.[column] ?? 0;
        const alpha = Math.pow(Math.max(0, value) / maxValue, 0.45) * 0.65;
        const offset = (rowIndex * visibleColumns + column) * 4;
        image.data[offset] = red;
        image.data[offset + 1] = green;
        image.data[offset + 2] = blue;
        image.data[offset + 3] = Math.round(alpha * 255);
      }
    }
    offscreenContext.putImageData(image, 0, 0);

    const center = mainWidth / 2;
    context.save();
    context.imageSmoothingEnabled = true;
    context.drawImage(offscreen, center, 0, center, CANVAS_HEIGHT);
    context.translate(center, 0);
    context.scale(-1, 1);
    context.drawImage(offscreen, 0, 0, center, CANVAS_HEIGHT);
    context.restore();

    const glow = clamp((peakTemperature - 0.3) / 2.0, 0, 0.55);
    if (glow > 0) {
      const tint =
        peakTemperature > THERMAL_LIMIT_C ? "244, 63, 94" : "245, 158, 11";
      context.save();
      context.translate(center, 0);
      context.scale(1, 0.32);
      const gradient = context.createRadialGradient(0, 0, 0, 0, 0, center);
      gradient.addColorStop(0, `rgba(${tint}, ${glow.toFixed(3)})`);
      gradient.addColorStop(
        0.55,
        `rgba(${tint}, ${(glow * 0.35).toFixed(3)})`,
      );
      gradient.addColorStop(1, "rgba(0, 0, 0, 0)");
      context.fillStyle = gradient;
      context.beginPath();
      context.arc(0, 0, center, 0, Math.PI * 2);
      context.fill();
      context.restore();
    }
  }, [iteration, mainWidth, peakTemperature]);

  const thermalUnsafe = peakTemperature > THERMAL_LIMIT_C;

  return (
    <section className="flex min-w-0 flex-col gap-3 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Tissue &amp; Photon Depth
        </h2>
        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-muted">
          {iteration?.proposal && (
            <span
              className="rounded-full border border-hairline px-2 py-0.5"
              style={{ color: beamColor }}
            >
              {iteration.proposal.opsin} · {iteration.proposal.wavelength_nm} nm
            </span>
          )}
          <span
            className={`flex items-center gap-1 rounded-full border px-2 py-0.5 tabular-nums ${
              thermalUnsafe
                ? "border-crimson/50 bg-crimson/10 text-crimson"
                : "border-emerald/40 bg-emerald/10 text-emerald"
            }`}
            title={`Peak temperature rise ${peakTemperature.toFixed(2)} °C vs +${THERMAL_LIMIT_C.toFixed(1)} °C safety limit`}
          >
            <span
              className={`size-1.5 rounded-full ${
                thermalUnsafe ? "bg-crimson" : "bg-emerald"
              }`}
            />
            ΔT +{peakTemperature.toFixed(2)} °C · limit +{THERMAL_LIMIT_C.toFixed(1)} °C
          </span>
          <span>Iter {iteration?.iteration ?? "-"}</span>
        </div>
      </div>

      <div
        ref={containerRef}
        className="relative w-full overflow-hidden rounded-md border border-hairline bg-background"
      >
        <div className="flex items-stretch">
          <div className="relative min-w-0 flex-1">
            <canvas ref={canvasRef} className="block" />
            {mainWidth > 0 && (
              <svg
                className="pointer-events-none absolute inset-0"
                width={mainWidth}
                height={CANVAS_HEIGHT}
                viewBox={`0 0 ${mainWidth} ${CANVAS_HEIGHT}`}
                aria-hidden="true"
              >
                <line
                  x1={RULER_WIDTH}
                  x2={RULER_WIDTH}
                  y1={0}
                  y2={CANVAS_HEIGHT}
                  stroke="#1C2536"
                  strokeWidth={1}
                />
                <text
                  x={2}
                  y={9}
                  fill="#8B9BB4"
                  fontSize={7}
                  fontFamily="JetBrains Mono, monospace"
                >
                  mm
                </text>
                {Array.from({ length: MAX_DEPTH_MM + 1 }, (_, mm) => {
                  const y = (mm / MAX_DEPTH_MM) * CANVAS_HEIGHT;
                  const major = mm % 5 === 0;
                  return (
                    <g key={mm}>
                      <line
                        x1={RULER_WIDTH - (major ? 8 : 4)}
                        x2={RULER_WIDTH}
                        y1={y}
                        y2={y}
                        stroke="#1C2536"
                        strokeWidth={1}
                      />
                      {major && (
                        <text
                          x={RULER_WIDTH - 10}
                          y={y + 3}
                          textAnchor="end"
                          fill="#8B9BB4"
                          fontSize={8}
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {mm}
                        </text>
                      )}
                    </g>
                  );
                })}

                {LAYERS.map((layer) => {
                  const mid =
                    ((layer.start + layer.end) / 2 / MAX_DEPTH_MM) *
                    CANVAS_HEIGHT;
                  return (
                    <g key={layer.name}>
                      <line
                        x1={RULER_WIDTH}
                        x2={mainWidth}
                        y1={(layer.end / MAX_DEPTH_MM) * CANVAS_HEIGHT}
                        y2={(layer.end / MAX_DEPTH_MM) * CANVAS_HEIGHT}
                        stroke="#1C2536"
                        strokeWidth={1}
                        opacity={0.9}
                      />
                      <text
                        x={RULER_WIDTH + 6}
                        y={mid + 3}
                        fill="#8B9BB4"
                        fontSize={compact ? 8 : 9}
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {compact
                          ? layer.name
                          : `${layer.name} · ${layer.start}–${layer.end} mm`}
                      </text>
                    </g>
                  );
                })}

                {secondaryContour && (
                  <path
                    d={secondaryContour}
                    fill="none"
                    stroke="#8B9BB4"
                    strokeWidth={1}
                    strokeDasharray="2 3"
                    opacity={0.55}
                  />
                )}
                {primaryContour && (
                  <path
                    d={primaryContour}
                    fill="none"
                    stroke={beamColor}
                    strokeWidth={1.2}
                    strokeDasharray="5 4"
                    opacity={0.9}
                  />
                )}

                <line
                  x1={RULER_WIDTH}
                  x2={mainWidth}
                  y1={targetY}
                  y2={targetY}
                  stroke="#F59E0B"
                  strokeWidth={1}
                  strokeDasharray="4 4"
                  opacity={0.85}
                />
                <text
                  x={RULER_WIDTH + 6}
                  y={targetY - 4}
                  fill="#F59E0B"
                  fontSize={9}
                  fontFamily="JetBrains Mono, monospace"
                >
                  L5 target · {targetDepth.toFixed(2)} mm
                </text>
                {compact ? null : (
                  <text
                    x={mainWidth - 6}
                    y={targetY - 4}
                    textAnchor="end"
                    fill="#F59E0B"
                    fontSize={8}
                    fontFamily="JetBrains Mono, monospace"
                  >
                    Φ {targetIrradiance.toExponential(1)} mW/mm²
                  </text>
                )}
              </svg>
            )}
            {!visualization && (
              <div className="absolute inset-0 grid place-items-center text-xs text-muted">
                No simulation loaded
              </div>
            )}
          </div>

          <div
            className="shrink-0 border-l border-hairline bg-background/40"
            style={{ width: profileWidth, height: CANVAS_HEIGHT }}
            title="Depth profile: photon fluence (log) and temperature rise"
          >
            {profileWidth > 0 && depthProfile && (
              <svg
                width="100%"
                height={CANVAS_HEIGHT}
                viewBox={`0 0 100 ${CANVAS_HEIGHT}`}
                preserveAspectRatio="none"
                aria-label="Photon fluence and temperature rise by depth"
              >
                {[5, 10, 15].map((mm) => (
                  <line
                    key={mm}
                    x1={0}
                    x2={100}
                    y1={(mm / MAX_DEPTH_MM) * CANVAS_HEIGHT}
                    y2={(mm / MAX_DEPTH_MM) * CANVAS_HEIGHT}
                    stroke="#1C2536"
                    strokeWidth={1}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}

                <path
                  d={profilePath(profileFluence, profileDepths, xForFluence)}
                  fill="none"
                  stroke={beamColor}
                  strokeWidth={1.2}
                  opacity={0.9}
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  x1={fluenceMarkerX}
                  x2={fluenceMarkerX}
                  y1={0}
                  y2={CANVAS_HEIGHT}
                  stroke={beamColor}
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  opacity={0.7}
                  vectorEffect="non-scaling-stroke"
                />

                <path
                  d={profilePath(profileThermal, profileDepths, xForThermal)}
                  fill="none"
                  stroke={thermalUnsafe ? "#F43F5E" : "#F59E0B"}
                  strokeWidth={1.2}
                  opacity={0.9}
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  x1={thermalMarkerX}
                  x2={thermalMarkerX}
                  y1={0}
                  y2={CANVAS_HEIGHT}
                  stroke="#F43F5E"
                  strokeWidth={1}
                  strokeDasharray="2 3"
                  opacity={0.8}
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
            )}
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-1 text-[10px] text-muted">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="flex items-center gap-1.5">
            <span
              className="h-0.5 w-4"
              style={{ backgroundColor: beamColor }}
            />
            {primaryLabel} ({primaryThreshold.toFixed(3)})
          </span>
          {thresholdFromBackend !== undefined && (
            <span className="flex items-center gap-1.5">
              <span className="w-4 border-t border-dotted border-muted" />
              1% optical
            </span>
          )}
          <span className="flex items-center gap-1.5">
            <span className="w-4 border-t border-dashed border-amber" />
            L5 target
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-3 rounded-sm bg-gradient-to-r from-optic/30 to-panel" />
            thermal glow ∝ ΔT
          </span>
          <span className="ml-auto font-mono tabular-nums">
            Φ_L5 {targetIrradiance.toExponential(2)} mW/mm²
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-4" style={{ backgroundColor: beamColor }} />
            Φ depth (log)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-amber" />
            ΔT depth{thermalEstimated ? " (est.)" : ""}
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-4 border-t border-dashed border-optic" />
            target fluence
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-4 border-t border-dashed border-crimson" />
            +1.0 °C limit
          </span>
        </div>
      </div>
    </section>
  );
}
