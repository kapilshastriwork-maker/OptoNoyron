import { useEffect, useRef, useState } from "react";

import type { IterationRecord } from "../types";
import { WAVELENGTH_COLORS } from "../types";

const CANVAS_HEIGHT = 320;
const MAX_DEPTH_MM = 20;
const RADIAL_VIEW_MM = 6;
const THERMAL_LIMIT_C = 1.0;
const THERMAL_SCALE_MAX_C = 2.0;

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
  { name: "White Matter", start: 13.5, end: 20, fill: "rgba(139, 155, 180, 0.035)" },
];

interface BrainDepthCanvasProps {
  iteration: IterationRecord | null;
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

function thermalColor(value: number): string {
  if (value > THERMAL_LIMIT_C) return "#F43F5E";
  if (value > THERMAL_LIMIT_C / 2) return "#F59E0B";
  return "#10B981";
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

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width <= 0) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(CANVAS_HEIGHT * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${CANVAS_HEIGHT}px`;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, CANVAS_HEIGHT);

    const yForDepth = (depth: number) => (depth / MAX_DEPTH_MM) * CANVAS_HEIGHT;

    for (const layer of LAYERS) {
      const top = yForDepth(layer.start);
      context.fillStyle = layer.fill;
      context.fillRect(0, top, width, yForDepth(layer.end) - top);
      context.strokeStyle = "rgba(28, 37, 54, 0.9)";
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(0, Math.round(yForDepth(layer.end)) + 0.5);
      context.lineTo(width, Math.round(yForDepth(layer.end)) + 0.5);
      context.stroke();
    }

    const visualization = iteration?.visualization;
    if (!visualization) return;

    const { fluence } = visualization;
    const [red, green, blue] = hexToRgb(
      wavelengthColor(iteration?.proposal?.wavelength_nm),
    );
    const rows = fluence.matrix_mw_mm2.length;
    const columns = fluence.radial_mm.length;
    let visibleColumns = columns;
    for (let index = 0; index < columns; index += 1) {
      if (fluence.radial_mm[index] > RADIAL_VIEW_MM) {
        visibleColumns = Math.max(index, 2);
        break;
      }
    }
    let maxValue = 0;
    for (const row of fluence.matrix_mw_mm2) {
      for (let index = 0; index < Math.min(visibleColumns, row.length); index += 1) {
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
        const value = fluence.matrix_mw_mm2[rowIndex]?.[column] ?? 0;
        const alpha = Math.pow(Math.max(0, value) / maxValue, 0.45) * 0.65;
        const offset = (rowIndex * visibleColumns + column) * 4;
        image.data[offset] = red;
        image.data[offset + 1] = green;
        image.data[offset + 2] = blue;
        image.data[offset + 3] = Math.round(alpha * 255);
      }
    }
    offscreenContext.putImageData(image, 0, 0);

    const center = width / 2;
    context.save();
    context.imageSmoothingEnabled = true;
    context.drawImage(offscreen, center, 0, center, CANVAS_HEIGHT);
    context.translate(center, 0);
    context.scale(-1, 1);
    context.drawImage(offscreen, 0, 0, center, CANVAS_HEIGHT);
    context.restore();
  }, [iteration, width]);

  const targetDepth = iteration?.proposal?.target_depth_mm ?? 12.65;
  const targetY = (targetDepth / MAX_DEPTH_MM) * CANVAS_HEIGHT;
  const temperature = iteration?.metrics?.peak_delta_t_c ?? 0;
  const gaugeWidth = Math.min(150, Math.max(width - 24, 80));
  const gaugeX = width - gaugeWidth - 12;
  const gaugeY = CANVAS_HEIGHT - 24;
  const gaugeFill =
    Math.min(1, temperature / THERMAL_SCALE_MAX_C) * gaugeWidth;
  const beamColor = wavelengthColor(iteration?.proposal?.wavelength_nm);

  return (
    <section className="flex min-w-0 flex-col gap-3 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Tissue &amp; Photon Depth
        </h2>
        <div className="flex items-center gap-2 font-mono text-[10px] text-muted">
          {iteration?.proposal && (
            <span
              className="rounded-full border border-hairline px-2 py-0.5"
              style={{ color: beamColor }}
            >
              {iteration.proposal.opsin} · {iteration.proposal.wavelength_nm} nm
            </span>
          )}
          <span>Iter {iteration?.iteration ?? "-"}</span>
        </div>
      </div>

      <div
        ref={containerRef}
        className="relative w-full overflow-hidden rounded-md border border-hairline bg-background"
      >
        <canvas ref={canvasRef} className="block" />
        {width > 0 && (
          <svg
            className="pointer-events-none absolute inset-0"
            width={width}
            height={CANVAS_HEIGHT}
            viewBox={`0 0 ${width} ${CANVAS_HEIGHT}`}
            aria-hidden="true"
          >
            {LAYERS.map((layer) => {
              const mid = ((layer.start + layer.end) / 2 / MAX_DEPTH_MM) * CANVAS_HEIGHT;
              return (
                <text
                  key={layer.name}
                  x={8}
                  y={mid + 3}
                  fill="#8B9BB4"
                  fontSize={9}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {layer.name}
                </text>
              );
            })}

            <line
              x1={0}
              x2={width}
              y1={targetY}
              y2={targetY}
              stroke="#F59E0B"
              strokeWidth={1}
              strokeDasharray="4 4"
              opacity={0.8}
            />
            <text
              x={width - 8}
              y={targetY - 4}
              textAnchor="end"
              fill="#F59E0B"
              fontSize={9}
              fontFamily="JetBrains Mono, monospace"
            >
              L5 target · {targetDepth.toFixed(2)} mm
            </text>

            <rect
              x={gaugeX}
              y={gaugeY}
              width={gaugeWidth}
              height={8}
              rx={4}
              fill="#07090E"
              stroke="#1C2536"
            />
            <rect
              x={gaugeX}
              y={gaugeY}
              width={Math.max(gaugeFill, 2)}
              height={8}
              rx={4}
              fill={thermalColor(temperature)}
              opacity={0.75}
            />
            <line
              x1={gaugeX + (THERMAL_LIMIT_C / THERMAL_SCALE_MAX_C) * gaugeWidth}
              x2={gaugeX + (THERMAL_LIMIT_C / THERMAL_SCALE_MAX_C) * gaugeWidth}
              y1={gaugeY - 2}
              y2={gaugeY + 10}
              stroke="#F1F5F9"
              strokeWidth={1}
              strokeDasharray="2 2"
              opacity={0.7}
            />
            <text
              x={gaugeX + gaugeWidth}
              y={gaugeY - 6}
              textAnchor="end"
              fill={thermalColor(temperature)}
              fontSize={9}
              fontFamily="JetBrains Mono, monospace"
            >
              ΔT {temperature >= 0 ? "+" : ""}
              {temperature.toFixed(2)} °C · limit +{THERMAL_LIMIT_C.toFixed(1)} °C
            </text>
          </svg>
        )}
        {!iteration?.visualization && (
          <div className="absolute inset-0 grid place-items-center text-xs text-muted">
            No simulation loaded
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-muted">
        <span>Beam color = wavelength · opacity = fluence</span>
        <span className="font-mono tabular-nums">
          Target{" "}
          {iteration?.diagnostics?.target_irradiance_mw_mm2.toExponential(2) ?? "-"}{" "}
          mW/mm²
        </span>
      </div>
    </section>
  );
}
