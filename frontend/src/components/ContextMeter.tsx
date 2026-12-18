import type { CorpusStatus, IterationRecord } from "../types";
import { CONTEXT_WINDOW_TOKENS } from "../types";

interface ContextMeterProps {
  corpusStatus: CorpusStatus | null;
  iterations: IterationRecord[];
}

function formatTokens(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

function formatShare(value: number, total: number): string {
  if (total <= 0) return "0%";
  return `${((value / total) * 100).toFixed(1)}%`;
}

export default function ContextMeter({
  corpusStatus,
  iterations,
}: ContextMeterProps) {
  const breakdown = corpusStatus?.prefix.breakdown;
  const prefixTotal = corpusStatus?.prefix.total_tokens ?? 0;
  const usageRecords = iterations.filter(
    (record) => record.usage.prompt_tokens > 0,
  );
  const latestUsage = usageRecords.length
    ? usageRecords[usageRecords.length - 1].usage
    : null;
  const liveTrace = latestUsage
    ? Math.max(0, latestUsage.prompt_tokens - prefixTotal)
    : 0;
  const cachedPct =
    latestUsage && latestUsage.prompt_tokens > 0
      ? (latestUsage.cached_tokens / latestUsage.prompt_tokens) * 100
      : null;
  const hasCached = latestUsage !== null && latestUsage.cached_tokens > 0;

  const segments = [
    {
      key: "papers",
      label: "Papers",
      tokens: breakdown?.papers ?? 0,
      color: "#38BDF8",
    },
    {
      key: "anatomy",
      label: "Human Anatomy & Opsins",
      tokens: (breakdown?.anatomy ?? 0) + (breakdown?.opsin_params ?? 0),
      color: "#10B981",
    },
    {
      key: "simulator",
      label: "Simulator Source",
      tokens: breakdown?.simulator_sources ?? 0,
      color: "#F59E0B",
    },
    {
      key: "trace",
      label: "Live Trace History",
      tokens: liveTrace,
      color: "#F43F5E",
    },
  ];

  const usedTokens = prefixTotal + liveTrace;
  const usedPct = Math.min(100, (usedTokens / CONTEXT_WINDOW_TOKENS) * 100);

  return (
    <section className="flex min-w-0 shrink-0 flex-col gap-2.5 rounded-lg border border-hairline bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[11px] font-medium uppercase tracking-[0.22em] text-muted">
          Context Window
        </h2>
        <span
          className={`flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[10px] tabular-nums ${
            hasCached
              ? "border-emerald/40 bg-emerald/10 text-emerald"
              : "border-hairline text-muted"
          }`}
          title={
            hasCached
              ? `${formatTokens(latestUsage?.cached_tokens ?? 0)} cached prompt tokens`
              : "No cached tokens yet"
          }
        >
          {hasCached && (
            <span className="size-1.5 animate-pulse rounded-full bg-emerald" />
          )}
          Cached {cachedPct === null ? "–" : `${cachedPct.toFixed(1)}%`}
        </span>
      </div>

      <div
        className="flex h-3 w-full overflow-hidden rounded-full border border-hairline bg-background"
        role="img"
        aria-label="Context window composition"
      >
        {segments.map((segment) =>
          segment.tokens > 0 ? (
            <div
              key={segment.key}
              title={`${segment.label}: ${formatTokens(segment.tokens)} tokens`}
              className="h-full min-w-px"
              style={{
                flexGrow: segment.tokens,
                backgroundColor: segment.color,
                opacity: 0.85,
              }}
            />
          ) : null,
        )}
      </div>

      <div className="flex items-baseline justify-between gap-2 font-mono text-[11px] tabular-nums text-muted">
        <span>
          <span className="text-foreground">{formatTokens(usedTokens)}</span>
          {" / "}
          {formatTokens(CONTEXT_WINDOW_TOKENS)}
        </span>
        <span>{usedPct.toFixed(2)}%</span>
      </div>

      <dl className="grid grid-cols-1 gap-x-3 gap-y-1 sm:grid-cols-2">
        {segments.map((segment) => (
          <div key={segment.key} className="flex min-w-0 items-center gap-1.5">
            <span
              className="size-2 shrink-0 rounded-sm"
              style={{ backgroundColor: segment.color }}
            />
            <dt className="truncate text-[10px] text-muted">{segment.label}</dt>
            <dd className="ml-auto shrink-0 font-mono text-[10px] tabular-nums text-foreground">
              {formatTokens(segment.tokens)}
              <span className="ml-1 text-muted">
                {formatShare(segment.tokens, usedTokens)}
              </span>
            </dd>
          </div>
        ))}
      </dl>

      {corpusStatus === null && (
        <p className="text-[10px] text-muted">Awaiting corpus status…</p>
      )}
    </section>
  );
}
