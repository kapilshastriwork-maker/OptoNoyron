import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  getBaseline,
  getCorpusStatus,
  getHealth,
  getRun,
  getRuns,
  openLoopStream,
  startLoop,
  stopLoop,
} from "./api";
import BrainDepthCanvas from "./components/BrainDepthCanvas";
import ContextMeter from "./components/ContextMeter";
import ActiveProtocolCard from "./components/ActiveProtocolCard";
import EvolutionChart from "./components/EvolutionChart";
import ExportDrawer from "./components/ExportDrawer";
import HeaderBar, { TARGET_CHALLENGES } from "./components/HeaderBar";
import IterationFeed from "./components/IterationFeed";
import SignalPlots from "./components/SignalPlots";
import type {
  CorpusStatus,
  HealthResponse,
  HealthState,
  IterationRecord,
  LoopStreamEvent,
  ProtocolProposal,
  RunSummary,
  SimulationResult,
} from "./types";

const MODEL_FALLBACK = "subq-savant-1.4";

interface LiveOverlay {
  proposal?: ProtocolProposal;
  clamped?: string[];
  metrics?: IterationRecord["metrics"];
  visualization?: IterationRecord["visualization"];
  scoreDelta?: number;
}

function toBaselineRecord(simulation: SimulationResult): IterationRecord {
  return {
    iteration: 0,
    timestamp: new Date().toISOString(),
    status: "ok",
    proposal: {
      ...simulation.protocol,
      hypothesis_title: "Baseline textbook protocol",
      hypothesis_rationale:
        "470 nm, 20 Hz square-wave ChR2 stimulation with the default wide transcranial beam.",
    },
    raw_proposal: simulation.protocol as unknown as Record<string, unknown>,
    clamped_fields: [],
    metrics: simulation.metrics,
    diagnostics: {
      target_cell_type: simulation.target.cell_type,
      target_depth_mm: simulation.target.depth_mm,
      target_irradiance_mw_mm2: simulation.target.irradiance_mw_mm2,
      target_fidelity: simulation.metrics.target_fidelity,
      peak_delta_t_c: simulation.metrics.peak_delta_t_c,
      desensitization_ratio: simulation.metrics.desensitization_ratio,
      off_target_ratio: simulation.metrics.off_target_ratio,
    },
    score_delta_vs_baseline: 0,
    score_delta_vs_previous: 0,
    usage: {
      prompt_tokens: 0,
      cached_tokens: 0,
      completion_tokens: 0,
      reasoning_tokens: 0,
    },
    model: MODEL_FALLBACK,
    reasoning: null,
    savant_content: null,
    repair_used: false,
    error: null,
    visualization: {
      time_ms: simulation.series.time_ms,
      light_mw_mm2: simulation.series.light_mw_mm2,
      recovery_light_mw_mm2: simulation.series.recovery_light_mw_mm2,
      photocurrent_pa: simulation.series.photocurrent_pa,
      membrane_mv: simulation.series.membrane_mv,
      spike_raster: simulation.series.spike_raster,
      fluence: simulation.fluence,
      depth_profile: simulation.depth_profile,
    },
  };
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function ErrorBanner({
  message,
  onDismiss,
}: {
  message: string;
  onDismiss: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-3 rounded-md border border-crimson/40 bg-crimson/5 px-3 py-2 text-xs text-crimson"
    >
      <span className="min-w-0 break-words">{message}</span>
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss error"
        className="shrink-0 rounded px-1 leading-none text-crimson/80 transition-colors hover:text-crimson"
      >
        ×
      </button>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState<HealthState>("loading");
  const [healthData, setHealthData] = useState<HealthResponse | null>(null);
  const [corpusStatus, setCorpusStatus] = useState<CorpusStatus | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [iterations, setIterations] = useState<IterationRecord[]>([]);
  const [overlay, setOverlay] = useState<Record<number, LiveOverlay>>({});
  const [selectedIteration, setSelectedIteration] = useState(0);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [challengeId, setChallengeId] = useState(TARGET_CHALLENGES[0].id);
  const [iterationCount, setIterationCount] = useState(10);
  const [robustnessMode, setRobustnessMode] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [activeStep, setActiveStep] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [exportTarget, setExportTarget] = useState<{
    runId: string;
    iteration: number;
  } | null>(null);

  const sourceRef = useRef<EventSource | null>(null);
  const activeRunIdRef = useRef<string | null>(null);

  const refreshHealth = useCallback(async () => {
    setHealth("loading");
    try {
      const payload = await getHealth();
      setHealthData(payload);
      setHealth(payload.status === "ok" ? "connected" : "error");
      if (payload.status === "ok" && !payload.has_api_key) {
        setBanner(
          (current) =>
            current ??
            "SUBQ_API_KEY is not configured - discovery loops are disabled, but baseline, saved runs and exports remain available.",
        );
      }
    } catch {
      setHealth("error");
    }
  }, []);

  const refreshRuns = useCallback(async () => {
    try {
      setRuns(await getRuns());
    } catch {
      // runs list is best-effort
    }
  }, []);

  const refreshRunById = useCallback(async (runId: string) => {
    try {
      const detail = await getRun(runId);
      setIterations(detail.iterations);
      setOverlay({});
    } catch {
      // the run may not have been persisted yet
    }
  }, []);

  const loadBaseline = useCallback(async () => {
    const simulation = await getBaseline();
    setIterations([toBaselineRecord(simulation)]);
    setOverlay({});
    setSelectedIteration(0);
    setSelectedRunId(null);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refreshHealth();
    void getCorpusStatus()
      .then(setCorpusStatus)
      .catch(() => setCorpusStatus(null));
    void loadBaseline().catch((error: unknown) =>
      setBanner(`Could not load baseline simulation: ${errorMessage(error)}`),
    );
    void refreshRuns();
    return () => {
      controller.abort();
      sourceRef.current?.close();
    };
  }, [loadBaseline, refreshHealth, refreshRuns]);

  const handleStreamEvent = useCallback(
    (event: LoopStreamEvent) => {
      switch (event.event) {
        case "status":
          setActiveStep("Discovery loop started");
          break;
        case "iteration_start":
          setActiveStep(
            event.data.iteration === 0
              ? "Running baseline Brian2 sim…"
              : "Generating hypothesis via Savant…",
          );
          break;
        case "hypothesis_ready":
          setActiveStep("Running Brian2 cortical sim…");
          setOverlay((previous) => ({
            ...previous,
            [event.data.iteration]: {
              ...previous[event.data.iteration],
              proposal: event.data.proposal,
              clamped: event.data.clamped_fields,
            },
          }));
          break;
        case "sim_complete": {
          const { iteration, metrics, visualization, score_delta_vs_baseline } =
            event.data;
          setActiveStep(
            iteration === 0
              ? "Baseline complete - awaiting first hypothesis…"
              : "Iteration complete - awaiting next hypothesis…",
          );
          setOverlay((previous) => ({
            ...previous,
            [iteration]: {
              ...previous[iteration],
              metrics,
              visualization,
              scoreDelta: score_delta_vs_baseline,
            },
          }));
          setSelectedIteration(iteration);
          if (activeRunIdRef.current) {
            void refreshRunById(activeRunIdRef.current);
          }
          break;
        }
        case "run_complete":
          setRunning(false);
          setActiveStep(null);
          activeRunIdRef.current = null;
          if (event.data.error) {
            setBanner(`Run finished with error: ${event.data.error}`);
          }
          void refreshRuns();
          if (event.data.run_id) {
            setSelectedRunId(event.data.run_id);
            void refreshRunById(event.data.run_id);
          }
          break;
        case "error":
          setBanner(
            `Iteration ${event.data.iteration ?? "-"}: ${event.data.message}`,
          );
          break;
      }
    },
    [refreshRunById, refreshRuns],
  );

  const handleStart = useCallback(async () => {
    if (!healthData?.has_api_key) {
      setBanner(
        "SUBQ_API_KEY is not configured - add it to backend/.env to start a discovery loop.",
      );
      return;
    }
    const challenge =
      TARGET_CHALLENGES.find((item) => item.id === challengeId) ??
      TARGET_CHALLENGES[0];
    try {
      const { run_id } = await startLoop(
        iterationCount,
        challenge.goal,
        robustnessMode,
      );
      activeRunIdRef.current = run_id;
      setActiveRunId(run_id);
      setRunning(true);
      setActiveStep("Starting discovery loop…");
      setBanner(null);
      sourceRef.current?.close();
      sourceRef.current = openLoopStream(run_id, {
        onEvent: handleStreamEvent,
        onOpen: () =>
          setBanner((current) =>
            current?.startsWith("Live stream disconnected") ? null : current,
          ),
        onError: () =>
          setBanner(
            "Live stream disconnected - reconnecting… saved-run inspection and export remain available.",
          ),
      });
    } catch (error) {
      setBanner(`Could not start discovery loop: ${errorMessage(error)}`);
    }
  }, [challengeId, handleStreamEvent, healthData, iterationCount, robustnessMode]);

  const handleStop = useCallback(async () => {
    const runId = activeRunIdRef.current;
    if (!runId) return;
    try {
      await stopLoop(runId);
      setActiveStep("Stopping after the current iteration…");
    } catch (error) {
      setBanner(`Could not stop discovery loop: ${errorMessage(error)}`);
    }
  }, []);

  const handleRunSelect = useCallback(
    async (runId: string | null) => {
      if (runId === null) {
        try {
          await loadBaseline();
        } catch (error) {
          setBanner(`Could not load baseline: ${errorMessage(error)}`);
        }
        return;
      }
      try {
        const detail = await getRun(runId);
        setSelectedRunId(runId);
        setIterations(detail.iterations);
        setOverlay({});
        const best = detail.meta.best_iteration ?? 0;
        setSelectedIteration(
          detail.iterations.some((record) => record.iteration === best)
            ? best
            : 0,
        );
      } catch (error) {
        setBanner(`Could not load run ${runId}: ${errorMessage(error)}`);
      }
    },
    [loadBaseline],
  );

  const displayIterations = useMemo(
    () =>
      iterations.map((record) => {
        const live = overlay[record.iteration];
        if (!live) return record;
        return {
          ...record,
          proposal: live.proposal ?? record.proposal,
          clamped_fields: live.clamped ?? record.clamped_fields,
          metrics: live.metrics ?? record.metrics,
          visualization: live.visualization ?? record.visualization,
          score_delta_vs_baseline:
            live.scoreDelta ?? record.score_delta_vs_baseline,
        };
      }),
    [iterations, overlay],
  );

  const selectedRecord = useMemo(
    () =>
      displayIterations.find(
        (record) => record.iteration === selectedIteration,
      ) ??
      displayIterations[0] ??
      null,
    [displayIterations, selectedIteration],
  );

  const baselineRecord = useMemo(
    () => displayIterations.find((record) => record.iteration === 0) ?? null,
    [displayIterations],
  );

  const previousRecord = useMemo(() => {
    const earlier = displayIterations.filter(
      (record) => record.iteration < selectedIteration && record.metrics !== null,
    );
    return earlier.length > 0 ? earlier[earlier.length - 1] : null;
  }, [displayIterations, selectedIteration]);

  const exportRunId = selectedRunId ?? activeRunId ?? "baseline";

  const openExport = useCallback(
    (iteration: number) => {
      setExportTarget({ runId: exportRunId, iteration });
    },
    [exportRunId],
  );

  return (
    <div className="flex min-h-dvh flex-col bg-background text-foreground">
      <HeaderBar
        health={health}
        model={healthData?.model ?? MODEL_FALLBACK}
        hasApiKey={healthData?.has_api_key ?? false}
        runs={runs}
        selectedRunId={selectedRunId}
        challengeId={challengeId}
        iterations={iterationCount}
        robustnessMode={robustnessMode}
        onRobustnessChange={setRobustnessMode}
        running={running}
        activeStep={activeStep}
        onChallengeChange={setChallengeId}
        onIterationsChange={setIterationCount}
        onRunSelect={(runId) => void handleRunSelect(runId)}
        onStart={() => void handleStart()}
        onStop={() => void handleStop()}
        onExport={() => {
          if (selectedRecord) openExport(selectedRecord.iteration);
        }}
        exportDisabled={!selectedRecord || selectedRecord.status === "error"}
        onRetryHealth={() => void refreshHealth()}
      />

      <main className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-4 px-4 py-4 md:px-6">
        {banner && (
          <ErrorBanner message={banner} onDismiss={() => setBanner(null)} />
        )}

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 lg:items-start">
          <div className="flex min-w-0 flex-col gap-4 lg:col-span-7">
            <BrainDepthCanvas iteration={selectedRecord} />
            <SignalPlots iteration={selectedRecord} />
          </div>

          <div className="flex min-w-0 flex-col gap-4 lg:col-span-5">
            <ContextMeter
              corpusStatus={corpusStatus}
              iterations={displayIterations}
            />
            <ActiveProtocolCard
              iteration={selectedRecord}
              baseline={baselineRecord}
              previous={previousRecord}
            />
            <EvolutionChart
              iterations={displayIterations}
              selectedIteration={selectedIteration}
              onSelect={setSelectedIteration}
            />
          </div>

          <div className="min-w-0 lg:col-span-12">
            <IterationFeed
              iterations={displayIterations}
              selectedIteration={selectedIteration}
              onSelect={setSelectedIteration}
              activeStep={running ? activeStep : null}
              onExport={openExport}
            />
          </div>
        </div>

        <footer className="mt-auto flex flex-wrap items-center justify-between gap-2 pt-2 font-mono text-[10px] tabular-nums text-muted">
          <span>OptoNoyron · Optical Lab Precision</span>
          <span>
            {activeRunId ? `active run ${activeRunId}` : "no active run"} ·{" "}
            {corpusStatus
              ? `${corpusStatus.paper_count} papers in corpus`
              : "corpus offline"}
          </span>
        </footer>
      </main>

      {exportTarget && (
        <ExportDrawer
          open
          runId={exportTarget.runId}
          iteration={exportTarget.iteration}
          onClose={() => setExportTarget(null)}
        />
      )}
    </div>
  );
}
