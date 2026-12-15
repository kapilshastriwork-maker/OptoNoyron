export type CellType = "pyramidal" | "pv" | "sst";
export type OpsinName = "ChR2" | "ChrimsonR" | "ChRmine" | "GtACR2";
export type PulsePattern =
  | "square"
  | "ramp"
  | "chirped_burst"
  | "dual_color_recovery";
export type HealthState = "loading" | "connected" | "error";

export interface HealthResponse {
  status: string;
  model: string;
  has_api_key: boolean;
}

export interface TokenBreakdown {
  system: number;
  anatomy: number;
  opsin_params: number;
  simulator_sources: number;
  papers: number;
}

export interface CorpusStatus {
  paper_count: number;
  corpus_tokens: number;
  anatomy_tokens: number;
  opsin_tokens: number;
  prefix: {
    total_tokens: number;
    breakdown: TokenBreakdown;
  };
  model: string;
  has_api_key: boolean;
  generated_at: string | null;
}

export interface Metrics {
  target_fidelity: number;
  peak_delta_t_c: number;
  desensitization_ratio: number;
  off_target_ratio: number;
  composite_score: number;
}

export interface ProtocolParams {
  opsin: OpsinName;
  wavelength_nm: number;
  power_mw: number;
  frequency_hz: number;
  duty_cycle: number;
  pulse_pattern: PulsePattern;
  target_cell_type: CellType;
  target_depth_mm: number;
  fiber_radius_mm: number;
  secondary_recovery_pulse: boolean | number;
  duration_ms: number;
}

export interface ProtocolProposal extends ProtocolParams {
  hypothesis_title: string;
  hypothesis_rationale: string;
}

export interface TargetInfo {
  cell_type: CellType;
  depth_mm: number;
  irradiance_mw_mm2: number;
  opsin: OpsinName;
  opsin_kind: string;
}

export interface SpikeRaster {
  neuron_ids: number[];
  times_ms: number[];
}

export interface SeriesData {
  time_ms: number[];
  light_mw_mm2: number[];
  recovery_light_mw_mm2: number[];
  photocurrent_pa: number[];
  membrane_mv: number[];
  spike_raster: SpikeRaster;
}

export interface FluenceGrid {
  radial_mm: number[];
  depth_mm: number[];
  matrix_mw_mm2: number[][];
  unit: string;
}

export interface DepthProfile {
  depth_mm: number[];
  fluence_mw_mm2: number[];
}

export interface Visualization {
  time_ms: number[];
  light_mw_mm2: number[];
  recovery_light_mw_mm2: number[];
  photocurrent_pa: number[];
  membrane_mv: number[];
  spike_raster: SpikeRaster;
  fluence: FluenceGrid;
  depth_profile: DepthProfile;
}

export interface SimulationResult {
  protocol: ProtocolParams;
  metrics: Metrics;
  target: TargetInfo;
  series: SeriesData;
  fluence: FluenceGrid;
  depth_profile: DepthProfile;
  cell_counts: Record<CellType, number>;
  runtime_s: number;
}

export interface TokenUsage {
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
}

export interface Diagnostics {
  target_cell_type: CellType;
  target_depth_mm: number;
  target_irradiance_mw_mm2: number;
  target_fidelity: number;
  peak_delta_t_c: number;
  desensitization_ratio: number;
  off_target_ratio: number;
}

export interface IterationRecord {
  iteration: number;
  timestamp: string;
  status: "ok" | "error" | string;
  proposal: ProtocolProposal | null;
  raw_proposal: Record<string, unknown> | null;
  clamped_fields: string[];
  metrics: Metrics | null;
  diagnostics: Diagnostics | null;
  score_delta_vs_baseline: number | null;
  score_delta_vs_previous: number | null;
  usage: TokenUsage;
  model: string;
  reasoning: string | null;
  savant_content: string | null;
  repair_used: boolean;
  error: string | null;
  visualization: Visualization | null;
}

export interface RunMeta {
  run_id: string;
  target_goal: string;
  iterations_requested: number;
  iterations_completed: number;
  status: string;
  started_at: string | null;
  updated_at: string;
  finished_at: string | null;
  model: string;
  master_prefix_tokens: number;
  baseline_score: number;
  best_score: number;
  best_iteration: number;
  stop_requested: boolean;
  error: string | null;
}

export interface RunSummary {
  run_id: string | null;
  status: string | null;
  target_goal: string | null;
  iterations_requested: number | null;
  iterations_completed: number | null;
  baseline_score: number | null;
  best_score: number | null;
  best_iteration: number | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface RunDetail {
  meta: RunMeta;
  iterations: IterationRecord[];
}

export interface LoopStartResponse {
  run_id: string;
}

export interface LoopStopResponse {
  run_id: string;
  stopping: boolean;
}

export interface LoopStatusEvent {
  run_id: string;
  status: string;
  iterations: number;
  target_goal: string;
}

export interface IterationStartEvent {
  iteration: number;
  kind?: string;
}

export interface HypothesisReadyEvent {
  iteration: number;
  hypothesis_title: string;
  hypothesis_rationale: string;
  proposal: ProtocolProposal;
  clamped_fields: string[];
}

export interface SimCompleteEvent {
  iteration: number;
  metrics: Metrics;
  score_delta_vs_baseline: number;
  visualization: Visualization;
}

export interface RunCompleteEvent {
  run_id: string;
  status: string;
  iterations_completed: number;
  baseline_score: number;
  best_score: number;
  best_iteration: number;
  error: string | null;
}

export interface LoopErrorEvent {
  iteration: number | null;
  message: string;
}

export type LoopStreamEvent =
  | { event: "status"; data: LoopStatusEvent }
  | { event: "iteration_start"; data: IterationStartEvent }
  | { event: "hypothesis_ready"; data: HypothesisReadyEvent }
  | { event: "sim_complete"; data: SimCompleteEvent }
  | { event: "run_complete"; data: RunCompleteEvent }
  | { event: "error"; data: LoopErrorEvent };

export const CONTEXT_WINDOW_TOKENS = 4_000_000;

export const WAVELENGTH_COLORS: Record<number, string> = {
  470: "#38BDF8",
  590: "#F59E0B",
  635: "#F43F5E",
  808: "#FB7185",
};

export const POPULATION_COLORS: Record<CellType, string> = {
  pyramidal: "#38BDF8",
  pv: "#F43F5E",
  sst: "#10B981",
};

export const POPULATION_LABELS: Record<CellType, string> = {
  pyramidal: "Pyramidal",
  pv: "PV+",
  sst: "SST+",
};

export const POPULATION_ENDS: Record<CellType, number> = {
  pyramidal: 140,
  pv: 180,
  sst: 200,
};

export function populationForNeuron(neuronId: number): CellType {
  if (neuronId < POPULATION_ENDS.pyramidal) return "pyramidal";
  if (neuronId < POPULATION_ENDS.pv) return "pv";
  return "sst";
}
