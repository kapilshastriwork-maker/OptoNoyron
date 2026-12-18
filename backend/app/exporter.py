from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np

from app.sandbox.anatomy import layer_stack, opsin_spec
from app.sandbox.opsin import build_light_waveform

PROMOTERS: dict[str, str] = {
    "pyramidal": "CaMKIIa",
    "pv": "S5E2 (PV interneuron enhancer)",
    "sst": "SST enhancer (SST1.1)",
}

SAFETY_CEILING_C = 1.0
SLICES_PER_GROUP = 8


def _proposal(iteration_data: dict[str, Any]) -> dict[str, Any]:
    proposal = iteration_data.get("proposal")
    if not isinstance(proposal, dict):
        raise ValueError("iteration has no protocol proposal")
    return proposal


def _num(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return number


def _cell(value: Any) -> str:
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _layer_at_depth(depth_mm: float) -> str:
    stack = layer_stack(470)
    for name, start, end in zip(
        stack.names, stack.boundaries_mm[:-1], stack.boundaries_mm[1:]
    ):
        if start <= depth_mm < end:
            return name
    return stack.names[-1]


def baseline_iteration_record(simulation: dict[str, Any]) -> dict[str, Any]:
    protocol = simulation["protocol"]
    metrics = simulation["metrics"]
    target = simulation["target"]
    series = simulation["series"]
    return {
        "iteration": 0,
        "timestamp": "",
        "status": "ok",
        "proposal": {
            **protocol,
            "hypothesis_title": "Baseline textbook protocol",
            "hypothesis_rationale": (
                "470 nm, 20 Hz square-wave ChR2 stimulation with the default "
                "wide transcranial beam."
            ),
        },
        "raw_proposal": protocol,
        "clamped_fields": [],
        "metrics": metrics,
        "diagnostics": {
            "target_cell_type": target["cell_type"],
            "target_depth_mm": target["depth_mm"],
            "target_irradiance_mw_mm2": target["irradiance_mw_mm2"],
            "target_fidelity": metrics["target_fidelity"],
            "peak_delta_t_c": metrics["peak_delta_t_c"],
            "desensitization_ratio": metrics["desensitization_ratio"],
            "off_target_ratio": metrics["off_target_ratio"],
        },
        "score_delta_vs_baseline": 0.0,
        "score_delta_vs_previous": 0.0,
        "usage": {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
        },
        "model": "subq-savant-1.4",
        "reasoning": None,
        "savant_content": None,
        "repair_used": False,
        "error": None,
        "cohort": simulation.get("cohort"),
        "hardware_safety": simulation.get("hardware_safety"),
        "visualization": {
            "time_ms": series["time_ms"],
            "light_mw_mm2": series["light_mw_mm2"],
            "recovery_light_mw_mm2": series["recovery_light_mw_mm2"],
            "photocurrent_pa": series["photocurrent_pa"],
            "membrane_mv": series["membrane_mv"],
            "spike_raster": series["spike_raster"],
            "fluence": simulation["fluence"],
            "depth_profile": simulation["depth_profile"],
        },
    }


def generate_wetlab_protocol(
    iteration_data: dict[str, Any],
    baseline_data: dict[str, Any] | None = None,
) -> str:
    proposal = _proposal(iteration_data)
    baseline = baseline_data or {}
    baseline_proposal = baseline.get("proposal") or {}

    metrics = iteration_data.get("metrics") or {}
    diagnostics = iteration_data.get("diagnostics") or {}
    baseline_metrics = baseline.get("metrics") or {}

    iteration = iteration_data.get("iteration", "?")
    opsin_name = str(proposal.get("opsin", "ChR2"))
    opsin = opsin_spec(opsin_name)
    cell_type = str(proposal.get("target_cell_type", "pyramidal"))
    promoter = PROMOTERS.get(cell_type, PROMOTERS["pyramidal"])
    depth = _num(proposal.get("target_depth_mm"), 12.65)
    layer = _layer_at_depth(depth)
    wavelength = int(_num(proposal.get("wavelength_nm"), 470))
    power = _num(proposal.get("power_mw"), 50.0)
    fiber = _num(proposal.get("fiber_radius_mm"), 1.5)
    frequency = _num(proposal.get("frequency_hz"), 20.0)
    duty = _num(proposal.get("duty_cycle"), 0.2)
    duration = _num(proposal.get("duration_ms"), 500.0)
    pattern = str(proposal.get("pulse_pattern", "square"))
    secondary = proposal.get("secondary_recovery_pulse", False)
    title = str(proposal.get("hypothesis_title", "Untitled hypothesis"))
    rationale = str(proposal.get("hypothesis_rationale", ""))
    irradiance = _num(diagnostics.get("target_irradiance_mw_mm2"), 0.0)

    fidelity = _num(metrics.get("target_fidelity"))
    thermal = _num(metrics.get("peak_delta_t_c"))
    desensitization = _num(metrics.get("desensitization_ratio"))
    off_target = _num(metrics.get("off_target_ratio"))
    score = _num(metrics.get("composite_score"))

    baseline_fidelity = _num(baseline_metrics.get("target_fidelity"), fidelity)
    baseline_thermal = _num(baseline_metrics.get("peak_delta_t_c"), thermal)
    baseline_desensitization = _num(
        baseline_metrics.get("desensitization_ratio"), desensitization
    )
    baseline_score = _num(baseline_metrics.get("composite_score"), score)

    fidelity_delta_pp = (fidelity - baseline_fidelity) * 100.0
    thermal_delta = thermal - baseline_thermal
    score_delta = score - baseline_score
    fidelity_threshold = baseline_fidelity * 100.0 + max(5.0, fidelity_delta_pp / 2.0)
    thermal_status = "within" if thermal <= SAFETY_CEILING_C else "EXCEEDS"
    pulse_width = 1000.0 / frequency * duty if frequency else 0.0
    inhibitory_note = (
        " For this inhibitory opsin, fidelity is the suppression index "
        "(1 - light rate / baseline rate) of the targeted population."
        if opsin.get("kind") == "inhibitory"
        else ""
    )

    def metric_text(value: float, digits: int, suffix: str = "") -> str:
        return f"{value:.{digits}f}{suffix}"

    def row(label: str, base: Any, candidate: Any) -> str:
        return f"| {_cell(label)} | {_cell(base)} | {_cell(candidate)} |"

    def row2(label: str, value: Any) -> str:
        return f"| {_cell(label)} | {_cell(value)} |"

    comparison_rows = [
        row("Opsin", baseline_proposal.get("opsin", "n/a"), opsin_name),
        row(
            "Wavelength",
            f"{int(_num(baseline_proposal.get('wavelength_nm'), 470))} nm",
            f"{wavelength} nm",
        ),
        row(
            "Power",
            f"{_num(baseline_proposal.get('power_mw'), 0.0):.1f} mW",
            f"{power:.1f} mW",
        ),
        row(
            "Fiber radius",
            f"{_num(baseline_proposal.get('fiber_radius_mm'), 0.0):.2f} mm",
            f"{fiber:.2f} mm",
        ),
        row(
            "Pulse pattern",
            str(baseline_proposal.get("pulse_pattern", "n/a")),
            pattern,
        ),
        row(
            "Frequency",
            f"{_num(baseline_proposal.get('frequency_hz'), 0.0):.1f} Hz",
            f"{frequency:.1f} Hz",
        ),
        row(
            "Duty cycle",
            f"{_num(baseline_proposal.get('duty_cycle'), 0.0):.2f}",
            f"{duty:.2f}",
        ),
        row(
            "Duration",
            f"{_num(baseline_proposal.get('duration_ms'), 0.0):.0f} ms",
            f"{duration:.0f} ms",
        ),
        row(
            "Secondary recovery",
            str(baseline_proposal.get("secondary_recovery_pulse", False)),
            str(secondary),
        ),
        row(
            "Target fidelity",
            metric_text(baseline_fidelity, 3),
            metric_text(fidelity, 3),
        ),
        row(
            "Peak delta T",
            metric_text(baseline_thermal, 3, " C"),
            metric_text(thermal, 3, " C"),
        ),
        row(
            "Desensitization",
            metric_text(baseline_desensitization, 3),
            metric_text(desensitization, 3),
        ),
        row(
            "Off-target ratio",
            metric_text(_num(baseline_metrics.get("off_target_ratio")), 3),
            metric_text(off_target, 3),
        ),
        row(
            "Composite score",
            metric_text(baseline_score, 2),
            metric_text(score, 2),
        ),
        row(
            "Score delta",
            "-",
            f"{score_delta:+.2f}",
        ),
    ]

    lines = [
        "# Real-Life Experiment Protocol",
        "",
        f"> Iteration {iteration} - OptoNoyron - research use only, not medical advice.",
        "> Verify optical power and thermal limits with calibrated instrumentation before use.",
        "",
        "---",
        "",
        "## 1. Hypothesis & Falsification Criteria",
        "",
        f"**Hypothesis:** {title}",
        "",
        f"**Rationale:** {rationale}",
        "",
        "**Predicted effect vs textbook baseline (Iter 0):**",
        "",
        f"- Target fidelity: {fidelity:.1%} vs {baseline_fidelity:.1%} ({fidelity_delta_pp:+.1f} pp)",
        f"- Peak thermal rise: {thermal:.2f} C vs {baseline_thermal:.2f} C ({thermal_delta:+.2f} C)",
        f"- Composite score: {score:.2f} vs {baseline_score:.2f} ({score_delta:+.2f})",
        "",
        f"**Falsification criteria (n = {SLICES_PER_GROUP} ex-vivo human cortical slices per group):**",
        "",
        f"- PASS if mean target fidelity exceeds {fidelity_threshold:.1f}% "
        "(baseline + max(5 pp, half the predicted gain)) with a one-sided paired "
        "t-test p < 0.05.",
        f"- PASS requires peak delta T <= +{SAFETY_CEILING_C:.1f} C and a desensitization "
        f"ratio no worse than baseline ({baseline_desensitization:.2f}).",
        "- FAIL if the fidelity gain is not statistically significant, the thermal "
        f"ceiling (+{SAFETY_CEILING_C:.1f} C) is exceeded, or off-target activation rises "
        "more than 10% over baseline.",
        "- With n = 8, alpha = 0.05 and power = 0.8 the design detects a standardized "
        "effect near d = 1.0; pre-register the primary endpoint and correct the secondary "
        f"thermal endpoint.{inhibitory_note}",
        "",
        "## 2. Genetic & Anatomical Construct",
        "",
        "| Item | Specification |",
        "| --- | --- |",
        row("Target region", "Human cortex", f"{layer}"),
        row("Target depth", "-", f"{depth:.2f} mm below scalp"),
        row("Target cell type", "-", cell_type),
        row("Promoter", "-", promoter),
        row("Opsin variant", "-", f"{opsin_name} ({opsin.get('kind', 'excitatory')})"),
        row(
            "Peak activation",
            "-",
            f"{int(_num(opsin.get('peak_wavelength_nm'), 0))} nm",
        ),
        row(
            "Reversal potential",
            "-",
            f"{_num(opsin.get('reversal_potential_mv')):+.0f} mV",
        ),
        row(
            "Macroscopic conductance",
            "-",
            f"{_num(opsin.get('conductance_ns')):.1f} nS",
        ),
        row(
            "Suggested vector",
            "-",
            f"pAAV-{promoter.split(' ')[0]}-{opsin_name}-WPRE (AAV9 / AAV-PHP.eB), "
            f"stereotaxic delivery to {depth:.2f} mm",
        ),
        "",
        "Confirm expression with a fluorescent reporter in a pilot slice and titrate "
        "viral titer to avoid opsin aggregation.",
        "",
        "## 3. Optical Delivery Parameters",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
        row2("Wavelength", f"{wavelength} nm"),
        row2("Optical power", f"{power:.1f} mW"),
        row2("Fiber radius", f"{fiber:.2f} mm"),
        row2("Target irradiance", f"{irradiance:.4f} mW/mm2"),
        row2("Pulse pattern", pattern),
        row2("Frequency", f"{frequency:.1f} Hz"),
        row2("Duty cycle", f"{duty:.2f}"),
        row2("Pulse width", f"{pulse_width:.1f} ms"),
        row2("Duration", f"{duration:.0f} ms"),
        row2("Secondary recovery pulse", str(secondary)),
        row2(
            "Peak delta T",
            f"{thermal:.2f} C ({thermal_status} +{SAFETY_CEILING_C:.1f} C safety ceiling)",
        ),
        "",
        "Calibrate power at the fiber tip with a thermal power meter before each "
        "session. Companion artifacts: `waveform.csv` and `driver.ino`.",
        "",
        "## 4. Control vs. Experimental Group Design",
        "",
        f"| Parameter | Baseline (Iter 0) | Candidate (Iter {iteration}) |",
        "| --- | --- | --- |",
        *comparison_rows,
        "",
        f"Both groups: n = {SLICES_PER_GROUP} slices, paired by donor and slice "
        "viability. Randomize slice-to-group assignment, blind the analyst to group, "
        "and report mean +/- SD with individual data points. Controls receive identical "
        "surgical and optical handling under sham light or opsin-free tissue.",
        "",
        "## 5. Hardware Requirements & Safety",
        "",
    ]

    hardware = iteration_data.get("hardware_safety")
    if hardware:
        diode = f"{hardware['commercial_wavelength_nm']} nm"
        if not hardware.get("commercial_wavelength_exact", True):
            diode += " (nearest commercial diode)"
        lines.extend(
            [
                "| Parameter | Value |",
                "| --- | --- |",
                row2("Commercial diode", diode),
                row2("Fiber / spot radius", f"{fiber:.2f} mm"),
                row2("Peak optical power", f"{power:.1f} mW"),
                row2("Average optical power", f"{power * duty:.1f} mW"),
                row2(
                    "Surface irradiance",
                    f"{hardware['surface_irradiance_mw_mm2']:.3f} mW/mm2 "
                    f"({hardware['surface_irradiance_w_cm2']:.3f} W/cm2)",
                ),
                row2(
                    "Pulse energy density",
                    f"{hardware['pulse_energy_density_mj_cm2']:.2f} mJ/cm2",
                ),
                row2(
                    "ANSI skin status",
                    f"{str(hardware['status']).upper()} - worst "
                    f"{hardware['worst_exposure_ratio']:.2f}x MPE, margin "
                    f"{hardware['margin_factor']:.2f}x",
                ),
                row2(
                    "Wavelength correction C_A",
                    f"{hardware['wavelength_correction_ca']:.3f}",
                ),
                row2(
                    "Available diodes",
                    ", ".join(
                        str(value)
                        for value in hardware["commercial_wavelengths_available_nm"]
                    )
                    + " nm",
                ),
                "",
                "*ANSI Z136.1 / IEC 60825-1 skin MPE screening only - not a "
                "certified Laser Safety Officer determination.*",
                "",
            ]
        )
    else:
        lines.extend(["Hardware safety data unavailable for this iteration.", ""])

    lines.extend(["## 6. Five-Patient Robustness & Sensitivity Report", ""])
    cohort = iteration_data.get("cohort")
    if cohort:
        lines.extend(
            [
                f"Cohort pass rate: **{cohort['pass_rate']}** "
                f"(safe ΔT <= {cohort['safe_delta_t_limit_c']:.1f} °C and "
                f"fidelity >= {cohort['effective_fidelity_threshold']:.2f}). "
                f"Worst-case ΔT: **{cohort['worst_case_delta_t_c']:.2f} °C**; "
                f"minimum fidelity: **{cohort['min_fidelity']:.3f}**.",
                "",
                "| Patient | Target depth (mm) | Radial offset (mm) | Fidelity | ΔT (°C) | Status |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for patient in cohort["patients"]:
            lines.append(
                f"| {_cell(patient['label'])} | "
                f"{patient['target_depth_mm']:.2f} | "
                f"{patient['radial_offset_mm']:.2f} | "
                f"{patient['fidelity']:.3f} | "
                f"{patient['peak_delta_t_c']:.2f} | "
                f"{'PASS' if patient['status'] == 'pass' else 'FAIL'} |"
            )
        lines.extend(
            [
                "",
                f"*Fidelity basis: {cohort['fidelity_basis']} - the Brian2 "
                "circuit is run once for the reference patient and other "
                "patients scale by peak opsin open probability.*",
                "",
            ]
        )
    else:
        lines.extend(["Cohort report unavailable for this iteration.", ""])

    return "\n".join(lines)


def generate_waveform_csv(iteration_data: dict[str, Any]) -> str:
    proposal = _proposal(iteration_data)
    waveform = build_light_waveform(proposal)
    duration = _num(proposal.get("duration_ms"), 500.0)
    power = _num(proposal.get("power_mw"), 50.0)
    grid = np.arange(0.0, duration + 1.0, 1.0)
    primary = (
        np.clip(np.interp(grid, waveform.time_ms, waveform.primary_mw_mm2), 0.0, 1.0)
        * power
    )
    recovery = (
        np.clip(np.interp(grid, waveform.time_ms, waveform.recovery_mw_mm2), 0.0, 1.0)
        * power
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["time_ms", "primary_mw", "recovery_mw"])
    for time_ms, primary_value, recovery_value in zip(grid, primary, recovery):
        writer.writerow([int(time_ms), f"{primary_value:.4f}", f"{recovery_value:.4f}"])
    return buffer.getvalue()


def _arduino_pattern_code(pattern: str) -> tuple[str, str, str, str]:
    if pattern == "ramp":
        return (
            "",
            "",
            "",
            """    int primary = 0;
    if (phaseMs < PULSE_MS) {
      primary = (int)(255.0 * (phaseMs / PULSE_MS));
    }
    setOutputs(primary, 0);""",
        )
    if pattern == "chirped_burst":
        return (
            "",
            "  float chirpPhase = 0.0;\n  unsigned long lastUs = micros();",
            "      lastUs = micros();",
            """    unsigned long nowUs = micros();
    float dtSeconds = (nowUs - lastUs) / 1000000.0;
    lastUs = nowUs;
    float sweep = constrain(trainMs / DURATION_MS, 0.0, 1.0);
    float sweepHz = 5.0 + (40.0 - 5.0) * sweep;
    chirpPhase += 2.0 * PI * sweepHz * dtSeconds;
    if (chirpPhase > 2.0 * PI) {
      chirpPhase -= 2.0 * PI;
    }
    setOutputs(chirpPhase < 2.0 * PI * DUTY_CYCLE ? 255 : 0, 0);""",
        )
    return (
        "",
        "",
        "",
        """    int primary = phaseMs < PULSE_MS ? 255 : 0;
    int recovery = 0;
    if (SECONDARY_RECOVERY && phaseMs >= PULSE_MS && phaseMs < PULSE_MS + RECOVERY_WINDOW_MS) {
      recovery = RECOVERY_LEVEL;
    }
    setOutputs(primary, recovery);""",
    )


def generate_arduino_sketch(iteration_data: dict[str, Any]) -> str:
    proposal = _proposal(iteration_data)
    iteration = iteration_data.get("iteration", "?")
    pattern = str(proposal.get("pulse_pattern", "square"))
    frequency = _num(proposal.get("frequency_hz"), 20.0)
    duty = _num(proposal.get("duty_cycle"), 0.2)
    duration = _num(proposal.get("duration_ms"), 500.0)
    secondary = bool(proposal.get("secondary_recovery_pulse", False))
    opsin = str(proposal.get("opsin", "ChR2"))
    wavelength = int(_num(proposal.get("wavelength_nm"), 470))
    power = _num(proposal.get("power_mw"), 50.0)
    fiber = _num(proposal.get("fiber_radius_mm"), 1.5)
    title = str(proposal.get("hypothesis_title", "OptoNoyron protocol"))
    declarations, init, idle, body = _arduino_pattern_code(pattern)

    return f"""// OptoNoyron - real-life optical driver
// Iteration {iteration} - {title}
// {opsin} @ {wavelength} nm - {power:.1f} mW - fiber {fiber:.2f} mm
// Pattern: {pattern} - {frequency:.1f} Hz - duty {duty:.2f} - {duration:.0f} ms
//
// SAFETY: never drive a laser diode directly from an Arduino pin. Use an
// external constant-current driver or MOSFET stage and verify optical power
// with a calibrated power meter before in-vivo use.

const uint8_t PRIMARY_LED_PIN = 9;
const uint8_t RECOVERY_LED_PIN = 10;

const unsigned long DURATION_MS = {duration:.0f}UL;
const unsigned long LIGHT_ONSET_MS = 100UL;
const float FREQUENCY_HZ = {frequency:.4f};
const float DUTY_CYCLE = {duty:.4f};
const float PERIOD_MS = 1000.0 / FREQUENCY_HZ;
const float PULSE_MS = PERIOD_MS * DUTY_CYCLE;
const bool SECONDARY_RECOVERY = {"true" if secondary else "false"};
const float RECOVERY_WINDOW_MS = 0.3 * (PERIOD_MS - PULSE_MS);
const uint8_t RECOVERY_LEVEL = 64;
{declarations}

void setup() {{
  pinMode(PRIMARY_LED_PIN, OUTPUT);
  pinMode(RECOVERY_LED_PIN, OUTPUT);
  analogWrite(PRIMARY_LED_PIN, 0);
  analogWrite(RECOVERY_LED_PIN, 0);
  Serial.begin(115200);
}}

void setOutputs(int primary, int recovery) {{
  analogWrite(PRIMARY_LED_PIN, primary);
  analogWrite(RECOVERY_LED_PIN, recovery);
}}

void runPulseTrain() {{
  unsigned long startUs = micros();
  const unsigned long durationUs = DURATION_MS * 1000UL;
  const unsigned long onsetUs = LIGHT_ONSET_MS * 1000UL;
{init}
  while (micros() - startUs < durationUs) {{
    unsigned long elapsedUs = micros() - startUs;
    if (elapsedUs < onsetUs) {{
      setOutputs(0, 0);
{idle}
      continue;
    }}
    float trainMs = (elapsedUs - onsetUs) / 1000.0;
    float phaseMs = fmod(trainMs, PERIOD_MS);
{body}
  }}
}}

void loop() {{
  runPulseTrain();
  setOutputs(0, 0);
  delay(1000);
}}
"""
