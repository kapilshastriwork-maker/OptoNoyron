from __future__ import annotations

import time as _time
from dataclasses import dataclass
from typing import Any

import brian2

brian2.prefs.codegen.target = "numpy"

import numpy as np
from brian2 import (
    Network,
    NeuronGroup,
    SpikeGeneratorGroup,
    SpikeMonitor,
    StateMonitor,
    Synapses,
    TimedArray,
    amp,
    defaultclock,
    ms,
    mV,
    nS,
    pA,
    pF,
    seed,
)

DT_MS = 0.5
DURATION_MS = 500.0

NEURON_EQS = """
dv/dt = (g_leak * (E_leak - v) + I_syn_exc + I_syn_inh + I_opto + I_tonic) / C : volt (unless refractory)
dI_syn_exc/dt = -I_syn_exc / tau_exc : amp
dI_syn_inh/dt = -I_syn_inh / tau_inh : amp
I_opto = g_opto(t) * (E_rev - v) : amp
"""


@dataclass(frozen=True)
class CircuitResult:
    target_fidelity: float
    off_target_ratio: float
    rates_hz: dict[str, dict[str, float]]
    spike_times_ms: np.ndarray
    spike_neuron_ids: np.ndarray
    membrane_time_ms: np.ndarray
    membrane_mv: np.ndarray
    runtime_s: float


def _background_spikes(
    count: int, rate_hz: float, rng: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray]:
    n_bins = int(DURATION_MS / DT_MS)
    expected = rate_hz * DURATION_MS / 1000.0
    indices: list[int] = []
    times: list[float] = []
    for neuron in range(count):
        n_spikes = int(rng.poisson(expected))
        if n_spikes == 0:
            continue
        bins = rng.choice(n_bins, size=min(n_spikes, n_bins), replace=False)
        indices.extend([neuron] * bins.size)
        times.extend((bins + 0.5) * DT_MS)
    index_array = np.asarray(indices, dtype=int)
    time_array = np.asarray(times, dtype=float)
    order = np.argsort(time_array, kind="stable")
    return index_array[order], time_array[order]


def _rate_hz(monitor: SpikeMonitor, count: int, t0_ms: float, t1_ms: float) -> float:
    times = np.asarray(monitor.t / ms)
    n_spikes = int(np.count_nonzero((times >= t0_ms) & (times < t1_ms)))
    return n_spikes / count / ((t1_ms - t0_ms) / 1000.0)


def run_circuit(
    conductance_ns: np.ndarray,
    conductance_time_ms: np.ndarray,
    target_cell_type: str,
    opsin_kind: str,
    reversal_potential_mv: float,
    frequency_hz: float,
    duty_cycle: float,
    light_onset_ms: float,
    counts: dict[str, int],
    seed_value: int = 0,
) -> CircuitResult:
    started = _time.perf_counter()
    seed(seed_value)
    defaultclock.dt = DT_MS * ms

    params = {
        "pyramidal": dict(
            C=250 * pF,
            g_leak=25 * nS,
            E_leak=-65 * mV,
            V_th=-50 * mV,
            V_reset=-70 * mV,
            refractory=2 * ms,
            I_tonic=340 * pA,
        ),
        "pv": dict(
            C=100 * pF,
            g_leak=12.5 * nS,
            E_leak=-65 * mV,
            V_th=-45 * mV,
            V_reset=-70 * mV,
            refractory=1.5 * ms,
            I_tonic=200 * pA,
        ),
        "sst": dict(
            C=150 * pF,
            g_leak=10 * nS,
            E_leak=-65 * mV,
            V_th=-48 * mV,
            V_reset=-70 * mV,
            refractory=2 * ms,
            I_tonic=120 * pA,
        ),
    }

    circuit_t = np.arange(0.0, DURATION_MS, DT_MS)
    conductance = np.interp(circuit_t, conductance_time_ms, conductance_ns) * nS
    zero_conductance = TimedArray(np.zeros_like(circuit_t) * nS, dt=defaultclock.dt)
    opsin_conductance = TimedArray(conductance, dt=defaultclock.dt)

    groups: dict[str, NeuronGroup] = {}
    monitors: dict[str, SpikeMonitor] = {}
    for name, count in counts.items():
        namespace = {
            **params[name],
            "tau_exc": 5 * ms,
            "tau_inh": 8 * ms,
            "E_rev": reversal_potential_mv * mV if name == target_cell_type else 0 * mV,
            "g_opto": opsin_conductance
            if name == target_cell_type
            else zero_conductance,
        }
        group = NeuronGroup(
            count,
            NEURON_EQS,
            threshold="v > V_th",
            reset="v = V_reset",
            refractory=params[name]["refractory"],
            method="euler",
            namespace=namespace,
            name=f"{name}_neurons",
        )
        group.v = -65 * mV
        groups[name] = group
        monitors[name] = SpikeMonitor(group, name=f"{name}_spikes")

    rng = np.random.RandomState(seed_value)
    background_rates = {"pyramidal": 2.0, "pv": 6.0, "sst": 4.0}
    background_groups = {}
    for name, count in counts.items():
        indices, times = _background_spikes(count, background_rates[name], rng)
        background_groups[name] = SpikeGeneratorGroup(
            count, indices.astype(int), times * ms, name=f"{name}_background"
        )

    objects: list[Any] = [
        *groups.values(),
        *monitors.values(),
        *background_groups.values(),
    ]
    synapses: list[Synapses] = []

    def _add_synapses(
        pre: NeuronGroup,
        post: NeuronGroup,
        weight: float,
        target: str,
        condition: str | None = None,
        identity: bool = False,
    ) -> None:
        synapses_group = Synapses(
            pre, post, model="w : amp", on_pre=f"I_syn_{target}_post += w"
        )
        synapses_group.connect(
            condition=condition
        ) if condition else synapses_group.connect(
            j="i"
        ) if identity else synapses_group.connect()
        synapses_group.w = weight * pA
        synapses_group.delay = 1 * ms
        synapses.append(synapses_group)
        objects.append(synapses_group)

    _add_synapses(
        groups["pyramidal"],
        groups["pyramidal"],
        120.0,
        "exc",
        condition="i != j and abs(i - j) <= 3",
    )
    _add_synapses(
        groups["pyramidal"],
        groups["pv"],
        200.0,
        "exc",
        condition="(i * 7 + j) % 19 == 0",
    )
    _add_synapses(
        groups["pyramidal"],
        groups["sst"],
        150.0,
        "exc",
        condition="(i * 5 + j) % 13 == 0",
    )
    _add_synapses(
        groups["pv"],
        groups["pyramidal"],
        -300.0,
        "inh",
        condition="(i * 3 + j) % 11 == 0",
    )
    _add_synapses(
        groups["sst"],
        groups["pyramidal"],
        -150.0,
        "inh",
        condition="(i * 2 + j) % 7 == 0",
    )
    for name in counts:
        _add_synapses(
            background_groups[name],
            groups[name],
            300.0 if name == "pyramidal" else 250.0,
            "exc",
            identity=True,
        )

    membrane_monitor = StateMonitor(
        groups["pyramidal"], "v", record=[0], name="pyramidal_membrane"
    )
    objects.append(membrane_monitor)

    network = Network(*objects)
    network.run(DURATION_MS * ms)

    light_start = light_onset_ms
    light_end = DURATION_MS
    pre_start = 0.0
    pre_end = light_onset_ms
    period = 1000.0 / frequency_hz
    width = duty_cycle * period
    pulse_onsets = []
    onset = light_onset_ms
    while onset + width <= light_end:
        pulse_onsets.append(onset)
        onset += period

    target_count = counts[target_cell_type]
    rates = {
        name: {
            "pre_hz": _rate_hz(monitors[name], counts[name], pre_start, pre_end),
            "light_hz": _rate_hz(monitors[name], counts[name], light_start, light_end),
        }
        for name in counts
    }

    target_times = np.asarray(monitors[target_cell_type].t / ms)

    if opsin_kind == "inhibitory":
        rate_pre = max(rates[target_cell_type]["pre_hz"], 1.0)
        target_fidelity = float(
            np.clip(1.0 - rates[target_cell_type]["light_hz"] / rate_pre, 0.0, 1.0)
        )
    else:
        fractions = []
        for pulse in pulse_onsets:
            n_spikes = int(
                np.count_nonzero(
                    (target_times >= pulse) & (target_times < pulse + width + 3.0)
                )
            )
            fractions.append(min(1.0, n_spikes / max(float(target_count), 1.0)))
        target_fidelity = float(np.mean(fractions)) if fractions else 0.0

    off_target_ratios = []
    for name in counts:
        if name == target_cell_type:
            continue
        excess = max(0.0, rates[name]["light_hz"] - rates[name]["pre_hz"])
        off_target_ratios.append(excess / (excess + 20.0))
    off_target_ratio = float(np.mean(off_target_ratios)) if off_target_ratios else 0.0

    offsets = {}
    offset = 0
    for name in counts:
        offsets[name] = offset
        offset += counts[name]

    spike_times = []
    spike_ids = []
    for name in counts:
        times = np.asarray(monitors[name].t / ms)
        ids = np.asarray(monitors[name].i) + offsets[name]
        spike_times.append(times)
        spike_ids.append(ids)

    return CircuitResult(
        target_fidelity=target_fidelity,
        off_target_ratio=off_target_ratio,
        rates_hz=rates,
        spike_times_ms=np.concatenate(spike_times) if spike_times else np.array([]),
        spike_neuron_ids=np.concatenate(spike_ids) if spike_ids else np.array([]),
        membrane_time_ms=np.asarray(membrane_monitor.t / ms),
        membrane_mv=np.asarray(membrane_monitor.v[0] / mV),
        runtime_s=_time.perf_counter() - started,
    )
