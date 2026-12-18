# OptoNoyron

**Autonomous Human Optogenetics Lab** - a closed-loop discovery engine that turns a
research challenge into a simulated, scored and physically exportable optogenetics
experiment.

SubQ Savant 4M context window LLM reasons over a 4M-token context, proposes a protocol, the deterministic
sandbox simulates light transport, heating, opsin kinetics and a human cortical
microcircuit, and the result is compiled into a wet-lab protocol, a waveform CSV and a
ready-to-flash Arduino driver.

---

## Motivation

The **2026 Nobel Prize in Physiology or Medicine** honored the pioneers of
optogenetics - **Karl Deisseroth, Peter Hegemann and Georg Nagel** - for turning
microbial opsins into a light switch for genetically defined neurons. That switch
transformed rodent neuroscience, but translating it to the **human** brain collides
with two hard physical walls:

1. **Photon penetration** - scalp, skull, CSF and several millimeters of cortex absorb
   and scatter most visible light before it reaches deep layers such as Layer V.
2. **Photothermal load** - every absorbed photon becomes heat. Continuous illumination
   can silently push tissue past safe temperature limits long before the opsin
   response saturates.

OptoNoyron treats both as first-class constraints. It searches the protocol space
(opsin, wavelength, power, beam size, pulse pattern, frequency, duty cycle, target
depth, target cell type) with a reasoning model, evaluates every candidate with a real
numerical simulation, and keeps an uncompressed trace so each hypothesis is grounded
in what previous experiments actually measured.

## Architecture

The engine follows a **LEAP 71-style Discovery Loop**: a generative design loop where
the model proposes, a physics evaluator disposes, and the trace feeds the next
proposal.

```
                 ┌────────────────────────────────────────────┐
                 │  4M-Token Context Window                   │
                 │  anatomy · opsins · simulator source ·     │
                 │  Europe PMC corpus · uncompressed trace    │
                 └────────────────────┬───────────────────────┘
                                      │ byte-identical prefix (prompt caching)
                                      ▼
                 ┌────────────────────────────────────────────┐
                 │  SubQ Savant Hypothesis                    │
                 │  subq-savant-1.4 · reasoning_effort=high    │
                 │  strict-JSON ProtocolProposal              │
                 └────────────────────┬───────────────────────┘
                                      ▼
                 ┌────────────────────────────────────────────┐
                 │  2D Photon Diffusion & Pennes Bioheat      │
                 │  finite-volume sparse solve on (r, z)      │
                 │  fluence mW/mm² · depth profile · peak ΔT  │
                 └────────────────────┬───────────────────────┘
                                      ▼
                 ┌────────────────────────────────────────────┐
                 │  4-State Opsin Photocycle ODE              │
                 │  S1 → S2 → S3(open) → S4(desensitized)     │
                 │  photocurrent · desensitization ratio      │
                 └────────────────────┬───────────────────────┘
                                      ▼
                 ┌────────────────────────────────────────────┐
                 │  Brian2 Human Cortical Microcircuit        │
                 │  200 neurons: Pyramidal / PV+ / SST+       │
                 │  spike fidelity · off-target activation    │
                 └────────────────────┬───────────────────────┘
                                      ▼
                 ┌────────────────────────────────────────────┐
                 │  Composite Score (0-100) → trace memory    │
                 └────────────────────┬───────────────────────┘
                                      ▼
                 ┌────────────────────────────────────────────┐
                 │  Real-Life Experiment Compiler             │
                 │  protocol.md · waveform.csv · driver.ino   │
                 └────────────────────────────────────────────┘
```

**Stage notes**

- **Context** - anatomy/optical properties, opsin biophysics, the simulator source
  itself and an open-access literature corpus are assembled into one master prefix.
  The prefix is kept byte-identical across iterations so SubQ prompt caching hits.
- **Hypothesis** - Savant returns a `ProtocolProposal`; unsafe values are clamped to
  physical ranges (power 1-200 mW, duty 0.02-0.9, wavelength snapped to the supported
  spectral set, ...).
- **Optics & heat** - anisotropic layered tissue is solved with a diffusion
  approximation and a steady-state Pennes bioheat equation on the same grid.
- **Opsin** - the four-state photocycle is propagated exactly per 0.1 ms step with a
  matrix exponential; spectral weighting follows a Gaussian action spectrum.
- **Circuit** - Brian2 (`codegen.target = "numpy"`, no C++ compiler) simulates a
  200-neuron Layer V microcircuit with deterministic background input.
- **Scoring** - `40% fidelity + 25% selectivity + 20% thermal safety + 15% anti-desensitization`,
  clipped to 0-100.

## Repository layout

```
backend/
  app/
    main.py            FastAPI application and routes
    config.py          environment-driven settings (SUBQ_API_KEY, SUBQ_BASE_URL, MODEL_ID)
    loop_engine.py     OptoLoop: hypothesis → simulation → evaluation → trace memory
    corpus_builder.py  Europe PMC fetcher, Markdown conversion, master prefix
    savant_client.py   SubQ Savant client (OpenAI-compatible SDK)
    exporter.py        Real-Life Experiment Compiler (.md / .csv / .ino)
    sandbox/           optics_heat · opsin · circuit · runner · anatomy
  data/                anatomy baseline, opsin parameters, committed paper corpus
  runs/                saved discovery runs (demo-* sample included)
  tests/               pytest suites
frontend/              Vite + React + TypeScript + Tailwind workstation UI
```

## Setup & Run

Prerequisites: Python 3.12+ (tested on 3.14), Node 20+ and npm.

### Backend

Windows:

```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
python -m uvicorn app.main:app --reload --port 8000
```

macOS / Linux:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --reload --port 8000
```

Edit `.env` and set `SUBQ_API_KEY` to enable discovery loops. Everything else
(baseline simulation, saved runs, exports, corpus status) works without a key.

### Corpus builder

A 14-paper corpus is committed under `backend/data/corpus/`, so the app demos
offline. To fetch more open-access papers from Europe PMC:

```bash
cd backend
.venv/Scripts/python -m app.corpus_builder --limit 50
```

The builder resumes across runs, respects a wall-clock deadline and falls back to
bundled excerpts if the network is unavailable.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>.

### Tests & build

```bash
cd backend
.venv/Scripts/python -m pytest tests -v

cd frontend
npm run build
```

## API & Export summary

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Backend status, model id, whether an API key is configured |
| GET | `/api/corpus/status` | Corpus paper count + context-window token breakdown |
| POST | `/api/corpus/build` | Fetch/refresh the Europe PMC corpus (`{"limit": 50}`) |
| GET | `/api/sandbox/baseline` | Textbook 470 nm 20 Hz ChR2 baseline simulation |
| POST | `/api/loop/start` | Start a discovery loop (`{"iterations", "target_goal"}`) |
| POST | `/api/loop/stop/{run_id}` | Request a clean stop between iterations |
| GET | `/api/loop/stream/{run_id}` | Server-Sent Events: status, iteration, hypothesis, sim, error |
| GET | `/api/runs` | List saved runs |
| GET | `/api/runs/{run_id}` | Full run: metadata + every iteration |
| GET | `/api/runs/{run_id}/export/{iter}/protocol.md` | Wet-lab protocol |
| GET | `/api/runs/{run_id}/export/{iter}/waveform.csv` | 1 ms pulse waveform |
| GET | `/api/runs/{run_id}/export/{iter}/driver.ino` | Arduino driver sketch |

`run_id=baseline` (with `iter=0`) exports the textbook baseline without needing a
saved loop.

## Design notes

- **Determinism** - fixed Brian2/NumPy seeds, pre-generated background spike trains,
  fixed ODE propagation and rounded metrics make runs reproducible.
- **Speed** - one full evaluation (optics + heat + photocycle + 200-neuron circuit)
  runs in roughly 1-2 seconds on CPU, inside the 3-second budget.
- **Prefix caching** - the static master prefix is passed as the exact leading
  context on every Savant call; only the dynamic trace and question change.
- **Graceful degradation** - network failures in Europe PMC, the SubQ API or the SSE
  stream produce recorded error iterations and dismissible UI banners, never crashes.

## Simulation Approximations & Research-Use-Only

OptoNoyron is a research and design aid, **not** a medical device or a substitute for
experimental validation.

- Tissue optical coefficients are literature-inspired approximations of human
  anatomy, not subject-specific measurements; the diffusion approximation degrades
  near the source and at very high scattering.
- The opsin photocycle is a reduced four-state model with representative rate
  constants; real channel kinetics vary by expression level, voltage and temperature.
- The cortical circuit is a 200-neuron reduced microcircuit (Pyramidal / PV+ / SST+),
  not a full cortical column.
- The thermal model is steady-state Pennes bioheat with homogeneous perfusion per
  layer; it does not model blood vessels, convection at the scalp or transient pulse
  heating.
- Composite scores are relative design guides, not biological outcomes.

Any wet-lab or animal work must follow institutional biosafety, IACUC and IRB
requirements. Laser safety: never drive a laser diode directly from a microcontroller
pin - use a certified constant-current driver and calibrated power meter.

## Credits

Optogenetics was made possible by the work honored with the 2026 Nobel Prize in
Physiology or Medicine (Karl Deisseroth, Peter Hegemann, Georg Nagel) and the wider
channelrhodopsin research community. Built with SubQ Savant, FastAPI, Brian2, SciPy,
Vite, React and Tailwind CSS.
