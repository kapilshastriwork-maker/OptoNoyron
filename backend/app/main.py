import asyncio
import json
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from app.config import settings
from app.corpus_builder import build_corpus, build_master_prefix, load_manifest
from app.exporter import (
    baseline_iteration_record,
    generate_arduino_sketch,
    generate_waveform_csv,
    generate_wetlab_protocol,
)
from app.loop_engine import (
    DEFAULT_TARGET_GOAL,
    ensure_runs_dir,
    get_run,
    list_runs,
    read_run,
    request_stop,
    start_run,
)
from app.sandbox.runner import evaluate_protocol, run_baseline


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_runs_dir()
    yield


app = FastAPI(title="OptoNoyron", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model": settings.model_id,
        "has_api_key": bool(settings.subq_api_key),
    }


@app.get("/api/sandbox/baseline")
def sandbox_baseline() -> dict:
    return run_baseline()


class CorpusBuildRequest(BaseModel):
    limit: int = 15


@app.post("/api/corpus/build")
def corpus_build(request: CorpusBuildRequest) -> dict:
    try:
        manifest = build_corpus(limit=request.limit)
    finally:
        _corpus_status_payload.cache_clear()
    return {
        "paper_count": manifest["paper_count"],
        "downloaded_count": manifest["downloaded_count"],
        "fallback_count": manifest["fallback_count"],
        "total_tokens": manifest["total_tokens"],
        "failed": manifest["failed"],
        "queries": manifest["queries"],
        "generated_at": manifest["generated_at"],
    }


@lru_cache(maxsize=1)
def _corpus_status_payload() -> dict:
    manifest = load_manifest()
    prefix = build_master_prefix()
    return {
        "paper_count": manifest.get("paper_count", prefix["paper_count"]),
        "corpus_tokens": manifest.get("total_tokens", prefix["breakdown"]["papers"]),
        "anatomy_tokens": prefix["breakdown"]["anatomy"],
        "opsin_tokens": prefix["breakdown"]["opsin_params"],
        "prefix": {
            "total_tokens": prefix["total_tokens"],
            "breakdown": prefix["breakdown"],
        },
        "model": settings.model_id,
        "has_api_key": bool(settings.subq_api_key),
        "generated_at": manifest.get("generated_at"),
    }


@app.get("/api/corpus/status")
def corpus_status() -> dict:
    return _corpus_status_payload()


class LoopStartRequest(BaseModel):
    iterations: int = 10
    target_goal: str = DEFAULT_TARGET_GOAL
    robustness_mode: bool = False


@app.post("/api/loop/start")
async def loop_start(request: LoopStartRequest) -> dict:
    if not settings.subq_api_key:
        raise HTTPException(status_code=400, detail="SUBQ_API_KEY is not configured")
    iterations = max(1, min(50, request.iterations))
    run_id = await start_run(
        iterations=iterations,
        target_goal=request.target_goal,
        robustness_mode=request.robustness_mode,
    )
    return {"run_id": run_id}


@app.post("/api/loop/stop/{run_id}")
def loop_stop(run_id: str) -> dict:
    if not request_stop(run_id):
        raise HTTPException(status_code=404, detail="run not found")
    return {"run_id": run_id, "stopping": True}


@app.get("/api/loop/stream/{run_id}")
async def loop_stream(run_id: str) -> EventSourceResponse:
    engine = get_run(run_id)
    if engine is None:
        raise HTTPException(status_code=404, detail="run not found")

    async def event_generator():
        index = 0
        while True:
            events = engine.events
            while index < len(events):
                event = events[index]
                index += 1
                yield {
                    "event": event["event"],
                    "data": json.dumps(event["data"]),
                }
            if engine.finished and index >= len(engine.events):
                break
            await asyncio.sleep(0.05)

    return EventSourceResponse(event_generator())


@app.get("/api/runs")
def runs_index() -> dict:
    return {"runs": list_runs()}


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str) -> dict:
    data = read_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="run not found")
    return data


PROTOCOL_KEYS = (
    "opsin",
    "wavelength_nm",
    "power_mw",
    "frequency_hz",
    "duty_cycle",
    "pulse_pattern",
    "target_cell_type",
    "target_depth_mm",
    "fiber_radius_mm",
    "secondary_recovery_pulse",
    "duration_ms",
)


def _enrich_export_record(record: dict) -> dict:
    if record.get("cohort") is not None:
        return record
    proposal = record.get("proposal")
    if not isinstance(proposal, dict):
        return record
    protocol = {key: proposal[key] for key in PROTOCOL_KEYS if key in proposal}
    protocol.setdefault("target_depth_mm", 12.65)
    try:
        simulation = evaluate_protocol(protocol)
    except Exception:
        return record
    return {
        **record,
        "cohort": simulation.get("cohort"),
        "hardware_safety": simulation.get("hardware_safety"),
    }


def _export_iteration(run_id: str, iter_num: int) -> tuple[dict, dict | None]:
    if run_id == "baseline":
        if iter_num != 0:
            raise HTTPException(status_code=404, detail="iteration not found")
        record = baseline_iteration_record(run_baseline())
        return record, record
    detail = read_run(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="run not found")
    iterations = detail["iterations"]
    record = next(
        (item for item in iterations if int(item.get("iteration", -1)) == iter_num),
        None,
    )
    if record is None:
        raise HTTPException(status_code=404, detail="iteration not found")
    baseline = next(
        (item for item in iterations if int(item.get("iteration", -1)) == 0),
        None,
    )
    return _enrich_export_record(record), (
        _enrich_export_record(baseline) if baseline is not None else None
    )


def _export_response(content: str, media_type: str, filename: str) -> Response:
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/runs/{run_id}/export/{iter_num}/protocol.md")
def export_protocol(run_id: str, iter_num: int) -> Response:
    record, baseline = _export_iteration(run_id, iter_num)
    try:
        content = generate_wetlab_protocol(record, baseline)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _export_response(
        content,
        "text/markdown; charset=utf-8",
        f"{run_id}_iter_{iter_num:02d}_protocol.md",
    )


@app.get("/api/runs/{run_id}/export/{iter_num}/waveform.csv")
def export_waveform(run_id: str, iter_num: int) -> Response:
    record, _ = _export_iteration(run_id, iter_num)
    try:
        content = generate_waveform_csv(record)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _export_response(
        content,
        "text/csv; charset=utf-8",
        f"{run_id}_iter_{iter_num:02d}_waveform.csv",
    )


@app.get("/api/runs/{run_id}/export/{iter_num}/driver.ino")
def export_driver(run_id: str, iter_num: int) -> Response:
    record, _ = _export_iteration(run_id, iter_num)
    try:
        content = generate_arduino_sketch(record)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _export_response(
        content,
        "text/plain; charset=utf-8",
        f"{run_id}_iter_{iter_num:02d}_driver.ino",
    )
