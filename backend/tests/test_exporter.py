import csv
import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.main as main_module
from app.exporter import (
    baseline_iteration_record,
    generate_arduino_sketch,
    generate_waveform_csv,
    generate_wetlab_protocol,
)
from app.main import app
from app.sandbox.runner import run_baseline


@pytest.fixture(scope="module")
def baseline_record() -> dict:
    return baseline_iteration_record(run_baseline())


@pytest.fixture(scope="module")
def candidate_record(baseline_record: dict) -> dict:
    record = json.loads(json.dumps(baseline_record))
    record["iteration"] = 1
    record["proposal"].update(
        {
            "hypothesis_title": "Red-shifted dual-color recovery protocol",
            "hypothesis_rationale": (
                "590 nm light penetrates deeper and recovery pulses reduce desensitization."
            ),
            "opsin": "ChrimsonR",
            "wavelength_nm": 590,
            "power_mw": 70.0,
            "pulse_pattern": "dual_color_recovery",
            "secondary_recovery_pulse": True,
            "frequency_hz": 20.0,
            "duty_cycle": 0.2,
        }
    )
    record["metrics"] = {
        **record["metrics"],
        "target_fidelity": 0.42,
        "peak_delta_t_c": 1.2,
        "desensitization_ratio": 0.2,
        "composite_score": 52.0,
    }
    record["score_delta_vs_baseline"] = 8.89
    return record


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_protocol_markdown_sections(
    candidate_record: dict, baseline_record: dict
) -> None:
    text = generate_wetlab_protocol(candidate_record, baseline_record)
    for heading in (
        "## 1. Hypothesis & Falsification Criteria",
        "## 2. Genetic & Anatomical Construct",
        "## 3. Optical Delivery Parameters",
        "## 4. Control vs. Experimental Group Design",
    ):
        assert heading in text
    assert "Red-shifted dual-color recovery protocol" in text
    assert "ChrimsonR" in text
    assert "| Parameter | Baseline (Iter 0) | Candidate (Iter 1) |" in text
    assert "CaMKIIa" in text
    assert "+1.0 C" in text
    assert "n = 8" in text
    assert "## 5. Hardware Requirements & Safety" in text
    assert "## 6. Five-Patient Robustness & Sensitivity Report" in text
    assert "| Patient | Target depth (mm) |" in text
    assert "photocycle_scaled_surrogate" in text
    assert "ANSI skin status" in text


def test_waveform_csv_rows_and_bounds(candidate_record: dict) -> None:
    text = generate_waveform_csv(candidate_record)
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["time_ms", "primary_mw", "recovery_mw"]
    data = rows[1:]
    duration = int(candidate_record["proposal"]["duration_ms"])
    power = float(candidate_record["proposal"]["power_mw"])
    assert len(data) == duration + 1
    times = [float(row[0]) for row in data]
    primary = [float(row[1]) for row in data]
    recovery = [float(row[2]) for row in data]
    assert times[0] == 0.0
    assert times[-1] == duration
    assert all(0.0 <= value <= power for value in primary + recovery)
    assert min(primary) == 0.0
    assert max(primary) == pytest.approx(power)
    assert max(recovery) == pytest.approx(0.25 * power)
    assert all(value == 0.0 for value in primary[:100])


def test_arduino_sketch_structure(candidate_record: dict) -> None:
    sketch = generate_arduino_sketch(candidate_record)
    assert "void setup()" in sketch
    assert "void loop()" in sketch
    assert "PRIMARY_LED_PIN = 9" in sketch
    assert "RECOVERY_LED_PIN = 10" in sketch
    assert "SECONDARY_RECOVERY = true" in sketch
    assert sketch.count("{") == sketch.count("}")


def test_baseline_export_endpoints(client: TestClient) -> None:
    protocol = client.get("/api/runs/baseline/export/0/protocol.md")
    assert protocol.status_code == 200
    assert protocol.headers["content-type"].startswith("text/markdown")
    assert "attachment" in protocol.headers["content-disposition"]
    assert "## 1. Hypothesis & Falsification Criteria" in protocol.text

    waveform = client.get("/api/runs/baseline/export/0/waveform.csv")
    assert waveform.status_code == 200
    assert waveform.headers["content-type"].startswith("text/csv")
    assert waveform.text.splitlines()[0] == ("time_ms,primary_mw,recovery_mw")

    driver = client.get("/api/runs/baseline/export/0/driver.ino")
    assert driver.status_code == 200
    assert driver.headers["content-type"].startswith("text/plain")
    assert "void loop()" in driver.text


def test_export_unknown_entities(client: TestClient) -> None:
    assert client.get("/api/runs/baseline/export/1/protocol.md").status_code == 404
    assert (
        client.get("/api/runs/does-not-exist/export/0/protocol.md").status_code == 404
    )


def test_saved_run_export_endpoint(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    baseline_record: dict,
    candidate_record: dict,
) -> None:
    detail = {
        "meta": {"run_id": "testrun0001"},
        "iterations": [baseline_record, candidate_record],
    }
    monkeypatch.setattr(
        main_module,
        "read_run",
        lambda run_id: detail if run_id == "testrun0001" else None,
    )
    response = client.get("/api/runs/testrun0001/export/1/protocol.md")
    assert response.status_code == 200
    assert "Red-shifted dual-color recovery protocol" in response.text
    assert client.get("/api/runs/testrun0001/export/9/protocol.md").status_code == 404


def test_export_error_iteration_returns_400(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, baseline_record: dict
) -> None:
    error_record = {
        **baseline_record,
        "iteration": 2,
        "status": "error",
        "proposal": None,
        "metrics": None,
    }
    detail = {
        "meta": {"run_id": "testrun0002"},
        "iterations": [baseline_record, error_record],
    }
    monkeypatch.setattr(main_module, "read_run", lambda run_id: detail)
    response = client.get("/api/runs/testrun0002/export/2/protocol.md")
    assert response.status_code == 400
