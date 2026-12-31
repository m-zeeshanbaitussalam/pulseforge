"""Tests for the PulseForge Studio FastAPI backend endpoints."""

from fastapi.testclient import TestClient

from pulseforge.studio.server import create_app


def test_studio_api_endpoints():
    client = TestClient(create_app())

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "PulseForge" in r_idx.text

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert "rabi_pi" in meta["presets"]
    assert len(meta["systems"]) >= 5

    r_run = client.post("/api/run", json=meta["presets"]["qec_violation"])
    assert r_run.status_code == 200
    data = r_run.json()
    assert data["compiled"]["latency"]["passed"] is False
    assert data["exports"]["sequencer_valid"] is True
    assert "OPENQASM 3.0;" in data["exports"]["openpulse"]

    r_grape = client.post(
        "/api/grape",
        json={"system": "transmon_single", "gate": "X", "duration_ns": 28, "num_slices": 28, "iterations": 180},
    )
    assert r_grape.status_code == 200
    g = r_grape.json()
    assert g["fidelity"] > 0.99
    assert len(g["samples_i"]) == 28
