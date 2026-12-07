"""GPU diagnostika a oprava: hlášení do UI, detekce konfliktu CPU onnxruntime, značka opravy."""

from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

from fastapi.testclient import TestClient

from findex import gpu_repair, gpu_runtime
from findex.config import FindexConfig
from findex.server import create_app


def test_diagnosis_without_nvidia_gives_driver_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    monkeypatch.setattr(gpu_repair, "detect_nvidia_gpu", lambda: None)
    d = gpu_runtime.gpu_diagnosis()
    assert d["torch_cuda"] is False
    assert len(d["problems"]) == 1 and "NVIDIA" in d["problems"][0]
    assert "ovladač" in d["fix_hint"]


def test_diagnosis_cpu_torch_and_ort_conflict(monkeypatch):
    fake_torch = types.SimpleNamespace(
        __version__="2.7.0+cpu",
        version=types.SimpleNamespace(cuda=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(gpu_repair, "detect_nvidia_gpu", lambda: "NVIDIA GeForce RTX 5060 Ti, 16311 MiB")
    monkeypatch.setattr(gpu_runtime, "_installed_dists", lambda: ["onnxruntime", "onnxruntime-gpu", "torch"])
    monkeypatch.setattr(gpu_runtime, "ort_cuda_available", lambda: False)
    d = gpu_runtime.gpu_diagnosis()
    assert d["gpu_name"] == "NVIDIA GeForce RTX 5060 Ti"
    assert d["ort_cpu_package_conflict"] is True
    text = " ".join(d["problems"])
    assert "jen pro procesor" in text and "onnxruntime" in text
    assert "opravit_gpu.bat" in d["fix_hint"]


def test_repair_marker_logic(monkeypatch):
    with tempfile.TemporaryDirectory() as t:
        marker = Path(t) / ".findex_gpu_check.json"
        monkeypatch.setattr(gpu_repair, "marker_path", lambda: str(marker))
        assert gpu_repair.repair_needed() is True  # nikdy nekontrolováno
        gpu_repair._write_marker({"gpu": "RTX", "torch_ok": True, "ort_ok": True})
        assert gpu_repair.repair_needed() is False
        gpu_repair._write_marker({"gpu": None})
        assert gpu_repair.repair_needed() is True  # bez karty se zkusí znovu (levné)
        marker.write_text(json.dumps({"gpu": "RTX", "version": 0}))
        assert gpu_repair.repair_needed() is True  # nová verze opravy


def test_hardware_endpoint_and_accel_in_status():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = FindexConfig(archive_root=str(tmp), data_dir=str(tmp / "data"))
        client = TestClient(create_app(cfg, mock_ai=True))
        assert client.get("/api/hardware").json()["mock"] is True
        assert "accel" in client.get("/api/index/status").json()
