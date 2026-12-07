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
    assert d["fixable"] is True and "Opravit automaticky" in d["fix_hint"]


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
        assert client.post("/api/hardware/repair").status_code == 400  # mock režim nic neopravuje


def test_one_click_repair_flow(monkeypatch):
    """--wait-pid počká na konec serveru, opraví a znovu spustí Findex."""
    import subprocess

    calls = []
    import threading

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.6)"])
    threading.Thread(target=child.wait, daemon=True).start()  # uklidit zombie (v praxi rodič není oprava)
    assert gpu_repair.wait_for_pid_exit(child.pid, timeout=10) is True

    monkeypatch.setattr(gpu_repair, "wait_for_pid_exit", lambda pid, timeout=120.0: calls.append(("wait", pid)) or True)
    monkeypatch.setattr(gpu_repair, "run_repair", lambda: calls.append("repair") or 0)
    monkeypatch.setattr(gpu_repair, "relaunch_findex", lambda: calls.append("relaunch") or 0)
    monkeypatch.setattr(gpu_repair.time, "sleep", lambda s: None)
    assert gpu_repair.main(["--wait-pid", "4242", "--relaunch"]) == 0
    assert calls == [("wait", 4242), "repair", "relaunch"]


def test_duplicate_cudnn_and_cuda_mismatch_diagnosis(monkeypatch):
    """Detekce kolize torch\\lib vs nvidia\\cudnn\\bin a nesouladu CUDA 12.8 vs ORT 1.32 (CUDA 13)."""
    with tempfile.TemporaryDirectory() as t:
        sp = Path(t) / "site-packages"
        (sp / "torch" / "lib").mkdir(parents=True)
        (sp / "nvidia" / "cudnn" / "bin").mkdir(parents=True)
        (sp / "torch" / "lib" / "cudnn64_9.dll").write_bytes(b"dll")
        (sp / "nvidia" / "cudnn" / "bin" / "cudnn_adv64_9.dll").write_bytes(b"dll")

        monkeypatch.setattr(gpu_runtime.os, "name", "nt")
        monkeypatch.setattr(gpu_runtime, "_site_packages_dirs", lambda: [sp])
        assert gpu_runtime.has_duplicate_cudnn_conflict() is True

        fake_torch = types.SimpleNamespace(
            __version__="2.11.0+cu128",
            version=types.SimpleNamespace(cuda="12.8"),
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_properties=lambda idx: types.SimpleNamespace(
                    name="NVIDIA GeForce RTX 5060 Ti", total_memory=16 * 1024 ** 3
                ),
                get_device_capability=lambda idx: (12, 0),
                get_arch_list=lambda: ["sm_120"],
            ),
        )
        fake_ort = types.SimpleNamespace(__version__="1.32.0")
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setattr(gpu_runtime, "_installed_dists", lambda: ["torch", "onnxruntime-gpu", "nvidia-cudnn-cu13"])
        monkeypatch.setattr(gpu_runtime, "ort_cuda_available", lambda: False)

        d = gpu_runtime.gpu_diagnosis()
        assert d["duplicate_cudnn_conflict"] is True
        assert d["fixable"] is True
        joined = " ".join(d["problems"])
        assert "cuDNN 9" in joined
        assert "CUDA 13" in joined


def test_repair_cleans_cudnn_and_selects_cuda12_ort(monkeypatch):
    """Oprava smaže duplicitní nvidia/cudnn a nainstaluje CUDA 12.8 onnxruntime-gpu (<1.27) bez [cuda,cudnn]."""
    assert gpu_repair.ort_gpu_spec_for_torch("12.8") == "onnxruntime-gpu>=1.21.0,<1.27.0"
    assert gpu_repair.ort_gpu_spec_for_torch("13.0") == "onnxruntime-gpu>=1.27.0"

    with tempfile.TemporaryDirectory() as t:
        sp = Path(t) / "site-packages"
        tlib = sp / "torch" / "lib"
        nv_bin = sp / "nvidia" / "cudnn" / "bin"
        tlib.mkdir(parents=True)
        nv_bin.mkdir(parents=True)
        (tlib / "cudnn64_9.dll").write_bytes(b"dll")
        (nv_bin / "cudnn_engines_precompiled64_9.dll").write_bytes(b"dll")

        pip_calls: list[list[str]] = []
        monkeypatch.setattr(gpu_runtime.os, "name", "nt")
        monkeypatch.setattr(gpu_repair.os, "name", "nt")
        monkeypatch.setattr(gpu_runtime, "_site_packages_dirs", lambda: [sp])
        monkeypatch.setattr(gpu_repair, "_installed_dists", lambda: ["onnxruntime-gpu", "nvidia-cudnn-cu13"])
        monkeypatch.setattr(gpu_repair, "_pip", lambda args: pip_calls.append(list(args)) or True)

        probe_results = iter([
            {"ok": False, "version": "1.32.0", "providers": ["CPUExecutionProvider"]},
            {"ok": True, "version": "1.26.0", "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]},
        ])
        monkeypatch.setattr(gpu_repair, "_probe", lambda code, timeout=180: next(probe_results))

        res = gpu_repair.fix_onnxruntime("12.8")
        assert res["ok"] is True
        assert not (sp / "nvidia" / "cudnn").exists()
        assert any("nvidia-cudnn-cu13" in c for c in pip_calls)
        assert any("onnxruntime-gpu>=1.21.0,<1.27.0" in c for c in pip_calls)
        assert not any("[cuda,cudnn]" in " ".join(c) for c in pip_calls)

