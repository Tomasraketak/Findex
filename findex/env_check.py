"""
Ověření hardwarového a softwarového prostředí pro Findex:
Python, SQLite FTS5, PyTorch + CUDA (RTX 5060 Ti / Blackwell), onnxruntime-gpu,
FFmpeg / ffprobe / PyAV, Pillow + pillow-heif, RapidOCR, Ultralytics, InsightFace.
"""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from typing import Any, Dict, List, Optional

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def find_ffmpeg_executable() -> Optional[str]:
    """Najde systémový `ffmpeg` nebo přibalenou binárku z `imageio_ffmpeg`."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None


def find_ffprobe_executable() -> Optional[str]:
    """Najde systémový `ffprobe` (nebo vedle `ffmpeg`)."""
    sys_ffprobe = shutil.which("ffprobe")
    if sys_ffprobe:
        return sys_ffprobe
    ffmpeg_exe = find_ffmpeg_executable()
    if ffmpeg_exe:
        sibling = os.path.join(
            os.path.dirname(ffmpeg_exe),
            "ffprobe.exe" if os.name == "nt" else "ffprobe",
        )
        if os.path.isfile(sibling):
            return sibling
    return None


def check_ffmpeg_cuda_decoders(ffmpeg_exe: Optional[str]) -> List[str]:
    """Zjistí dostupné NVIDIA CUVID dekodéry (např. h264_cuvid, hevc_cuvid)."""
    if not ffmpeg_exe:
        return []
    found: List[str] = []
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-decoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=5,
        )
        if proc.returncode == 0:
            for codec in ("h264_cuvid", "hevc_cuvid", "vp9_cuvid", "av1_cuvid"):
                if codec in proc.stdout:
                    found.append(codec)
    except Exception:
        pass
    return found


def get_gpu_vram_info() -> Dict[str, Optional[float]]:
    """Vrátí aktuální využití VRAM na GPU 0 v GB (přes PyTorch CUDA nebo prázdné)."""
    info: Dict[str, Optional[float]] = {
        "total_gb": None,
        "free_gb": None,
        "used_gb": None,
        "allocated_gb": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            alloc_b = torch.cuda.memory_allocated(0)
            info["total_gb"] = round(total_b / (1024 ** 3), 2)
            info["free_gb"] = round(free_b / (1024 ** 3), 2)
            info["used_gb"] = round((total_b - free_b) / (1024 ** 3), 2)
            info["allocated_gb"] = round(alloc_b / (1024 ** 3), 2)
    except Exception:
        pass
    return info


def check_environment() -> Dict[str, Any]:
    """Provede kompletní diagnostiku prostředí a vrátí strukturovaný report."""
    report: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count": os.cpu_count() or 1,
        "sqlite_version": sqlite3.sqlite_version,
        "sqlite_fts5": False,
        "torch_ok": False,
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_compute_cap": None,
        "vram_total_gb": None,
        "bf16_supported": False,
        "onnxruntime_ok": False,
        "onnxruntime_version": None,
        "onnxruntime_providers": [],
        "onnxruntime_gpu_ready": False,
        "ffmpeg_exe": find_ffmpeg_executable(),
        "ffprobe_exe": find_ffprobe_executable(),
        "ffmpeg_cuvid_decoders": [],
        "pyav_ok": False,
        "pillow_heif_ok": False,
        "transformers_ok": False,
        "ultralytics_ok": False,
        "insightface_ok": False,
        "rapidocr_ok": False,
        "reverse_geocoder_ok": False,
        "warnings": [],
    }

    # SQLite FTS5
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE _t USING fts5(x)")
        conn.close()
        report["sqlite_fts5"] = True
    except Exception as exc:
        report["warnings"].append(f"SQLite FTS5 není dostupné: {exc}")

    # PyTorch & CUDA
    try:
        import torch

        report["torch_ok"] = True
        report["torch_version"] = getattr(torch, "__version__", "unknown")
        report["cuda_version"] = getattr(torch.version, "cuda", None)
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            report["gpu_name"] = props.name
            report["gpu_compute_cap"] = f"{props.major}.{props.minor}"
            report["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
            report["bf16_supported"] = bool(
                hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
            )
            if props.major >= 12 and report["cuda_version"]:
                # RTX 50xx Blackwell vyžaduje CUDA 12.8+
                try:
                    major_c, minor_c = [int(x) for x in str(report["cuda_version"]).split(".")[:2]]
                    if (major_c, minor_c) < (12, 8):
                        report["warnings"].append(
                            f"Detekována architektura Blackwell (SM {props.major}.{props.minor}), "
                            f"ale PyTorch používá CUDA {report['cuda_version']}. Doporučeno CUDA 12.8+."
                        )
                except Exception:
                    pass
    except Exception:
        report["warnings"].append("PyTorch není nainstalován (SigLIP 2 / YOLO11m vyžadují PyTorch).")

    # ONNX Runtime
    try:
        import onnxruntime as ort

        report["onnxruntime_ok"] = True
        report["onnxruntime_version"] = getattr(ort, "__version__", "unknown")
        providers = list(ort.get_available_providers())
        report["onnxruntime_providers"] = providers
        report["onnxruntime_gpu_ready"] = "CUDAExecutionProvider" in providers
    except Exception:
        report["warnings"].append("onnxruntime není nainstalován (InsightFace a RapidOCR jej vyžadují).")

    # FFmpeg / PyAV
    if report["ffmpeg_exe"]:
        report["ffmpeg_cuvid_decoders"] = check_ffmpeg_cuda_decoders(report["ffmpeg_exe"])
    try:
        import av  # noqa: F401

        report["pyav_ok"] = True
    except Exception:
        pass
    if not report["ffmpeg_exe"] and not report["pyav_ok"]:
        report["warnings"].append("Chybí ffmpeg i PyAV — indexace videí na 1 FPS nebude fungovat.")

    # Ostatní volitelné / AI moduly
    for key, mod_name in (
        ("pillow_heif_ok", "pillow_heif"),
        ("transformers_ok", "transformers"),
        ("ultralytics_ok", "ultralytics"),
        ("insightface_ok", "insightface"),
        ("rapidocr_ok", "rapidocr_onnxruntime"),
        ("reverse_geocoder_ok", "reverse_geocoder"),
    ):
        try:
            __import__(mod_name)
            report[key] = True
        except Exception:
            report[key] = False

    return report


def format_environment_report(report: Optional[Dict[str, Any]] = None) -> str:
    """Naformátuje lidsky čitelný výpis diagnostiky prostředí pro CLI."""
    r = report or check_environment()
    lines = [
        "=== Findex — Diagnostika prostředí ===",
        f"Python:          {r['python_version']} ({sys.executable})",
        f"OS / CPU:        {r['os']} | {r['cpu_count']} logických jader",
        f"SQLite / FTS5:   {r['sqlite_version']} | FTS5: {'ANO' if r['sqlite_fts5'] else 'NE'}",
    ]
    if r["torch_ok"]:
        if r["cuda_available"]:
            bf16 = "BF16+FP16" if r["bf16_supported"] else "FP16"
            lines.append(
                f"PyTorch / GPU:   {r['torch_version']} | CUDA {r['cuda_version']} | "
                f"{r['gpu_name']} ({r['vram_total_gb']} GB VRAM, SM {r['gpu_compute_cap']}, {bf16})"
            )
        else:
            lines.append(f"PyTorch / GPU:   {r['torch_version']} | CPU režim (CUDA nedostupná)")
    else:
        lines.append("PyTorch / GPU:   NENÍ NAINSTALOVÁN")

    if r["onnxruntime_ok"]:
        gpu_tag = "GPU (CUDAExecutionProvider)" if r["onnxruntime_gpu_ready"] else "CPU"
        lines.append(
            f"ONNX Runtime:    {r['onnxruntime_version']} | {gpu_tag} "
            f"({', '.join(r['onnxruntime_providers'])})"
        )
    else:
        lines.append("ONNX Runtime:    NENÍ NAINSTALOVÁN")

    ff_status = r["ffmpeg_exe"] or "nenalezen"
    cuvid = ", ".join(r["ffmpeg_cuvid_decoders"]) if r["ffmpeg_cuvid_decoders"] else "žádné"
    lines.append(f"FFmpeg:          {ff_status} | CUVID: {cuvid} | PyAV: {'ANO' if r['pyav_ok'] else 'NE'}")
    lines.append(
        "AI moduly:       "
        f"transformers={'OK' if r['transformers_ok'] else 'CHYBÍ'}, "
        f"ultralytics={'OK' if r['ultralytics_ok'] else 'CHYBÍ'}, "
        f"insightface={'OK' if r['insightface_ok'] else 'CHYBÍ'}, "
        f"rapidocr={'OK' if r['rapidocr_ok'] else 'CHYBÍ'}, "
        f"heif={'OK' if r['pillow_heif_ok'] else 'CHYBÍ'}, "
        f"geocoder={'OK' if r['reverse_geocoder_ok'] else 'CHYBÍ'}"
    )
    if r["warnings"]:
        lines.append("Upozornění:")
        for w in r["warnings"]:
            lines.append(f"  - {w}")
    return "\n".join(lines)
