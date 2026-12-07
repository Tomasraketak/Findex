"""
Zprovoznění GPU akcelerace za běhu a hlášení, na čem který model skutečně běží.

ONNX Runtime (InsightFace, RapidOCR) na Windows potřebuje najít knihovny CUDA a cuDNN.
Když je nenajde, *potichu* přejde na procesor. Nejspolehlivější zdroj těch knihoven je
nainstalovaný PyTorch s CUDA — proto nejdřív importujeme torch (načte své DLL)
a pak zavoláme ``onnxruntime.preload_dlls()`` (ORT >= 1.21).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_prepared = False
_prepare_lock = threading.Lock()


def prepare_onnxruntime_gpu() -> None:
    """Jednorázově připraví CUDA/cuDNN knihovny pro onnxruntime-gpu (bezpečné volat opakovaně)."""
    global _prepared
    if _prepared:
        return
    with _prepare_lock:
        if _prepared:
            return
        _prepared = True
        try:
            import torch  # noqa: F401 — načte CUDA/cuDNN DLL z balíčku torch

            if torch.cuda.is_available():
                torch.cuda.init()
        except Exception:
            logger.debug("PyTorch s CUDA není k dispozici pro předběžné načtení DLL", exc_info=True)
        try:
            import onnxruntime as ort

            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                preload()
        except Exception:
            logger.debug("onnxruntime.preload_dlls() selhalo", exc_info=True)


def ort_cuda_available() -> bool:
    """True, pokud onnxruntime nabízí CUDAExecutionProvider (po předběžném načtení DLL)."""
    prepare_onnxruntime_gpu()
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def session_uses_cuda(session: Any) -> bool:
    """True, pokud konkrétní InferenceSession opravdu běží na CUDA (ne jen „by mohla“)."""
    try:
        return "CUDAExecutionProvider" in list(session.get_providers())
    except Exception:
        return False


def _installed_dists() -> List[str]:
    try:
        from importlib import metadata

        return [str(d.metadata["Name"] or "").lower() for d in metadata.distributions()]
    except Exception:
        return []


def gpu_diagnosis() -> Dict[str, Any]:
    """
    Souhrn pro UI: vidí PyTorch GPU, funguje onnxruntime-gpu, a pokud ne — proč a jak to opravit.
    Načte torch/onnxruntime, proto výsledek volající ukládá do mezipaměti.
    """
    out: Dict[str, Any] = {
        "gpu_name": None,
        "vram_total_gb": None,
        "torch_version": None,
        "torch_cuda": False,
        "torch_cuda_build": None,
        "torch_arch_ok": None,
        "ort_version": None,
        "ort_cuda": False,
        "ort_cpu_package_conflict": False,
        "problems": [],
        "fix_hint": None,
    }
    try:
        import torch

        out["torch_version"] = torch.__version__
        out["torch_cuda_build"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            out["torch_cuda"] = True
            props = torch.cuda.get_device_properties(0)
            out["gpu_name"] = props.name
            out["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 1)
            cap = torch.cuda.get_device_capability(0)
            arch = f"sm_{cap[0]}{cap[1]}"
            arch_list = list(getattr(torch.cuda, "get_arch_list", lambda: [])())
            out["torch_arch_ok"] = (not arch_list) or arch in arch_list or any(
                a.startswith("compute_") for a in arch_list
            )
            if not out["torch_arch_ok"]:
                out["problems"].append(
                    f"Nainstalovaný PyTorch nepodporuje architekturu karty ({arch}). "
                    "Karty RTX 50xx (Blackwell) potřebují PyTorch pro CUDA 12.8 nebo novější."
                )
        elif out["torch_cuda_build"] is None:
            out["problems"].append(
                "Nainstalovaný PyTorch je verze jen pro procesor (bez CUDA) — AI popis scény a detekce předmětů běží na CPU."
            )
        else:
            out["problems"].append(
                "PyTorch má podporu CUDA, ale nevidí grafickou kartu (ovladač NVIDIA chybí nebo je zastaralý)."
            )
    except Exception:
        out["problems"].append("PyTorch není nainstalovaný — AI modely nelze spustit.")

    dists = _installed_dists()
    out["ort_cpu_package_conflict"] = "onnxruntime" in dists and "onnxruntime-gpu" in dists
    try:
        import onnxruntime as ort

        out["ort_version"] = ort.__version__
        out["ort_cuda"] = ort_cuda_available()
    except Exception:
        pass
    if not out["ort_cuda"]:
        if out["ort_cpu_package_conflict"] or "onnxruntime-gpu" not in dists:
            out["problems"].append(
                "Místo onnxruntime-gpu je aktivní CPU balíček onnxruntime (stáhla ho knihovna RapidOCR) — "
                "rozpoznávání obličejů a textu běží na CPU."
            )
        else:
            out["problems"].append(
                "onnxruntime-gpu nenašel knihovny CUDA/cuDNN — rozpoznávání obličejů a textu běží na CPU."
            )

    if not out["torch_cuda"]:
        try:
            from .gpu_repair import detect_nvidia_gpu

            smi = detect_nvidia_gpu()
        except Exception:
            smi = None
        out["nvidia_smi"] = smi
        if smi is None:
            out["problems"] = [
                "Nebyla nalezena grafická karta NVIDIA (nebo chybí její ovladač) — indexace běží na procesoru."
            ]
            out["fix_hint"] = "Nainstalujte aktuální ovladač NVIDIA a Findex spusťte znovu."
            return out
        if not out["gpu_name"]:
            out["gpu_name"] = smi.split(",")[0].strip()

    if out["problems"]:
        out["fixable"] = True
        out["fix_hint"] = (
            "Klikněte na Opravit automaticky — Findex se na pár minut zavře, stáhne správné knihovny "
            "a sám se znovu otevře."
        )
    return out


_diag_cache: Optional[Dict[str, Any]] = None
_diag_lock = threading.Lock()


def cached_gpu_diagnosis(refresh: bool = False) -> Dict[str, Any]:
    global _diag_cache
    with _diag_lock:
        if _diag_cache is None or refresh:
            _diag_cache = gpu_diagnosis()
        return dict(_diag_cache)


def spawn_repair_and_restart(pid: int) -> None:
    """
    Spustí opravu GPU v novém (viditelném) okně konzole. Oprava počká, až se tento proces
    ukončí (Windows nedovolí přepsat DLL načtené běžícím serverem), opraví knihovny
    a Findex znovu spustí.
    """
    import subprocess
    import sys

    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-m", "findex.gpu_repair", "--wait-pid", str(pid), "--relaunch"]
    kwargs: Dict[str, Any] = {"cwd": app_dir, "close_fds": True}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


def exit_process_soon(before_exit=None, delay: float = 1.5) -> None:
    """Ukončí server chvíli po odeslání odpovědi (prohlížeč stihne dostat potvrzení)."""

    def _run() -> None:
        time.sleep(delay)
        try:
            if before_exit:
                before_exit()
        finally:
            os._exit(0)

    threading.Thread(target=_run, daemon=True).start()
