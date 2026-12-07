"""
Zprovoznění GPU akcelerace za běhu a hlášení, na čem který model skutečně běží.

ONNX Runtime (InsightFace, RapidOCR) na Windows potřebuje najít knihovny CUDA a cuDNN.
Nejspolehlivější zdroj je nainstalovaný PyTorch s CUDA (``torch\\lib``) — proto:
1. Na Windows potlačíme blokující systémové dialogy (``SetErrorMode``) a upřednostníme
   jedinou konzistentní sadu cuDNN 9 DLL (``torch\\lib``), aby se nikdy nemíchaly dvě různé
   minor verze cuDNN 9 (``torch\\lib`` vs. ``nvidia\\cudnn\\bin`` → chyba „Vstupní bod
   procedury nebyl nalezen“).
2. Nejdřív importujeme ``torch`` a pak zavoláme ``onnxruntime.preload_dlls(directory=torch_lib)``
   (ORT >= 1.21), takže ONNX Runtime sdílí přesně ty samé DLL jako PyTorch.
"""

from __future__ import annotations

import logging
import os
import site
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_dll_configured = False
_dll_handles: List[Any] = []
_prepared = False
_prepare_lock = threading.Lock()


def _site_packages_dirs() -> List[Path]:
    dirs: List[Path] = []
    seen: set[str] = set()
    candidates: List[str] = []
    try:
        candidates.extend(site.getsitepackages())
    except Exception:
        pass
    for p in sys.path:
        if p and "site-packages" in p.lower():
            candidates.append(p)
    for raw in candidates:
        try:
            rp = Path(raw).resolve()
        except Exception:
            continue
        key = str(rp).lower()
        if key not in seen and rp.is_dir():
            seen.add(key)
            dirs.append(rp)
    return dirs


def find_torch_lib_dir() -> Optional[Path]:
    """Najde ``site-packages/torch/lib`` bez importu PyTorch."""
    for sp in _site_packages_dirs():
        cand = sp / "torch" / "lib"
        if cand.is_dir():
            return cand
    return None


def torch_has_bundled_cudnn() -> bool:
    """True, pokud ``torch\\lib`` obsahuje vlastní cuDNN 9 DLL (standard u Windows PyTorch CUDA)."""
    tlib = find_torch_lib_dir()
    return bool(tlib and any(tlib.glob("cudnn*64_9.dll")))


def find_nvidia_cudnn_bin_dirs() -> List[Path]:
    """Najde případné ``site-packages/nvidia/cudnn/bin`` složky v aktuálním prostředí."""
    found: List[Path] = []
    for sp in _site_packages_dirs():
        cand = sp / "nvidia" / "cudnn" / "bin"
        if cand.is_dir():
            found.append(cand)
    return found


def has_duplicate_cudnn_conflict() -> bool:
    """
    True na Windows, pokud ve stejném prostředí koexistují ``torch\\lib\\cudnn*_9.dll``
    i ``nvidia\\cudnn\\bin\\cudnn*_9.dll`` (způsobuje chyby „Vstupní bod procedury nebyl nalezen“).
    """
    if os.name != "nt":
        return False
    if not torch_has_bundled_cudnn():
        return False
    return any(any(d.glob("cudnn*64_9.dll")) for d in find_nvidia_cudnn_bin_dirs())


def suppress_windows_dll_popups() -> None:
    """
    Nastaví Win32 ``SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX)``,
    aby případná nekompatibilní DLL nikdy nezablokovala aplikaci vyskakovacím dialogem.
    """
    if os.name != "nt":
        return
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        old = k32.SetErrorMode(0)
        k32.SetErrorMode(old | 0x0001 | 0x8000)
    except Exception:
        pass


def configure_windows_dll_paths() -> None:
    """
    Jednorázově (před importem ``torch`` / ``onnxruntime``) potlačí Win32 DLL dialogy
    a vyčistí procesní ``PATH`` od konfliktních ``nvidia\\cudnn\\bin`` cest, pokud
    ``torch\\lib`` již obsahuje vlastní cuDNN 9 DLL.
    """
    global _dll_configured
    if _dll_configured:
        return
    _dll_configured = True
    if os.name != "nt":
        return

    suppress_windows_dll_popups()
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:256,garbage_collection_threshold:0.8",
    )

    tlib = find_torch_lib_dir()
    has_torch_cudnn = bool(tlib and any(tlib.glob("cudnn*64_9.dll")))

    priority_dirs: List[str] = []
    if tlib and tlib.is_dir():
        priority_dirs.append(str(tlib))
        if hasattr(os, "add_dll_directory"):
            try:
                _dll_handles.append(os.add_dll_directory(str(tlib)))
            except Exception:
                pass

    if not has_torch_cudnn:
        for sp in _site_packages_dirs():
            nv_root = sp / "nvidia"
            if not nv_root.is_dir():
                continue
            for sub in sorted(nv_root.iterdir()):
                bdir = sub / "bin"
                if bdir.is_dir():
                    priority_dirs.append(str(bdir))
                    if hasattr(os, "add_dll_directory"):
                        try:
                            _dll_handles.append(os.add_dll_directory(str(bdir)))
                        except Exception:
                            pass

    venv_has_cudnn = has_torch_cudnn or bool(find_nvidia_cudnn_bin_dirs())
    cur_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    priority_lower = {p.lower().rstrip("\\/") for p in priority_dirs}
    filtered: List[str] = []
    for part in cur_parts:
        low = part.lower().rstrip("\\/")
        if low in priority_lower:
            continue
        if has_torch_cudnn and ("\\nvidia\\cudnn\\" in low or low.endswith("\\nvidia\\cudnn\\bin")):
            continue
        if venv_has_cudnn and "\\nvidia\\cudnn\\" in low:
            continue
        filtered.append(part)

    if priority_dirs:
        os.environ["PATH"] = os.pathsep.join(priority_dirs + filtered)


def _parse_major_minor(version: Optional[str]) -> Optional[Tuple[int, int]]:
    if not version:
        return None
    nums: List[int] = []
    for tok in str(version).split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            return None
        nums.append(int(digits))
    return (nums[0], nums[1]) if len(nums) == 2 else None


def ort_cuda_version_mismatch(
    torch_cuda_build: Optional[str],
    ort_version: Optional[str],
) -> Optional[str]:
    """
    Od verze ``onnxruntime-gpu 1.27`` je výchozí balíček na PyPI sestaven pro CUDA 13.0,
    zatímco verze ``1.21–1.26`` jsou pro CUDA 12.8. Vrátí popis nesouladu nebo ``None``.
    """
    if not torch_cuda_build or not ort_version:
        return None
    tc = _parse_major_minor(torch_cuda_build)
    om = _parse_major_minor(ort_version)
    if not tc or not om:
        return None
    if tc[0] == 12 and om >= (1, 27):
        return (
            f"Nesoulad CUDA verzí: PyTorch používá CUDA {torch_cuda_build}, ale onnxruntime-gpu "
            f"{ort_version} vyžaduje CUDA 13 (pro CUDA 12.8 patří onnxruntime-gpu 1.26.x)."
        )
    if tc[0] >= 13 and om < (1, 27):
        return (
            f"Nesoulad CUDA verzí: PyTorch používá CUDA {torch_cuda_build}, ale onnxruntime-gpu "
            f"{ort_version} je pro CUDA 12."
        )
    return None


def prepare_onnxruntime_gpu() -> None:
    """Jednorázově připraví CUDA/cuDNN knihovny pro onnxruntime-gpu (bezpečné volat opakovaně)."""
    global _prepared
    if _prepared:
        return
    with _prepare_lock:
        if _prepared:
            return
        _prepared = True
        configure_windows_dll_paths()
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
                tlib = find_torch_lib_dir()
                if os.name == "nt" and tlib and any(tlib.glob("cudnn*64_9.dll")):
                    # Načíst výhradně z torch\lib — NIKDY neskenovat kolizní nvidia\cudnn\bin!
                    try:
                        preload(cuda=True, cudnn=True, msvc=True, directory=str(tlib))
                    except TypeError:
                        preload()
                elif not has_duplicate_cudnn_conflict():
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
    configure_windows_dll_paths()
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
        "duplicate_cudnn_conflict": has_duplicate_cudnn_conflict(),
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

    if out["duplicate_cudnn_conflict"]:
        out["problems"].append(
            "V prostředí jsou dvě konfliktní verze knihovny cuDNN 9 (torch\\lib i nvidia\\cudnn\\bin) — "
            "způsobuje Windows chyby „Vstupní bod procedury nebyl nalezen“."
        )

    mismatch_msg = ort_cuda_version_mismatch(out["torch_cuda_build"], out["ort_version"])
    if mismatch_msg:
        out["problems"].append(mismatch_msg)
    elif not out["ort_cuda"]:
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
