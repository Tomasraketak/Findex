"""
Automatická oprava GPU akcelerace (NVIDIA / CUDA) ve virtuálním prostředí Findexu.

Spuštění:  ``python -m findex.gpu_repair``  (nebo dvojklik na ``opravit_gpu.bat``)

Typické příčiny, proč indexace běží na procesoru nebo na Windows vyskakují chyby DLL:

1. **PyTorch bez CUDA** — z PyPI se na Windows instaluje verze jen pro CPU
   (stane se to např. když ``pip install -r requirements.txt`` „povýší“ torch).
   → Přeinstaluje se PyTorch z indexu CUDA 12.8 (nutné pro RTX 50xx / Blackwell).
2. **Duplicitní cuDNN 9 DLL (``torch\\lib`` vs. ``nvidia\\cudnn\\bin``)** — instalace
   ``nvidia-cudnn-cu12`` / ``nvidia-cudnn-cu13`` vedle PyTorch na Windows míchá dvě různé
   verze cuDNN 9 a způsobuje vyskakovací chyby *„Vstupní bod procedury nebyl nalezen“*.
   → Konfliktní balíčky ``nvidia-cudnn-*`` se odstraní, protože ``torch\\lib`` už obsahuje
   kompletní sadu CUDA + cuDNN 9.
3. **CPU ``onnxruntime`` nebo nekompatibilní CUDA 13 verze ``onnxruntime-gpu >= 1.27``** —
   RapidOCR/InsightFace jako závislost stáhnou CPU ``onnxruntime``, nebo pip nainstaluje
   ``onnxruntime-gpu 1.27+`` (CUDA 13.0) vedle PyTorch CUDA 12.8.
   → Odstraní se CPU balíček a nainstaluje se přesná verze ``onnxruntime-gpu`` odpovídající
   CUDA verzi PyTorch (``>=1.21.0,<1.27.0`` pro CUDA 12.8).

Každý krok se po provedení ověřuje v čerstvém procesu Pythonu s potlačenými Win32 DLL dialogy.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from findex.gpu_runtime import (
    configure_windows_dll_paths,
    find_nvidia_cudnn_bin_dirs,
    has_duplicate_cudnn_conflict,
    ort_cuda_version_mismatch,
    torch_has_bundled_cudnn,
)

# Zvýšit, když se změní logika opravy — spouštěč pak opravu jednou spustí znovu.
REPAIR_VERSION = 2
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
ORT_GPU_CUDA12_SPEC = "onnxruntime-gpu>=1.21.0,<1.27.0"
ORT_GPU_CUDA13_SPEC = "onnxruntime-gpu>=1.27.0"

# NVIDIA runtime/cuDNN pip balíčky, které na Windows kolidují s DLL přibalenými v torch\lib
_CONFLICTING_NVIDIA_PKGS = (
    "nvidia-cudnn-cu13",
    "nvidia-cudnn-cu12",
    "nvidia-cuda-runtime",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-nvrtc",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-cufft",
    "nvidia-cufft-cu12",
    "nvidia-curand",
    "nvidia-curand-cu12",
)

_PROBE_TORCH = r"""
import json
from findex.gpu_runtime import configure_windows_dll_paths
configure_windows_dll_paths()
out = {"ok": False, "cuda_build": None, "cuda": False, "arch_ok": None, "name": None, "error": None}
try:
    import torch
    out["version"] = torch.__version__
    out["cuda_build"] = getattr(torch.version, "cuda", None)
    if torch.cuda.is_available():
        out["cuda"] = True
        out["name"] = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        arch = "sm_%d%d" % cap
        archs = list(torch.cuda.get_arch_list())
        out["arch_ok"] = (not archs) or arch in archs or any(a.startswith("compute_") for a in archs)
        if out["arch_ok"]:
            x = torch.ones(8, device="cuda")
            out["ok"] = float((x * 2).sum().item()) == 16.0
except Exception as exc:
    out["error"] = repr(exc)[:300]
print("@@PROBE@@" + json.dumps(out))
"""

_PROBE_ORT = r"""
import json, os
from findex.gpu_runtime import configure_windows_dll_paths, find_torch_lib_dir
configure_windows_dll_paths()
out = {"ok": False, "providers": [], "session_providers": [], "version": None, "error": None}
try:
    try:
        import torch  # načte CUDA/cuDNN DLL z PyTorch
        if torch.cuda.is_available():
            torch.cuda.init()
    except Exception:
        pass
    import onnxruntime as ort
    out["version"] = ort.__version__
    if hasattr(ort, "preload_dlls"):
        try:
            tlib = find_torch_lib_dir()
            if os.name == "nt" and tlib and any(tlib.glob("cudnn*64_9.dll")):
                ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory=str(tlib))
            else:
                ort.preload_dlls()
        except TypeError:
            try:
                ort.preload_dlls()
            except Exception:
                pass
        except Exception:
            pass
    out["providers"] = list(ort.get_available_providers())
    if "CUDAExecutionProvider" in out["providers"]:
        try:
            import onnx
            from onnx import TensorProto, helper
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])
            w = helper.make_tensor("w", TensorProto.FLOAT, [4, 3, 1, 1], [0.1] * 12)
            node = helper.make_node("Conv", ["x", "w"], ["y"])
            graph = helper.make_graph([node], "probe", [x], [y], [w])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 8
            sess = ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
            out["session_providers"] = list(sess.get_providers())
            import numpy as np
            sess.run(None, {"x": np.ones((1, 3, 8, 8), dtype=np.float32)})
            out["ok"] = "CUDAExecutionProvider" in out["session_providers"]
        except ImportError:
            out["ok"] = True  # bez balíčku onnx nelze sestavit testovací model — věříme seznamu providerů
except Exception as exc:
    out["error"] = repr(exc)[:300]
print("@@PROBE@@" + json.dumps(out))
"""


APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(APP_DIR, "gpu_repair.log")


def _say(msg: str) -> None:
    try:
        print(msg, flush=True)
    except Exception:
        pass
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def ort_gpu_spec_for_torch(torch_cuda_build: Optional[str]) -> str:
    """Vybere kompatibilní větev ``onnxruntime-gpu`` podle CUDA major verze PyTorch."""
    if torch_cuda_build:
        major_str = str(torch_cuda_build).strip().split(".")[0]
        if major_str.isdigit() and int(major_str) >= 13:
            return ORT_GPU_CUDA13_SPEC
    return ORT_GPU_CUDA12_SPEC


def clean_conflicting_nvidia_cudnn() -> bool:
    """
    Na Windows odstraní konfliktní duplicitní ``nvidia-cudnn-*`` (a doprovodné CUDA wheel
    knihovny), pokud ``torch\\lib`` již obsahuje vlastní cuDNN 9 DLL.
    Tím odstraní chyby *„Vstupní bod procedury ... cudnn_*64_9.dll nebyl nalezen“*.
    """
    if os.name != "nt":
        return False
    if not torch_has_bundled_cudnn():
        return False

    dists = set(_installed_dists())
    to_remove = [p for p in _CONFLICTING_NVIDIA_PKGS if p in dists]
    removed_any = False

    if to_remove:
        _say("   Odstraňuji konfliktní duplicitní NVIDIA/cuDNN balíčky (kolidují s torch\\lib): " + ", ".join(to_remove))
        _pip(["uninstall", "-y"] + to_remove)
        removed_any = True

    # Odstranit i případné zbytkové DLL soubory v site-packages\nvidia\cudnn\bin
    for nv_bin in find_nvidia_cudnn_bin_dirs():
        if any(nv_bin.glob("cudnn*64_9.dll")):
            nv_cudnn_root = nv_bin.parent
            try:
                shutil.rmtree(nv_cudnn_root)
                _say(f"   Smazána duplicitní složka cuDNN: {nv_cudnn_root}")
                removed_any = True
            except Exception as exc:
                _say(f"   [VAROVÁNÍ] Nepodařilo se smazat {nv_cudnn_root}: {exc}")

    return removed_any


def wait_for_pid_exit(pid: int, timeout: float = 120.0) -> bool:
    """Počká, až se ukončí proces Findexu (jinak by Windows nedovolil přepsat načtené DLL)."""
    deadline = time.time() + timeout
    if os.name == "nt":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(SYNCHRONIZE, False, int(pid))
            if not h:
                return True  # už neběží
            try:
                return k32.WaitForSingleObject(h, int(timeout * 1000)) == 0
            finally:
                k32.CloseHandle(h)
        except Exception:
            time.sleep(5)
            return True
    while time.time() < deadline:
        try:
            os.kill(int(pid), 0)
        except OSError:
            return True
        time.sleep(0.5)
    return False


def relaunch_findex() -> int:
    """Znovu spustí Findex stejným spouštěčem jako zástupce na Ploše (otevře i prohlížeč)."""
    launcher = os.path.join(APP_DIR, "update_and_launch.py")
    target = launcher if os.path.isfile(launcher) else os.path.join(APP_DIR, "app.py")
    _say("\nSpouštím Findex znovu…")
    try:
        return subprocess.call([_python(), target], cwd=APP_DIR)
    except Exception as exc:
        _say(f"[CHYBA] Findex se nepodařilo spustit: {exc}")
        return 1


def _python() -> str:
    return sys.executable


def _probe(code: str, timeout: int = 180) -> Dict[str, Any]:
    try:
        res = subprocess.run(
            [_python(), "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=APP_DIR,
        )
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}
    for line in res.stdout.splitlines():
        if line.startswith("@@PROBE@@"):
            try:
                return json.loads(line[len("@@PROBE@@"):])
            except Exception:
                break
    return {"ok": False, "error": (res.stderr or res.stdout)[-400:]}


def _pip(args: List[str]) -> bool:
    cmd = [_python(), "-m", "pip"] + args
    _say("   > pip " + " ".join(args))
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                _say("     " + line)
        return proc.wait() == 0
    except Exception as exc:
        _say(f"   [CHYBA] {exc}")
        return False


def _installed_dists() -> List[str]:
    code = (
        "import json\nfrom importlib import metadata\n"
        "print('@@PROBE@@'+json.dumps({'d':[str(d.metadata['Name'] or '').lower() for d in metadata.distributions()]}))"
    )
    return list(_probe(code, timeout=60).get("d") or [])


def detect_nvidia_gpu() -> Optional[str]:
    """Název NVIDIA karty podle ``nvidia-smi`` (součást ovladače), jinak None."""
    candidates = [shutil.which("nvidia-smi")]
    if os.name == "nt":
        candidates.append(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"))
    for exe in candidates:
        if not exe or not os.path.isfile(exe):
            continue
        try:
            res = subprocess.run(
                [exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            line = (res.stdout or "").strip().splitlines()
            if res.returncode == 0 and line:
                return line[0].strip()
        except Exception:
            continue
    return None


def marker_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(_python()))), ".findex_gpu_check.json")


def repair_needed() -> bool:
    """Spouštěč volá opravu jen jednou (a znovu po změně REPAIR_VERSION nebo při konfliktu cuDNN)."""
    if has_duplicate_cudnn_conflict():
        return True
    try:
        with open(marker_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        # bez nalezené karty je kontrola levná (jen nvidia-smi) — zkusit znovu při dalším spuštění
        return int(data.get("version", 0)) < REPAIR_VERSION or not data.get("gpu")
    except Exception:
        return True


def _write_marker(summary: Dict[str, Any]) -> None:
    summary = dict(summary, version=REPAIR_VERSION, checked_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        with open(marker_path(), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def fix_torch() -> Dict[str, Any]:
    _say("\n[1/2] PyTorch (popis scény SigLIP 2 + detekce předmětů YOLO)")
    st = _probe(_PROBE_TORCH)
    if st.get("ok"):
        _say(f"   OK — PyTorch {st.get('version')} běží na GPU: {st.get('name')}")
        return st
    if st.get("cuda_build") is None:
        _say(f"   PyTorch {st.get('version') or '(nenainstalován)'} je verze jen pro procesor → instaluji verzi s CUDA 12.8.")
    elif not st.get("cuda"):
        _say("   PyTorch s CUDA nevidí kartu → zkouším přeinstalovat CUDA 12.8 verzi.")
    else:
        _say("   PyTorch nepodporuje architekturu karty (RTX 50xx potřebuje CUDA 12.8+) → přeinstalovávám.")
    _say("   Stahuje se cca 3 GB, může to trvat několik minut…")
    _pip(["uninstall", "-y", "torch", "torchvision"])
    if not _pip(["install", "torch", "torchvision", "--index-url", TORCH_CUDA_INDEX]):
        _say("   [CHYBA] Instalace PyTorch s CUDA selhala (není k dispozici pro tuto verzi Pythonu?).")
        _say("           Pokud nic nepomůže: nainstalujte Python 3.12, smažte složku .venv a spusťte setup.bat.")
        _pip(["install", "torch", "torchvision"])  # aby aplikace aspoň běžela
    clean_conflicting_nvidia_cudnn()
    st = _probe(_PROBE_TORCH)
    _say(f"   {'OK — GPU: ' + str(st.get('name')) if st.get('ok') else '[STÁLE CPU] ' + str(st.get('error') or '')}")
    return st


def fix_onnxruntime(torch_cuda_build: Optional[str] = None) -> Dict[str, Any]:
    _say("\n[2/2] ONNX Runtime (rozpoznávání obličejů InsightFace + čtení textu RapidOCR)")
    clean_conflicting_nvidia_cudnn()

    target_spec = ort_gpu_spec_for_torch(torch_cuda_build)
    dists = _installed_dists()
    st = _probe(_PROBE_ORT)
    cpu_conflict = "onnxruntime" in dists
    cuda_mismatch = ort_cuda_version_mismatch(torch_cuda_build, st.get("version"))

    if st.get("ok") and not cpu_conflict and not cuda_mismatch:
        _say(f"   OK — onnxruntime-gpu {st.get('version')} běží na CUDA (sdílí knihovny z PyTorch).")
        return st

    if cpu_conflict or cuda_mismatch or "onnxruntime-gpu" not in dists or not st.get("ok"):
        if cuda_mismatch:
            _say(f"   {cuda_mismatch} → instaluji {target_spec}.")
        elif cpu_conflict or "onnxruntime-gpu" not in dists:
            _say(f"   Je nainstalovaný CPU balíček onnxruntime (přepisuje GPU verzi) → nahrazuji ho {target_spec}.")
        else:
            _say(f"   Přeinstalovávám {target_spec} pro sladění s PyTorch CUDA {torch_cuda_build or '12.8'}.")

        _pip(["uninstall", "-y", "onnxruntime", "onnxruntime-gpu"])
        _pip(["install", "--force-reinstall", target_spec])
        clean_conflicting_nvidia_cudnn()
        st = _probe(_PROBE_ORT)
        if st.get("ok"):
            _say(f"   OK — onnxruntime-gpu {st.get('version')} běží na CUDA.")
            return st

    # Pouze pokud torch\lib NEOBSAHUJE vlastní cuDNN 9 (např. Linux / atypický build),
    # můžeme bezpečně doinstalovat [cuda,cudnn] se sladěnou CUDA verzí — nikdy ne vedle Windows torch\lib!
    if not (os.name == "nt" and torch_has_bundled_cudnn()):
        extras_spec = target_spec.replace("onnxruntime-gpu", "onnxruntime-gpu[cuda,cudnn]", 1)
        _say(f"   onnxruntime-gpu nenašel knihovny CUDA/cuDNN → doinstalovávám {extras_spec}.")
        _pip(["install", extras_spec])
        st = _probe(_PROBE_ORT)

    _say(
        f"   {'OK — běží na CUDA.' if st.get('ok') else '[STÁLE CPU] obličeje a OCR poběží na procesoru. ' + str(st.get('error') or '')}"
    )
    return st


def run_repair() -> int:
    configure_windows_dll_paths()
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    except Exception:
        pass
    _say("=" * 76)
    _say("  FINDEX — kontrola a oprava GPU akcelerace")
    _say("=" * 76)
    _say(f"Python: {sys.version.split()[0]}  ({_python()})")
    gpu = detect_nvidia_gpu()
    if not gpu:
        _say("\nNVIDIA grafická karta nebyla nalezena (nvidia-smi neodpovídá).")
        _say("Pokud kartu máte, nainstalujte/aktualizujte ovladač NVIDIA (Game Ready nebo Studio) a spusťte opravu znovu.")
        _write_marker({"gpu": None, "torch_ok": False, "ort_ok": False})
        return 0
    _say(f"Nalezena karta: {gpu}")
    if sys.version_info >= (3, 13):
        _say("[UPOZORNĚNÍ] Prostředí běží na Pythonu 3.13+, pro OCR doporučujeme Python 3.12 (viz README).")

    # Nejdřív vyčistit případné staré duplicitní nvidia-cudnn-* DLL, aby ani úvodní probe neházel chyby
    clean_conflicting_nvidia_cudnn()

    torch_st = fix_torch()
    ort_st = fix_onnxruntime(torch_st.get("cuda_build"))
    torch_ok, ort_ok = bool(torch_st.get("ok")), bool(ort_st.get("ok"))
    _write_marker({"gpu": gpu, "torch_ok": torch_ok, "ort_ok": ort_ok})

    _say("\n" + "=" * 76)
    _say(f"  SigLIP 2 + YOLO (PyTorch):   {'GPU ✓' if torch_ok else 'CPU ✗'}")
    _say(f"  Obličeje + OCR (ONNX):       {'GPU ✓' if ort_ok else 'CPU ✗'}")
    _say("=" * 76)
    return 0 if (torch_ok and ort_ok) else 2


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--if-needed" in argv and not repair_needed():
        return 0
    if "--wait-pid" in argv:
        try:
            pid = int(argv[argv.index("--wait-pid") + 1])
            _say("Čekám, až se Findex ukončí…")
            wait_for_pid_exit(pid)
            time.sleep(1.5)
        except (IndexError, ValueError):
            pass
    code = run_repair()
    if "--relaunch" in argv:
        if code != 0:
            _say("\nOprava se úplně nepovedla — Findex poběží, ale část AI zůstane na procesoru.")
            _say(f"Podrobnosti jsou v souboru {LOG_PATH} (pošlete ho prosím vývojáři).")
            time.sleep(8)
        return relaunch_findex()
    if "--pause" in argv:
        try:
            input("\nStiskněte Enter pro zavření…")
        except Exception:
            pass
    return code


if __name__ == "__main__":
    raise SystemExit(main())
