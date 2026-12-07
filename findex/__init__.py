"""Findex — Lokální offline AI vyhledávač fotek a videí pro velké archivy na externím HDD."""

from findex.gpu_runtime import configure_windows_dll_paths

# Na Windows potlačit blokující DLL dialogy a sjednotit cestu na jedinou sadu cuDNN 9
# ještě před jakýmkoli importem torch / onnxruntime.
configure_windows_dll_paths()

__version__ = "1.0.0"
