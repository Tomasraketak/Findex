"""
Rychlé, 100% lokální vektorové úložiště v přesnosti float16 nad NumPy memmap.

Navrženo speciálně pro Windows i Linux bez nutnosti C++ kompilace:
- Sekvenční append-only binární soubor ``*.f16`` + atomická metadata ``*.meta.json``.
- Crash-safe: při přerušení ``Ctrl+C`` zůstávají dosud potvrzené vektory neporušené.
- Nízké nároky na SSD i RAM: 90 000 × 768D vektorů v float16 zabírá jen ~138 MB.
- Vyhledávání po dávkách v float32 s kosinovou podobností běží na CPU za jednotky až desítky ms.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    """L2-normalizuje 1D nebo 2D vektor(y) v přesnosti float32."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 1:
        norm = float(np.linalg.norm(x))
        return x / norm if norm > 1e-12 else x
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return x / norms


def total_ram_bytes() -> int:
    """Velikost fyzické RAM (Windows i Linux, bez dalších balíčků); 8 GB když nejde zjistit."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullTotalPhys)
        else:
            return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        pass
    return 8 << 30


def vector_cache_budget_bytes() -> int:
    """Kolik RAM smí jedno úložiště držet jako hotovou matici (FINDEX_VECTOR_RAM_MB, jinak 10 % RAM, max 1 GB)."""
    env = os.environ.get("FINDEX_VECTOR_RAM_MB", "").strip()
    if env:
        try:
            return max(0, int(float(env) * (1 << 20)))
        except ValueError:
            pass
    return min(int(total_ram_bytes() * 0.10), 1024 << 20)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Kosinová podobnost dvou 1D vektorů."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    return float(np.dot(a, b))


class VectorStore:
    """Append-only úložiště L2-normalizovaných float16 embeddingů na lokálním SSD."""

    def __init__(self, file_path: Path | str, expected_dim: Optional[int] = None, model_name: str = ""):
        self.file_path = Path(file_path)
        self.meta_path = self.file_path.with_suffix(self.file_path.suffix + ".meta.json")
        self._lock = threading.RLock()
        self._dim: int = int(expected_dim or 0)
        self._count: int = 0
        self._model_name: str = model_name
        self._meta_mtime: float = -1.0
        self._memmap: Optional[np.memmap] = None
        # Matice vektorů v RAM: hledání pak neřeší disk ani převod float16 → float32 při každém dotazu.
        # Při přírůstku se dočítají jen nové řádky. float32 když se vejde do rozpočtu, jinak float16
        # (výsledky jsou stejné — skóre se vždy počítá ve float32, float16 jsou i data na disku).
        self._cache: Optional[np.ndarray] = None
        self._cache_n: int = 0
        self._cache_mtime: float = -1.0
        self._cache_budget: Optional[int] = vector_cache_budget_bytes()
        self._reload_meta(force=True)

    @property
    def dim(self) -> int:
        self._reload_meta()
        return self._dim

    @property
    def count(self) -> int:
        self._reload_meta()
        return self._count

    @property
    def model_name(self) -> str:
        self._reload_meta()
        return self._model_name

    def _close_memmap(self) -> None:
        if self._memmap is not None:
            try:
                mm = getattr(self._memmap, "_mmap", None)
                if mm is not None:
                    mm.close()
            except Exception:
                pass
            self._memmap = None

    def close(self) -> None:
        with self._lock:
            self._close_memmap()
            self._drop_cache()

    def _drop_cache(self) -> None:
        self._cache = None
        self._cache_n = 0
        self._cache_mtime = -1.0

    def _grow_cache_for(self, n: int, d: int) -> Optional[np.ndarray]:
        """Zvětší kapacitu RAM cache alokací NOVÉHO pole (staré zůstane neměnné pro souběžné čtenáře)."""
        if self._cache_budget is None:
            self._cache_budget = vector_cache_budget_bytes()
        budget = self._cache_budget
        cache = self._cache
        assert cache is not None
        isz = cache.dtype.itemsize
        cap = n + max(n // 4, 256)
        if cap * d * isz > budget:
            cap = n
        if n * d * isz > budget:
            if cache.dtype == np.float32 and n * d * 2 <= budget:
                cap16 = n + max(n // 4, 256)
                grown = np.empty((cap16 if cap16 * d * 2 <= budget else n, d), dtype=np.float16)
                grown[: self._cache_n] = cache[: self._cache_n]
            else:
                self._drop_cache()
                return None
        else:
            grown = np.empty((cap, d), dtype=cache.dtype)
            grown[: self._cache_n] = cache[: self._cache_n]
        self._cache = grown
        return grown

    def _ensure_cache(self) -> Optional[np.ndarray]:
        """Vrátí matici ``(count, dim)`` v RAM (float32 nebo float16), nebo None když se nevejde."""
        self._reload_meta()
        # Rychlá cesta: RAM cache už je synchronní (doplňovaná přímo v append() bez otevírání memmapu)
        if (
            self._cache is not None
            and self._count > 0
            and self._cache_n == self._count
            and self._cache.shape[1] == self._dim
            and self._cache_mtime == self._meta_mtime
        ):
            return self._cache[: self._count]

        mm = self._ensure_memmap()
        if mm is None:
            self._drop_cache()
            return None
        n, d = self._count, self._dim
        if self._cache_budget is None:
            self._cache_budget = vector_cache_budget_bytes()
        budget = self._cache_budget
        cache = self._cache
        if cache is not None:
            stale = cache.shape[1] != d or self._cache_n > n
            if not stale and self._cache_n > 0:
                # Soubor mohl být mezitím smazán a zaindexován znovu → ověřit první a poslední řádek
                k = self._cache_n - 1
                stale = not (
                    np.array_equal(np.asarray(mm[0], dtype=np.float16), cache[0].astype(np.float16))
                    and np.array_equal(np.asarray(mm[k], dtype=np.float16), cache[k].astype(np.float16))
                )
            if stale:
                self._drop_cache()
                cache = None
        if cache is None:
            if n * d * 4 <= budget:
                dtype = np.float32
            elif n * d * 2 <= budget:
                dtype = np.float16
            else:
                return None
            cap = max(n, 1024)
            cap = cap + cap // 4
            if cap * d * np.dtype(dtype).itemsize > budget:
                cap = n
            cache = np.empty((cap, d), dtype=dtype)
            self._cache, self._cache_n = cache, 0
        if self._cache_n < n:
            if n > cache.shape[0]:
                cache = self._grow_cache_for(n, d)
                if cache is None:
                    return None
            step = 65536
            for start in range(self._cache_n, n, step):
                end = min(start + step, n)
                cache[start:end] = mm[start:end]
            self._cache_n = n
        self._cache_mtime = self._meta_mtime
        return cache[:n]

    def warm(self) -> bool:
        """Předem načte vektory do RAM (volá se na pozadí po startu serveru)."""
        with self._lock:
            return self._ensure_cache() is not None

    def _matrix(self):
        """Zdroj řádků pro hledání: matice v RAM, nebo memmap když je úložiště moc velké."""
        cache = self._ensure_cache()
        if cache is not None:
            return cache
        return self._ensure_memmap()

    def _reload_meta(self, force: bool = False) -> None:
        with self._lock:
            if not self.meta_path.is_file():
                if force:
                    self._count = 0
                    self._close_memmap()
                return
            try:
                mtime = self.meta_path.stat().st_mtime
            except OSError:
                return
            if not force and mtime == self._meta_mtime:
                return
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self._dim = int(meta.get("dim", self._dim or 0))
                self._count = int(meta.get("count", 0))
                if meta.get("model_name"):
                    self._model_name = str(meta["model_name"])
                self._meta_mtime = mtime
                self._close_memmap()
            except Exception:
                pass

    def _write_meta(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.meta_path.with_suffix(".meta.json.tmp")
        payload = {
            "dim": self._dim,
            "count": self._count,
            "dtype": "float16",
            "model_name": self._model_name,
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.meta_path)
        try:
            self._meta_mtime = self.meta_path.stat().st_mtime
        except OSError:
            self._meta_mtime = -1.0

    def _ensure_memmap(self) -> Optional[np.memmap]:
        self._reload_meta()
        if self._count <= 0 or self._dim <= 0 or not self.file_path.is_file():
            return None
        expected_bytes = self._count * self._dim * 2
        try:
            actual_bytes = self.file_path.stat().st_size
        except OSError:
            return None
        if actual_bytes < expected_bytes:
            safe_count = actual_bytes // (self._dim * 2)
            if safe_count <= 0:
                return None
            self._count = int(safe_count)
        if self._memmap is None or self._memmap.shape != (self._count, self._dim):
            self._close_memmap()
            self._memmap = np.memmap(
                self.file_path,
                dtype=np.float16,
                mode="r",
                shape=(self._count, self._dim),
            )
        return self._memmap

    def append(self, vectors: np.ndarray, model_name: Optional[str] = None) -> List[int]:
        """
        Připojí jeden nebo více vektorů (automaticky L2-normalizovaných na float16)
        a vrátí seznam jejich přidělených indexů.
        """
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return []

        normed = l2_normalize(arr).astype(np.float16)
        batch_n, vec_dim = normed.shape

        with self._lock:
            self._reload_meta()
            if self._dim == 0:
                self._dim = int(vec_dim)
            elif self._dim != int(vec_dim):
                raise ValueError(
                    f"Nesoulad dimenze vektorového úložiště {self.file_path.name}: "
                    f"uloženo {self._dim}D, nový vektor má {vec_dim}D. "
                    f"Pokud jste změnili AI model, smažte soubory v data/ a spusťte novou indexaci."
                )
            if model_name:
                self._model_name = model_name

            self._close_memmap()
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            start_idx = self._count
            byte_offset = start_idx * self._dim * 2

            mode = "r+b" if self.file_path.is_file() else "w+b"
            with open(self.file_path, mode) as f:
                f.seek(byte_offset)
                f.write(normed.tobytes(order="C"))
                f.flush()
                os.fsync(f.fileno())

            self._count = start_idx + batch_n
            self._write_meta()
            # Pokud už je RAM cache nahřátá a navazuje, doplnit ji přímo v paměti bez otevírání memmapu
            if (
                self._cache is not None
                and self._cache_n == start_idx
                and self._cache.shape[1] == self._dim
            ):
                cache: Optional[np.ndarray] = self._cache
                if self._count > cache.shape[0]:
                    cache = self._grow_cache_for(self._count, self._dim)
                if cache is not None:
                    cache[start_idx : self._count] = normed
                    self._cache_n = self._count
                    self._cache_mtime = self._meta_mtime
            return list(range(start_idx, self._count))

    @staticmethod
    def _slice_vectors(mm: Any, total: int, dim: int, indices: Sequence[int]) -> np.ndarray:
        if mm is None or len(indices) == 0:
            return np.zeros((0, dim), dtype=np.float32)
        idx_arr = np.asarray(indices, dtype=np.int64)
        valid_mask = (idx_arr >= 0) & (idx_arr < total)
        if not np.all(valid_mask):
            out = np.zeros((len(idx_arr), dim), dtype=np.float32)
            if np.any(valid_mask):
                out[valid_mask] = np.asarray(mm[idx_arr[valid_mask]], dtype=np.float32)
            return out
        return np.asarray(mm[idx_arr], dtype=np.float32)

    def get_vectors(self, indices: Sequence[int]) -> np.ndarray:
        """Načte vybrané vektory jako pole float32 tvaru `(N, dim)`."""
        with self._lock:
            cache = self._ensure_cache()
            if cache is not None:
                mat = cache
                total, dim = mat.shape[0], self._dim
            else:
                mm = self._ensure_memmap()
                return self._slice_vectors(mm, self._count, self._dim, indices)
        return self._slice_vectors(mat, total, dim, indices)

    def get_all_float32(self) -> np.ndarray:
        """Načte všechny vektory jako float32 (používá se např. pro shlukování obličejů)."""
        with self._lock:
            cache = self._ensure_cache()
            if cache is not None:
                mat = cache
            else:
                mm = self._ensure_memmap()
                if mm is None:
                    return np.zeros((0, self._dim), dtype=np.float32)
                return np.array(mm, dtype=np.float32)
        return np.array(mat, dtype=np.float32)  # kopie — volající nesmí měnit cache

    @staticmethod
    def _search_matrix(
        mm: Any,
        total: int,
        dim: int,
        q: np.ndarray,
        allowed_indices: Optional[Sequence[int]],
        top_k: int,
        min_score: float,
        chunk_size: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if mm is None or dim != q.shape[0] or total <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        in_ram32 = isinstance(mm, np.ndarray) and not isinstance(mm, np.memmap) and mm.dtype == np.float32

        if allowed_indices is not None:
            cand = np.asarray(allowed_indices, dtype=np.int64)
            cand = cand[(cand >= 0) & (cand < total)]
            if cand.size == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            scores_parts: List[np.ndarray] = []
            if in_ram32 and cand.size * 8 > total:
                # Velká část indexu: jedno násobení celé matice je rychlejší než vybírat řádky
                scores_parts.append((mm @ q)[cand])
            for start in range(0, cand.size if not scores_parts else 0, chunk_size):
                sub_idx = cand[start : start + chunk_size]
                sub_mat = np.asarray(mm[sub_idx], dtype=np.float32)
                scores_parts.append(sub_mat @ q)
            all_scores = np.concatenate(scores_parts) if len(scores_parts) > 1 else scores_parts[0]
            mask = all_scores >= min_score
            cand = cand[mask]
            all_scores = all_scores[mask]
            if cand.size == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            k = min(top_k, cand.size)
            if k < cand.size:
                part = np.argpartition(-all_scores, k - 1)[:k]
                order = part[np.argsort(-all_scores[part])]
            else:
                order = np.argsort(-all_scores)
            return cand[order], all_scores[order]

        if in_ram32:
            # Celá matice je v RAM ve float32 → jedno násobení přes všechna jádra (BLAS)
            sc = mm @ q
            cand = np.nonzero(sc >= min_score)[0] if min_score > -1.0 else np.arange(sc.size)
            if cand.size == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            sc = sc[cand]
            k = min(top_k, cand.size)
            if k < cand.size:
                part = np.argpartition(-sc, k - 1)[:k]
                order = part[np.argsort(-sc[part])]
            else:
                order = np.argsort(-sc)
            return cand[order].astype(np.int64), sc[order].astype(np.float32)

        # Celý index po dávkách
        best_idx_parts: List[np.ndarray] = []
        best_score_parts: List[np.ndarray] = []
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            chunk = np.asarray(mm[start:end], dtype=np.float32)
            sc = chunk @ q
            mask = sc >= min_score
            if not np.any(mask):
                continue
            local_idx = np.nonzero(mask)[0]
            local_sc = sc[mask]
            k_local = min(top_k, local_idx.size)
            if k_local < local_idx.size:
                part = np.argpartition(-local_sc, k_local - 1)[:k_local]
                local_idx = local_idx[part]
                local_sc = local_sc[part]
            best_idx_parts.append(local_idx.astype(np.int64) + start)
            best_score_parts.append(local_sc.astype(np.float32))

        if not best_idx_parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        merged_idx = np.concatenate(best_idx_parts)
        merged_sc = np.concatenate(best_score_parts)
        k = min(top_k, merged_idx.size)
        if k < merged_idx.size:
            part = np.argpartition(-merged_sc, k - 1)[:k]
            order = part[np.argsort(-merged_sc[part])]
        else:
            order = np.argsort(-merged_sc)
        return merged_idx[order], merged_sc[order]

    def search(
        self,
        query_vector: np.ndarray,
        allowed_indices: Optional[Sequence[int]] = None,
        top_k: int = 500,
        min_score: float = -1.0,
        chunk_size: int = 65536,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Najde nejpodobnější vektory kosinovou podobností (v přesnosti float32 po dávkách).
        Vrátí dvojici ``(indices, scores)`` seřazenou sestupně podle skóre.
        """
        q = l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(-1))
        with self._lock:
            cache = self._ensure_cache()
            if cache is not None:
                # Pohled [:total] na RAM pole je neměnný (append zapisuje až za konec nebo alokuje nové pole)
                # → násobení matice běží bez držení zámku, takže neblokuje indexaci ani další dotazy.
                mat = cache
                total, dim = mat.shape[0], self._dim
            else:
                mm = self._ensure_memmap()
                return self._search_matrix(mm, self._count, self._dim, q, allowed_indices, top_k, min_score, chunk_size)
        return self._search_matrix(mat, total, dim, q, allowed_indices, top_k, min_score, chunk_size)

    def reset(self) -> None:
        """Bezpečně vymaže obsah vektorového úložiště (pouze pro plný re-index nebo testy)."""
        with self._lock:
            self._close_memmap()
            self._drop_cache()
            for p in (self.file_path, self.meta_path):
                if p.is_file():
                    p.unlink()
            self._count = 0
            self._meta_mtime = -1.0
