"""
Koordinace priority mezi běžící indexací na pozadí a aktivním uživatelem v UI.

Cíl:
- Když uživatel s aplikací zrovna nepracuje (99 % doby indexace), indexace běží naplno bez zpoždění.
- Ve chvíli, kdy přijde interaktivní požadavek z prohlížeče (vyhledávání, filtry, detail fotky,
  mapa, úprava osoby…), vlákna indexeru na nejbližším čistém místě krátce ustoupí, uvolní GIL,
  CPU jádra i GPU a po dokončení požadavku (nebo po bezpečnostním limitu) okamžitě pokračují dál.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import threading
import time
from typing import Iterator, Optional

from findex.env_check import CREATE_NO_WINDOW

# Nízká priorita procesů (FFmpeg dekódování videí) a vláken indexeru na Windows:
# když je počítač v klidu, běží 100% rychlostí; jakmile potřebuje CPU web server nebo prohlížeč,
# plánovač OS jim dá okamžitě přednost.
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000 if os.name == "nt" else 0
BG_SUBPROCESS_FLAGS = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
_THREAD_PRIORITY_BELOW_NORMAL = -1


def lower_current_thread_priority() -> bool:
    """Sníží prioritu aktuálního vlákna na Windows (pod normální); na ostatních OS nic nedělá."""
    if os.name != "nt":
        return False
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        get_thread = kernel32.GetCurrentThread
        get_thread.restype = ctypes.c_void_p
        set_prio = kernel32.SetThreadPriority
        set_prio.argtypes = [ctypes.c_void_p, ctypes.c_int]
        set_prio.restype = ctypes.c_int
        handle = get_thread()
        return bool(set_prio(handle, _THREAD_PRIORITY_BELOW_NORMAL))
    except Exception:
        return False


class InteractiveGate:
    """
    Lehký koordinační zámek pro interaktivní požadavky UI.

    Rychlá cesta (když neběží žádný požadavek uživatele) je jen jedno přečtení integeru ``_active <= 0``
    bez zamykání — pro indexaci má nulovou režii.
    """

    def __init__(self, default_max_wait: float = 1.2, cooldown_sec: float = 0.08) -> None:
        self._cond = threading.Condition()
        self._active: int = 0
        self._default_max_wait = max(0.05, float(default_max_wait))
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._last_yield_end: float = 0.0
        self._yield_count: int = 0

    @property
    def active_count(self) -> int:
        return self._active

    @property
    def is_active(self) -> bool:
        return self._active > 0

    @property
    def yield_count(self) -> int:
        return self._yield_count

    def begin_request(self) -> None:
        with self._cond:
            self._active += 1

    def end_request(self) -> None:
        with self._cond:
            if self._active > 0:
                self._active -= 1
            if self._active == 0:
                self._cond.notify_all()

    @contextlib.contextmanager
    def request(self) -> Iterator[None]:
        self.begin_request()
        try:
            yield
        finally:
            self.end_request()

    def yield_if_interactive(
        self,
        stop_event: Optional[threading.Event] = None,
        max_wait: Optional[float] = None,
    ) -> bool:
        """
        Pokud právě běží interaktivní požadavek uživatele, krátce pozastaví pozadí, dokud
        požadavek neskončí (nejdéle ``max_wait`` s). Vrátí ``True``, pokud došlo k ustoupení.
        """
        # Rychlá cesta bez zámku — když uživatel nic nedělá, režie je zanedbatelná
        if self._active <= 0:
            return False
        if stop_event is not None and stop_event.is_set():
            return False
        now = time.monotonic()
        # Ochrana proti hladovění indexace při nepřetržitém klikání: krátký interval mezi pauzami
        if self._cooldown_sec > 0.0 and (now - self._last_yield_end) < self._cooldown_sec:
            return False

        limit = self._default_max_wait if max_wait is None else max(0.01, float(max_wait))
        deadline = now + limit
        yielded = False
        with self._cond:
            while self._active > 0:
                if stop_event is not None and stop_event.is_set():
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                yielded = True
                self._cond.wait(timeout=min(rem, 0.1))
            if yielded:
                self._yield_count += 1
                if self._active > 0:
                    self._last_yield_end = time.monotonic()
        return yielded
