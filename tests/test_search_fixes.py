"""Regresní testy pro opravy vyhledávání (párování jmen osob, LIKE escape složek)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from findex.config import FindexConfig
from findex.db import FindexDB
from findex.search import SearchEngine, SearchQuery, _person_name_matches
from findex.vectors import VectorStore


def test_person_name_matching_is_word_based():
    assert _person_name_matches(["tomas"], ["tomas"])
    assert _person_name_matches(["tomas"], ["tomas", "u", "more"])
    assert _person_name_matches(["tomas", "novak"], ["novak", "tomas"])
    assert _person_name_matches(["tomas"], ["tom"])  # prefix >= 3 znaky
    # Dříve: jakýkoli podřetězec v obou směrech -> „a“ trefilo každé jméno
    assert not _person_name_matches(["jana"], ["a"])
    assert not _person_name_matches(["tomas"], ["to"])
    assert not _person_name_matches(["eva"], ["pes", "na", "kole"])


def _insert(db: FindexDB, rel_path: str, folder: str) -> None:
    db.upsert_media(
        {
            "rel_path": rel_path,
            "folder": folder,
            "filename": Path(rel_path).name,
            "media_type": "photo",
            "file_size": 10,
            "mtime": 1.0,
            "status": "ok",
        }
    )


def test_folder_filter_escapes_like_wildcards():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = FindexConfig(data_dir=str(Path(tmp) / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        _insert(db, "2024_07/a.jpg", "2024_07")
        _insert(db, "2024_07/sub/b.jpg", "2024_07/sub")
        _insert(db, "2024x07/sub/c.jpg", "2024x07/sub")  # „_“ nesmí fungovat jako zástupný znak
        engine = SearchEngine(cfg, db, VectorStore(cfg.visual_vectors_path), mock_ai=True)
        res = engine.search(SearchQuery(folder="2024_07"))
        assert sorted(i["rel_path"] for i in res["items"]) == ["2024_07/a.jpg", "2024_07/sub/b.jpg"]
        db.close()
