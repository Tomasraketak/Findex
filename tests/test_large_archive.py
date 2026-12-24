"""Archiv přes 100 tisíc souborů: nic se nesmí potichu uříznout a paměť nesmí růst s druhou mocninou."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.faces import _chunked_cosine_dbscan, _weighted_cosine_dbscan
from findex.server import create_app
from findex.vectors import VectorStore, l2_normalize

N = 120_000


def test_nothing_is_cut_off_above_100k_files():
    with tempfile.TemporaryDirectory() as t:
        cfg = FindexConfig(archive_root=t, data_dir=str(Path(t) / "data"))
        cfg.ensure_ssd_dirs()
        db = FindexDB(cfg.db_path)
        now = utc_now_iso()
        with db.transaction() as conn:
            conn.executemany(
                "INSERT INTO media_files(rel_path, folder, filename, media_type, file_size, mtime, taken_at, city, country, "
                "gps_lat, gps_lon, gps_source, indexed_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'Praha', 'Česko', 50.0, ?, 'exif', ?)",
                ((f"s{i % 700:04d}/{i}.jpg", f"s{i % 700:04d}", f"{i}.jpg", "video" if i % 10 == 0 else "photo", 1000 + i,
                  1.7e9 + i, f"20{10 + i % 15}-05-{1 + i % 28:02d} 10:00:00", 14.0 + (i % 1000) / 1000, now) for i in range(N)),
            )
        client = TestClient(create_app(cfg, mock_ai=True))
        # Podklad pro „kopírovat vybrané do složky“ a „přidat vše do alba“
        ids = client.get("/api/search/export?fmt=ids").json()["ids"]
        assert len(ids) == len(set(ids)) == N
        videos = client.get("/api/search/export?fmt=ids&media_type=video&sort=oldest").json()["ids"]
        assert len(videos) == N // 10
        page = client.get("/api/search?media_type=video&sort=oldest&limit=200").json()["items"]
        assert videos[:200] == [it["id"] for it in page]
        # Výpis po stránkách: žádný řádek nechybí ani se neopakuje
        rows = client.get("/api/search/export?fmt=json&media_type=video").json()["items"]
        assert len({r["id"] for r in rows}) == len(rows) == N // 10
        assert client.get("/api/map/points").json()["total"] == len(client.get("/api/map/points").json()["points"]) == N
        assert len(client.get("/api/facets").json()["folders"]) == 700
        assert client.post("/api/export/files", json={"media_ids": ids, "dest_dir": ""}).status_code != 422


def _reference_dbscan(x: np.ndarray, w: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    near = x @ x.T >= 1.0 - eps
    core = near @ w >= min_samples
    labels = np.full(len(x), -1)
    cid = 0
    for i in np.flatnonzero(core):
        if labels[i] >= 0:
            continue
        todo = [i]
        labels[i] = cid
        while todo:
            for j in np.flatnonzero(near[todo.pop()] & (labels < 0)):
                labels[j] = cid
                if core[j]:
                    todo.append(j)
        cid += 1
    return labels


def test_face_clustering_matches_reference():
    rng = np.random.default_rng(3)
    for k in range(25):
        n = int(rng.integers(1, 500))
        centers = rng.standard_normal((int(rng.integers(1, 20)), 32))
        x = l2_normalize(centers[rng.integers(0, len(centers), n)] + rng.uniform(0.3, 1.2) * rng.standard_normal((n, 32)))
        w = rng.integers(1, 3, n)
        eps, ms = float(rng.uniform(0.1, 0.5)), int(rng.integers(1, 6))
        got = _weighted_cosine_dbscan(x, w, eps=eps, min_samples=ms, chunk_size=int(rng.choice([7, 64, 2048])))
        assert np.array_equal(got, _reference_dbscan(x, w, eps, ms)), k


def test_many_faces_of_one_person_stay_together():
    # 20 tisíc obličejů jednoho člověka: seznamy sousedů by tu měly 400 milionů položek
    rng = np.random.default_rng(1)
    centers = rng.standard_normal((3, 64))
    who = np.repeat([0, 1, 2], [20_000, 500, 500])
    x = l2_normalize(centers[who] + 0.45 * rng.standard_normal((who.size, 64)))
    labels = _chunked_cosine_dbscan(x)
    main = [np.bincount(labels[who == p] + 1).argmax() for p in range(3)]
    assert len(set(main)) == 3 and 0 not in main
    assert all((labels[who == p] + 1 == main[p]).mean() > 0.99 for p in range(3))


def test_vector_search_is_the_same_from_ram_and_disk(tmp_path):
    rng = np.random.default_rng(2)
    vecs = rng.standard_normal((40_000, 32)).astype(np.float32)
    path = tmp_path / "v.f16"
    VectorStore(path).append(vecs)
    subset = np.sort(rng.choice(40_000, 9_000, replace=False))
    results = []
    for budget in (1 << 30, 40_000 * 32 * 3, 0):  # float32 v RAM, float16 v RAM, čtení ze SSD
        store = VectorStore(path)
        store._cache_budget = budget
        results.append([store.search(vecs[7], allowed_indices=allowed, top_k=300) for allowed in (None, subset, subset[:50])])
        store.close()
    for other in results[1:]:
        for (i0, s0), (i1, s1) in zip(results[0], other):
            assert np.array_equal(i0, i1) and np.allclose(s0, s1, atol=1e-5)
