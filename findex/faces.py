"""
Rozpoznávání a shlukování osob (obličejů) pro Findex:
- Detekce obličejů a extrakce 512D embeddingů přes ``insightface`` (``buffalo_l``)
  na ``onnxruntime-gpu`` (s omezením ``gpu_mem_limit`` kvůli sdílení 12 GB VRAM s PyTorch).
- Ukládání úsporných 160x160 WebP výřezů obličejů na interní SSD pro UI.
- Paměťově úsporné dvoufázové shlukování:
  1) Přiřazení nových obličejů k již pojmenovaným osobám podle centroidu.
  2) Dávkový kosinový DBSCAN (bez O(N^2) matice v RAM -> zvládne i 50 000+ obličejů).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from findex.config import FindexConfig
from findex.db import FindexDB, utc_now_iso
from findex.vectors import VectorStore, l2_normalize
from findex.vision import cleanup_cuda_cache

logger = logging.getLogger(__name__)


def save_face_crop_webp(
    img: Image.Image,
    bbox_px: Sequence[float],
    faces_dir: Path,
    key_seed: str,
    crop_size: int = 160,
    quality: int = 80,
) -> str:
    """Vyřízne obličej s lehkým 25% okrajem do čtvercového WebP náhledu na SSD."""
    w, h = img.size
    x1, y1, x2, y2 = [float(v) for v in bbox_px]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = max(bw, bh) * 1.45
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    left = int(max(0, round(cx - side / 2.0)))
    top = int(max(0, round(cy - side / 2.0)))
    right = int(min(w, round(cx + side / 2.0)))
    bottom = int(min(h, round(cy + side / 2.0)))

    digest = hashlib.blake2b(key_seed.encode("utf-8"), digest_size=12).hexdigest()
    sub = digest[:2]
    rel = f"{sub}/{digest}.webp"
    dest = faces_dir / sub / f"{digest}.webp"
    if dest.is_file() and dest.stat().st_size > 0:
        return rel

    if right <= left or bottom <= top:
        crop = img if img.mode == "RGB" else img.convert("RGB")
    else:
        crop = img.crop((left, top, right, bottom))
        if crop.mode != "RGB":
            crop = crop.convert("RGB")

    crop = crop.resize((crop_size, crop_size), Image.Resampling.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dest, format="WEBP", quality=quality, method=2)
    return rel


def merge_boxes(boxes: np.ndarray, iou_thr: float = 0.4) -> List[int]:
    """Indexy rámečků ``(x1, y1, x2, y2, skóre)`` po sloučení překryvů ze dvou průchodů; vítězí vyšší skóre."""
    keep: List[int] = []
    area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    for i in np.argsort(-boxes[:, 4]).tolist():
        ok = True
        for j in keep:
            iw = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            ih = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            inter = max(0.0, float(iw)) * max(0.0, float(ih))
            # I obličej celý uvnitř jiného rámečku je tentýž (rámečky z obou průchodů se liší velikostí)
            if inter > iou_thr * (area[i] + area[j] - inter) or inter > 0.7 * min(area[i], area[j]):
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


class FaceEngine:
    """Wrapper nad ``insightface`` (``buffalo_l``) běžící na ``onnxruntime-gpu`` nebo CPU."""

    def __init__(self, config: FindexConfig, mock_ai: bool = False) -> None:
        self.config = config
        self.mock_ai = mock_ai
        self._app = None
        self._lock = threading.RLock()
        self.active_device = "cpu"  # skutečné zařízení po načtení: "cuda" | "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._app is not None

    def _build_providers(self) -> List[Any]:
        try:
            from findex.gpu_runtime import prepare_onnxruntime_gpu

            prepare_onnxruntime_gpu()
            import onnxruntime as ort

            avail = ort.get_available_providers()
        except Exception:
            return ["CPUExecutionProvider"]

        want_gpu = (self.config.device or "auto").lower().strip() in ("auto", "cuda")
        if want_gpu and "CUDAExecutionProvider" in avail:
            mem_limit = int(max(0.5, float(self.config.ort_gpu_mem_limit_gb)) * (1024 ** 3))
            cuda_opts = {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "gpu_mem_limit": mem_limit,
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
            return [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def load(self) -> None:
        if self.mock_ai:
            return
        with self._lock:
            if self._app is not None:
                return
            from insightface.app import FaceAnalysis  # type: ignore

            root_dir = self.config.models_cache_path / "insightface"
            root_dir.mkdir(parents=True, exist_ok=True)
            providers = self._build_providers()
            # Načíst jen detekci a 512D rozpoznávání (přeskočí 3 nepoužívané modely landmark/genderage:
            # ~2,5–3× rychlejší běh a ~500 MB méně VRAM při 100% shodných embeddingech).
            try:
                app = FaceAnalysis(
                    name=self.config.face_model,
                    root=str(root_dir),
                    providers=providers,
                    allowed_modules=["detection", "recognition"],
                )
            except TypeError:
                app = FaceAnalysis(
                    name=self.config.face_model,
                    root=str(root_dir),
                    providers=providers,
                )
            ctx_id = 0 if any(
                (isinstance(p, tuple) and p[0] == "CUDAExecutionProvider") or p == "CUDAExecutionProvider"
                for p in providers
            ) else -1
            app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=float(self.config.face_det_threshold))
            self._app = app
            from findex.gpu_runtime import session_uses_cuda

            sessions = [getattr(m, "session", None) for m in getattr(app, "models", {}).values()]
            on_gpu = [session_uses_cuda(sess) for sess in sessions if sess is not None]
            self.active_device = "cuda" if on_gpu and all(on_gpu) else "cpu"
            if ctx_id == 0 and self.active_device != "cuda":
                logger.warning(
                    "InsightFace měl běžet na GPU, ale onnxruntime přešel na CPU (chybí CUDA/cuDNN knihovny)."
                )

    def unload(self) -> None:
        with self._lock:
            self._app = None
            cleanup_cuda_cache()

    def _detect_and_embed(self, bgr: np.ndarray, thorough: bool) -> List[Any]:
        assert self._app is not None
        h, w = bgr.shape[:2]
        native = int(np.ceil(max(h, w) / 32.0)) * 32
        det = getattr(self._app, "det_model", None)
        rec = (getattr(self._app, "models", None) or {}).get("recognition")
        if not thorough or native <= 700 or det is None or rec is None:
            return self._app.get(bgr)
        try:
            from insightface.app.common import Face  # type: ignore

            boxes, points = [], []
            # Malý vstup najde velké obličeje (selfie), velký ty drobné; ani jeden sám nestačí na obojí
            for size in (640, min(native, 1280)):
                b, k = det.detect(bgr, input_size=(size, size), max_num=0, metric="default")
                if b is not None and len(b) and k is not None:
                    boxes.append(b)
                    points.append(k)
            if not boxes:
                return []
            bb, kk = np.vstack(boxes), np.concatenate(points)
            faces = []
            for i in merge_boxes(bb):
                face = Face(bbox=bb[i, :4], kps=kk[i], det_score=float(bb[i, 4]))
                rec.get(bgr, face)
                faces.append(face)
            return faces
        except Exception:  # noqa: BLE001 — jiná verze insightface: raději jeden průchod než žádný
            logger.warning("Podrobná detekce obličejů selhala, používám základní", exc_info=True)
            return self._app.get(bgr)

    def _detect_mock_faces(self, img: Image.Image) -> List[Dict[str, Any]]:
        """
        Deterministická detekce „syntetického portrétu“ pro smoke-testy bez insightface:
        hledá teplou pleťovou oválnou oblast v centru snímku (např. vygenerovanou v smoke_test.py).
        """
        arr = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.float32)
        h, w = arr.shape[:2]
        if h < 64 or w < 64:
            return []
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        # Typický odstín pleti v RGB
        skin_mask = (r > 150) & (g > 100) & (g < 220) & (b > 70) & (b < 190) & (r > g + 15) & (g > b + 10)
        ys, xs = np.nonzero(skin_mask)
        if xs.size < (w * h * 0.015):
            return []
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        if (x2 - x1) < self.config.face_min_size_px or (y2 - y1) < self.config.face_min_size_px:
            return []

        # Stabilní 512D embedding podle barevného podpisu samotného obličeje (bez pozadí v rozích bboxu)
        mean_rgb = arr[skin_mask].mean(axis=0) / 255.0
        # Kvantizovat na tón, aby stejná syntetická osoba měla > 0.98 kosinovou podobnost
        bucket = tuple(int(round(c * 8)) for c in mean_rgb)
        rng = np.random.default_rng(abs(hash(bucket)) % (2 ** 32))
        emb = l2_normalize(rng.standard_normal(512).astype(np.float32))
        return [
            {
                "det_score": 0.94,
                "bbox_px": [x1, y1, x2, y2],
                "bbox": [
                    round(x1 / w, 4),
                    round(y1 / h, 4),
                    round(x2 / w, 4),
                    round(y2 / h, 4),
                ],
                "embedding": emb,
            }
        ]

    def detect_faces(
        self,
        img: Image.Image,
        crop_key_prefix: str = "",
        save_crops: bool = True,
        thorough: bool = False,
    ) -> List[Dict[str, Any]]:
        """``thorough`` = druhý průchod v plném rozlišení pro malé obličeje (skupinové fotky, lidé v dálce)."""
        if not self.config.enable_faces:
            return []

        if self.mock_ai:
            raw_faces = self._detect_mock_faces(img)
        else:
            self.load()
            assert self._app is not None
            rgb = np.asarray(img if img.mode == "RGB" else img.convert("RGB"))
            # InsightFace vyžaduje BGR
            bgr = rgb[:, :, ::-1].copy()
            h, w = bgr.shape[:2]
            w_safe = max(1, w)
            h_safe = max(1, h)
            detected = self._detect_and_embed(bgr, thorough)
            raw_faces = []
            for f in detected:
                score = float(getattr(f, "det_score", 0.0))
                if score < self.config.face_det_threshold:
                    continue
                bbox = getattr(f, "bbox", None)
                emb = getattr(f, "normed_embedding", None)
                if emb is None:
                    emb = getattr(f, "embedding", None)
                if bbox is None or emb is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
                if (x2 - x1) < self.config.face_min_size_px or (y2 - y1) < self.config.face_min_size_px:
                    continue
                raw_faces.append(
                    {
                        "det_score": round(score, 4),
                        "bbox_px": [x1, y1, x2, y2],
                        "bbox": [
                            round(max(0.0, min(1.0, x1 / w_safe)), 4),
                            round(max(0.0, min(1.0, y1 / h_safe)), 4),
                            round(max(0.0, min(1.0, x2 / w_safe)), 4),
                            round(max(0.0, min(1.0, y2 / h_safe)), 4),
                        ],
                        "embedding": l2_normalize(np.asarray(emb, dtype=np.float32)),
                    }
                )

        out: List[Dict[str, Any]] = []
        for idx, rf in enumerate(raw_faces):
            crop_rel = None
            if save_crops:
                crop_rel = save_face_crop_webp(
                    img=img,
                    bbox_px=rf["bbox_px"],
                    faces_dir=self.config.faces_dir,
                    key_seed=f"{crop_key_prefix}#face{idx}",
                    crop_size=self.config.face_crop_size,
                )
            out.append(
                {
                    "det_score": rf["det_score"],
                    "bbox": rf["bbox"],
                    "crop_rel_path": crop_rel,
                    "embedding": rf["embedding"],
                }
            )
        return out


def _weighted_cosine_dbscan(
    vecs: np.ndarray,
    weights: np.ndarray,
    eps: float = 0.42,
    min_samples: int = 2,
    chunk_size: int = 2048,
) -> np.ndarray:
    """
    Vážený kosinový DBSCAN. Sousedé se počítají po blocích a neukládají se: seznam sousedů roste s druhou
    mocninou (člověk na 30 tisících snímků = přes 3 GB RAM), tady stačí pár bloků ``chunk × n``.
    """
    n = vecs.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)

    thr = 1.0 - float(eps)
    w = np.asarray(weights, dtype=np.float32)
    # 1) Jádra: body s dost velkým okolím (včetně sebe)
    core = np.zeros(n, dtype=bool)
    for start in range(0, n, chunk_size):
        rows = np.arange(start, min(start + chunk_size, n))
        found = np.zeros(rows.size, dtype=np.float32)
        for c in range(0, n, 4 * chunk_size):
            near = (vecs[rows] @ vecs[c : c + 4 * chunk_size].T) >= thr
            found += near @ w[c : c + 4 * chunk_size]
            enough = found >= min_samples  # dál už hledat jen sousedy těch, kterým chybí
            core[rows[enough]] = True
            rows, found = rows[~enough], found[~enough]
            if not rows.size:
                break

    # 2) Shluky = souvislé skupiny jader; každé jádro se porovná jen s těmi, která ještě nikam nepatří
    labels = np.full(n, -1, dtype=np.int32)
    left = np.flatnonzero(core)
    left_vecs = vecs[left]
    cluster_id = 0
    while left.size:
        labels[left[0]] = cluster_id
        frontier = left_vecs[:1]
        left, left_vecs = left[1:], left_vecs[1:]
        while frontier.shape[0] and left.size:
            hit = np.zeros(left.size, dtype=bool)
            for start in range(0, frontier.shape[0], chunk_size):
                rest = np.flatnonzero(~hit)
                if not rest.size:
                    break
                pool = left_vecs if rest.size == left.size else left_vecs[rest]
                hit[rest[((frontier[start : start + chunk_size] @ pool.T) >= thr).any(axis=0)]] = True
            if not hit.any():
                break
            labels[left[hit]] = cluster_id
            frontier = left_vecs[hit]
            left, left_vecs = left[~hit], left_vecs[~hit]
        cluster_id += 1

    # 3) Okrajové body: patří k prvnímu shluku, jehož jádro mají v okolí
    core_idx = np.flatnonzero(core)
    border = np.flatnonzero(~core)
    if core_idx.size and border.size:
        order = core_idx[np.argsort(labels[core_idx], kind="stable")]
        core_vecs, core_labels = vecs[order], labels[order]
        for start in range(0, border.size, chunk_size):
            sub = border[start : start + chunk_size]
            near = (vecs[sub] @ core_vecs.T) >= thr
            has = near.any(axis=1)
            labels[sub[has]] = core_labels[near.argmax(axis=1)[has]]
    return labels


def _chunked_cosine_dbscan(
    embeddings: np.ndarray,
    eps: float = 0.42,
    min_samples: int = 2,
    chunk_size: int = 2048,
) -> np.ndarray:
    """
    Paměťově úsporný DBSCAN s kosinovou vzdáleností ``1 - dot(u, v) <= eps``.
    - Do 15 000 obličejů běží přímý blokový DBSCAN.
    - Nad 15 000 obličejů (celý disk + 1FPS videa) nejprve sloučí téměř totožné obličeje
      (podobnost >= 0.88) do vážených zástupců, čímž srazí spotřebu RAM i čas o řády.
    """
    n = embeddings.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)

    vecs = l2_normalize(embeddings).astype(np.float32)
    if n <= 15_000:
        return _weighted_cosine_dbscan(
            vecs, np.ones(n, dtype=np.int32), eps=eps, min_samples=min_samples, chunk_size=chunk_size
        )

    # Rychlá redukce téměř identických obličejů (typicky po sobě jdoucí 1FPS snímky videa)
    merge_sim = max(0.88, 1.0 - float(eps) * 0.25)
    d = vecs.shape[1]
    cap = 4096
    rep_vecs = np.empty((cap, d), dtype=np.float32)
    rep_sums = np.empty((cap, d), dtype=np.float32)
    rep_counts = np.zeros(cap, dtype=np.int64)
    n_rep = 0
    assign = np.empty(n, dtype=np.int32)

    # Dávková kontrola proti dosavadním zástupcům po blocích 1024 obličejů
    block = 1024
    for start in range(0, n, block):
        end = min(start + block, n)
        sub = vecs[start:end]
        if n_rep + block > cap:
            cap = max(cap * 2, n_rep + block)
            rep_vecs = np.concatenate([rep_vecs[:n_rep], np.empty((cap - n_rep, d), dtype=np.float32)])
            rep_sums = np.concatenate([rep_sums[:n_rep], np.empty((cap - n_rep, d), dtype=np.float32)])
            rep_counts = np.concatenate([rep_counts[:n_rep], np.zeros(cap - n_rep, dtype=np.int64)])
        if n_rep:
            sims = sub @ rep_vecs[:n_rep].T
            best_idx = np.argmax(sims, axis=1)
            best_sim = sims[np.arange(end - start), best_idx]
        else:
            best_idx = np.zeros(end - start, dtype=np.int64)
            best_sim = np.full(end - start, -1.0, dtype=np.float32)

        first_new = n_rep
        for off in range(end - start):
            v = sub[off]
            r_i = int(best_idx[off]) if float(best_sim[off]) >= merge_sim else -1
            if r_i < 0 and n_rep > first_new:
                # Zkontrolovat i nově přidané zástupce v rámci tohoto bloku
                t_sims = rep_vecs[first_new:n_rep] @ v
                bi = int(np.argmax(t_sims))
                if float(t_sims[bi]) >= merge_sim:
                    r_i = first_new + bi
            if r_i >= 0:
                rep_sums[r_i] += v
                rep_counts[r_i] += 1
            else:
                r_i = n_rep
                rep_sums[r_i] = v
                rep_vecs[r_i] = v
                rep_counts[r_i] = 1
                n_rep += 1
            assign[start + off] = r_i
        # Obnovit normalizované centroidy zástupců, které se v bloku změnily
        touched = np.unique(assign[start:end])
        touched = touched[rep_counts[touched] > 1]
        if touched.size:
            rep_vecs[touched] = l2_normalize(rep_sums[touched]).astype(np.float32)

    rep_mat_final = rep_vecs[:n_rep]
    weights = rep_counts[:n_rep].astype(np.int32)
    rep_labels = _weighted_cosine_dbscan(
        rep_mat_final, weights, eps=eps, min_samples=min_samples, chunk_size=chunk_size
    )
    return rep_labels[assign]


EXEMPLARS_PER_PERSON = 40
EXEMPLAR_MARGIN = 0.07  # shoda s jedním vzorovým obličejem musí být o kus jistější než s průměrem
NAMED_BONUS = 0.08      # o kolik smí být „Osoba #N“ podobnější, než přebije pojmenovanou osobu


class _PersonMatcher:
    """Přiřazení obličeje k osobě: průměr všech jejích obličejů, u pojmenovaných i nejpodobnější vzorový obličej."""

    def __init__(self) -> None:
        self.pids: List[int] = []
        self.named: np.ndarray = np.zeros(0, dtype=bool)
        self.centroids: Optional[np.ndarray] = None
        self.exemplars: Optional[np.ndarray] = None
        self.ex_owner: np.ndarray = np.zeros(0, dtype=np.int64)  # sloupec osoby pro každý vzorový obličej

    @property
    def ready(self) -> bool:
        return self.centroids is not None and len(self.pids) > 0

    @classmethod
    def build(cls, conn: Any, face_store: VectorStore, named_only: bool = False) -> "_PersonMatcher":
        """
        Počítá i se skrytými osobami: nové fotky skrytého člověka patří k němu, jinak by se po každé indexaci
        znovu objevil jako „Osoba #N“.
        """
        m = cls()
        sql = "SELECT id, is_named FROM persons" + (" WHERE is_named = 1" if named_only else "")
        cents, named, ex_parts, ex_owner = [], [], [], []
        for pr in conn.execute(sql).fetchall():
            pid = int(pr["id"])
            f_rows = conn.execute(
                "SELECT embedding_idx, media_id FROM faces WHERE person_id = ? AND not_face = 0 ORDER BY det_score DESC", (pid,)
            ).fetchall()
            # Vzory z co nejvíc různých souborů: 40 nejostřejších snímků bývá z jednoho videa a nic nového neřekne
            seen: set = set()
            first, rest = [], []
            for r in f_rows:
                (rest if r["media_id"] in seen else first).append(r)
                seen.add(r["media_id"])
            f_rows = first + rest
            if not f_rows:
                continue
            vecs = face_store.get_vectors([int(r["embedding_idx"]) for r in f_rows])
            if vecs.shape[0] == 0:
                continue
            col = len(m.pids)
            m.pids.append(pid)
            named.append(bool(pr["is_named"]))
            cents.append(l2_normalize(vecs.mean(axis=0)))
            if pr["is_named"]:
                ex = vecs[:EXEMPLARS_PER_PERSON]
                ex_parts.append(ex)
                ex_owner.extend([col] * ex.shape[0])
        if cents:
            m.centroids = np.vstack(cents).astype(np.float32)
            m.named = np.array(named, dtype=bool)
            if ex_parts:
                m.exemplars = np.vstack(ex_parts).astype(np.float32)
                m.ex_owner = np.array(ex_owner, dtype=np.int64)
        return m

    def scores(self, vecs: np.ndarray) -> np.ndarray:
        assert self.centroids is not None
        sims = vecs @ self.centroids.T  # (N, P)
        if self.exemplars is not None and self.exemplars.shape[0]:
            ex = vecs @ self.exemplars.T  # (N, E)
            # Vzorové obličeje jsou seřazené po osobách → maximum každého úseku = nejlepší vzor dané osoby
            starts = np.flatnonzero(np.r_[True, self.ex_owner[1:] != self.ex_owner[:-1]])
            best = np.maximum.reduceat(ex, starts, axis=1)  # (N, osoby se vzory)
            cols = self.ex_owner[starts]
            sims[:, cols] = np.maximum(sims[:, cols], best - EXEMPLAR_MARGIN)
        return sims

    def choose(
        self,
        vecs: np.ndarray,
        rejected: Sequence[Optional[set]],
        thresh: float,
        images: Optional[Sequence[Any]] = None,
        taken: Optional[Dict[Any, set]] = None,
    ) -> List[Optional[int]]:
        """
        Osoba pro každý obličej, nebo ``None``. ``images`` = ze které fotky / okamžiku videa obličej je: jeden člověk
        tam může být jen jednou, takže si ho vezme nejpodobnější obličej (sourozenci na jedné fotce). ``taken`` =
        kdo už na snímku přiřazený je; doplňuje se.
        """
        sims = self.scores(vecs)
        out: List[Optional[int]] = [None] * sims.shape[0]
        taken = taken if taken is not None else {}
        # Pojmenovaná osoba má přednost před „Osoba #N“, ale ne když je druhá podobná výrazně víc
        rank = sims + NAMED_BONUS * self.named[None, :]
        rows, cols = np.nonzero(sims >= thresh)
        for k in np.argsort(-rank[rows, cols], kind="stable").tolist():
            i, pid = int(rows[k]), self.pids[int(cols[k])]
            if out[i] is not None or pid in (rejected[i] or ()):
                continue
            if images is not None:
                used = taken.setdefault(images[i], set())
                if pid in used:
                    continue
                used.add(pid)
            out[i] = pid
        return out


def _image_key(row: Any) -> Tuple[int, Optional[float]]:
    return int(row["media_id"]), (round(float(row["timestamp_sec"]), 3) if row["timestamp_sec"] is not None else None)


def _taken_persons(conn: Any, rows: Sequence[Any]) -> Dict[Any, set]:
    """Kdo už je na daných snímcích přiřazený (ručně nebo dřív)."""
    out: Dict[Any, set] = {}
    ids = sorted({int(r["media_id"]) for r in rows})
    for i in range(0, len(ids), 900):
        sub = ids[i : i + 900]
        ph = ",".join("?" for _ in sub)
        for r in conn.execute(
            f"SELECT media_id, timestamp_sec, person_id FROM faces WHERE person_id IS NOT NULL AND media_id IN ({ph})", sub
        ).fetchall():
            out.setdefault(_image_key(r), set()).add(int(r["person_id"]))
    return out


def assign_new_faces_to_named(
    db: FindexDB,
    face_store: VectorStore,
    config: FindexConfig,
    min_face_id: int = 0,
    interactive_gate: Optional[Any] = None,
) -> int:
    """
    Rychlé přiřazení právě zaindexovaných obličejů k POJMENOVANÝM osobám (běží i během indexace),
    takže nové fotky známých lidí jdou hledat hned — bez čekání na celé shlukování na konci.
    """
    conn = db._get_conn()
    matcher = _PersonMatcher.build(conn, face_store, named_only=True)
    if not matcher.ready:
        return 0
    rows = conn.execute(
        "SELECT id, media_id, timestamp_sec, embedding_idx FROM faces "
        "WHERE person_id IS NULL AND not_face = 0 AND id > ? ORDER BY id",
        (int(min_face_id),),
    ).fetchall()
    if not rows:
        return 0
    rejected: Dict[int, set] = {}
    for r_fid, r_pid in conn.execute("SELECT face_id, person_id FROM face_rejections").fetchall():
        rejected.setdefault(int(r_fid), set()).add(int(r_pid))
    updates: List[Tuple[int, int]] = []
    media: set = set()
    thresh = float(config.face_assign_named_threshold)
    taken = _taken_persons(conn, rows)
    for start in range(0, len(rows), 4096):
        if interactive_gate is not None:
            interactive_gate.yield_if_interactive(max_wait=0.5)
        sub = rows[start : start + 4096]
        vecs = face_store.get_vectors([int(r["embedding_idx"]) for r in sub])
        for r, pid in zip(sub, matcher.choose(
            vecs, [rejected.get(int(r["id"])) for r in sub], thresh, images=[_image_key(r) for r in sub], taken=taken
        )):
            if pid is not None:
                updates.append((pid, int(r["id"])))
                media.add(int(r["media_id"]))
    if updates:
        # Zapisovat po menších dávkách, ať zámek databáze neblokuje klikání v UI
        for start in range(0, len(updates), 500):
            if interactive_gate is not None:
                interactive_gate.yield_if_interactive(max_wait=0.5)
            with db.transaction() as tx:
                tx.executemany("UPDATE faces SET person_id = ? WHERE id = ? AND person_id IS NULL", updates[start : start + 500])
        media_list = sorted(media)
        for start in range(0, len(media_list), 200):
            if interactive_gate is not None:
                interactive_gate.yield_if_interactive(max_wait=0.5)
            db.sync_fts_for_media_ids(media_list[start : start + 200])
    return len(updates)


def cluster_faces(
    db: FindexDB,
    face_store: VectorStore,
    config: FindexConfig,
    eps: Optional[float] = None,
    min_samples: Optional[int] = None,
    reset_unnamed: bool = False,
    reset_all: bool = False,
    interactive_gate: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Shlukuje 512D embeddingy obličejů do skupin osob (``Osoba #1``, ``Osoba #2``, ...).
    - Standardně zachovává pojmenované osoby a přiřazuje k nim nové podobné obličeje.
    - Nové neshluknuté obličeje rozdělí paměťově úsporným kosinovým DBSCANem.
    - Po skončení automaticky aktualizuje SQLite FTS5 index pro dotčená média.
    """
    # Nejdřív schovat podezřelé „obličeje“ (naučeno z ručních oprav), ať se nepřidají k osobám
    try:
        from findex import face_quality

        face_quality.retrain_and_flag(db, face_store)
    except Exception:  # noqa: BLE001
        logger.debug("Učení „není obličej“ před shlukováním selhalo", exc_info=True)

    eps_val = float(eps if eps is not None else config.face_cluster_eps)
    min_samp = max(1, int(min_samples if min_samples is not None else config.face_cluster_min_samples))
    assign_thresh = float(config.face_assign_named_threshold)

    affected_media_ids: set[int] = set()
    assigned_to_existing = 0
    new_persons_created = 0
    clustered_new_faces = 0
    noise_faces = 0

    if reset_all or reset_unnamed:
        with db.transaction() as tx:
            if reset_all:
                tx.execute("UPDATE faces SET person_id = NULL")
                tx.execute("DELETE FROM persons")
            elif reset_unnamed:
                unnamed_ids = [
                    int(r["id"])
                    for r in tx.execute("SELECT id FROM persons WHERE is_named = 0 AND is_hidden = 0").fetchall()
                ]
                for start in range(0, len(unnamed_ids), 500):
                    chunk = unnamed_ids[start : start + 500]
                    ph = ",".join("?" for _ in chunk)
                    tx.execute(f"UPDATE faces SET person_id = NULL WHERE person_id IN ({ph})", tuple(chunk))
                    tx.execute(f"DELETE FROM persons WHERE id IN ({ph})", tuple(chunk))

    # Čtení, přiřazení i náročný DBSCAN probíhají MIMO zápisovou transakci DB, takže UI může dál ukládat změny
    conn = db._get_conn()
    # 1. Centroidy existujících osob + u pojmenovaných i vzorové obličeje (jeden člověk s brýlemi / bez,
    #    dítě / dospělý — samotný průměr by ho někdy minul)
    matcher = _PersonMatcher.build(conn, face_store)

    # Načíst všechny nepřiřazené obličeje
    unassigned_rows = conn.execute(
        """
        SELECT id, media_id, timestamp_sec, det_score, embedding_idx
        FROM faces
        WHERE person_id IS NULL AND not_face = 0
        ORDER BY id ASC
        """
    ).fetchall()

    if not unassigned_rows:
        total_persons = int(conn.execute("SELECT COUNT(*) FROM persons WHERE is_hidden = 0").fetchone()[0])
        return {
            "assigned_to_existing": 0,
            "new_persons": 0,
            "clustered_faces": 0,
            "noise_faces": 0,
            "total_persons": total_persons,
        }

    unassigned_emb_idx = [int(r["embedding_idx"]) for r in unassigned_rows]
    unassigned_vecs = face_store.get_vectors(unassigned_emb_idx)

    remaining_rows: List[Any] = []
    remaining_vecs_list: List[np.ndarray] = []

    # Načíst ruční zamítnutí (uživatel označil, že na daném obličeji daná osoba NENÍ)
    rejected_by_face: Dict[int, set[int]] = {}
    try:
        for r_fid, r_pid in conn.execute("SELECT face_id, person_id FROM face_rejections").fetchall():
            rejected_by_face.setdefault(int(r_fid), set()).add(int(r_pid))
    except Exception:
        pass

    # Fáze A: Přiřazení k již existujícím osobám (pojmenované mají přednost, ruční zamítnutí platí)
    existing_updates: List[Tuple[int, int]] = []
    if matcher.ready and unassigned_vecs.shape[0] > 0:
        taken = _taken_persons(conn, unassigned_rows)
        for start in range(0, unassigned_vecs.shape[0], 4096):
            if interactive_gate is not None:
                interactive_gate.yield_if_interactive(max_wait=0.5)
            sub_vecs = unassigned_vecs[start : start + 4096]
            sub_rows = unassigned_rows[start : start + 4096]
            chosen = matcher.choose(
                sub_vecs, [rejected_by_face.get(int(r["id"])) for r in sub_rows], assign_thresh,
                images=[_image_key(r) for r in sub_rows], taken=taken,
            )
            for off, (row, pid) in enumerate(zip(sub_rows, chosen)):
                if pid is not None:
                    existing_updates.append((pid, int(row["id"])))
                    affected_media_ids.add(int(row["media_id"]))
                    assigned_to_existing += 1
                else:
                    remaining_rows.append(row)
                    remaining_vecs_list.append(sub_vecs[off])
    else:
        remaining_rows = list(unassigned_rows)
        remaining_vecs_list = [unassigned_vecs[i] for i in range(unassigned_vecs.shape[0])]

    # Fáze B: Kosinový DBSCAN nad zbývajícími nepřiřazenými obličeji (čistý CPU/RAM výpočet bez DB zámku)
    clusters: Dict[int, List[Any]] = {}
    if remaining_rows:
        if interactive_gate is not None:
            interactive_gate.yield_if_interactive(max_wait=0.5)
        rem_mat = np.vstack(remaining_vecs_list).astype(np.float32)
        labels = _chunked_cosine_dbscan(rem_mat, eps=eps_val, min_samples=min_samp)

        for row, lbl in zip(remaining_rows, labels):
            lbl_i = int(lbl)
            if lbl_i < 0:
                noise_faces += 1
                continue
            clusters.setdefault(lbl_i, []).append(row)

    # Zápis výsledků do databáze v krátké transakci
    if existing_updates or clusters:
        if interactive_gate is not None:
            interactive_gate.yield_if_interactive(max_wait=0.5)
        with db.transaction() as tx:
            if existing_updates:
                tx.executemany("UPDATE faces SET person_id = ? WHERE id = ? AND person_id IS NULL", existing_updates)

            if clusters:
                # Zjistit nejvyšší existující číslo "Osoba #N"
                existing_names = [
                    str(r["name"]) for r in tx.execute("SELECT name FROM persons").fetchall()
                ]
                next_num = 1
                for nm in existing_names:
                    if nm.startswith("Osoba #"):
                        tail = nm[len("Osoba #") :].strip()
                        if tail.isdigit():
                            next_num = max(next_num, int(tail) + 1)

                # Seřadit nové shluky od největších po nejmenší
                now_iso = utc_now_iso()
                for _, member_rows in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True):
                    best_face = max(member_rows, key=lambda r: float(r["det_score"]))
                    person_name = f"Osoba #{next_num}"
                    next_num += 1
                    cur = tx.execute(
                        """
                        INSERT INTO persons (name, is_named, is_hidden, cover_face_id, created_at, updated_at)
                        VALUES (?, 0, 0, ?, ?, ?)
                        """,
                        (person_name, int(best_face["id"]), now_iso, now_iso),
                    )
                    new_pid = int(cur.lastrowid)
                    new_persons_created += 1

                    face_updates = [(new_pid, int(r["id"])) for r in member_rows]
                    tx.executemany("UPDATE faces SET person_id = ? WHERE id = ?", face_updates)
                    for r in member_rows:
                        affected_media_ids.add(int(r["media_id"]))
                    clustered_new_faces += len(member_rows)

    if affected_media_ids:
        media_list = sorted(affected_media_ids)
        for start in range(0, len(media_list), 200):
            if interactive_gate is not None:
                interactive_gate.yield_if_interactive(max_wait=0.5)
            db.sync_fts_for_media_ids(media_list[start : start + 200])

    total_persons = int(conn.execute("SELECT COUNT(*) FROM persons WHERE is_hidden = 0").fetchone()[0])

    return {
        "assigned_to_existing": assigned_to_existing,
        "new_persons": new_persons_created,
        "clustered_faces": clustered_new_faces,
        "noise_faces": noise_faces,
        "total_persons": total_persons,
    }


def suggest_person_merges(
    db: FindexDB,
    face_store: VectorStore,
    min_similarity: float = 0.42,
    limit: int = 24,
    for_person_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Najde dvojice shluků osob s podobným centroidem 512D embeddingů, které mohou být tentýž člověk
    (těsně pod prahem automatického DBSCAN shlukování).
    - Při ``for_person_id=None`` vrací nejpravděpodobnější dvojice ke sloučení (``similarity >= min_similarity``).
    - Při zadaném ``for_person_id`` vrací ostatní osoby seřazené podle vizuální podobnosti k této osobě.
    """
    persons = db.list_persons(include_hidden=False)
    if len(persons) < 2 or face_store.count <= 0:
        return []

    person_by_id: Dict[int, Dict[str, Any]] = {int(p["id"]): p for p in persons}
    conn = db._get_conn()
    rows = conn.execute(
        """
        SELECT f.person_id, f.embedding_idx
        FROM faces f
        JOIN persons p ON p.id = f.person_id
        WHERE p.is_hidden = 0
        """
    ).fetchall()

    emb_by_person: Dict[int, List[int]] = {}
    max_idx = face_store.count
    for r in rows:
        pid = int(r["person_id"])
        eidx = int(r["embedding_idx"])
        if pid in person_by_id and 0 <= eidx < max_idx:
            emb_by_person.setdefault(pid, []).append(eidx)

    centroid_pids: List[int] = []
    centroid_vecs: List[np.ndarray] = []
    for p in persons:
        pid = int(p["id"])
        idxs = emb_by_person.get(pid)
        if not idxs:
            continue
        vecs = face_store.get_vectors(idxs)
        if vecs.shape[0] == 0:
            continue
        centroid_pids.append(pid)
        centroid_vecs.append(l2_normalize(vecs.mean(axis=0)).astype(np.float32))

    if len(centroid_pids) < 2:
        return []

    mat = np.vstack(centroid_vecs).astype(np.float32)

    def _brief(pid: int) -> Dict[str, Any]:
        p = person_by_id[pid]
        return {
            "id": pid,
            "name": p["name"],
            "is_named": bool(p["is_named"]),
            "cover_crop": p.get("cover_crop"),
            "photo_count": int(p.get("photo_count", 0)),
            "video_count": int(p.get("video_count", 0)),
            "media_count": int(p.get("media_count", 0)),
        }

    if for_person_id is not None:
        if for_person_id not in centroid_pids:
            return []
        src_pos = centroid_pids.index(for_person_id)
        sims = mat @ mat[src_pos]
        candidates: List[Dict[str, Any]] = []
        for idx, pid in enumerate(centroid_pids):
            if pid == for_person_id:
                continue
            sim_val = float(sims[idx])
            candidates.append(
                {
                    "person": _brief(pid),
                    "similarity": round(max(0.0, min(1.0, sim_val)), 4),
                }
            )
        candidates.sort(key=lambda c: c["similarity"], reverse=True)
        return candidates[: max(1, int(limit))]

    sim_mat = mat @ mat.T
    pairs: List[Tuple[float, int, int]] = []
    for i, j in np.argwhere(np.triu(sim_mat >= float(min_similarity), k=1)):
        pairs.append((float(sim_mat[i, j]), centroid_pids[i], centroid_pids[j]))

    pairs.sort(key=lambda t: t[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for sv, pid_a, pid_b in pairs[: max(1, int(limit))]:
        pa = person_by_id[pid_a]
        pb = person_by_id[pid_b]
        rank_a = (1 if pa["is_named"] else 0, int(pa.get("media_count", 0)))
        rank_b = (1 if pb["is_named"] else 0, int(pb.get("media_count", 0)))
        target_id, source_id = (pid_a, pid_b) if rank_a >= rank_b else (pid_b, pid_a)
        out.append(
            {
                "target": _brief(target_id),
                "source": _brief(source_id),
                "similarity": round(max(0.0, min(1.0, sv)), 4),
            }
        )
    return out
