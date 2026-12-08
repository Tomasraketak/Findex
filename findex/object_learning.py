"""
Učení vlastních předmětů z příkladů a z odpovědí uživatele.

Čistě numerická část (bez databáze a bez GPU), aby šla samostatně testovat:

* ``augment_positive_crops`` — z jednoho označení udělá víc pohledů (okraje, zrcadlení,
  pootočení, jiné světlo, menší/vzdálenější předmět), takže už první příklad pokryje víc situací.
* ``Probe`` — naučený lineární klasifikátor (logistická regrese) pro každý předmět zvlášť.
  Pozitiva: označení a potvrzené nálezy. Negativa: odmítnuté nálezy (váží víc) a náhodné
  výřezy z archivu (pozadí). Naučí se, *čím* se předmět liší od toho, s čím se plete.
* ``fuse_scores`` — kombinuje podobnost k nejbližšímu příkladu (funguje i s jedním příkladem)
  s klasifikátorem (čím víc odpovědí, tím víc se mu věří).
* ``cross_validated_scores`` + ``calibrate_thresholds`` — prahy se nastaví podle toho, jak
  vycházejí potvrzené a odmítnuté nálezy, když je model při učení neviděl (křížová validace).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

SENS_RANGE = (-2, 2)


# ==============================================================================
# Augmentace
# ==============================================================================


def augment_positive_crops(base: Image.Image) -> List[Image.Image]:
    """Další pohledy na čtvercový výřez předmětu (vstup už má velikost pro enkodér)."""
    size = base.size
    out: List[Image.Image] = [ImageOps.mirror(base)]
    for angle in (12, -12):
        rot = base.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=_edge_color(base))
        out.append(rot)
    # jiné světlo / barvy (jiný fotoaparát, večer, stín)
    out.append(ImageEnhance.Contrast(ImageEnhance.Brightness(base).enhance(0.72)).enhance(1.2))
    out.append(ImageEnhance.Color(ImageEnhance.Brightness(base).enhance(1.25)).enhance(0.7))
    # malý a rozmazaný předmět (daleko od fotoaparátu, video v nízkém rozlišení)
    small = base.resize((max(8, size[0] // 4), max(8, size[1] // 4)), Image.Resampling.BILINEAR)
    out.append(small.resize(size, Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(0.6)))
    return out


def _edge_color(img: Image.Image) -> Tuple[int, ...]:
    arr = np.asarray(img.convert("RGB"))
    edge = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


# ==============================================================================
# Klasifikátor
# ==============================================================================


@dataclass
class Probe:
    w: np.ndarray
    b: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        z = X.astype(np.float32) @ self.w + self.b
        return (1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))).astype(np.float32)


def train_probe(
    pos: np.ndarray,
    neg: Optional[np.ndarray],
    background: Optional[np.ndarray],
    C: float = 1.0,
    explicit_neg_share: float = 0.6,
) -> Optional[Probe]:
    """
    Logistická regrese: pozitiva vs. (odmítnuté + pozadí). Váhy tříd jsou vyrovnané,
    odmítnuté nálezy dostanou větší díl váhy negativ než náhodné pozadí.
    """
    if pos is None or pos.shape[0] < 2:
        return None
    neg_parts: List[Tuple[np.ndarray, float]] = []
    has_neg = neg is not None and neg.shape[0] > 0
    has_bg = background is not None and background.shape[0] > 0
    if not has_neg and not has_bg:
        return None
    if has_neg and has_bg:
        neg_parts = [(neg, explicit_neg_share), (background, 1.0 - explicit_neg_share)]  # type: ignore[list-item]
    elif has_neg:
        neg_parts = [(neg, 1.0)]  # type: ignore[list-item]
    else:
        neg_parts = [(background, 1.0)]  # type: ignore[list-item]
    X = np.vstack([pos] + [p for p, _ in neg_parts]).astype(np.float32)
    # Standardizace podle pozadí (a všech dat): i rozměry s malým rozptylem, ve kterých se
    # předmět liší od podobné věci, dostanou šanci — L2 regularizace je jinak potlačí.
    ref = background if has_bg and background.shape[0] >= 50 else X  # type: ignore[union-attr]
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0) + 0.25 * float(ref.std(axis=0).mean()) + 1e-6
    y = np.concatenate([np.ones(pos.shape[0])] + [np.zeros(p.shape[0]) for p, _ in neg_parts])
    n = X.shape[0]
    # průměrná váha 1 (aby C mělo obvyklý význam), polovina na pozitiva, polovina na negativa
    sw = np.concatenate(
        [np.full(pos.shape[0], 0.5 * n / pos.shape[0])]
        + [np.full(p.shape[0], 0.5 * n * share / p.shape[0]) for p, share in neg_parts]
    )
    Z = (X - mu) / sd
    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs")
        clf.fit(Z, y, sample_weight=sw)
        w, b = clf.coef_[0].astype(np.float64), float(clf.intercept_[0])
    except Exception:
        pr = _train_probe_numpy(Z, y, sw, C)
        w, b = pr.w.astype(np.float64), pr.b
    # zpět do původních souřadnic: w·(x−μ)/σ + b = (w/σ)·x + (b − Σ wμ/σ)
    w_x = w / sd
    return Probe(w=w_x.astype(np.float32), b=float(b - np.sum(w_x * mu)))


def _train_probe_numpy(X: np.ndarray, y: np.ndarray, sw: np.ndarray, C: float, iters: int = 400) -> Probe:
    """Záloha bez scikit-learn: gradientní sestup s L2 regularizací."""
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    lr = 0.5
    lam = 1.0 / (C * X.shape[0])
    for _ in range(iters):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = sw * (p - y) / X.shape[0]
        w -= lr * (X.T @ g + lam * w)
        b -= lr * float(g.sum())
    return Probe(w=w.astype(np.float32), b=float(b))


def classifier_weight(n_pos_groups: int, n_neg_groups: int) -> float:
    """
    Kolik se věří klasifikátoru oproti podobnosti k nejbližšímu příkladu.
    Bez odmítnutých míst se klasifikátor naučí jen „předmět vs. pozadí“ — to umí k-NN sám
    a podobné věci by naopak přiblížil k předmětu. Zapíná se až s první odpovědí „Ne“.
    """
    if n_neg_groups < 1 or n_pos_groups < 1:
        return 0.0
    return float(min(0.65, 0.3 + 0.035 * (n_pos_groups + n_neg_groups)))


def knn_scores(V: np.ndarray, pos: np.ndarray, neg: Optional[np.ndarray]) -> np.ndarray:
    """Podobnost k nejbližšímu pozitivnímu příkladu, penalizace za blízkost k negativnímu."""
    if V.shape[0] == 0 or pos.shape[0] == 0:
        return np.full((V.shape[0],), -2.0, dtype=np.float32)
    sp = (V @ pos.T).max(axis=1)
    if neg is not None and neg.shape[0] > 0:
        sn = (V @ neg.T).max(axis=1)
        sp = sp - 1.5 * np.maximum(0.0, sn - sp + 0.02)
    return sp.astype(np.float32)


PENALTY_SCALE = 0.35


def fuse_scores(knn: np.ndarray, prob: Optional[np.ndarray], beta: float) -> np.ndarray:
    """
    Klasifikátor smí skóre jen *snížit* — u míst, o kterých si myslí, že to předmět není
    (naučil se to z odmítnutých nálezů). Skóre tak zůstává na stupnici podobnosti, prahy
    odvozené z pozadí platí dál a učení nikdy nepřidá omyly, jen je ubírá.
    """
    if prob is None or beta <= 0:
        return knn.astype(np.float32)
    out = knn - beta * PENALTY_SCALE * (1.0 - prob)
    out[knn <= -1.5] = -2.0  # „cizí“ řádky (jemné výřezy jiného předmětu) zůstávají mimo
    return out.astype(np.float32)


# ==============================================================================
# Křížová validace a kalibrace prahů z odpovědí uživatele
# ==============================================================================


@dataclass
class Group:
    """Jeden příklad (jedno označení / jedna odpověď) = několik vektorů téhož místa."""

    unit: str
    label: int  # 1 = je to předmět, 0 = není
    vecs: np.ndarray


def cross_validated_scores(
    groups: Sequence[Group],
    background: Optional[np.ndarray],
    folds: int = 4,
) -> Tuple[List[float], List[float]]:
    """
    Skóre potvrzených a odmítnutých míst, když model při učení dané místo neviděl.
    Místa se dělí podle jednotky (fotky/scény), aby se do testu nedostalo nic z tréninku.
    """
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    units = sorted({g.unit for g in groups})
    if len(units) < 3:
        return pos_scores, neg_scores
    folds = max(2, min(folds, len(units)))
    fold_of = {u: i % folds for i, u in enumerate(units)}
    for f in range(folds):
        train = [g for g in groups if fold_of[g.unit] != f]
        test = [g for g in groups if fold_of[g.unit] == f]
        tp = [g.vecs for g in train if g.label == 1]
        tn = [g.vecs for g in train if g.label == 0]
        if not tp or not test:
            continue
        pos = np.vstack(tp)
        neg = np.vstack(tn) if tn else None
        n_pg, n_ng = len(tp), len(tn)
        probe = train_probe(pos, neg, background)
        beta = classifier_weight(n_pg, n_ng)
        for g in test:
            k = knn_scores(g.vecs, pos, neg)
            p = probe.predict(g.vecs) if probe is not None else None
            s = float(fuse_scores(k, p, beta).max())
            (pos_scores if g.label == 1 else neg_scores).append(s)
    return pos_scores, neg_scores


def auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> Optional[float]:
    """Pravděpodobnost, že náhodné potvrzené místo má vyšší skóre než náhodné odmítnuté."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return None
    p = np.asarray(pos_scores)[:, None]
    n = np.asarray(neg_scores)[None, :]
    return float(np.mean((p > n) + 0.5 * (p == n)))


def calibrate_thresholds(
    stat_auto: float,
    stat_review: float,
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    sensitivity: int,
) -> Tuple[float, float, float]:
    """
    Posune prahy podle odpovědí: jistý nález má být nad většinou odmítnutých míst,
    návrh ke kontrole má zachytit skoro všechna potvrzená místa.
    Vrací (práh_jistý, práh_ke_kontrole, váha_kalibrace).
    """
    sens = max(SENS_RANGE[0], min(SENS_RANGE[1], int(sensitivity)))
    n_p, n_n = len(pos_scores), len(neg_scores)
    if n_p < 2 or n_n < 2:
        return stat_auto, stat_review, 0.0
    ps = np.sort(np.asarray(pos_scores, dtype=np.float64))
    ns = np.sort(np.asarray(neg_scores, dtype=np.float64))
    # kolik potvrzených má zůstat aspoň v návrzích (přísnější = méně)
    keep = {-2: 0.7, -1: 0.8, 0: 0.9, 1: 0.95, 2: 1.0}[sens]
    review_cal = float(np.quantile(ps, 1.0 - keep)) - 0.01
    # jistý nález: nad (téměř) všemi odmítnutými
    q_neg = {-2: 1.0, -1: 1.0, 0: 0.95, 1: 0.9, 2: 0.8}[sens]
    margin = {-2: 0.03, -1: 0.015, 0: 0.01, 1: 0.005, 2: 0.0}[sens]
    auto_cal = float(np.quantile(ns, q_neg)) + margin
    # když se potvrzená a odmítnutá dobře oddělují, jistý práh nemusí být nad mediánem potvrzených
    separation = auc(ps, ns) or 0.0
    if separation >= 0.97:
        auto_cal = min(auto_cal, float(np.quantile(ps, 0.75)))
    w = float(min(0.85, (min(n_p, n_n) + 0.5 * max(n_p, n_n)) / 12.0))
    t_auto = (1.0 - w) * stat_auto + w * auto_cal
    t_review = (1.0 - w) * stat_review + w * review_cal
    t_review = min(t_review, t_auto - 0.005)
    return round(t_auto, 4), round(t_review, 4), round(w, 3)


def describe_learning(info: Dict[str, Any]) -> str:
    """Lidsky čitelný stav učení pro UI."""
    parts = []
    if info.get("features"):
        parts.append(str(info["features"]))
    if info.get("classifier"):
        parts.append("naučený klasifikátor")
    a = info.get("auc")
    if a is not None:
        parts.append(f"rozlišuje {int(round(100 * a))} %")
    return " · ".join(parts)

