"""Dependency-free gradient-boosted stumps (numpy only).

Why this exists: the training pipeline must be runnable on the machine that runs
the recorder. `lightgbm` pulls scipy (~40 MB) and there is no wheel for the local
interpreter; a 1.5k-row per-symbol dataset does not need it anyway.

This is the same algorithm family — binary log-loss gradient boosting over
axis-aligned splits — with depth-1 trees (stumps), quantile thresholds, shrinkage,
and early stopping on an out-of-time holdout.  Swap in LightGBM
(`trainer.py --backend lightgbm`) once a symbol has tens of thousands of rows;
both backends export the same JSON schema consumed by `run_mm.py`.

Artifact JSON:
  {"kind":"gbdt-stumps","f0":float,"features":[...],"trees":[{"f":i,"thr":x,
   "l":float,"r":float}, ...],"meta":{"k_bps":..,"horizon_s":..,...}}
"""

from __future__ import annotations

import json
import math

import numpy as np

EPS = 1e-9


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class StumpBooster:
    def __init__(self, n_rounds: int = 300, lr: float = 0.08, n_bins: int = 32,
                 min_leaf: int = 25, l2: float = 1.0, patience: int = 40):
        self.n_rounds = n_rounds
        self.lr = lr
        self.n_bins = n_bins
        self.min_leaf = min_leaf
        self.l2 = l2
        self.patience = patience
        self.f0 = 0.0
        self.trees: list[dict] = []
        self.features: list[str] = []
        self.thresholds: list[np.ndarray] = []

    # ---- fit -----------------------------------------------------------
    def _make_thresholds(self, X: np.ndarray) -> list[np.ndarray]:
        out = []
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                out.append(np.array([], dtype=float))
                continue
            qs = np.quantile(col, np.linspace(0, 1, self.n_bins + 2)[1:-1])
            out.append(np.unique(qs))
        return out

    @staticmethod
    def _best_stump(x: np.ndarray, g: np.ndarray, h: np.ndarray,
                    thrs: np.ndarray, min_leaf: int, l2: float) -> tuple[float, float, float]:
        best = (-1.0, 0.0, 0.0, 0.0)  # gain, thr, left, right
        for t in thrs:
            left = x <= t
            nl = int(left.sum())
            if nl < min_leaf or len(x) - nl < min_leaf:
                continue
            gl, hl = g[left].sum(), h[left].sum()
            gr, hr = g[~left].sum(), h[~left].sum()
            gain = (gl * gl) / (hl + l2) + (gr * gr) / (hr + l2)
            if gain > best[0]:
                best = (gain, float(t), float(-gl / (hl + l2)), float(-gr / (hr + l2)))
        return best

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None, features: list[str] | None = None) -> "StumpBooster":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.features = features or [f"f{i}" for i in range(X.shape[1])]
        prior = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
        self.f0 = math.log(prior / (1 - prior))
        self.thresholds = self._make_thresholds(X)
        F = np.full(len(y), self.f0)
        Fv = np.full(len(y_val), self.f0) if y_val is not None else None
        best_auc, best_round = -1.0, 0
        best_trees: list[dict] = []

        for m in range(self.n_rounds):
            p = _sigmoid(F)
            g = p - y
            h = np.maximum(p * (1 - p), 1e-6)
            best = (-1.0, 0, 0.0, 0.0, 0.0)
            for j, thrs in enumerate(self.thresholds):
                if len(thrs) == 0:
                    continue
                gain, thr, left_v, right_v = self._best_stump(X[:, j], g, h, thrs, self.min_leaf, self.l2)
                if gain > best[0]:
                    best = (gain, j, thr, left_v, right_v)
            if best[0] <= 0:
                break
            _, j, thr, left_v, right_v = best
            self.trees.append({"f": int(j), "thr": thr, "l": left_v * self.lr, "r": right_v * self.lr})
            F += np.where(X[:, j] <= thr, left_v * self.lr, right_v * self.lr)
            if X_val is not None and len(self.trees) >= 20:
                Fv += np.where(X_val[:, j] <= thr, left_v * self.lr, right_v * self.lr)
                if m % 5 == 0:
                    a = _auc(y_val, _sigmoid(Fv))
                    if a > best_auc + 1e-4:
                        best_auc, best_round, best_trees = a, len(self.trees), list(self.trees)
                    elif len(self.trees) - best_round >= self.patience:
                        break
        if best_trees and best_auc > 0:
            self.trees = best_trees
        return self

    # ---- predict -------------------------------------------------------
    def decision(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.full(len(X), self.f0)
        for t in self.trees:
            out += np.where(X[:, t["f"]] <= t["thr"], t["l"], t["r"])
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.decision(X))

    # ---- io ------------------------------------------------------------
    def to_dict(self, meta: dict | None = None) -> dict:
        return {"kind": "gbdt-stumps", "f0": self.f0, "features": self.features,
                "trees": self.trees, "meta": meta or {}}

    def save(self, path: str, meta: dict | None = None) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(meta), fh, indent=1)

    @classmethod
    def load(cls, path: str) -> "StumpBooster":
        blob = json.load(open(path, encoding="utf-8"))
        m = cls()
        m.f0 = blob["f0"]
        m.trees = blob["trees"]
        m.features = blob.get("features", [])
        m.n_rounds = len(m.trees)
        return m


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    npos = int(y.sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    # average ties
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n = 3000
    X = rng.normal(size=(n, 4))
    logit = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * X[:, 0] * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    cut = int(n * 0.7)
    b = StumpBooster(n_rounds=200).fit(X[:cut], y[:cut], X[cut:], y[cut:], ["a", "b", "c", "d"])
    p = b.predict_proba(X[cut:])
    print(f"trees={len(b.trees)} auc={_auc(y[cut:], p):.4f} base={y[cut:].mean():.3f}")
