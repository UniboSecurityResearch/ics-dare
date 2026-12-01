# Ported from ipal_ids_framework (github.com/ipal-ids/ipal_ids_framework, commit 0d71866), MIT licence, Copyright (c) 2021 FKIE-CAD; see baselines/LICENSE-ipal_ids_framework. Changes: baselines/README.md.
"""IsolationForest (ids/classifier/IsolationForest.py of IPAL).

IPAL's description: "Isolation forest classifier."

Training: scikit-learn's IsolationForest with IPAL's parameters, fitted on the training
rows (IPAL ignores the labels; main_train_baseline.py passes benign rows only). Note
IPAL's default ``max_features: 1``: an int, so every tree sees ONE randomly drawn feature
(scikit-learn's own default is 1.0, all features); the port keeps IPAL's value.

Detection (IPAL): alert when ``predict`` returns -1, i.e. when
score_samples(x) - offset_ < 0 (offset_ = -0.5 with contamination "auto"). One decision
per row, not per feature. Stateless: history 0.

Score: score_samples(x) / offset_ (both negative: > 1 <=> score_samples < offset_ <=>
IPAL's alert; with "auto" it is twice the anomaly score of Liu et al.), the same value in
every feature column. The fitted forest is stored in ``<prefix>.pkl`` (pickle) next to the
model .json.
"""
from __future__ import annotations

import pickle
from typing import Any, Dict, Optional

import numpy as np

from .base import Baseline, consistent


class IsolationForest(Baseline):
    kind = "ISOLATIONFOREST"
    ipal_name = "IsolationForest"
    DEFAULTS: Dict[str, Any] = {
        "n_estimators": 100,
        "max_samples": "auto",
        "contamination": "auto",
        "max_features": 1,
        "bootstrap": False,
        "random_state": None,
        "warm_start": False,
    }

    def __init__(self, **settings):
        super().__init__(**settings)
        self.forest = None
        self.offset: Optional[float] = None

    def _fit(self, x: np.ndarray) -> None:
        from sklearn.ensemble import IsolationForest as SkIsolationForest
        self.forest = SkIsolationForest(**self.settings)
        self.forest.fit(x)
        self.offset = float(self.forest.offset_)
        self.history = 0

    def _scores(self, xs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        if self.forest is None:
            raise RuntimeError("the forest is not loaded: use Baseline.load(prefix), which reads <prefix>.pkl")
        s = self.forest.score_samples(xs[rows])
        alert = (s - self.forest.offset_) < 0           # predict(x) == -1
        score = consistent(s / self.forest.offset_, alert)
        return np.repeat(score[:, None], xs.shape[1], axis=1)

    def _state(self) -> Dict[str, Any]:
        return {"offset": self.offset, "pkl": "<prefix>.pkl"}

    def _set_state(self, state: Dict[str, Any]) -> None:
        self.offset = float(state["offset"])

    def _save_files(self, path_prefix: str) -> None:
        with open(path_prefix + ".pkl", "wb") as fd:
            pickle.dump(self.forest, fd, protocol=pickle.HIGHEST_PROTOCOL)

    def _load_files(self, path_prefix: str) -> None:
        with open(path_prefix + ".pkl", "rb") as fd:
            forest = pickle.load(fd)
        if float(forest.offset_) != self.offset or forest.n_features_in_ != len(self.columns):
            raise ValueError(f"{path_prefix}.pkl does not belong to {path_prefix}.json")
        self.forest = forest
