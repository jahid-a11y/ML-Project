"""Fail-closed SHA-256 verified inference & real-time local grouped SHAP engine (STEP-038)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.data.load_dengue import get_project_root, load_raw_dengue
from src.data.make_split import load_split_indices
from src.explainability.ohe_aggregator import aggregate_shap_values
from src.models.export_frozen import FROZEN_DIR_REL, FROZEN_JOBLIB_NAME, MODEL_CARD_NAME
from src.preprocessing.schema import PREDICTOR_COLUMNS


@dataclass(frozen=True)
class PredictionResult:
    screening_score: float
    operating_threshold: float
    screening_flag: bool
    screening_label: str
    clinical_red_flags: list[str]
    base_value: float
    local_shap: dict[str, float]
    model_version: str
    tune_id: str
    artifact_sha256_short: str


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class DenguePredictor:
    """Verified frozen pipeline loader for risk screening and local SHAP explanations."""

    def __init__(
        self,
        *,
        joblib_path: Path | None = None,
        card_path: Path | None = None,
    ) -> None:
        root = get_project_root()
        self.joblib_path = Path(joblib_path) if joblib_path is not None else root / FROZEN_DIR_REL / FROZEN_JOBLIB_NAME
        self.card_path = Path(card_path) if card_path is not None else root / FROZEN_DIR_REL / MODEL_CARD_NAME

        if not self.card_path.exists():
            raise FileNotFoundError(f"Frozen model card missing: {self.card_path}")
        if not self.joblib_path.exists():
            raise FileNotFoundError(f"Frozen pipeline artifact missing: {self.joblib_path}")

        self.card: dict[str, Any] = json.loads(self.card_path.read_text(encoding="utf-8"))
        actual_sha = _sha256_bytes(self.joblib_path)
        expected_sha = str(self.card["artifact_sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"Frozen pipeline SHA-256 mismatch! Expected {expected_sha}, got {actual_sha}. Refusing tampered load."
            )

        self.pipeline = joblib.load(self.joblib_path)
        clf = self.pipeline.named_steps["clf"]
        classes = [int(c) for c in clf.classes_]
        if classes != [0, 1]:
            raise ValueError(f"Expected class order [0, 1], got {classes}")

        self.raw_columns: tuple[str, ...] = tuple(self.card["raw_feature_columns"])
        if self.raw_columns != PREDICTOR_COLUMNS:
            raise ValueError("Frozen model card feature columns deviate from canonical PREDICTOR_COLUMNS.")

        self.threshold = float(self.card["operating_threshold"])
        self.artifact_sha256 = actual_sha
        self._explainer: shap.TreeExplainer | None = None
        self._transformed_names: list[str] | None = None

    def _ensure_explainer(self) -> tuple[shap.TreeExplainer, list[str]]:
        if self._explainer is not None and self._transformed_names is not None:
            return self._explainer, self._transformed_names

        df_raw = load_raw_dengue()
        train_idx = load_split_indices()["train"]
        X_tr = df_raw.iloc[train_idx].loc[:, list(self.raw_columns)].copy()

        prep = self.pipeline[:-1]
        X_tr_t = np.asarray(prep.transform(X_tr), dtype=float)
        rng = np.random.default_rng(42)
        bg_idx = np.sort(rng.choice(len(X_tr_t), size=min(100, len(X_tr_t)), replace=False))
        X_bg = X_tr_t[bg_idx]

        self._explainer = shap.TreeExplainer(
            self.pipeline.named_steps["clf"],
            data=X_bg,
            feature_perturbation="interventional",
            model_output="probability",
        )
        self._transformed_names = list(self.pipeline.named_steps["encoder"].get_feature_names_out())
        return self._explainer, self._transformed_names

    @staticmethod
    def detect_red_flags(row_df: pd.DataFrame) -> list[str]:
        """Identify WHO-aligned clinical red flags deterministically from cleaned fields."""
        flags: list[str] = []
        row = row_df.iloc[0]
        bleed = str(row["early_bleeding"]).strip()
        ab_pain = str(row["early_abdominal_pain"]).strip()
        vomit = float(row["vomiting_per_day"])

        if bleed.startswith("Yes"):
            flags.append("Early bleeding reported (`early_bleeding = Yes`)")
        if ab_pain.startswith("Yes"):
            flags.append("Abdominal pain reported (`early_abdominal_pain = Yes`)")
        if np.isfinite(vomit) and vomit >= 3.0:
            flags.append(f"Frequent vomiting (`vomiting_per_day = {int(vomit) if vomit.is_integer() else vomit} >= 3`)")
        return flags

    def predict_proba_aligned(self, df: pd.DataFrame) -> np.ndarray:
        """Align columns by exact feature contract name and return P(Dengue Positive)."""
        aligned = df.loc[:, list(self.raw_columns)].copy()
        probs = self.pipeline.predict_proba(aligned)[:, 1]
        return np.asarray(probs, dtype=float)

    def predict_single(self, validated_row_df: pd.DataFrame, *, include_shap: bool = True) -> PredictionResult:
        """Predict screening score, flag, red flags, and local 22-predictor SHAP drivers."""
        if len(validated_row_df) != 1:
            raise ValueError(f"Expected 1 row for predict_single, got {len(validated_row_df)}")

        aligned = validated_row_df.loc[:, list(self.raw_columns)].copy()
        score = float(self.predict_proba_aligned(aligned)[0])
        flag = bool(score >= self.threshold)
        label = "Positive Screening Flag" if flag else "Negative Screening Flag"
        red_flags = self.detect_red_flags(aligned)

        base_value = 0.0
        local_shap: dict[str, float] = {}
        if include_shap:
            explainer, tnames = self._ensure_explainer()
            X_t = np.asarray(self.pipeline[:-1].transform(aligned), dtype=float)
            raw_phi = np.asarray(explainer.shap_values(X_t), dtype=float)
            base_value = float(np.atleast_1d(explainer.expected_value)[0])
            grp_phi, grp_names = aggregate_shap_values(raw_phi, tnames, merge_temp_flag=True)
            local_shap = {
                name: float(grp_phi[0, i])
                for i, name in enumerate(grp_names)
            }

        return PredictionResult(
            screening_score=score,
            operating_threshold=self.threshold,
            screening_flag=flag,
            screening_label=label,
            clinical_red_flags=red_flags,
            base_value=base_value,
            local_shap=local_shap,
            model_version=str(self.card["model_version"]),
            tune_id=str(self.card["tune_id"]),
            artifact_sha256_short=self.artifact_sha256[:12],
        )

    def predict_batch(self, validated_df: pd.DataFrame) -> pd.DataFrame:
        """Score a schema-validated in-memory batch DataFrame cleanly."""
        aligned = validated_df.loc[:, list(self.raw_columns)].copy()
        scores = self.predict_proba_aligned(aligned)
        flags = scores >= self.threshold

        red_flag_lists = [
            "; ".join(self.detect_red_flags(aligned.iloc[[i]])) or "None"
            for i in range(len(aligned))
        ]
        out = aligned.copy()
        out["screening_score"] = np.round(scores, 4)
        out["operating_threshold"] = self.threshold
        out["screening_flag"] = np.where(flags, "Positive Screening Flag", "Negative Screening Flag")
        out["clinical_red_flags"] = red_flag_lists
        return out
