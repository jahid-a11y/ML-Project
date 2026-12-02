"""Parity tests for exported frozen pipeline artifact and model card (STEP-036)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from src.data.load_dengue import get_project_root, load_raw_dengue
from src.data.make_split import load_split_indices
from src.models.export_frozen import FROZEN_DIR_REL, FROZEN_JOBLIB_NAME, MODEL_CARD_NAME, export_frozen_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS


def test_frozen_artifact_exists_matches_sha256_and_predicts_raw_inputs() -> None:
    root = get_project_root()
    out_dir = root / FROZEN_DIR_REL
    joblib_path = out_dir / FROZEN_JOBLIB_NAME
    card_path = out_dir / MODEL_CARD_NAME

    if not joblib_path.exists() or not card_path.exists():
        export_frozen_pipeline(verify_subprocess=False)

    assert joblib_path.exists()
    assert card_path.exists()

    card = json.loads(card_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(joblib_path.read_bytes()).hexdigest()
    assert actual_sha == card["artifact_sha256"]
    assert card["classes"] == [0, 1]
    assert card["raw_feature_columns"] == list(PREDICTOR_COLUMNS)

    pipe = joblib.load(joblib_path)
    df = load_raw_dengue()
    val_idx = load_split_indices()["val"][:5]
    X_sample = df.iloc[val_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()

    probs = pipe.predict_proba(X_sample)
    assert probs.shape == (5, 2)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0)
