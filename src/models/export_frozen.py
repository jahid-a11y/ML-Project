"""Export frozen winning pipeline artifact & verify fresh-subprocess SHA-256 reload parity (STEP-036)."""

from __future__ import annotations

import json
import hashlib
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml

from src.data.load_dengue import EXPECTED_RAW_SHA256, TARGET_COLUMN, get_project_root, load_raw_dengue
from src.data.make_split import PROTOCOL_RELPATH, load_split_indices
from src.models.run_baseline import _git_head_short
from src.models.run_tuning import instantiate_tuned_estimator, load_tuning_catalog
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, encode_target


FROZEN_DIR_REL = Path("models") / "MODEL_FINAL"
FROZEN_JOBLIB_NAME = "denguesense_pipeline_v1.joblib"
MODEL_CARD_NAME = "model_card.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_frozen_pipeline(
    *,
    tune_id: str = "TUNE-GB",
    operating_threshold: float = 0.40,
    verify_subprocess: bool = True,
) -> dict:
    """Fit winning tuned pipeline strictly on SPLIT001 train (N=712) and export + verify."""
    root = get_project_root()
    with (root / PROTOCOL_RELPATH).open("r", encoding="utf-8") as handle:
        proto = yaml.safe_load(handle)

    exp_dir = root / "reports" / "experiments"
    out_dir = root / FROZEN_DIR_REL
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = next(s for s in load_tuning_catalog() if s.tune_id == tune_id)
    best_info = json.loads((exp_dir / f"{spec.run_id}_{spec.tune_id}_best_params.json").read_text(encoding="utf-8"))
    best_params = best_info["best_params"]
    rare_freq = int(best_params.get("encoder__geo__min_frequency", proto["rare_district_min_frequency"]))

    df = load_raw_dengue()
    splits = load_split_indices()
    train_idx = splits["train"]
    split_sha = _sha256_file(root / "reports" / "splits" / "SPLIT001.csv")

    X_train = df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_train = encode_target(df.iloc[train_idx][TARGET_COLUMN]).to_numpy()
    assert len(X_train) == 712

    est = instantiate_tuned_estimator(spec)
    pipe = build_full_pipeline(
        est,
        scale_numeric=spec.scale_numeric,
        include_fe=spec.include_fe,
        rare_min_freq=rare_freq,
    )
    valid_params = pipe.get_params()
    apply_params = {
        k: (tuple(v) if k.endswith("hidden_layer_sizes") and isinstance(v, list) else v)
        for k, v in best_params.items()
        if k in valid_params
    }
    pipe.set_params(**apply_params)
    pipe.fit(X_train, y_train)

    clf = pipe.named_steps["clf"]
    classes = [int(c) for c in clf.classes_]
    assert classes == [0, 1], f"Unexpected class order: {classes}"

    # Verify in-process probabilities before serialization
    sample_X = X_train.iloc[:10].copy()
    expected_probs = np.asarray(pipe.predict_proba(sample_X)[:, 1], dtype=float)

    joblib_path = out_dir / FROZEN_JOBLIB_NAME
    joblib.dump(pipe, joblib_path, compress=3)
    artifact_sha = _sha256_file(joblib_path)

    # Fresh subprocess reload check (proves independent process deserialization parity)
    max_reload_diff = 0.0
    if verify_subprocess:
        probe_script = (
            "import json, joblib, numpy as np, pandas as pd; "
            f"from src.data.load_dengue import load_raw_dengue; "
            f"from src.data.make_split import load_split_indices; "
            f"from src.preprocessing.schema import PREDICTOR_COLUMNS; "
            f"p = joblib.load(r'{joblib_path}'); "
            "df = load_raw_dengue(); tr = load_split_indices()['train'][:10]; "
            "X = df.iloc[tr].loc[:, list(PREDICTOR_COLUMNS)].copy(); "
            "probs = p.predict_proba(X)[:, 1].tolist(); "
            "print(json.dumps(probs))"
        )
        out_raw = subprocess.check_output([sys.executable, "-c", probe_script], cwd=root, text=True).strip()
        reloaded_probs = np.asarray(json.loads(out_raw), dtype=float)
        max_reload_diff = float(np.max(np.abs(expected_probs - reloaded_probs)))
        assert max_reload_diff == 0.0, f"Subprocess reload parity diff nonzero: {max_reload_diff}"

    import sklearn

    card = {
        "model_version": "denguesense_pipeline_v1",
        "gate_freeze": "G06",
        "tune_id": spec.tune_id,
        "run_id": spec.run_id,
        "baseline_model_id": spec.baseline_model_id,
        "display_name": spec.display_name,
        "family": spec.family,
        "estimator_class": spec.estimator_class,
        "feature_set": "Set A (22 base predictors + cleaner temp_missing_flag)",
        "scale_numeric": spec.scale_numeric,
        "include_fe": spec.include_fe,
        "best_params": best_params,
        "operating_threshold": float(operating_threshold),
        "positive_class": 1,
        "classes": classes,
        "raw_feature_columns": list(PREDICTOR_COLUMNS),
        "n_train_rows": len(X_train),
        "dataset_sha256": EXPECTED_RAW_SHA256,
        "split_sha256": split_sha,
        "artifact_path": joblib_path.relative_to(root).as_posix(),
        "artifact_sha256": artifact_sha,
        "artifact_size_bytes": joblib_path.stat().st_size,
        "sklearn_version": sklearn.__version__,
        "git_revision": _git_head_short(root),
        "subprocess_reload_max_abs_diff": max_reload_diff,
        "held_out_test_status": "LOCKED / UNTOUCHED (N=153)",
    }
    card_path = out_dir / MODEL_CARD_NAME
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


if __name__ == "__main__":
    card = export_frozen_pipeline()
    print(json.dumps(card, indent=2))
