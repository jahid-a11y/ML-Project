"""Training-only 5-fold CV ablation comparing Set A (22 base) vs Set B (+5 engineered features)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data.load_dengue import get_project_root, load_raw_dengue
from src.data.make_split import PROTOCOL_RELPATH, load_split_indices
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, TARGET_COLUMN, encode_target


def run_fe_ablation() -> pd.DataFrame:
    """Compare Set A vs Set B strictly inside the 70% training partition via 5-fold CV."""
    root = get_project_root()
    with (root / PROTOCOL_RELPATH).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    df = load_raw_dengue()
    splits = load_split_indices()
    train_idx = splits["train"]

    X_train = df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_train = encode_target(df.iloc[train_idx][TARGET_COLUMN]).to_numpy()

    cv = StratifiedKFold(
        n_splits=int(cfg["cv"]["n_splits"]),
        shuffle=bool(cfg["cv"]["shuffle"]),
        random_state=int(cfg["cv"]["random_state"]),
    )
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc", "recall": "recall"}

    specs = [
        ("LogisticRegression", True, lambda: LogisticRegression(max_iter=1000, random_state=42)),
        ("RandomForest", False, lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ]

    rows = []
    for model_name, scale_num, make_est in specs:
        for include_fe, set_label in ((False, "Set A (22 Base)"), (True, "Set B (22 + 5 Domain FE)")):
            pipe = build_full_pipeline(
                make_est(),
                scale_numeric=scale_num,
                include_fe=include_fe,
                rare_min_freq=int(cfg["rare_district_min_frequency"]),
            )
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
            # Determine transformed output width on a single full-train fit for audit transparency
            pipe.named_steps["cleaner"].fit(X_train)
            x_clean = pipe.named_steps["cleaner"].transform(X_train)
            x_imp = pipe.named_steps["imputer"].fit_transform(x_clean)
            x_eng = pipe.named_steps["engineer"].fit_transform(x_imp)
            x_enc = pipe.named_steps["encoder"].fit_transform(x_eng)

            rows.append(
                {
                    "model": model_name,
                    "feature_set": set_label,
                    "include_fe": include_fe,
                    "n_train_rows": len(X_train),
                    "transformed_dim": int(x_enc.shape[1]),
                    "cv_accuracy_mean": float(res["test_accuracy"].mean()),
                    "cv_accuracy_sd": float(res["test_accuracy"].std()),
                    "cv_recall_mean": float(res["test_recall"].mean()),
                    "cv_f1_mean": float(res["test_f1"].mean()),
                    "cv_roc_auc_mean": float(res["test_roc_auc"].mean()),
                    "cv_roc_auc_sd": float(res["test_roc_auc"].std()),
                }
            )

    out_df = pd.DataFrame(rows)
    out_path = root / "reports" / "tables" / "TAB03_fe_ablation.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    return out_df


if __name__ == "__main__":
    summary = run_fe_ablation()
    print(summary.to_string(index=False))
