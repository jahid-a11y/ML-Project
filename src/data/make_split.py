"""Create and verify the locked 70/15/15 stratified Train/Validation/Test split (SPLIT001)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data.load_dengue import EXPECTED_RAW_SHA256, TARGET_COLUMN, get_project_root, load_raw_dengue
from src.preprocessing.schema import encode_target

SPLIT_OUTPUT_RELPATH = Path("reports") / "splits" / "SPLIT001.csv"
PROTOCOL_RELPATH = Path("src") / "configs" / "protocol.yaml"


def _row_sha256(row: pd.Series) -> str:
    payload = "|".join("" if pd.isna(v) else str(v) for v in row.tolist())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def create_split_manifest(
    df: pd.DataFrame,
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Perform deterministic two-stage stratified 70/15/15 split and verify invariants."""
    y = encode_target(df[TARGET_COLUMN])
    indices = df.index.to_numpy()

    # Stage 1: carve out untouched 15% held-out test set
    train_val_idx, test_idx, y_train_val, _ = train_test_split(
        indices,
        y,
        test_size=test_ratio,
        stratify=y,
        random_state=random_state,
    )

    # Stage 2: carve out 15% validation set relative to full N (15 / 85 of remaining)
    relative_val = val_ratio / (1.0 - test_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val,
        stratify=y_train_val,
        random_state=random_state,
    )

    # Disjointness and exact count checks
    s_tr, s_va, s_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), "Split overlap detected!"
    assert len(s_tr) + len(s_va) + len(s_te) == len(df), "Split sizes do not sum to N!"

    partition_map: dict[int, str] = {}
    for idx in train_idx:
        partition_map[int(idx)] = "train"
    for idx in val_idx:
        partition_map[int(idx)] = "val"
    for idx in test_idx:
        partition_map[int(idx)] = "test"

    manifest = pd.DataFrame(
        {
            "row_index": df.index.astype(int),
            "row_sha256": [_row_sha256(df.iloc[i]) for i in range(len(df))],
            "target_binary": y.astype(int),
            "target_label": df[TARGET_COLUMN].astype(str),
            "partition": [partition_map[int(i)] for i in df.index],
            "split_seed": random_state,
            "source_sha256": EXPECTED_RAW_SHA256,
        }
    )
    return manifest


def load_split_indices(split_path: Path | None = None) -> dict[str, list[int]]:
    """Load verified train/val/test row indices from SPLIT001.csv."""
    root = get_project_root()
    path = Path(split_path) if split_path is not None else root / SPLIT_OUTPUT_RELPATH
    manifest = pd.read_csv(path)
    out = {
        part: manifest.loc[manifest["partition"] == part, "row_index"].astype(int).tolist()
        for part in ("train", "val", "test")
    }
    assert set(out["train"]).isdisjoint(out["val"])
    assert set(out["train"]).isdisjoint(out["test"])
    assert set(out["val"]).isdisjoint(out["test"])
    return out


def main() -> None:
    root = get_project_root()
    with (root / PROTOCOL_RELPATH).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    df = load_raw_dengue()
    manifest = create_split_manifest(
        df,
        val_ratio=float(cfg["split"]["val_ratio"]),
        test_ratio=float(cfg["split"]["test_ratio"]),
        random_state=int(cfg["random_state"]),
    )

    out_path = root / SPLIT_OUTPUT_RELPATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_path, index=False, encoding="utf-8")

    summary = (
        manifest.groupby("partition")["target_binary"]
        .agg(count="count", positives="sum", pos_rate="mean")
        .reindex(["train", "val", "test"])
    )
    summary["negatives"] = summary["count"] - summary["positives"]
    print(f"Saved {out_path} (total={len(manifest)})")
    print(summary.to_string())


if __name__ == "__main__":
    main()
