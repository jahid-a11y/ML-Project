"""Model catalog loader and YAML config instantiation (STEP-019)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
from pathlib import Path
from typing import Any
import yaml

from src.data.load_dengue import get_project_root

CONFIGS_RELPATH = Path("src") / "configs"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    run_id: str
    display_name: str
    family: str
    core_required: bool
    owner: str
    reviewer: str
    estimator_class: str
    scale_numeric: bool
    include_fe: bool
    params: dict[str, Any]
    config_path: Path
    config_sha256: str


def load_model_catalog(configs_dir: Path | None = None) -> list[ModelSpec]:
    """Load all MODEL*.yaml specs in deterministic sorted order."""
    target_dir = Path(configs_dir) if configs_dir is not None else get_project_root() / CONFIGS_RELPATH
    specs: list[ModelSpec] = []
    for path in sorted(target_dir.glob("MODEL*.yaml")):
        raw_bytes = path.read_bytes()
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
        specs.append(
            ModelSpec(
                model_id=str(data["model_id"]),
                run_id=str(data["run_id"]),
                display_name=str(data["display_name"]),
                family=str(data["family"]),
                core_required=bool(data.get("core_required", False)),
                owner=str(data["owner"]),
                reviewer=str(data["reviewer"]),
                estimator_class=str(data["estimator_class"]),
                scale_numeric=bool(data["scale_numeric"]),
                include_fe=bool(data.get("include_fe", False)),
                params=dict(data.get("params", {})),
                config_path=path,
                config_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            )
        )
    if not specs:
        raise FileNotFoundError(f"No MODEL*.yaml files found in {target_dir}")
    return specs


def instantiate_estimator(spec: ModelSpec) -> Any:
    """Instantiate estimator class dynamically with explicit config parameters."""
    module_name, cls_name = spec.estimator_class.rsplit(".", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)

    params = dict(spec.params)
    if "hidden_layer_sizes" in params and isinstance(params["hidden_layer_sizes"], list):
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return cls(**params)
