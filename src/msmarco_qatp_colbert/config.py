"""Configuration loading and validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "name": "msmarco-qatp-colbert",
        "seed": 13,
        "deterministic": True,
        "device": "cpu",
    },
    "paths": {
        "data_root": "data",
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "artifacts_dir": "artifacts",
        "checkpoints_dir": "artifacts/checkpoints",
    },
    "data": {
        "mode": "smoke",
        "download": False,
        "verify_checksums": True,
        "triples_subset": 200,
        "smoke": {
            "num_docs": 240,
            "num_queries": 24,
            "num_train_triples": 720,
        },
    },
    "tokenization": {
        "min_freq": 1,
        "max_query_tokens": 16,
        "max_doc_tokens": 64,
    },
    "training": {
        "epochs": 2,
        "batch_size": 32,
        "lr": 0.002,
        "weight_decay": 0.0,
        "margin": 0.2,
        "embedding_dim": 128,
        "gate_loss_weight": 0.02,
    },
    "evaluation": {
        "top_k": 100,
        "bootstrap_samples": 200,
    },
    "experiments": {
        "run": [],
        "definitions": {},
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    cfg = _deep_merge(copy.deepcopy(DEFAULT_CONFIG), user_cfg)
    cfg["_config_path"] = str(path.resolve())
    cfg["_project_root"] = str(Path.cwd().resolve())

    _validate_config(cfg)
    return cfg


def _validate_config(cfg: Dict[str, Any]) -> None:
    if cfg["data"]["mode"] not in {"smoke", "full"}:
        raise ValueError("data.mode must be 'smoke' or 'full'")

    run_ids = cfg["experiments"]["run"]
    defs = cfg["experiments"]["definitions"]
    if not run_ids:
        raise ValueError("experiments.run cannot be empty")

    missing = [exp_id for exp_id in run_ids if exp_id not in defs]
    if missing:
        raise ValueError(f"Missing experiment definitions: {missing}")


def resolve_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    project_root = Path(cfg["_project_root"])  # absolute
    resolved: Dict[str, Path] = {}
    for key, value in cfg["paths"].items():
        p = Path(value)
        resolved[key] = p if p.is_absolute() else (project_root / p)
    return resolved


def ensure_directories(cfg: Dict[str, Any]) -> Dict[str, Path]:
    paths = resolve_paths(cfg)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
