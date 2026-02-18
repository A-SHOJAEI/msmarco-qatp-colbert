"""Command-line entrypoints for the research pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .config import load_config
from .dataset import prepare_data
from .evaluation import evaluate_experiments
from .reporting import generate_report
from .training import train_experiments


def _print_json(title: str, payload: Dict[str, Any]) -> None:
    print(f"[{title}]")
    print(json.dumps(payload, indent=2))


def cmd_data(cfg: Dict[str, Any]) -> None:
    summary = prepare_data(cfg)
    _print_json("data", summary)


def cmd_train(cfg: Dict[str, Any]) -> None:
    summary = train_experiments(cfg)
    _print_json("train", summary)


def cmd_eval(cfg: Dict[str, Any]) -> None:
    results = evaluate_experiments(cfg)
    report_path = generate_report(cfg, results=results)
    print(f"[eval] wrote results to artifacts/results.json")
    print(f"[eval] wrote report to {report_path}")


def cmd_report(cfg: Dict[str, Any]) -> None:
    report_path = generate_report(cfg)
    print(f"[report] wrote {report_path}")


def cmd_all(cfg: Dict[str, Any]) -> None:
    cmd_data(cfg)
    cmd_train(cfg)
    cmd_eval(cfg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MS MARCO QATP ColBERT research pipeline")
    parser.add_argument(
        "command",
        choices=["data", "train", "eval", "report", "all"],
        help="Pipeline command",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/smoke.yaml",
        help="Path to YAML config",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    cfg = load_config(Path(args.config))

    if args.command == "data":
        cmd_data(cfg)
    elif args.command == "train":
        cmd_train(cfg)
    elif args.command == "eval":
        cmd_eval(cfg)
    elif args.command == "report":
        cmd_report(cfg)
    elif args.command == "all":
        cmd_all(cfg)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
