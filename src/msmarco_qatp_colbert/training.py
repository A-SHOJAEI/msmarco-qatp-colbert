"""Training routines for DPR and ColBERT variants."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
from torch import nn

from .config import ensure_directories
from .dataset import ProcessedDataset, load_processed_dataset
from .models import DPRBiEncoder, QueryAdaptiveColBERT
from .reproducibility import get_torch_device, set_seed
from .tokenizer import WordTokenizer


@dataclass
class EncodedData:
    query_ids: Dict[str, List[int]]
    doc_ids: Dict[str, List[int]]


def _batch_iter(items: Sequence[Tuple[str, str, str]], batch_size: int) -> Iterable[Sequence[Tuple[str, str, str]]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _filter_triples(ds: ProcessedDataset) -> List[Tuple[str, str, str]]:
    valid: List[Tuple[str, str, str]] = []
    for qid, pos_pid, neg_pid in ds.triples:
        if qid not in ds.queries:
            continue
        if pos_pid not in ds.corpus:
            continue
        if neg_pid not in ds.corpus:
            continue
        valid.append((qid, pos_pid, neg_pid))
    if not valid:
        raise RuntimeError("No valid training triples after filtering.")
    return valid


def _encode_dataset(ds: ProcessedDataset, tokenizer: WordTokenizer, cfg: Dict[str, Any]) -> EncodedData:
    max_q = int(cfg["tokenization"]["max_query_tokens"])
    max_d = int(cfg["tokenization"]["max_doc_tokens"])
    return EncodedData(
        query_ids={qid: tokenizer.encode(text, max_q) for qid, text in ds.queries.items()},
        doc_ids={pid: tokenizer.encode(text, max_d) for pid, text in ds.corpus.items()},
    )


def _materialize_epoch_triples(
    triples: Sequence[Tuple[str, str, str]],
    doc_ids: Sequence[str],
    strategy: str,
    rng: random.Random,
) -> List[Tuple[str, str, str]]:
    if strategy == "hard":
        return list(triples)

    if strategy != "random":
        raise ValueError(f"Unknown negative strategy: {strategy}")

    out: List[Tuple[str, str, str]] = []
    for qid, pos_pid, _ in triples:
        neg_pid = doc_ids[rng.randrange(len(doc_ids))]
        while neg_pid == pos_pid:
            neg_pid = doc_ids[rng.randrange(len(doc_ids))]
        out.append((qid, pos_pid, neg_pid))
    return out


def _tensorize_batch(
    batch: Sequence[Tuple[str, str, str]],
    encoded: EncodedData,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.tensor([encoded.query_ids[qid] for qid, _, _ in batch], dtype=torch.long, device=device)
    pos = torch.tensor([encoded.doc_ids[pos] for _, pos, _ in batch], dtype=torch.long, device=device)
    neg = torch.tensor([encoded.doc_ids[neg] for _, _, neg in batch], dtype=torch.long, device=device)
    return q, pos, neg


def _pairwise_margin_loss(pos_score: torch.Tensor, neg_score: torch.Tensor, margin: float) -> torch.Tensor:
    return torch.relu(torch.tensor(margin, device=pos_score.device) - pos_score + neg_score).mean()


def _train_dpr(
    model: DPRBiEncoder,
    triples: Sequence[Tuple[str, str, str]],
    encoded: EncodedData,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    epochs = int(cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    margin = float(cfg["training"]["margin"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()

    losses: List[float] = []
    for _ in range(epochs):
        for batch in _batch_iter(triples, batch_size):
            q, pos, neg = _tensorize_batch(batch, encoded, device)
            optimizer.zero_grad(set_to_none=True)

            pos_score = model.score_pairs(q, pos)
            neg_score = model.score_pairs(q, neg)
            loss = _pairwise_margin_loss(pos_score, neg_score, margin)

            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))

    return {
        "final_loss": losses[-1] if losses else None,
        "mean_loss": sum(losses) / len(losses) if losses else None,
        "num_steps": len(losses),
    }


def _train_colbert(
    model: QueryAdaptiveColBERT,
    triples: Sequence[Tuple[str, str, str]],
    encoded: EncodedData,
    cfg: Dict[str, Any],
    device: torch.device,
    token_gate_mode: str,
    static_keep_ratio: float,
    negative_strategy: str,
) -> Dict[str, Any]:
    epochs = int(cfg["training"]["epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    margin = float(cfg["training"]["margin"])
    gate_loss_weight = float(cfg["training"].get("gate_loss_weight", 0.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()

    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)
    doc_ids = list(encoded.doc_ids.keys())

    losses: List[float] = []
    keep_ratios: List[float] = []

    for epoch in range(epochs):
        epoch_seed = seed + epoch + 101
        rng.seed(epoch_seed)
        epoch_triples = _materialize_epoch_triples(triples, doc_ids, strategy=negative_strategy, rng=rng)

        for batch in _batch_iter(epoch_triples, batch_size):
            q, pos, neg = _tensorize_batch(batch, encoded, device)
            optimizer.zero_grad(set_to_none=True)

            pos_score, pos_stats = model.score_pairs(
                q,
                pos,
                token_gate_mode=token_gate_mode,
                static_keep_ratio=static_keep_ratio,
            )
            neg_score, _ = model.score_pairs(
                q,
                neg,
                token_gate_mode=token_gate_mode,
                static_keep_ratio=static_keep_ratio,
            )

            rank_loss = _pairwise_margin_loss(pos_score, neg_score, margin)
            keep_ratio = pos_stats["avg_keep_ratio"]

            loss = rank_loss
            if token_gate_mode != "none":
                loss = loss + gate_loss_weight * keep_ratio

            loss.backward()
            optimizer.step()

            losses.append(float(loss.detach().item()))
            keep_ratios.append(float(keep_ratio.detach().item()))

    return {
        "final_loss": losses[-1] if losses else None,
        "mean_loss": sum(losses) / len(losses) if losses else None,
        "num_steps": len(losses),
        "mean_keep_ratio": sum(keep_ratios) / len(keep_ratios) if keep_ratios else None,
        "negative_strategy": negative_strategy,
        "token_gate_mode": token_gate_mode,
    }


def train_experiments(cfg: Dict[str, Any]) -> Dict[str, Any]:
    paths = ensure_directories(cfg)
    artifacts_dir = paths["artifacts_dir"]
    ckpt_dir = paths["checkpoints_dir"]
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["project"]["seed"])
    deterministic = bool(cfg["project"]["deterministic"])
    set_seed(seed, deterministic=deterministic)
    device = get_torch_device(cfg["project"].get("device"))

    ds = load_processed_dataset(cfg)
    triples = _filter_triples(ds)

    tokenizer = WordTokenizer(min_freq=int(cfg["tokenization"]["min_freq"]))
    tokenizer.fit(list(ds.corpus.values()) + list(ds.queries.values()))
    tokenizer_path = artifacts_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    encoded = _encode_dataset(ds, tokenizer, cfg)

    summary: Dict[str, Any] = {
        "seed": seed,
        "deterministic": deterministic,
        "device": str(device),
        "tokenizer_path": str(tokenizer_path),
        "experiments": [],
    }

    for exp_id in cfg["experiments"]["run"]:
        exp_cfg = cfg["experiments"]["definitions"][exp_id]
        kind = exp_cfg["kind"]

        if kind == "bm25":
            summary["experiments"].append(
                {
                    "id": exp_id,
                    "kind": kind,
                    "label": exp_cfg["label"],
                    "trained": False,
                }
            )
            continue

        embedding_dim = int(cfg["training"]["embedding_dim"])
        if kind == "dpr":
            model: nn.Module = DPRBiEncoder(tokenizer.vocab_size, embedding_dim)
            model.to(device)
            train_stats = _train_dpr(
                model=model,
                triples=triples,
                encoded=encoded,
                cfg=cfg,
                device=device,
            )
        elif kind == "colbert":
            model = QueryAdaptiveColBERT(tokenizer.vocab_size, embedding_dim)
            model.to(device)
            train_stats = _train_colbert(
                model=model,
                triples=triples,
                encoded=encoded,
                cfg=cfg,
                device=device,
                token_gate_mode=exp_cfg.get("token_gate", "adaptive"),
                static_keep_ratio=float(exp_cfg.get("static_keep_ratio", 0.5)),
                negative_strategy=exp_cfg.get("negative_strategy", "hard"),
            )
        else:
            raise ValueError(f"Unknown experiment kind: {kind}")

        ckpt_path = ckpt_dir / f"{exp_id}.pt"
        torch.save(
            {
                "experiment_id": exp_id,
                "kind": kind,
                "label": exp_cfg["label"],
                "model_state": model.state_dict(),
                "embedding_dim": embedding_dim,
                "vocab_size": tokenizer.vocab_size,
                "token_gate": exp_cfg.get("token_gate", "adaptive"),
                "static_keep_ratio": float(exp_cfg.get("static_keep_ratio", 0.5)),
                "negative_strategy": exp_cfg.get("negative_strategy", "hard"),
                "training": train_stats,
            },
            ckpt_path,
        )

        summary["experiments"].append(
            {
                "id": exp_id,
                "kind": kind,
                "label": exp_cfg["label"],
                "trained": True,
                "checkpoint": str(ckpt_path),
                "training": train_stats,
            }
        )

    summary_path = artifacts_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
