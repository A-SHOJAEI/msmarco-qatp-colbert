"""Evaluation routines and metric computation."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from .config import ensure_directories, resolve_paths
from .dataset import ProcessedDataset, load_processed_dataset
from .models import DPRBiEncoder, QueryAdaptiveColBERT
from .reproducibility import get_torch_device, set_seed
from .tokenizer import WordTokenizer


def _average(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _metrics_for_query(predicted: Sequence[str], qrels: Dict[str, int], k_mrr: int, k_ndcg: int, k_recall: int) -> Dict[str, float]:
    rr = 0.0
    for rank, pid in enumerate(predicted[:k_mrr], start=1):
        if qrels.get(pid, 0) > 0:
            rr = 1.0 / rank
            break

    dcg = 0.0
    for rank, pid in enumerate(predicted[:k_ndcg], start=1):
        rel = qrels.get(pid, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(rank + 1)
    ideal_rels = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k_ndcg]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, start=1):
        idcg += (2**rel - 1) / math.log2(rank + 1)
    ndcg = dcg / idcg if idcg > 0 else 0.0

    relevant_set = {pid for pid, rel in qrels.items() if rel > 0}
    hits = len(relevant_set.intersection(set(predicted[:k_recall])))
    recall = hits / max(1, len(relevant_set))

    success = 1.0 if any(pid in relevant_set for pid in predicted[:k_mrr]) else 0.0

    return {
        "rr": rr,
        "ndcg": ndcg,
        "recall": recall,
        "success": success,
    }


def _evaluate_rankings(rankings: Dict[str, List[str]], qrels: Dict[str, Dict[str, int]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    per_query: Dict[str, Dict[str, float]] = {}
    rr_vals: List[float] = []
    ndcg_vals: List[float] = []
    recall_vals: List[float] = []
    success_vals: List[float] = []

    for qid, rels in qrels.items():
        pred = rankings.get(qid, [])
        m = _metrics_for_query(pred, rels, k_mrr=10, k_ndcg=10, k_recall=100)
        per_query[qid] = m
        rr_vals.append(m["rr"])
        ndcg_vals.append(m["ndcg"])
        recall_vals.append(m["recall"])
        success_vals.append(m["success"])

    metrics = {
        "MRR@10": _average(rr_vals),
        "nDCG@10": _average(ndcg_vals),
        "Recall@100": _average(recall_vals),
        "Success@10": _average(success_vals),
    }
    return metrics, per_query


def _latency_stats_ms(latencies_s: Sequence[float]) -> Dict[str, float]:
    if not latencies_s:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    arr = np.array(latencies_s, dtype=np.float64) * 1000.0
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
    }


def _build_text_arrays(ds: ProcessedDataset) -> Tuple[List[str], List[str], List[str], List[str]]:
    doc_ids = sorted(ds.corpus.keys())
    docs = [ds.corpus[pid] for pid in doc_ids]

    query_ids = sorted(ds.queries.keys())
    queries = [ds.queries[qid] for qid in query_ids]
    return doc_ids, docs, query_ids, queries


def _bm25_rank(
    ds: ProcessedDataset,
    tokenizer: WordTokenizer,
    top_k: int,
) -> Tuple[Dict[str, List[str]], Dict[str, float], int]:
    doc_ids, docs, query_ids, queries = _build_text_arrays(ds)
    tokenized_docs = [tokenizer.tokenize(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)

    rankings: Dict[str, List[str]] = {}
    latencies: List[float] = []

    for qid, query in zip(query_ids, queries):
        start = time.perf_counter()
        scores = bm25.get_scores(tokenizer.tokenize(query))
        idx = np.argpartition(scores, -min(top_k, len(scores)))[-min(top_k, len(scores)) :]
        idx = idx[np.argsort(scores[idx])[::-1]]
        rankings[qid] = [doc_ids[int(i)] for i in idx]
        latencies.append(time.perf_counter() - start)

    # Approximate serialized BM25 footprint.
    index_bytes = sum(len(" ".join(tokens).encode("utf-8")) for tokens in tokenized_docs)
    return rankings, _latency_stats_ms(latencies), index_bytes


def _encode_batch(tokenizer: WordTokenizer, texts: Sequence[str], max_len: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([tokenizer.encode(t, max_len) for t in texts], dtype=torch.long, device=device)


def _dpr_rank(
    ds: ProcessedDataset,
    tokenizer: WordTokenizer,
    model: DPRBiEncoder,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, List[str]], Dict[str, float], int]:
    top_k = int(cfg["evaluation"]["top_k"])
    max_q = int(cfg["tokenization"]["max_query_tokens"])
    max_d = int(cfg["tokenization"]["max_doc_tokens"])

    doc_ids, docs, query_ids, queries = _build_text_arrays(ds)

    model.eval()
    with torch.no_grad():
        doc_tensor = _encode_batch(tokenizer, docs, max_d, device)
        doc_emb = model.encode_docs(doc_tensor)

        rankings: Dict[str, List[str]] = {}
        latencies: List[float] = []

        for qid, query in zip(query_ids, queries):
            q_tensor = _encode_batch(tokenizer, [query], max_q, device)
            start = time.perf_counter()
            q_emb = model.encode_queries(q_tensor)
            scores = torch.matmul(doc_emb, q_emb.squeeze(0))
            k = min(top_k, scores.size(0))
            top_idx = torch.topk(scores, k=k, largest=True).indices.tolist()
            rankings[qid] = [doc_ids[i] for i in top_idx]
            latencies.append(time.perf_counter() - start)

        index_bytes = int(doc_emb.numel() * doc_emb.element_size())

    return rankings, _latency_stats_ms(latencies), index_bytes


def _colbert_rank(
    ds: ProcessedDataset,
    tokenizer: WordTokenizer,
    model: QueryAdaptiveColBERT,
    device: torch.device,
    cfg: Dict[str, Any],
    token_gate_mode: str,
    static_keep_ratio: float,
) -> Tuple[Dict[str, List[str]], Dict[str, float], int, float]:
    top_k = int(cfg["evaluation"]["top_k"])
    max_q = int(cfg["tokenization"]["max_query_tokens"])
    max_d = int(cfg["tokenization"]["max_doc_tokens"])
    doc_batch = int(cfg["training"]["batch_size"])

    doc_ids, docs, query_ids, queries = _build_text_arrays(ds)
    model.eval()

    with torch.no_grad():
        doc_tensor = _encode_batch(tokenizer, docs, max_d, device)
        doc_tok = model.encode_doc_tokens(doc_tensor)
        index_bytes = int(doc_tok.numel() * doc_tok.element_size())

        rankings: Dict[str, List[str]] = {}
        latencies: List[float] = []
        keep_values: List[float] = []

        for qid, query in zip(query_ids, queries):
            q_tensor_single = _encode_batch(tokenizer, [query], max_q, device)
            start = time.perf_counter()

            scores_all: List[torch.Tensor] = []
            for i in range(0, len(doc_ids), doc_batch):
                d_batch = doc_tensor[i : i + doc_batch]
                q_batch = q_tensor_single.repeat(d_batch.size(0), 1)
                scores, stats = model.score_pairs(
                    q_batch,
                    d_batch,
                    token_gate_mode=token_gate_mode,
                    static_keep_ratio=static_keep_ratio,
                )
                scores_all.append(scores)
                keep_values.append(float(stats["avg_keep_ratio"].item()))

            scores_cat = torch.cat(scores_all, dim=0)
            k = min(top_k, scores_cat.size(0))
            top_idx = torch.topk(scores_cat, k=k, largest=True).indices.tolist()
            rankings[qid] = [doc_ids[i] for i in top_idx]

            latencies.append(time.perf_counter() - start)

    mean_keep = float(sum(keep_values) / len(keep_values)) if keep_values else 0.0
    return rankings, _latency_stats_ms(latencies), index_bytes, mean_keep


def evaluate_experiments(cfg: Dict[str, Any]) -> Dict[str, Any]:
    paths = ensure_directories(cfg)
    artifacts_dir = paths["artifacts_dir"]
    ckpt_dir = paths["checkpoints_dir"]

    ds = load_processed_dataset(cfg)

    seed = int(cfg["project"]["seed"])
    deterministic = bool(cfg["project"]["deterministic"])
    set_seed(seed, deterministic=deterministic)
    device = get_torch_device(cfg["project"].get("device"))

    tokenizer_path = artifacts_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {tokenizer_path}. Run training first: make train"
        )
    tokenizer = WordTokenizer.load(tokenizer_path)

    results: Dict[str, Any] = {
        "project": cfg["project"]["name"],
        "config_path": cfg["_config_path"],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "seed": seed,
        "deterministic": deterministic,
        "experiments": [],
    }

    for exp_id in cfg["experiments"]["run"]:
        exp_cfg = cfg["experiments"]["definitions"][exp_id]
        kind = exp_cfg["kind"]

        if kind == "bm25":
            rankings, latency, index_bytes = _bm25_rank(
                ds=ds,
                tokenizer=tokenizer,
                top_k=int(cfg["evaluation"]["top_k"]),
            )
            keep_ratio = None
        elif kind == "dpr":
            ckpt = torch.load(ckpt_dir / f"{exp_id}.pt", map_location=device)
            model = DPRBiEncoder(vocab_size=ckpt["vocab_size"], embedding_dim=ckpt["embedding_dim"])
            model.load_state_dict(ckpt["model_state"])
            model.to(device)

            rankings, latency, index_bytes = _dpr_rank(
                ds=ds,
                tokenizer=tokenizer,
                model=model,
                device=device,
                cfg=cfg,
            )
            keep_ratio = None
        elif kind == "colbert":
            ckpt = torch.load(ckpt_dir / f"{exp_id}.pt", map_location=device)
            model = QueryAdaptiveColBERT(vocab_size=ckpt["vocab_size"], embedding_dim=ckpt["embedding_dim"])
            model.load_state_dict(ckpt["model_state"])
            model.to(device)

            rankings, latency, index_bytes, keep_ratio = _colbert_rank(
                ds=ds,
                tokenizer=tokenizer,
                model=model,
                device=device,
                cfg=cfg,
                token_gate_mode=exp_cfg.get("token_gate", "adaptive"),
                static_keep_ratio=float(exp_cfg.get("static_keep_ratio", 0.5)),
            )
        else:
            raise ValueError(f"Unknown experiment kind: {kind}")

        metric_values, per_query = _evaluate_rankings(rankings, ds.qrels)
        metric_values["P95 latency per query (ms)"] = latency["p95"]
        metric_values["Index size (GB)"] = index_bytes / float(1024**3)

        exp_result: Dict[str, Any] = {
            "id": exp_id,
            "label": exp_cfg["label"],
            "kind": kind,
            "metrics": metric_values,
            "latency_ms": latency,
            "index_size_bytes": index_bytes,
            "per_query": per_query,
        }
        if keep_ratio is not None:
            exp_result["mean_keep_ratio"] = keep_ratio

        results["experiments"].append(exp_result)

    results_path = artifacts_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
