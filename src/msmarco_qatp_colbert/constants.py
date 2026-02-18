"""Project constants and canonical experiment labels."""

from __future__ import annotations

MSMARCO_FILES = [
    {
        "name": "collection.tar.gz",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz",
        "sha256": None,
    },
    {
        "name": "queries.tar.gz",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz",
        "sha256": None,
    },
    {
        "name": "qrels.train.tsv",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv",
        "sha256": None,
    },
    {
        "name": "qrels.dev.tsv",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv",
        "sha256": None,
    },
    {
        "name": "triples.train.small.tar.gz",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/triples.train.small.tar.gz",
        "sha256": None,
    },
    {
        "name": "top1000.dev.tar.gz",
        "url": "https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz",
        "sha256": None,
    },
]

EXACT_BASELINE_LABELS = [
    "BM25 full-ranking baseline (Pyserini/Anserini) on the same corpus.",
    "DPR-style dense bi-encoder (BERT-base) trained on identical train triples.",
]

EXACT_ABLATION_LABELS = [
    "No token gate (standard ColBERT late interaction).",
    "Random negatives only (no hard-negative mining).",
    "Static pruning ratio instead of query-adaptive pruning.",
]
