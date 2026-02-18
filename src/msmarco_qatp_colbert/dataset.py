"""Data download, preprocessing, and loading."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import requests
from tqdm import tqdm

from .config import ensure_directories, resolve_paths
from .constants import MSMARCO_FILES


@dataclass
class ProcessedDataset:
    corpus: Dict[str, str]
    queries: Dict[str, str]
    qrels: Dict[str, Dict[str, int]]
    triples: List[Tuple[str, str, str]]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_resume(url: str, out_path: Path, timeout_s: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = out_path.stat().st_size if out_path.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

    with requests.get(url, stream=True, timeout=timeout_s, headers=headers) as resp:
        if resp.status_code == 200 and existing > 0:
            # Server ignored range; restart cleanly.
            existing = 0
        resp.raise_for_status()

        mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
        total = resp.headers.get("Content-Length")
        if total is not None:
            total_bytes = int(total) + (existing if mode == "ab" else 0)
        else:
            total_bytes = None

        with out_path.open(mode) as f, tqdm(
            total=total_bytes,
            initial=existing if mode == "ab" else 0,
            unit="B",
            unit_scale=True,
            desc=out_path.name,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                pbar.update(len(chunk))


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    def _is_within(base: Path, maybe_child: Path) -> bool:
        base_resolved = base.resolve()
        child_resolved = maybe_child.resolve()
        return str(child_resolved).startswith(str(base_resolved))

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_target = target_dir / member.name
            if not _is_within(target_dir, member_target):
                raise RuntimeError(f"Blocked unsafe path in archive: {member.name}")
        tar.extractall(path=target_dir)


def _find_first(root: Path, candidates: Iterable[str]) -> Path:
    for name in candidates:
        matches = sorted(root.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find any of {list(candidates)} under {root}")


def _write_tsv(path: Path, rows: Iterable[Tuple[str, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        for row in rows:
            writer.writerow(row)


def _prepare_smoke_dataset(cfg: Dict[str, Any], processed_dir: Path) -> Dict[str, Any]:
    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)
    smoke_cfg = cfg["data"]["smoke"]

    num_docs = int(smoke_cfg["num_docs"])
    num_queries = int(smoke_cfg["num_queries"])
    num_triples = int(smoke_cfg["num_train_triples"])

    topics = [
        "space science",
        "marine biology",
        "quantum physics",
        "health policy",
        "climate models",
        "civil engineering",
        "machine learning",
        "ancient history",
    ]

    corpus_rows: List[Tuple[str, str]] = []
    topic_to_docs: Dict[str, List[str]] = {t: [] for t in topics}

    for i in range(num_docs):
        topic = topics[i % len(topics)]
        pid = f"D{i:06d}"
        text = (
            f"Document {pid} discusses {topic}. "
            f"Key facts about {topic} and retrieval benchmarks are included."
        )
        corpus_rows.append((pid, text))
        topic_to_docs[topic].append(pid)

    query_rows: List[Tuple[str, str]] = []
    qrels_rows: List[Tuple[str, str, str, str]] = []

    for i in range(num_queries):
        topic = topics[i % len(topics)]
        qid = f"Q{i:05d}"
        query_text = f"evidence and findings for {topic}"
        query_rows.append((qid, query_text))

        relevant_docs = topic_to_docs[topic][:3]
        for pid in relevant_docs:
            qrels_rows.append((qid, "0", pid, "1"))

    triples_rows: List[Tuple[str, str, str]] = []
    all_doc_ids = [pid for pid, _ in corpus_rows]
    for i in range(num_triples):
        qid, _ = query_rows[i % num_queries]
        topic = topics[i % len(topics)]
        pos = topic_to_docs[topic][(i // len(topics)) % len(topic_to_docs[topic])]

        hard_topic = topics[(topics.index(topic) + 1) % len(topics)]
        neg_candidates = topic_to_docs[hard_topic] + all_doc_ids
        neg = neg_candidates[rng.randrange(len(neg_candidates))]
        while neg == pos:
            neg = neg_candidates[rng.randrange(len(neg_candidates))]

        triples_rows.append((qid, pos, neg))

    _write_tsv(processed_dir / "corpus.tsv", corpus_rows)
    _write_tsv(processed_dir / "queries.dev.tsv", query_rows)
    _write_tsv(processed_dir / "qrels.dev.tsv", qrels_rows)
    _write_tsv(processed_dir / "train_triples.tsv", triples_rows)

    meta = {
        "mode": "smoke",
        "num_docs": num_docs,
        "num_queries": num_queries,
        "num_train_triples": num_triples,
    }
    with (processed_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def _normalize_full_dataset(cfg: Dict[str, Any], raw_dir: Path, processed_dir: Path) -> Dict[str, Any]:
    extracted_dir = raw_dir / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    for archive in sorted(raw_dir.glob("*.tar.gz")):
        _safe_extract_tar(archive, extracted_dir)

    collection_path = _find_first(extracted_dir, ["collection.tsv"])
    queries_path = _find_first(extracted_dir, ["queries.dev.tsv", "queries.dev.small.tsv"])
    triples_path = _find_first(extracted_dir, ["triples.train.small.tsv"])

    qrels_dev_path = raw_dir / "qrels.dev.tsv"
    if not qrels_dev_path.exists():
        qrels_dev_path = _find_first(extracted_dir, ["qrels.dev.tsv"])

    shutil.copy2(collection_path, processed_dir / "corpus.tsv")
    shutil.copy2(queries_path, processed_dir / "queries.dev.tsv")
    shutil.copy2(qrels_dev_path, processed_dir / "qrels.dev.tsv")

    triples_subset = int(cfg["data"].get("triples_subset", 0))
    with triples_path.open("r", encoding="utf-8") as src, (
        processed_dir / "train_triples.tsv"
    ).open("w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if triples_subset > 0 and i >= triples_subset:
                break
            dst.write(line)

    meta = {
        "mode": "full",
        "collection_source": str(collection_path),
        "queries_source": str(queries_path),
        "qrels_source": str(qrels_dev_path),
        "triples_source": str(triples_path),
        "triples_subset": triples_subset,
    }
    with (processed_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def _download_msmarco(cfg: Dict[str, Any], raw_dir: Path) -> Dict[str, Any]:
    verify_checksums = bool(cfg["data"].get("verify_checksums", True))
    manifest: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "files": [],
    }

    for entry in MSMARCO_FILES:
        target = raw_dir / entry["name"]
        _download_with_resume(entry["url"], target)
        checksum = sha256_file(target)
        expected = entry.get("sha256")
        verified = (expected is not None and checksum == expected) if verify_checksums else False

        manifest["files"].append(
            {
                "name": entry["name"],
                "url": entry["url"],
                "size_bytes": target.stat().st_size,
                "sha256": checksum,
                "expected_sha256": expected,
                "verified": verified,
                "verification_mode": "strict" if expected else "logged_only",
            }
        )

    manifest_path = raw_dir / "download_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def prepare_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    paths = ensure_directories(cfg)
    raw_dir = paths["raw_dir"]
    processed_dir = paths["processed_dir"]

    for required in [raw_dir, processed_dir]:
        required.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "mode": cfg["data"]["mode"],
    }

    if cfg["data"]["mode"] == "smoke":
        summary.update(_prepare_smoke_dataset(cfg, processed_dir))
    else:
        if cfg["data"].get("download", True):
            summary["download"] = _download_msmarco(cfg, raw_dir)
        summary["normalized"] = _normalize_full_dataset(cfg, raw_dir, processed_dir)

    with (processed_dir / "prepare_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _read_tsv(path: Path, expected_cols: int) -> List[List[str]]:
    rows: List[List[str]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row:
                continue
            if len(row) < expected_cols:
                continue
            rows.append(row)
    return rows


def load_processed_dataset(cfg: Dict[str, Any]) -> ProcessedDataset:
    paths = resolve_paths(cfg)
    processed_dir = paths["processed_dir"]

    corpus_rows = _read_tsv(processed_dir / "corpus.tsv", expected_cols=2)
    query_rows = _read_tsv(processed_dir / "queries.dev.tsv", expected_cols=2)
    qrels_rows = _read_tsv(processed_dir / "qrels.dev.tsv", expected_cols=4)
    triples_rows = _read_tsv(processed_dir / "train_triples.tsv", expected_cols=3)

    corpus = {row[0]: row[1] for row in corpus_rows}
    queries = {row[0]: row[1] for row in query_rows}

    qrels: Dict[str, Dict[str, int]] = {}
    for row in qrels_rows:
        qid, _, pid, rel = row[0], row[1], row[2], int(row[3])
        qrels.setdefault(qid, {})[pid] = rel

    triples: List[Tuple[str, str, str]] = [(row[0], row[1], row[2]) for row in triples_rows]

    return ProcessedDataset(corpus=corpus, queries=queries, qrels=qrels, triples=triples)
