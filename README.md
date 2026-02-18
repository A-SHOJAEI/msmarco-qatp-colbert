# msmarco-qatp-colbert

Query-Adaptive Token Pruning for ColBERT-style late-interaction passage retrieval on MS MARCO.

## Overview

This repository implements a ColBERT-style late-interaction retrieval model augmented with a query-adaptive token pruning (QATP) mechanism. The core idea is to learn a per-query gating policy that selectively prunes document tokens during late interaction scoring, aiming to reduce retrieval latency and index size while preserving ranking quality.

**No evaluation results are included in this repository.** The framework must be run on actual MS MARCO data to produce real metrics.

## Architecture

### Models

- **BM25 baseline**: Lexical retrieval using `rank-bm25` (BM25Okapi).
- **DPR bi-encoder**: Dense dual-encoder with mean-pooled embeddings and cosine-like dot-product scoring.
- **QATP-ColBERT**: Late-interaction model with a query-conditioned token gate and an adaptive keep-ratio head (bounded to `[0.1, 1.0]`).

### Token Gating Modes

| Mode | Description |
| --- | --- |
| `adaptive` | Learned per-query keep ratio via sigmoid head |
| `static` | Fixed keep ratio (e.g., 0.5) |
| `none` | No gating; standard ColBERT late interaction |

### Training

- Pairwise margin loss on (query, positive, negative) triples.
- Optional gate regularization: `gate_loss_weight * mean_keep_ratio` encourages pruning.
- Supports hard negatives (from dataset triples) and random negative sampling.

### Evaluation Metrics

- `MRR@10`, `nDCG@10`, `Recall@100`, `Success@10`
- P95 query latency (ms), serialized index size
- Paired bootstrap significance tests on per-query reciprocal rank vectors

## Experiments

The framework runs six experiment variants:

| ID | Variant | Key change |
| --- | --- | --- |
| `bm25_baseline` | Lexical BM25 | Non-neural sparse retrieval |
| `dpr_baseline` | DPR bi-encoder | Dense dual-encoder baseline |
| `qatp_colbert` | Main method | Adaptive token gate + hard negatives |
| `colbert_no_token_gate_ablation` | Ablation | Gate disabled (`token_gate=none`) |
| `colbert_random_negatives_ablation` | Ablation | Random negatives only |
| `colbert_static_pruning_ablation` | Ablation | Fixed keep ratio (0.5) |

## Dataset

This project uses the [MS MARCO Passage Ranking](https://microsoft.github.io/msmarco/) dataset. The data pipeline supports two modes:

- **`smoke`**: Generates a small synthetic dataset for testing the pipeline end-to-end (not for benchmarking).
- **`full`**: Downloads and processes the official MS MARCO passage ranking data from Microsoft's servers.

The `full` mode downloads: `collection.tar.gz`, `queries.tar.gz`, `qrels.train.tsv`, `qrels.dev.tsv`, `triples.train.small.tar.gz`, and `top1000.dev.tar.gz`.

## Usage

### Pipeline (lightweight models, smoke or full data)

```bash
make setup
make all CONFIG=configs/smoke.yaml    # Quick pipeline test with synthetic data
make all CONFIG=configs/full.yaml     # Full MS MARCO evaluation (GPU recommended)
```

Individual stages:

```bash
make data   CONFIG=configs/full.yaml
make train  CONFIG=configs/full.yaml
make eval   CONFIG=configs/full.yaml
make report CONFIG=configs/full.yaml
```

### Real evaluation with BERT-based models

For evaluation using pretrained BERT encoders on actual MS MARCO dev queries (requires GPU, `transformers`, and `ir_datasets`):

```bash
pip install ir_datasets transformers
python run_real_eval.py
```

This script:
- Loads MS MARCO passage dev/small via `ir_datasets`
- Trains and evaluates BM25, DPR (BERT-base), and QATP-ColBERT variants
- Writes results to `artifacts/results.json`

### Output Artifacts

After a run, results are saved to `artifacts/`:
- `artifacts/results.json` -- per-query metrics and aggregate scores
- `artifacts/report.md` -- formatted summary table
- `artifacts/training_summary.json` -- training loss curves
- `artifacts/checkpoints/*.pt` -- model checkpoints

## Project Structure

```
configs/
  smoke.yaml          # Quick pipeline test config (synthetic data, CPU)
  full.yaml           # Full MS MARCO config (GPU)
src/msmarco_qatp_colbert/
  cli.py              # Command-line entrypoints
  config.py           # YAML config loading and validation
  constants.py        # MS MARCO URLs and experiment labels
  dataset.py          # Data download, preprocessing, loading
  evaluation.py       # Ranking and metric computation
  models.py           # DPR and ColBERT PyTorch models
  reporting.py        # Report generation with significance tests
  reproducibility.py  # Seed and determinism helpers
  tokenizer.py        # Regex word tokenizer with vocab
  training.py         # Training loops for DPR and ColBERT variants
scripts/
  setup_venv.sh       # Virtual environment bootstrap
run_real_eval.py      # Standalone BERT-based evaluation script
```

## Requirements

- Python 3.9+
- PyTorch 2.2+
- See `requirements.txt` for the lightweight pipeline
- For `run_real_eval.py`: additionally `transformers` and `ir_datasets`

## Limitations

- The lightweight pipeline uses a simple regex tokenizer and shallow encoders, not full Transformer backbones. Results from this pipeline are not comparable to published ColBERT/DPR numbers.
- The BM25 experiment uses `rank-bm25` rather than Pyserini/Anserini.
- Latency and index size measurements are in-process approximations.
- Checksum verification for MS MARCO downloads is logged but not strictly enforced (expected SHA256 values are not hardcoded).

## License

This project is for research purposes. MS MARCO data is subject to [Microsoft's Terms and Conditions](https://microsoft.github.io/msmarco/).
