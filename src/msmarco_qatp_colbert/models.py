"""PyTorch retrieval models for DPR and ColBERT-style scoring."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (x * mask_f).sum(dim=1) / denom


class MeanTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.proj = nn.Linear(embedding_dim, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids.ne(0)
        x = self.embedding(token_ids)
        pooled = _masked_mean(x, mask)
        pooled = self.norm(self.proj(pooled))
        return F.normalize(pooled, p=2, dim=-1)


class DPRBiEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.query_encoder = MeanTextEncoder(vocab_size, embedding_dim)
        self.doc_encoder = MeanTextEncoder(vocab_size, embedding_dim)

    def score_pairs(self, query_ids: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
        q = self.query_encoder(query_ids)
        d = self.doc_encoder(doc_ids)
        return (q * d).sum(dim=-1)

    def encode_queries(self, query_ids: torch.Tensor) -> torch.Tensor:
        return self.query_encoder(query_ids)

    def encode_docs(self, doc_ids: torch.Tensor) -> torch.Tensor:
        return self.doc_encoder(doc_ids)


class QueryAdaptiveColBERT(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.query_proj = nn.Linear(embedding_dim, embedding_dim)
        self.doc_proj = nn.Linear(embedding_dim, embedding_dim)
        self.query_norm = nn.LayerNorm(embedding_dim)
        self.doc_norm = nn.LayerNorm(embedding_dim)

        # Query-conditioned token gating and adaptive keep-ratio head.
        self.token_gate = nn.Linear(embedding_dim * 2, 1)
        self.keep_ratio_head = nn.Linear(embedding_dim, 1)

    def _encode_tokens(self, token_ids: torch.Tensor, *, is_query: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = token_ids.ne(0)
        x = self.embedding(token_ids)
        if is_query:
            x = self.query_norm(self.query_proj(x))
        else:
            x = self.doc_norm(self.doc_proj(x))
        x = F.normalize(x, p=2, dim=-1)
        return x, mask

    def encode_doc_tokens(self, doc_ids: torch.Tensor) -> torch.Tensor:
        x, _ = self._encode_tokens(doc_ids, is_query=False)
        return x

    def _adaptive_keep_ratio(self, q_repr: torch.Tensor) -> torch.Tensor:
        # Bound to [0.1, 1.0] to avoid dropping all tokens.
        ratio = torch.sigmoid(self.keep_ratio_head(q_repr)).squeeze(-1)
        return 0.1 + 0.9 * ratio

    def score_pairs(
        self,
        query_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        token_gate_mode: str,
        static_keep_ratio: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        q_tok, q_mask = self._encode_tokens(query_ids, is_query=True)
        d_tok, d_mask = self._encode_tokens(doc_ids, is_query=False)

        batch_size, doc_len, _ = d_tok.shape
        q_repr = _masked_mean(q_tok, q_mask)

        if token_gate_mode == "none":
            hard_keep_mask = d_mask
            gate_scores = d_mask.float()
            keep_ratio = d_mask.float().sum(dim=1) / float(doc_len)
        else:
            if token_gate_mode == "adaptive":
                keep_ratio = self._adaptive_keep_ratio(q_repr)
            elif token_gate_mode == "static":
                keep_ratio = torch.full(
                    (batch_size,),
                    fill_value=float(static_keep_ratio),
                    dtype=d_tok.dtype,
                    device=d_tok.device,
                )
            else:
                raise ValueError(f"Unknown token_gate_mode: {token_gate_mode}")

            q_expand = q_repr.unsqueeze(1).expand(-1, doc_len, -1)
            gate_input = torch.cat([d_tok, q_expand], dim=-1)
            gate_scores = torch.sigmoid(self.token_gate(gate_input).squeeze(-1)) * d_mask.float()

            hard_keep_mask = torch.zeros_like(d_mask)
            for i in range(batch_size):
                valid_idx = torch.nonzero(d_mask[i], as_tuple=False).flatten()
                if valid_idx.numel() == 0:
                    continue
                k = max(1, int(round(float(keep_ratio[i].item()) * valid_idx.numel())))
                k = min(k, valid_idx.numel())
                valid_scores = gate_scores[i, valid_idx]
                topk = torch.topk(valid_scores, k=k, largest=True).indices
                selected = valid_idx[topk]
                hard_keep_mask[i, selected] = True

            gate_scores = gate_scores * hard_keep_mask.float()

        gated_docs = d_tok * gate_scores.unsqueeze(-1)
        sim = torch.einsum("bqd,bkd->bqk", q_tok, gated_docs)
        sim = sim.masked_fill(~hard_keep_mask.unsqueeze(1), -1e4)

        token_max = sim.max(dim=-1).values
        token_max = token_max * q_mask.float()
        denom = q_mask.float().sum(dim=-1).clamp(min=1.0)
        score = token_max.sum(dim=-1) / denom

        stats = {
            "keep_ratio": keep_ratio,
            "avg_keep_ratio": keep_ratio.mean(),
            "avg_gate_score": gate_scores.mean(),
        }
        return score, stats
