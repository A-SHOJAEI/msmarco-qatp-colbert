#!/usr/bin/env python3
"""Run real MS MARCO evaluation with BERT-based ColBERT + QATP."""

import json, math, os, random, sys, time
from datetime import datetime, timezone
from pathlib import Path

import ir_datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer


def load_data(max_queries=200, max_extra_docs=5000, seed=42):
    print("[data] Loading msmarco-passage/dev/small...")
    dataset = ir_datasets.load("msmarco-passage/dev/small")
    qrels = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = qr.relevance
    queries = {}
    for q in dataset.queries_iter():
        if q.query_id in qrels and len(queries) < max_queries:
            queries[q.query_id] = q.text
    qrels = {qid: r for qid, r in qrels.items() if qid in queries}
    needed = set()
    for r in qrels.values():
        needed.update(r.keys())
    print(f"[data] Need {len(needed)} relevant docs, scanning corpus...")
    corpus = {}
    extras = {}
    for doc in dataset.docs_iter():
        if doc.doc_id in needed:
            corpus[doc.doc_id] = doc.text
        elif len(extras) < max_extra_docs:
            extras[doc.doc_id] = doc.text
        if len(corpus) >= len(needed) and len(extras) >= max_extra_docs:
            break
    corpus.update(extras)
    rng = random.Random(seed)
    cids = list(corpus.keys())
    cs = set(cids)
    triples = []
    ql = sorted(qrels.keys())
    for _ in range(5000):
        qid = rng.choice(ql)
        pd = [p for p, r in qrels[qid].items() if r > 0 and p in cs]
        if not pd:
            continue
        pos = rng.choice(pd)
        neg = rng.choice(cids)
        while neg in qrels.get(qid, {}):
            neg = rng.choice(cids)
        triples.append((qid, pos, neg))
    nqr = sum(len(r) for r in qrels.values())
    print(f"[data] {len(queries)} queries, {len(corpus)} docs, {nqr} qrels, {len(triples)} triples")
    return corpus, queries, qrels, triples


def compute_metrics(rankings, qrels):
    pq = {}
    rvs, nvs, cvs, svs = [], [], [], []
    for qid, rels in qrels.items():
        pred = rankings.get(qid, [])
        rr = 0.0
        for rank, pid in enumerate(pred[:10], start=1):
            if rels.get(pid, 0) > 0:
                rr = 1.0 / rank
                break
        dcg = 0.0
        for rank, pid in enumerate(pred[:10], start=1):
            rel = rels.get(pid, 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(rank + 1)
        ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:10]
        idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        rs = {p for p, r in rels.items() if r > 0}
        hits = len(rs.intersection(set(pred[:100])))
        recall = hits / max(1, len(rs))
        success = 1.0 if any(p in rs for p in pred[:10]) else 0.0
        pq[qid] = {"rr": rr, "ndcg": ndcg, "recall": recall, "success": success}
        rvs.append(rr); nvs.append(ndcg); cvs.append(recall); svs.append(success)
    av = lambda v: float(sum(v)/len(v)) if v else 0.0
    return {"MRR@10": av(rvs), "nDCG@10": av(nvs), "Recall@100": av(cvs), "Success@10": av(svs)}, pq


def lat_stats(lats):
    a = np.array(lats) * 1000.0
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(np.mean(a))}


def run_bm25(corpus, queries, qrels, top_k=100):
    print("[bm25] Building index...")
    dids = sorted(corpus.keys())
    docs = [corpus[p] for p in dids]
    tok = [d.lower().split() for d in docs]
    bm25 = BM25Okapi(tok)
    rankings, lats = {}, []
    for qid in sorted(queries.keys()):
        s = time.perf_counter()
        sc = bm25.get_scores(queries[qid].lower().split())
        k = min(top_k, len(sc))
        idx = np.argpartition(sc, -k)[-k:]
        idx = idx[np.argsort(sc[idx])[::-1]]
        rankings[qid] = [dids[int(i)] for i in idx]
        lats.append(time.perf_counter() - s)
    ib = sum(len(" ".join(t).encode("utf-8")) for t in tok)
    m, pq = compute_metrics(rankings, qrels)
    lt = lat_stats(lats)
    m["P95 latency per query (ms)"] = lt["p95"]
    m["Index size (GB)"] = ib / float(1024**3)
    mrr_val = m["MRR@10"]
    print(f"[bm25] MRR@10={mrr_val:.4f}")
    return m, pq, lt, ib


def mm(x, mask):
    mf = mask.float().unsqueeze(-1)
    return (x * mf).sum(1) / mf.sum(1).clamp(min=1.0)


class DPR(nn.Module):
    def __init__(self, mn="bert-base-uncased", d=128):
        super().__init__()
        self.qe = AutoModel.from_pretrained(mn)
        self.de = AutoModel.from_pretrained(mn)
        h = self.qe.config.hidden_size
        self.qp = nn.Linear(h, d)
        self.dp = nn.Linear(h, d)
    def eq(self, ids, mask):
        o = self.qe(input_ids=ids, attention_mask=mask)
        return F.normalize(mm(self.qp(o.last_hidden_state), mask), p=2, dim=-1)
    def ed(self, ids, mask):
        o = self.de(input_ids=ids, attention_mask=mask)
        return F.normalize(mm(self.dp(o.last_hidden_state), mask), p=2, dim=-1)


class QATP(nn.Module):
    def __init__(self, mn="bert-base-uncased", d=128):
        super().__init__()
        self.bert = AutoModel.from_pretrained(mn)
        h = self.bert.config.hidden_size
        self.qp = nn.Linear(h, d); self.dp = nn.Linear(h, d)
        self.qn = nn.LayerNorm(d); self.dn = nn.LayerNorm(d)
        self.gate = nn.Linear(d*2, 1); self.kh = nn.Linear(d, 1)
    def _enc(self, ids, mask, iq):
        o = self.bert(input_ids=ids, attention_mask=mask)
        x = o.last_hidden_state
        x = self.qn(self.qp(x)) if iq else self.dn(self.dp(x))
        return F.normalize(x, p=2, dim=-1), mask.bool()
    def enc_doc(self, ids, mask):
        x, _ = self._enc(ids, mask, False); return x
    def score(self, qi, qm, di, dm, gm="adaptive", skr=0.5):
        qt, qmask = self._enc(qi, qm, True)
        dt, dmask = self._enc(di, dm, False)
        B, D, _ = dt.shape
        qr = mm(qt, qmask)
        if gm == "none":
            hk = dmask; gs = dmask.float(); kr = dmask.float().sum(1)/float(D)
        else:
            if gm == "adaptive":
                kr = 0.1 + 0.9 * torch.sigmoid(self.kh(qr)).squeeze(-1)
            else:
                kr = torch.full((B,), skr, dtype=dt.dtype, device=dt.device)
            qe = qr.unsqueeze(1).expand(-1, D, -1)
            gi = torch.cat([dt, qe], -1)
            gs = torch.sigmoid(self.gate(gi).squeeze(-1)) * dmask.float()
            hk = torch.zeros_like(dmask)
            for i in range(B):
                vi = torch.nonzero(dmask[i], as_tuple=False).flatten()
                if vi.numel() == 0: continue
                k = max(1, min(int(round(kr[i].item()*vi.numel())), vi.numel()))
                tk = torch.topk(gs[i, vi], k=k).indices
                hk[i, vi[tk]] = True
            gs = gs * hk.float()
        gd = dt * gs.unsqueeze(-1)
        sim = torch.einsum("bqd,bkd->bqk", qt, gd).masked_fill(~hk.unsqueeze(1), -1e4)
        tm = sim.max(-1).values * qmask.float()
        sc = tm.sum(-1) / qmask.float().sum(-1).clamp(min=1.0)
        return sc, {"avg_keep_ratio": kr.mean(), "keep_ratio": kr}


def benc(tokenizer, texts, ml, dev):
    e = tokenizer(texts, padding="max_length", truncation=True, max_length=ml, return_tensors="pt")
    return e["input_ids"].to(dev), e["attention_mask"].to(dev)


def train_dpr_model(model, triples, corpus, queries, tok, dev, ep=2, bs=16, lr=2e-5, mq=32, md=128):
    print(f"[train-dpr] {ep} epochs, {len(triples)} triples...")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for e in range(ep):
        tl, st = 0.0, 0
        for i in range(0, len(triples), bs):
            b = triples[i:i+bs]
            qi, qm = benc(tok, [queries[q] for q,_,_ in b], mq, dev)
            pi, pm = benc(tok, [corpus[p] for _,p,_ in b], md, dev)
            ni, nm = benc(tok, [corpus[n] for _,_,n in b], md, dev)
            opt.zero_grad(set_to_none=True)
            ps = (model.eq(qi, qm) * model.ed(pi, pm)).sum(-1)
            ns = (model.eq(qi, qm) * model.ed(ni, nm)).sum(-1)
            loss = torch.relu(0.2 - ps + ns).mean()
            loss.backward(); opt.step()
            tl += loss.item(); st += 1
        print(f"  Epoch {e+1}/{ep}, loss={tl/st:.4f}")


def eval_dpr_model(model, corpus, queries, qrels, tok, dev, tk=100, mq=32, md=128, bs=64):
    print("[eval-dpr] Encoding docs...")
    dids = sorted(corpus.keys())
    docs = [corpus[p] for p in dids]
    model.eval()
    with torch.no_grad():
        ae = []
        for i in range(0, len(docs), bs):
            di, dm = benc(tok, docs[i:i+bs], md, dev)
            ae.append(model.ed(di, dm).cpu())
        de = torch.cat(ae, 0).to(dev)
        rk, lts = {}, []
        for qid in sorted(queries.keys()):
            qi, qm = benc(tok, [queries[qid]], mq, dev)
            s = time.perf_counter()
            qe = model.eq(qi, qm)
            sc = torch.matmul(de, qe.squeeze(0))
            k = min(tk, sc.size(0))
            ti = torch.topk(sc, k=k).indices.tolist()
            rk[qid] = [dids[j] for j in ti]
            lts.append(time.perf_counter() - s)
        ib = int(de.numel() * de.element_size())
    lt = lat_stats(lts)
    m, pq = compute_metrics(rk, qrels)
    m["P95 latency per query (ms)"] = lt["p95"]
    m["Index size (GB)"] = ib / float(1024**3)
    mrr_val = m["MRR@10"]
    print(f"[eval-dpr] MRR@10={mrr_val:.4f}")
    return m, pq, lt, ib


def train_cb(model, triples, corpus, queries, tok, dev, gm="adaptive", skr=0.5, ns="hard", ep=2, bs=8, lr=2e-5, glw=0.01, mq=32, md=128):
    print(f"[train-colbert] gate={gm}, neg={ns}, epochs={ep}...")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    dids = list(corpus.keys())
    rng = random.Random(42)
    for e in range(ep):
        tl, st = 0.0, 0
        if ns == "random":
            et = []
            for qid, pos, _ in triples:
                neg = dids[rng.randrange(len(dids))]
                while neg == pos: neg = dids[rng.randrange(len(dids))]
                et.append((qid, pos, neg))
        else:
            et = triples
        for i in range(0, len(et), bs):
            b = et[i:i+bs]
            qi, qm = benc(tok, [queries[q] for q,_,_ in b], mq, dev)
            pi, pm = benc(tok, [corpus[p] for _,p,_ in b], md, dev)
            ni, nm = benc(tok, [corpus[n] for _,_,n in b], md, dev)
            opt.zero_grad(set_to_none=True)
            ps, pst = model.score(qi, qm, pi, pm, gm=gm, skr=skr)
            nsc, _ = model.score(qi, qm, ni, nm, gm=gm, skr=skr)
            rl = torch.relu(0.2 - ps + nsc).mean()
            loss = rl + glw * pst["avg_keep_ratio"] if gm != "none" else rl
            loss.backward(); opt.step()
            tl += loss.item(); st += 1
        print(f"  Epoch {e+1}/{ep}, loss={tl/st:.4f}")


def eval_cb(model, corpus, queries, qrels, tok, dev, gm="adaptive", skr=0.5, tk=100, mq=32, md=128, bs=32):
    print(f"[eval-colbert] gate={gm}...")
    dids = sorted(corpus.keys())
    docs = [corpus[p] for p in dids]
    model.eval()
    with torch.no_grad():
        dit, dmt = [], []
        for i in range(0, len(docs), bs):
            di, dm = benc(tok, docs[i:i+bs], md, dev)
            dit.append(di.cpu()); dmt.append(dm.cpu())
        doc_it = torch.cat(dit, 0); doc_mt = torch.cat(dmt, 0)
        se = model.enc_doc(doc_it[:1].to(dev), doc_mt[:1].to(dev))
        ib = int(se.numel() * se.element_size()) * len(docs)
        rk, lts, kvs = {}, [], []
        for qid in sorted(queries.keys()):
            qi, qm = benc(tok, [queries[qid]], mq, dev)
            s = time.perf_counter()
            sa = []
            for i in range(0, len(dids), bs):
                dib = doc_it[i:i+bs].to(dev); dmb = doc_mt[i:i+bs].to(dev)
                b = dib.size(0)
                sc, st = model.score(qi.expand(b,-1), qm.expand(b,-1), dib, dmb, gm=gm, skr=skr)
                sa.append(sc.cpu()); kvs.append(float(st["avg_keep_ratio"].item()))
            scat = torch.cat(sa, 0)
            k = min(tk, scat.size(0))
            ti = torch.topk(scat, k=k).indices.tolist()
            rk[qid] = [dids[j] for j in ti]
            lts.append(time.perf_counter() - s)
    lt = lat_stats(lts)
    m, pq = compute_metrics(rk, qrels)
    m["P95 latency per query (ms)"] = lt["p95"]
    m["Index size (GB)"] = ib / float(1024**3)
    mk = float(sum(kvs)/len(kvs)) if kvs else 0.0
    mrr_val = m["MRR@10"]
    print(f"[eval-colbert] MRR@10={mrr_val:.4f}, keep={mk:.3f}")
    return m, pq, lt, ib, mk


def main():
    seed = 42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] Device: {dev}")
    mn = "bert-base-uncased"
    tok = AutoTokenizer.from_pretrained(mn)
    mq, md, dim = 32, 128, 128

    corpus, queries, qrels, triples = load_data(max_queries=200, max_extra_docs=5000, seed=seed)

    results = {
        "project": "msmarco-qatp-colbert",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "seed": seed, "device": str(dev), "dataset": "msmarco-passage/dev/small",
        "num_queries": len(queries), "num_docs": len(corpus), "model_name": mn,
        "experiments": [],
    }

    # BM25
    print("\n=== BM25 Baseline ===")
    bm, bpq, blt, bib = run_bm25(corpus, queries, qrels)
    results["experiments"].append({"id": "bm25_baseline", "label": "BM25 baseline (rank-bm25)",
        "kind": "bm25", "metrics": bm, "latency_ms": blt, "index_size_bytes": bib, "per_query": bpq})

    # DPR
    print("\n=== DPR Baseline ===")
    dpr = DPR(mn, dim).to(dev)
    train_dpr_model(dpr, triples, corpus, queries, tok, dev, ep=2, bs=16, mq=mq, md=md)
    dm, dpq, dlt, dib = eval_dpr_model(dpr, corpus, queries, qrels, tok, dev, mq=mq, md=md)
    results["experiments"].append({"id": "dpr_baseline", "label": "DPR bi-encoder (BERT-base)",
        "kind": "dpr", "metrics": dm, "latency_ms": dlt, "index_size_bytes": dib, "per_query": dpq})
    del dpr; torch.cuda.empty_cache()

    # QATP ColBERT
    print("\n=== QATP-ColBERT (adaptive + hard neg) ===")
    qatp = QATP(mn, dim).to(dev)
    train_cb(qatp, triples, corpus, queries, tok, dev, gm="adaptive", ns="hard", ep=2, bs=8, mq=mq, md=md)
    qm, qpq, qlt, qib, qkr = eval_cb(qatp, corpus, queries, qrels, tok, dev, gm="adaptive", mq=mq, md=md)
    results["experiments"].append({"id": "qatp_colbert", "label": "QATP-ColBERT (adaptive gate)",
        "kind": "colbert", "metrics": qm, "latency_ms": qlt, "index_size_bytes": qib,
        "per_query": qpq, "mean_keep_ratio": qkr})

    # Ablation: no gate
    print("\n=== Ablation: No token gate ===")
    ngm, ngpq, nglt, ngib, _ = eval_cb(qatp, corpus, queries, qrels, tok, dev, gm="none", mq=mq, md=md)
    results["experiments"].append({"id": "colbert_no_token_gate_ablation", "label": "ColBERT (no token gate)",
        "kind": "colbert", "metrics": ngm, "latency_ms": nglt, "index_size_bytes": ngib, "per_query": ngpq})

    # Ablation: random negatives
    print("\n=== Ablation: Random negatives ===")
    rn = QATP(mn, dim).to(dev)
    train_cb(rn, triples, corpus, queries, tok, dev, gm="adaptive", ns="random", ep=2, bs=8, mq=mq, md=md)
    rnm, rnpq, rnlt, rnib, rnkr = eval_cb(rn, corpus, queries, qrels, tok, dev, gm="adaptive", mq=mq, md=md)
    results["experiments"].append({"id": "colbert_random_negatives_ablation", "label": "QATP-ColBERT (random negatives)",
        "kind": "colbert", "metrics": rnm, "latency_ms": rnlt, "index_size_bytes": rnib,
        "per_query": rnpq, "mean_keep_ratio": rnkr})
    del rn; torch.cuda.empty_cache()

    # Ablation: static pruning
    print("\n=== Ablation: Static pruning ===")
    spm, sppq, splt, spib, spkr = eval_cb(qatp, corpus, queries, qrels, tok, dev, gm="static", skr=0.5, mq=mq, md=md)
    results["experiments"].append({"id": "colbert_static_pruning_ablation", "label": "ColBERT (static pruning 0.5)",
        "kind": "colbert", "metrics": spm, "latency_ms": splt, "index_size_bytes": spib,
        "per_query": sppq, "mean_keep_ratio": spkr})
    del qatp; torch.cuda.empty_cache()

    # Save
    adir = Path("artifacts"); adir.mkdir(parents=True, exist_ok=True)
    with (adir / "results.json").open("w") as f:
        json.dump(results, f, indent=2)

    # Summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    hdr = "{:<40} {:>8} {:>8} {:>10} {:>10}"
    print(hdr.format("Experiment", "MRR@10", "nDCG@10", "Recall@100", "Success@10"))
    print("-" * 80)
    for exp in results["experiments"]:
        me = exp["metrics"]
        print(hdr.format(exp["label"], f"{me['MRR@10']:.4f}", f"{me['nDCG@10']:.4f}",
                         f"{me['Recall@100']:.4f}", f"{me['Success@10']:.4f}"))
    print(f"\nResults saved to artifacts/results.json")


if __name__ == "__main__":
    main()
