import json
import os
import random
import shutil
from pathlib import Path

import bm25s
import numpy as np
import Stemmer
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from metrics import evaluate_recall, print_metrics
from split_data import load_train_val_split


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_reviews(reviews):
    parts = []
    for r in reviews:
        title = (r.get("title") or "").strip()
        text = (r.get("text") or "").strip()
        combined = f"{title} {text}".strip()
        if combined:
            parts.append(combined)
    return " | ".join(parts)


def format_item(item):
    title = (item.get("title") or "").strip()
    store = (item.get("store") or "").strip()
    features = item.get("features") or []
    if isinstance(features, list):
        features = " ".join(str(x).strip() for x in features if x)
    desc = item.get("description") or []
    if isinstance(desc, list):
        desc = " ".join(str(x).strip() for x in desc if x)
    return f"{title} | {store} | {features} | {desc}".strip()


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def encode_texts(texts, tokenizer, model, device, batch_size=128, max_length=224, desc="Encoding"):
    embs = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(**enc)
                pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
                pooled = F.normalize(pooled, p=2, dim=1)
            embs.append(pooled.float().cpu())
    return torch.cat(embs, dim=0)


def minmax_norm(scores):
    arr = np.asarray(scores, dtype=np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-9:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def mine_pseudo_labels(
    test_queries,
    catalog_ids,
    corpus_texts,
    prod_texts,
    bi_ckpt,
    ce_ckpt,
    device,
    top_n=5000,
    alpha=0.80,
    w=0.50,
):
    print("Mining pseudo-labels with Hybrid + Cross-encoder...")
    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    test_texts = [format_reviews(q["reviews"]) for q in test_queries]
    query_tokens = bm25s.tokenize(test_texts, stopwords="en", stemmer=stemmer)
    bm25_idx, bm25_scores = retriever.retrieve(query_tokens, k=100)

    bi_tok = AutoTokenizer.from_pretrained(bi_ckpt)
    bi_model = AutoModel.from_pretrained(bi_ckpt).to(device)
    cat_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, desc="Catalog Bi-encoder")
    test_embs = encode_texts(test_texts, bi_tok, bi_model, device, desc="Test Bi-encoder")
    del bi_model
    torch.cuda.empty_cache()

    cat_embs_gpu = cat_embs.to(device)
    top20_cands = []
    top20_hyb_scores = []

    for start in tqdm(range(0, len(test_queries), 256), desc="Hybrid Top-20"):
        end = min(start + 256, len(test_queries))
        sims = torch.matmul(test_embs[start:end].to(device), cat_embs_gpu.T)
        bi_vals, bi_inds = torch.topk(sims, k=100, dim=1)
        bi_vals = bi_vals.cpu().numpy()
        bi_inds = bi_inds.cpu().numpy()

        for offset in range(end - start):
            qi = start + offset
            bm_map = dict(zip(bm25_idx[qi].tolist(), minmax_norm(bm25_scores[qi]).tolist()))
            bi_map = dict(zip(bi_inds[offset].tolist(), minmax_norm(bi_vals[offset]).tolist()))
            union_ids = set(bm_map.keys()) | set(bi_map.keys())
            scored = []
            for idx in union_ids:
                hyb = alpha * bi_map.get(idx, 0.0) + (1.0 - alpha) * bm_map.get(idx, 0.0)
                scored.append((hyb, catalog_ids[idx]))
            scored.sort(reverse=True)
            top20 = scored[:20]
            top20_hyb_scores.append([s for s, _ in top20])
            top20_cands.append([cid for _, cid in top20])

    del cat_embs_gpu
    torch.cuda.empty_cache()

    ce_tok = AutoTokenizer.from_pretrained(ce_ckpt)
    ce_model = AutoModelForSequenceClassification.from_pretrained(ce_ckpt).to(device)
    ce_model.eval()

    candidates_with_margin = []
    with torch.no_grad():
        for q, q_text, cands, hyb_scores in tqdm(
            zip(test_queries, test_texts, top20_cands, top20_hyb_scores),
            total=len(test_queries),
            desc="CE Top-20 Rerank",
        ):
            enc = ce_tok(
                [q_text] * len(cands),
                [prod_texts[cid] for cid in cands],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ce_logits = ce_model(**enc).logits.squeeze(-1).float().cpu().numpy()

            fusion = w * minmax_norm(ce_logits) + (1.0 - w) * minmax_norm(hyb_scores)
            order = np.argsort(-fusion)
            margin = float(fusion[order[0]] - fusion[order[1]])
            top1_id = cands[int(order[0])]
            candidates_with_margin.append((margin, q, top1_id))

    del ce_model
    torch.cuda.empty_cache()

    candidates_with_margin.sort(key=lambda x: x[0], reverse=True)
    selected = candidates_with_margin[:top_n]
    print(f"Selected {len(selected)} pseudo-labels (min margin: {selected[-1][0]:.4f})")

    pseudo_rows = []
    for _, q, item_id in selected:
        pseudo_rows.append({"query_id": q["query_id"], "reviews": q["reviews"], "item_id": item_id})
    return pseudo_rows


class BiPairDataset(Dataset):
    def __init__(self, rows, pid2text):
        self.rows = rows
        self.pid2text = pid2text

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return format_reviews(row["reviews"]), self.pid2text[row["item_id"]]


def make_bi_collate_fn(tokenizer, max_length=224):
    def collate_fn(batch):
        q_texts, d_texts = zip(*batch)
        q_enc = tokenizer(list(q_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        d_enc = tokenizer(list(d_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return q_enc, d_enc

    return collate_fn


def build_top_k_run(query_rows, q_embs, d_embs, item_ids, top_k=100, chunk_size=500):
    run = {}
    d_embs_t = d_embs.T
    for start in range(0, len(query_rows), chunk_size):
        end = min(start + chunk_size, len(query_rows))
        sims = q_embs[start:end] @ d_embs_t
        _, top_indices = torch.topk(sims, k=top_k, dim=1)
        for offset, indices in enumerate(top_indices.tolist()):
            qid = query_rows[start + offset]["query_id"]
            run[qid] = [item_ids[idx] for idx in indices]
    return run


class CrossTrainDataset(Dataset):
    def __init__(self, rows, prod_texts, all_item_ids, num_negs=3):
        self.rows = rows
        self.prod_texts = prod_texts
        self.all_item_ids = all_item_ids
        self.num_negs = num_negs

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        q_text = format_reviews(row["reviews"])
        pos_id = row["item_id"]
        negs = []
        while len(negs) < self.num_negs:
            cand = random.choice(self.all_item_ids)
            if cand != pos_id and cand not in negs:
                negs.append(cand)
        cand_texts = [self.prod_texts[pos_id]] + [self.prod_texts[n] for n in negs]
        return q_text, cand_texts


def make_ce_collate_fn(tokenizer, max_length=256):
    def collate_fn(batch):
        queries, docs = [], []
        for q_text, cand_texts in batch:
            for d_text in cand_texts:
                queries.append(q_text)
                docs.append(d_text)
        enc = tokenizer(queries, docs, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return enc, len(batch), len(batch[0][1])

    return collate_fn


def evaluate_cross_encoder(model, tokenizer, val_data, val_cands, prod_texts, device, batch_size=256, max_length=256):
    model.eval()
    val_run = {}
    with torch.no_grad():
        for row, cand_ids in tqdm(zip(val_data, val_cands), total=len(val_data), desc="Val Rerank"):
            q_text = format_reviews(row["reviews"])
            scores = []
            for i in range(0, len(cand_ids), batch_size):
                batch_ids = cand_ids[i : i + batch_size]
                enc = tokenizer(
                    [q_text] * len(batch_ids),
                    [prod_texts[cid] for cid in batch_ids],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(**enc).logits.squeeze(-1)
                scores.extend(logits.float().cpu().tolist())
            val_run[row["query_id"]] = [cid for _, cid in sorted(zip(scores, cand_ids), reverse=True)]
    return evaluate_recall(val_data, val_run, ks=(10, 50, 100))


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bi_init_ckpt = "checkpoints/biencoder_bs64_best"
    ce_init_ckpt = "checkpoints/cross_encoder_best"
    bi_st_ckpt = "checkpoints/biencoder_st_best"
    ce_st_ckpt = "checkpoints/cross_encoder_st_best"

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open("test_queries.json", "r", encoding="utf-8") as f:
        test_queries = json.load(f)

    train_rows, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)
    cat_ids = [item["item_id"] for item in catalog]
    corpus_texts = [format_item(item) for item in catalog]
    prod_texts = dict(zip(cat_ids, corpus_texts))
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    pseudo_rows = mine_pseudo_labels(
        test_queries,
        cat_ids,
        corpus_texts,
        prod_texts,
        bi_init_ckpt,
        ce_init_ckpt,
        device,
        top_n=5000,
    )
    combined_rows = train_rows + pseudo_rows

    if os.path.exists(bi_st_ckpt):
        shutil.rmtree(bi_st_ckpt)
    shutil.copytree(bi_init_ckpt, bi_st_ckpt)

    bi_tok = AutoTokenizer.from_pretrained(bi_init_ckpt)
    bi_model = AutoModel.from_pretrained(bi_init_ckpt).to(device)

    q_val_embs = encode_texts(val_texts, bi_tok, bi_model, device, desc="Bi Pre-ST Val")
    d_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, desc="Bi Pre-ST Catalog")
    pre_bi_scores = evaluate_recall(val_rows, build_top_k_run(val_rows, q_val_embs, d_embs, cat_ids, top_k=100), ks=(10, 50, 100))
    print_metrics(pre_bi_scores, "Bi-encoder Pre-ST Baseline")
    best_bi_r10 = pre_bi_scores[10] if 10 in pre_bi_scores else pre_bi_scores["Recall@10"]

    bi_loader = DataLoader(
        BiPairDataset(combined_rows, prod_texts),
        batch_size=64,
        shuffle=True,
        collate_fn=make_bi_collate_fn(bi_tok, max_length=224),
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    bi_epochs = 3
    bi_opt = torch.optim.AdamW(bi_model.parameters(), lr=1e-5, weight_decay=0.01)
    bi_steps = len(bi_loader) * bi_epochs
    bi_sched = get_cosine_schedule_with_warmup(bi_opt, int(bi_steps * 0.1), bi_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(1, bi_epochs + 1):
        bi_model.train()
        total_loss = 0.0
        for q_enc, d_enc in tqdm(bi_loader, desc=f"Bi ST Ep{epoch}"):
            q_enc = {k: v.to(device) for k, v in q_enc.items()}
            d_enc = {k: v.to(device) for k, v in d_enc.items()}
            bi_opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                q_out = bi_model(**q_enc)
                d_out = bi_model(**d_enc)
                q_emb = F.normalize(mean_pool(q_out.last_hidden_state, q_enc["attention_mask"]), p=2, dim=1)
                d_emb = F.normalize(mean_pool(d_out.last_hidden_state, d_enc["attention_mask"]), p=2, dim=1)
                logits = (q_emb @ d_emb.T) / 0.05
                loss = F.cross_entropy(logits, torch.arange(logits.size(0), device=device))
            scaler.scale(loss).backward()
            scaler.step(bi_opt)
            scaler.update()
            bi_sched.step()
            total_loss += loss.item()

        print(f"[Bi ST Ep{epoch}] Train Loss: {total_loss / len(bi_loader):.4f}")
        q_val_embs = encode_texts(val_texts, bi_tok, bi_model, device, desc=f"Bi ST Ep{epoch} Val")
        d_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, desc=f"Bi ST Ep{epoch} Catalog")
        scores = evaluate_recall(val_rows, build_top_k_run(val_rows, q_val_embs, d_embs, cat_ids, top_k=100), ks=(10, 50, 100))
        print_metrics(scores, f"Stage 3-3 Bi-encoder ST Ep{epoch}")

        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_bi_r10:
            best_bi_r10 = r10
            bi_model.save_pretrained(bi_st_ckpt)
            bi_tok.save_pretrained(bi_st_ckpt)
            print(f"[Bi ST Improved & Saved] Recall@10={best_bi_r10:.4f}")

    del bi_model
    torch.cuda.empty_cache()

    best_bi_model = AutoModel.from_pretrained(bi_st_ckpt).to(device)
    q_val_embs = encode_texts(val_texts, bi_tok, best_bi_model, device, desc="Final Bi Val")
    d_embs = encode_texts(corpus_texts, bi_tok, best_bi_model, device, desc="Final Bi Catalog")
    val_run = build_top_k_run(val_rows, q_val_embs, d_embs, cat_ids, top_k=100)
    val_cands = [val_run[row["query_id"]] for row in val_rows]
    del best_bi_model
    torch.cuda.empty_cache()

    if os.path.exists(ce_st_ckpt):
        shutil.rmtree(ce_st_ckpt)
    shutil.copytree(ce_init_ckpt, ce_st_ckpt)

    ce_tok = AutoTokenizer.from_pretrained(ce_init_ckpt)
    ce_model = AutoModelForSequenceClassification.from_pretrained(ce_init_ckpt).to(device)
    pre_ce_scores = evaluate_cross_encoder(ce_model, ce_tok, val_rows, val_cands, prod_texts, device)
    print_metrics(pre_ce_scores, "Cross-encoder Pre-ST Baseline")
    best_ce_r10 = pre_ce_scores[10] if 10 in pre_ce_scores else pre_ce_scores["Recall@10"]

    ce_loader = DataLoader(
        CrossTrainDataset(combined_rows, prod_texts, cat_ids, num_negs=3),
        batch_size=16,
        shuffle=True,
        num_workers=2,
        collate_fn=make_ce_collate_fn(ce_tok, max_length=256),
    )
    ce_epochs = 2
    ce_opt = torch.optim.AdamW(ce_model.parameters(), lr=1e-5, weight_decay=0.01)
    ce_steps = len(ce_loader) * ce_epochs
    ce_sched = get_cosine_schedule_with_warmup(ce_opt, int(ce_steps * 0.1), ce_steps)

    for epoch in range(1, ce_epochs + 1):
        ce_model.train()
        total_loss = 0.0
        for enc, bsz, n_cand in tqdm(ce_loader, desc=f"CE ST Ep{epoch}"):
            enc = {k: v.to(device) for k, v in enc.items()}
            targets = torch.zeros(bsz, dtype=torch.long, device=device)
            ce_opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = ce_model(**enc).logits.view(bsz, n_cand)
                loss = F.cross_entropy(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(ce_opt)
            scaler.update()
            ce_sched.step()
            total_loss += loss.item()

        print(f"[CE ST Ep{epoch}] Train Loss: {total_loss / len(ce_loader):.4f}")
        scores = evaluate_cross_encoder(ce_model, ce_tok, val_rows, val_cands, prod_texts, device)
        print_metrics(scores, f"Stage 3-3 Cross-encoder ST Ep{epoch}")

        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_ce_r10:
            best_ce_r10 = r10
            ce_model.save_pretrained(ce_st_ckpt)
            ce_tok.save_pretrained(ce_st_ckpt)
            print(f"[CE ST Improved & Saved] Recall@10={best_ce_r10:.4f}")

    print(f"Stage 3-3 Complete | Best Bi Recall@10={best_bi_r10:.4f} | Best CE Recall@10={best_ce_r10:.4f}")


if __name__ == "__main__":
    main()