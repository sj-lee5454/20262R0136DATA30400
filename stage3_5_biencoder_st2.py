import json
import os
import random
import shutil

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


def encode_texts(texts, tokenizer, model, device, batch_size=128, max_length=320, desc="Encoding"):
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


def mine_pseudo_and_negs(
    test_queries,
    cat_ids,
    corpus_texts,
    prod_texts,
    bi_ckpt,
    ce_ckpt,
    device,
    alpha=0.75,
    w=0.50,
    top_n=8000,
):
    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    test_texts = [format_reviews(q["reviews"]) for q in test_queries]
    query_tokens = bm25s.tokenize(test_texts, stopwords="en", stemmer=stemmer)
    bm25_idx, bm25_scores = retriever.retrieve(query_tokens, k=100)

    bi_tok = AutoTokenizer.from_pretrained(bi_ckpt)
    bi_model = AutoModel.from_pretrained(bi_ckpt).to(device)
    cat_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, max_length=320, desc="Mining Catalog")
    test_embs = encode_texts(test_texts, bi_tok, bi_model, device, max_length=320, desc="Mining Test")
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
            scored = sorted(
                ((alpha * bi_map.get(idx, 0.0) + (1.0 - alpha) * bm_map.get(idx, 0.0), cat_ids[idx]) for idx in union_ids),
                reverse=True,
            )[:20]
            top20_hyb_scores.append([s for s, _ in scored])
            top20_cands.append([cid for _, cid in scored])

    del cat_embs_gpu
    torch.cuda.empty_cache()

    ce_tok = AutoTokenizer.from_pretrained(ce_ckpt)
    ce_model = AutoModelForSequenceClassification.from_pretrained(ce_ckpt).to(device)
    ce_model.eval()

    scored_queries = []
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
                max_length=320,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ce_logits = ce_model(**enc).logits.squeeze(-1).float().cpu().numpy()

            fused = w * minmax_norm(ce_logits) + (1.0 - w) * minmax_norm(hyb_scores)
            order = np.argsort(-fused)
            margin = float(fused[order[0]] - fused[order[1]])
            top1_id = cands[int(order[0])]
            hard_pool = [cands[int(idx)] for idx in order[3:20]]
            scored_queries.append((margin, q, top1_id, hard_pool))

    del ce_model
    torch.cuda.empty_cache()

    scored_queries.sort(key=lambda x: x[0], reverse=True)
    selected = scored_queries[:top_n]
    print(f"Selected {len(selected):,} pseudo-labels (min margin: {selected[-1][0]:.4f})")

    pseudo_rows = []
    pseudo_negs = {}
    for _, q, item_id, hard_pool in selected:
        pseudo_rows.append({"query_id": q["query_id"], "reviews": q["reviews"], "item_id": item_id})
        pseudo_negs[q["query_id"]] = hard_pool
    return pseudo_rows, pseudo_negs


class BiHardNegDataset(Dataset):
    def __init__(self, rows, prod_texts, hard_negs, all_item_ids):
        self.rows = rows
        self.prod_texts = prod_texts
        self.hard_negs = hard_negs
        self.all_item_ids = all_item_ids

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        qid = row["query_id"]
        pos_id = row["item_id"]
        cands = self.hard_negs.get(qid, [])[:15]
        neg_id = random.choice(cands) if cands else random.choice(self.all_item_ids)
        while neg_id == pos_id:
            neg_id = random.choice(self.all_item_ids)
        return format_reviews(row["reviews"]), self.prod_texts[pos_id], self.prod_texts[neg_id]


def make_bi_collate_fn(tokenizer, max_length=320):
    def collate_fn(batch):
        q_texts, pos_texts, neg_texts = zip(*batch)
        q_enc = tokenizer(list(q_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        pos_enc = tokenizer(list(pos_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        neg_enc = tokenizer(list(neg_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return q_enc, pos_enc, neg_enc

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


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bi_init_ckpt = "checkpoints/biencoder_hn_best"
    ce_init_ckpt = "checkpoints/cross_encoder_hn_best"
    bi_out_ckpt = "checkpoints/biencoder_st2_best"

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open("test_queries.json", "r", encoding="utf-8") as f:
        test_queries = json.load(f)
    with open("outputs/train_hard_negs.json", "r", encoding="utf-8") as f:
        hard_negs = json.load(f)

    train_rows, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)
    cat_ids = [item["item_id"] for item in catalog]
    corpus_texts = [format_item(item) for item in catalog]
    prod_texts = dict(zip(cat_ids, corpus_texts))
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    pseudo_rows, pseudo_negs = mine_pseudo_and_negs(
        test_queries,
        cat_ids,
        corpus_texts,
        prod_texts,
        bi_init_ckpt,
        ce_init_ckpt,
        device,
        alpha=0.75,
        w=0.50,
        top_n=8000,
    )
    combined_rows = train_rows + pseudo_rows
    hard_negs.update(pseudo_negs)

    if os.path.exists(bi_out_ckpt):
        shutil.rmtree(bi_out_ckpt)
    shutil.copytree(bi_init_ckpt, bi_out_ckpt)

    bi_tok = AutoTokenizer.from_pretrained(bi_init_ckpt)
    bi_model = AutoModel.from_pretrained(bi_init_ckpt).to(device)

    q_val_embs = encode_texts(val_texts, bi_tok, bi_model, device, max_length=320, desc="Pre-ST2 Val")
    d_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, max_length=320, desc="Pre-ST2 Catalog")
    pre_scores = evaluate_recall(val_rows, build_top_k_run(val_rows, q_val_embs, d_embs, cat_ids, top_k=100), ks=(10, 50, 100))
    print_metrics(pre_scores, "Bi-encoder Pre-ST2 Baseline")
    best_r10 = pre_scores[10] if 10 in pre_scores else pre_scores["Recall@10"]

    loader = DataLoader(
        BiHardNegDataset(combined_rows, prod_texts, hard_negs, cat_ids),
        batch_size=32,
        shuffle=True,
        collate_fn=make_bi_collate_fn(bi_tok, max_length=320),
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    epochs = 2
    optimizer = torch.optim.AdamW(bi_model.parameters(), lr=1e-5, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(1, epochs + 1):
        bi_model.train()
        total_loss = 0.0
        for q_enc, pos_enc, neg_enc in tqdm(loader, desc=f"Bi ST2 Ep{epoch}"):
            q_enc = {k: v.to(device) for k, v in q_enc.items()}
            pos_enc = {k: v.to(device) for k, v in pos_enc.items()}
            neg_enc = {k: v.to(device) for k, v in neg_enc.items()}

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                q_out = bi_model(**q_enc)
                pos_out = bi_model(**pos_enc)
                neg_out = bi_model(**neg_enc)

                q_emb = F.normalize(mean_pool(q_out.last_hidden_state, q_enc["attention_mask"]), p=2, dim=1)
                pos_emb = F.normalize(mean_pool(pos_out.last_hidden_state, pos_enc["attention_mask"]), p=2, dim=1)
                neg_emb = F.normalize(mean_pool(neg_out.last_hidden_state, neg_enc["attention_mask"]), p=2, dim=1)

                doc_emb = torch.cat([pos_emb, neg_emb], dim=0)
                logits = (q_emb @ doc_emb.T) / 0.05
                labels = torch.arange(q_emb.size(0), device=device)
                loss = F.cross_entropy(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        print(f"[Bi ST2 Ep{epoch}] Train Loss: {total_loss / len(loader):.4f}")
        q_val_embs = encode_texts(val_texts, bi_tok, bi_model, device, max_length=320, desc=f"Bi ST2 Ep{epoch} Val")
        d_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, max_length=320, desc=f"Bi ST2 Ep{epoch} Catalog")
        scores = evaluate_recall(val_rows, build_top_k_run(val_rows, q_val_embs, d_embs, cat_ids, top_k=100), ks=(10, 50, 100))
        print_metrics(scores, f"Bi-encoder ST2 Ep{epoch}")

        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_r10:
            best_r10 = r10
            bi_model.save_pretrained(bi_out_ckpt)
            bi_tok.save_pretrained(bi_out_ckpt)
            print(f"[Bi ST2 Improved & Saved] Recall@10={best_r10:.4f}")

    print(f"Bi-encoder ST2 Complete | Best Recall@10={best_r10:.4f}")


if __name__ == "__main__":
    main()
