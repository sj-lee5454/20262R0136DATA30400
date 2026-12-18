import json
import os
import random

import bm25s
import numpy as np
import Stemmer
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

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


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bi_ckpt = "checkpoints/biencoder_st2_best"
    ce_ckpt = "checkpoints/cross_encoder_hn_best"

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    _, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)

    cat_ids = [item["item_id"] for item in catalog]
    corpus_texts = [format_item(item) for item in catalog]
    prod_texts = dict(zip(cat_ids, corpus_texts))
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    query_tokens = bm25s.tokenize(val_texts, stopwords="en", stemmer=stemmer)
    bm25_idx, bm25_scores = retriever.retrieve(query_tokens, k=100)

    bi_tok = AutoTokenizer.from_pretrained(bi_ckpt)
    bi_model = AutoModel.from_pretrained(bi_ckpt).to(device)
    cat_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, max_length=320, desc="Catalog Bi")
    val_embs = encode_texts(val_texts, bi_tok, bi_model, device, max_length=320, desc="Val Bi")
    del bi_model
    torch.cuda.empty_cache()

    sims = (val_embs @ cat_embs.T)
    bi_vals, bi_inds = torch.topk(sims, k=100, dim=1)
    bi_vals = bi_vals.numpy()
    bi_inds = bi_inds.numpy()

    best_alpha = 0.80
    best_hyb_r10 = -1.0
    for alpha in [0.70, 0.75, 0.80, 0.85, 0.90]:
        hyb_run = {}
        for qi, row in enumerate(val_rows):
            bm_map = dict(zip(bm25_idx[qi].tolist(), minmax_norm(bm25_scores[qi]).tolist()))
            bi_map = dict(zip(bi_inds[qi].tolist(), minmax_norm(bi_vals[qi]).tolist()))
            union_ids = set(bm_map.keys()) | set(bi_map.keys())
            scored = sorted(
                ((alpha * bi_map.get(idx, 0.0) + (1.0 - alpha) * bm_map.get(idx, 0.0), cat_ids[idx]) for idx in union_ids),
                reverse=True,
            )
            hyb_run[row["query_id"]] = [cid for _, cid in scored[:100]]
        scores = evaluate_recall(val_rows, hyb_run, ks=(10, 50, 100))
        print_metrics(scores, f"Hybrid alpha={alpha:.2f}")
        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_hyb_r10:
            best_hyb_r10 = r10
            best_alpha = alpha

    print(f"Selected alpha={best_alpha:.2f} (Hybrid Recall@10={best_hyb_r10:.4f})")

    val_cands = []
    val_hyb_scores = []
    for qi in range(len(val_rows)):
        bm_map = dict(zip(bm25_idx[qi].tolist(), minmax_norm(bm25_scores[qi]).tolist()))
        bi_map = dict(zip(bi_inds[qi].tolist(), minmax_norm(bi_vals[qi]).tolist()))
        union_ids = set(bm_map.keys()) | set(bi_map.keys())
        scored = sorted(
            ((best_alpha * bi_map.get(idx, 0.0) + (1.0 - best_alpha) * bm_map.get(idx, 0.0), cat_ids[idx]) for idx in union_ids),
            reverse=True,
        )[:100]
        val_hyb_scores.append([s for s, _ in scored])
        val_cands.append([cid for _, cid in scored])

    ce_tok = AutoTokenizer.from_pretrained(ce_ckpt)
    ce_model = AutoModelForSequenceClassification.from_pretrained(ce_ckpt).to(device)
    ce_model.eval()

    val_ce_scores = []
    with torch.no_grad():
        for q_text, cand_ids in tqdm(zip(val_texts, val_cands), total=len(val_rows), desc="Val CE Scoring"):
            scores = []
            for i in range(0, len(cand_ids), 256):
                batch_ids = cand_ids[i : i + 256]
                enc = ce_tok(
                    [q_text] * len(batch_ids),
                    [prod_texts[cid] for cid in batch_ids],
                    padding=True,
                    truncation=True,
                    max_length=320,
                    return_tensors="pt",
                ).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = ce_model(**enc).logits.squeeze(-1)
                scores.extend(logits.float().cpu().tolist())
            val_ce_scores.append(scores)

    best_w = 0.5
    best_r10 = -1.0
    for w in [round(i * 0.1, 1) for i in range(11)]:
        run = {}
        for qi, row in enumerate(val_rows):
            ce_norm = minmax_norm(val_ce_scores[qi])
            hyb_norm = minmax_norm(val_hyb_scores[qi])
            fused = w * ce_norm + (1.0 - w) * hyb_norm
            order = np.argsort(-fused)
            run[row["query_id"]] = [val_cands[qi][idx] for idx in order]
        scores = evaluate_recall(val_rows, run, ks=(10, 50, 100))
        print_metrics(scores, f"Pipeline w={w:.1f}")
        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_r10:
            best_r10 = r10
            best_w = w

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/best_params.json", "w", encoding="utf-8") as f:
        json.dump({"alpha": best_alpha, "w": best_w, "val_recall10": best_r10}, f, indent=2)
    print(f"Best Params Saved: alpha={best_alpha:.2f}, w={best_w:.1f}, Val Recall@10={best_r10:.4f}")


if __name__ == "__main__":
    main()