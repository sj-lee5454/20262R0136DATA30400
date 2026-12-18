import argparse
import csv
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="studentID_final.csv")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bi_ckpt = "checkpoints/biencoder_st2_best"
    ce_ckpt = "checkpoints/cross_encoder_hn_best"

    alpha, w = 0.70, 0.50
    if os.path.exists("outputs/best_params.json"):
        with open("outputs/best_params.json", "r", encoding="utf-8") as f:
            params = json.load(f)
            alpha = params["alpha"]
            w = params["w"]
    print(f"Using alpha={alpha:.2f}, w={w:.1f}")

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open("test_queries.json", "r", encoding="utf-8") as f:
        test_queries = json.load(f)

    cat_ids = [item["item_id"] for item in catalog]
    cat_set = set(cat_ids)
    corpus_texts = [format_item(item) for item in catalog]
    prod_texts = dict(zip(cat_ids, corpus_texts))
    test_texts = [format_reviews(q["reviews"]) for q in test_queries]

    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    query_tokens = bm25s.tokenize(test_texts, stopwords="en", stemmer=stemmer)
    bm25_idx, bm25_scores = retriever.retrieve(query_tokens, k=100)

    bi_tok = AutoTokenizer.from_pretrained(bi_ckpt)
    bi_model = AutoModel.from_pretrained(bi_ckpt).to(device)
    cat_embs = encode_texts(corpus_texts, bi_tok, bi_model, device, max_length=320, desc="Catalog Bi")
    test_embs = encode_texts(test_texts, bi_tok, bi_model, device, max_length=320, desc="Test Bi")
    del bi_model
    torch.cuda.empty_cache()

    cat_embs_gpu = cat_embs.to(device)
    test_cands = []
    test_hyb_scores = []

    for start in tqdm(range(0, len(test_queries), 256), desc="Test Hybrid Top-100"):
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
            )[:100]
            test_hyb_scores.append([s for s, _ in scored])
            test_cands.append([cid for _, cid in scored])

    del cat_embs_gpu
    torch.cuda.empty_cache()

    ce_tok = AutoTokenizer.from_pretrained(ce_ckpt)
    ce_model = AutoModelForSequenceClassification.from_pretrained(ce_ckpt).to(device)
    ce_model.eval()

    rows = []
    with torch.no_grad():
        for qi, (q, q_text, cand_ids, hyb_scores) in enumerate(
            tqdm(zip(test_queries, test_texts, test_cands, test_hyb_scores), total=len(test_queries), desc="Test CE Rerank")
        ):
            ce_scores = []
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
                ce_scores.extend(logits.float().cpu().tolist())

            fused = w * minmax_norm(ce_scores) + (1.0 - w) * minmax_norm(hyb_scores)
            order = np.argsort(-fused)[:10]
            top10 = [cand_ids[int(idx)] for idx in order]
            assert len(top10) == 10 and len(set(top10)) == 10
            assert all(pid in cat_set for pid in top10)
            rows.append([q["query_id"]] + top10)

    assert len(rows) == len(test_queries)
    assert [r[0] for r in rows] == [q["query_id"] for q in test_queries]

    header = ["query_id"] + [f"item_id_{k}" for k in range(1, 11)]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Verified & saved {len(rows):,} rows to {args.out}")


if __name__ == "__main__":
    main()
