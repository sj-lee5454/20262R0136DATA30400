import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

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
                normed = F.normalize(pooled, p=2, dim=1)
            embs.append(normed.float().cpu())
    return torch.cat(embs, dim=0)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    item_ids = [item["item_id"] for item in catalog]
    corpus_texts = [format_item(item) for item in catalog]

    _, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").to(device)

    d_embs = encode_texts(corpus_texts, tokenizer, model, device, desc="Catalog")
    q_embs = encode_texts(val_texts, tokenizer, model, device, desc="Val Queries")

    sims = q_embs @ d_embs.T
    _, top_indices = torch.topk(sims, k=100, dim=1)
    val_run = {
        val_rows[i]["query_id"]: [item_ids[idx] for idx in top_indices[i].tolist()]
        for i in range(len(val_rows))
    }
    print_metrics(evaluate_recall(val_rows, val_run, ks=(10, 50, 100)), "Stage 2: BERT")


if __name__ == "__main__":
    main()
