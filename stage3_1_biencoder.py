import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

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


class PairDataset(Dataset):
    def __init__(self, rows, pid2text):
        self.rows = rows
        self.pid2text = pid2text

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return format_reviews(row["reviews"]), self.pid2text[row["item_id"]]


def make_collate_fn(tokenizer, max_length=224):
    def collate_fn(batch):
        q_texts, d_texts = zip(*batch)
        q_enc = tokenizer(
            list(q_texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        d_enc = tokenizer(
            list(d_texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return q_enc, d_enc

    return collate_fn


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

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    item_ids = [item["item_id"] for item in catalog]
    corpus_texts = [format_item(item) for item in catalog]
    pid2text = dict(zip(item_ids, corpus_texts))

    train_rows, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    train_loader = DataLoader(
        PairDataset(train_rows, pid2text),
        batch_size=64,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer, max_length=224),
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    epochs = 8
    temp = 0.05
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_recall10 = -1.0
    no_improve = 0
    patience = 2
    ckpt_dir = Path("checkpoints/biencoder_bs64_best")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for q_enc, d_enc in tqdm(train_loader, desc=f"Epoch {epoch}"):
            q_enc = {k: v.to(device) for k, v in q_enc.items()}
            d_enc = {k: v.to(device) for k, v in d_enc.items()}

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                q_out = model(**q_enc)
                d_out = model(**d_enc)
                q_emb = F.normalize(mean_pool(q_out.last_hidden_state, q_enc["attention_mask"]), p=2, dim=1)
                d_emb = F.normalize(mean_pool(d_out.last_hidden_state, d_enc["attention_mask"]), p=2, dim=1)

                logits = (q_emb @ d_emb.T) / temp
                labels = torch.arange(logits.size(0), device=device)
                loss = F.cross_entropy(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        print(f"[Epoch {epoch}] Train Loss: {total_loss / len(train_loader):.4f}")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        q_val_embs = encode_texts(val_texts, tokenizer, model, device, desc=f"[Stage 3-1 Ep{epoch}] Val")
        d_embs = encode_texts(corpus_texts, tokenizer, model, device, desc=f"[Stage 3-1 Ep{epoch}] Catalog")
        val_run = build_top_k_run(val_rows, q_val_embs, d_embs, item_ids, top_k=100)
        scores = evaluate_recall(val_rows, val_run, ks=(10, 50, 100))
        print_metrics(scores, f"Stage 3-1 Bi-encoder Ep{epoch}")

        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_recall10:
            best_recall10 = r10
            no_improve = 0
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            print(f"[Best Model Saved] Recall@10={best_recall10:.4f}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break


if __name__ == "__main__":
    main()