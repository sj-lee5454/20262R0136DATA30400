import json
import os
import random

import numpy as np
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


def encode_biencoder(texts, model, tokenizer, device, batch_size=128, max_length=224, desc="Encoding"):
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


def get_top100_candidates(queries, cat_embs, cat_ids, bi_ckpt, device, desc="Candidates"):
    bi_tok = AutoTokenizer.from_pretrained(bi_ckpt)
    bi_model = AutoModel.from_pretrained(bi_ckpt).to(device)
    q_texts = [format_reviews(q["reviews"]) for q in queries]
    q_embs = encode_biencoder(q_texts, bi_model, bi_tok, device, desc=desc)
    cat_embs_gpu = cat_embs.to(device)

    candidates = []
    for i in range(0, len(q_embs), 256):
        scores = torch.matmul(q_embs[i : i + 256].to(device), cat_embs_gpu.T)
        top100 = torch.topk(scores, k=100, dim=1).indices.cpu().tolist()
        for idxs in top100:
            candidates.append([cat_ids[idx] for idx in idxs])

    del bi_model, cat_embs_gpu
    torch.cuda.empty_cache()
    return candidates


class CrossEncoderTrainDataset(Dataset):
    def __init__(self, train_data, prod_texts, all_item_ids, num_negs=3):
        self.data = train_data
        self.prod_texts = prod_texts
        self.all_item_ids = all_item_ids
        self.num_negs = num_negs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        q_text = format_reviews(row["reviews"])
        pos_id = row["item_id"]
        negs = []
        while len(negs) < self.num_negs:
            cand = random.choice(self.all_item_ids)
            if cand != pos_id and cand not in negs:
                negs.append(cand)
        cand_texts = [self.prod_texts[pos_id]] + [self.prod_texts[n] for n in negs]
        return q_text, cand_texts


def make_collate_fn(tokenizer, max_length=256):
    def collate_fn(batch):
        queries, docs = [], []
        for q_text, cand_texts in batch:
            for d_text in cand_texts:
                queries.append(q_text)
                docs.append(d_text)
        enc = tokenizer(
            queries,
            docs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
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
    bi_ckpt = "checkpoints/biencoder_bs64_best"
    save_dir = "checkpoints/cross_encoder_best"
    epochs = 3
    batch_size = 16
    lr = 2e-5

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    train_data, val_data = load_train_val_split("train_gold.json", val_size=2000, seed=42)

    cat_ids = [item["item_id"] for item in catalog]
    prod_texts = {item["item_id"]: format_item(item) for item in catalog}

    bi_tok = AutoTokenizer.from_pretrained(bi_ckpt)
    bi_model = AutoModel.from_pretrained(bi_ckpt).to(device)
    cat_embs = encode_biencoder(
        [prod_texts[cid] for cid in cat_ids],
        bi_model,
        bi_tok,
        device,
        desc="Catalog Bi-encoder",
    )
    del bi_model
    torch.cuda.empty_cache()

    val_cands = get_top100_candidates(val_data, cat_embs, cat_ids, bi_ckpt, device, desc="Val Bi-encoder")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=1).to(device)

    dataset = CrossEncoderTrainDataset(train_data, prod_texts, cat_ids, num_negs=3)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=make_collate_fn(tokenizer, max_length=256),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_r10 = -1.0
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for enc, bsz, n_cand in tqdm(loader, desc=f"Stage 3-2 Ep{epoch}"):
            enc = {k: v.to(device) for k, v in enc.items()}
            targets = torch.zeros(bsz, dtype=torch.long, device=device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(**enc).logits.view(bsz, n_cand)
                loss = F.cross_entropy(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        print(f"[Stage 3-2 Ep{epoch}] Train Loss: {total_loss / len(loader):.4f}")
        scores = evaluate_cross_encoder(model, tokenizer, val_data, val_cands, prod_texts, device)
        print_metrics(scores, f"Stage 3-2 Cross-encoder Ep{epoch}")

        r10 = scores[10] if 10 in scores else scores["Recall@10"]
        if r10 > best_r10:
            best_r10 = r10
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            print(f"[Best Cross-encoder Saved] Recall@10={best_r10:.4f}")


if __name__ == "__main__":
    main()
