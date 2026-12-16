import json
import random

import bm25s
import numpy as np

from metrics import evaluate_recall, print_metrics
from split_data import load_train_val_split


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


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


def main():
    set_seed(42)

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    item_ids = [item["item_id"] for item in catalog]
    corpus_texts = [format_item(item) for item in catalog]

    _, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    try:
        import Stemmer
        stemmer = Stemmer.Stemmer("english")
    except ImportError:
        stemmer = None

    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    val_tokens = bm25s.tokenize(val_texts, stopwords="en", stemmer=stemmer)
    val_idx, _ = retriever.retrieve(val_tokens, k=100)
    val_run = {
        val_rows[i]["query_id"]: [item_ids[int(idx)] for idx in val_idx[i]]
        for i in range(len(val_rows))
    }
    print_metrics(evaluate_recall(val_rows, val_run, ks=(10, 50, 100)), "Stage 1: BM25")


if __name__ == "__main__":
    main()
