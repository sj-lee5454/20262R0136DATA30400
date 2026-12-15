import csv
import json
import random
from pathlib import Path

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


def save_and_verify_csv(run, test_queries, catalog_id_set, output_path):
    top_k = 10
    fieldnames = ["query_id"] + [f"item_id_{rank}" for rank in range(1, top_k + 1)]
    test_instance_ids = [row["query_id"] for row in test_queries]
    out_path = Path(output_path)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in test_queries:
            qid = row["query_id"]
            ranked_items = run[qid][:top_k]
            out_row = {"query_id": qid}
            out_row.update({f"item_id_{rank}": pid for rank, pid in enumerate(ranked_items, start=1)})
            writer.writerow(out_row)

    with out_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        generated_rows = list(reader)

    assert reader.fieldnames == fieldnames
    assert len(generated_rows) == len(test_queries)
    assert [r["query_id"] for r in generated_rows] == test_instance_ids
    for r in generated_rows:
        assert set(r) == set(fieldnames)
        preds = [r[f"item_id_{rank}"] for rank in range(1, top_k + 1)]
        assert len(set(preds)) == top_k
        assert all(pid in catalog_id_set for pid in preds)

    print(f"Verified & saved {len(generated_rows):,} rows to {out_path}")


def main():
    set_seed(42)

    with open("catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)
    item_ids = [item["item_id"] for item in catalog]
    catalog_id_set = set(item_ids)
    corpus_texts = [format_item(item) for item in catalog]

    _, val_rows = load_train_val_split("train_gold.json", val_size=2000, seed=42)
    val_texts = [format_reviews(row["reviews"]) for row in val_rows]

    with open("test_queries.json", "r", encoding="utf-8") as f:
        test_queries = json.load(f)
    test_texts = [format_reviews(row["reviews"]) for row in test_queries]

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

    test_tokens = bm25s.tokenize(test_texts, stopwords="en", stemmer=stemmer)
    test_idx, _ = retriever.retrieve(test_tokens, k=10)
    test_run = {
        test_queries[i]["query_id"]: [item_ids[int(idx)] for idx in test_idx[i]]
        for i in range(len(test_queries))
    }
    save_and_verify_csv(test_run, test_queries, catalog_id_set, "bm25_submission.csv")


if __name__ == "__main__":
    main()