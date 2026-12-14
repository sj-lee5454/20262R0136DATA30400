def evaluate_recall(gold_data, predictions, ks=(10, 50, 100)):

    results = {}
    total = len(gold_data)

    for k in ks:
        hits = 0
        for row in gold_data:
            qid = row["query_id"]
            gold_id = row["item_id"]
            pred_ids = predictions.get(qid, [])[:k]
            if gold_id in pred_ids:
                hits += 1
        results[f"Recall@{k}"] = hits / total if total > 0 else 0.0

    return results

def print_metrics(results, model_name="Model"):
    summary = " | ".join(f"{k}: {v:.4f}" for k, v in results.items())
    print(f"[{model_name}] {summary}")