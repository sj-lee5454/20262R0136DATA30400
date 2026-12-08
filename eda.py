import json
import random
import numpy as np
from pathlib import Path

random.seed(42)
np.random.seed(42)

DATA_DIR = Path("data") if Path("data/catalog.json").exists() else Path(".")

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def inspect_sample(name, obj):
    sample = obj[0] if isinstance(obj, list) else next(iter(obj.values()))
    print(f"\n[{name}] type={type(obj).__name__}, len={len(obj)}")
    print(f"  keys: {list(sample.keys())}")
    for k, v in sample.items():
        preview = str(v)[:120].replace("\n", " ")
        print(f"  - {k} ({type(v).__name__}): {preview}")

def main():
    catalog = load_json(DATA_DIR / "catalog.json")
    train_gold = load_json(DATA_DIR / "train_gold.json")
    test_queries = load_json(DATA_DIR / "test_queries.json")

    with open(DATA_DIR / "category_taxonomy.txt", "r", encoding="utf-8") as f:
        taxonomy = [line.strip() for line in f if line.strip()]

    print(f"taxonomy count: {len(taxonomy)}")
    print(f"taxonomy sample: {taxonomy[:3]}")

    inspect_sample("catalog", catalog)
    inspect_sample("train_gold", train_gold)
    inspect_sample("test_queries", test_queries)

    cat_items = catalog if isinstance(catalog, list) else list(catalog.values())
    for field in ["title", "store", "features", "description"]:
        if field in cat_items[0]:
            empty_cnt = sum(1 for x in cat_items if not x.get(field))
            print(f"catalog empty '{field}': {empty_cnt} / {len(cat_items)} ({empty_cnt/len(cat_items):.1%})")

    train_items = train_gold if isinstance(train_gold, list) else list(train_gold.values())
    if "item_id" in train_items[0]:
        train_item_ids = [x["item_id"] for x in train_items]
        print(f"train unique item_id: {len(set(train_item_ids))} / {len(train_items)}")

if __name__ == "__main__":
    main()