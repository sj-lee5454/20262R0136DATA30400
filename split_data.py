import json
import random
from pathlib import Path

def load_train_val_split(
    train_path="train_gold.json",
    val_size=2000,
    seed=42,
):
    with open(train_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)

    val_idx = set(indices[:val_size])
    train_split = [data[i] for i in range(len(data)) if i not in val_idx]
    val_split = [data[i] for i in range(len(data)) if i in val_idx]
    return train_split, val_split