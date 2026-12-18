# DATA304 Final Project: Which Product Are These Reviews About?

Multi-stage product retrieval and reranking pipeline matching 5 user reviews to top-10 candidate products out of a 50,000-product catalog (**Kaggle `Recall@10` = `0.66834`**).

## Pipeline Overview

1. **Stage 1 (`stage1_bm25.py`)**: Naive lexical retrieval baseline using BM25.
2. **Stage 2 (`stage2_bert.py`)**: Zero-shot dense retrieval baseline using pretrained `bert-base-uncased`.
3. **Stage 3-1 (`stage3_1_biencoder.py`)**: Fine-tuned Bi-encoder (`bert-base-uncased`, `BS=64`, `max_len=224`, InfoNCE with in-batch negatives).
4. **Stage 3-2 (`stage3_2_cross_encoder.py`)**: Fine-tuned Cross-encoder (`bert-base-uncased`, List-wise Cross-Entropy with 3 random negatives).
5. **Stage 3-3 (`stage3_3_self_train.py`)**: Margin-filtered pseudo-labeling (`top-5,000`) via Hybrid + Cross-encoder and joint self-training.
6. **Stage 3-4 (`stage3_4_hard_neg.py`)**: Hard negative mining (`top-30`) and progressive sequence length scaling (`max_len=320`) for both Bi-encoder and Cross-encoder.
7. **Stage 3-5 (`stage3_5_biencoder_st2.py`)**: Iterative self-training (`top-8,000` pseudo-labels + hard negatives) on Bi-encoder.
8. **Stage 4 (`stage4_find_w.py`)**: Grid search on the 2,000-query validation set for optimal Hybrid weight (`alpha=0.75`) and Reranker fusion weight (`w=0.6`), achieving `val_recall10=0.6285` (saved in `best_params.json`).
9. **Stage 5 (`stage5_final.py`)**: Final multi-stage retrieval (`BM25 + Bi-encoder`, `alpha=0.75`) and score-fused reranking (`Hybrid + Cross-encoder`, `w=0.6`) generating the verified submission CSV.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── run.sh
├── best_params.json          # Saved fusion hyperparameters (alpha=0.75, w=0.6, val_recall10=0.6285)
├── eda.py                    # Exploratory data analysis
├── metrics.py                # Recall@K evaluation helpers
├── split_data.py             # Train/validation split (val_size=2000, seed=42)
├── stage1_bm25.py
├── stage2_bert.py
├── stage3_1_biencoder.py
├── stage3_2_cross_encoder.py
├── stage3_3_self_train.py
├── stage3_4_hard_neg.py
├── stage3_5_biencoder_st2.py
├── stage4_find_w.py
└── stage5_final.py
```

## Setup & Reproduction

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> Note: `stage3_3_self_train.py` uses `torch.amp.autocast("cuda", ...)` and `torch.amp.GradScaler("cuda", ...)`, which require **PyTorch >= 2.4.0** if running on GPU.

### 2. Run the Pipeline

```bash
bash run.sh 2022100104_final.csv
```

To run the final inference stage directly:

```bash
python stage5_final.py
```