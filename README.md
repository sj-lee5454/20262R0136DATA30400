# DATA304 Final Project: Which Product Are These Reviews About?

Multi-stage product retrieval and reranking pipeline matching 5 user reviews to the top-10 candidate products out of a 50,000-product catalog (`Recall@10` = **0.66834** on Kaggle).

## Pipeline Overview

1. **Stage 1 (`stage1_bm25.py`)**: Naive lexical retrieval baseline using BM25.
2. **Stage 2 (`stage2_bert.py`)**: Zero-shot dense retrieval baseline using pretrained `bert-base-uncased`.
3. **Stage 3-1 (`stage3_1_biencoder.py`)**: Fine-tuned Bi-encoder (`bert-base-uncased`, BS=64, max_len=224, InfoNCE with in-batch negatives).
4. **Stage 3-2 (`stage3_2_cross_encoder.py`)**: Fine-tuned Cross-encoder (`bert-base-uncased`, List-wise Cross-Entropy with 3 random negatives).
5. **Stage 3-3 (`stage3_3_self_train.py`)**: Margin-filtered pseudo-labeling (top-5,000) via Hybrid + Cross-encoder and joint self-training.
6. **Stage 3-4 (`stage3_4_hard_neg.py`)**: Hard negative mining (`top-30`) + progressive sequence length scaling (`max_len=320`) for both Bi-encoder and Cross-encoder.
7. **Stage 3-5 (`stage3_5_biencoder_st2.py`)**: Iterative self-training (top-8,000 pseudo-labels + hard negatives) on Bi-encoder.
8. **Stage 4 (`stage4_find_w.py`)**: Grid search on the 2,000-query validation set for optimal Hybrid weight (`alpha=0.70`) and Reranker fusion weight (`w=0.50`).
9. **Stage 5 (`stage5_final.py`)**: Final multi-stage retrieval (`BM25 + Bi-encoder`, `alpha=0.70`) and score-fused reranking (`Hybrid + Cross-encoder`, `w=0.50`) generating the verified submission CSV.

## Setup & Reproduction

```bash
pip install -r requirements.txt
```

Place `catalog.json`, `train_gold.json`, and `test_queries.json` in the project root directory, then run:

```bash
bash run.sh 2022100104_final.csv
```

All random seeds are fixed (`seed=42`).

### Pretrained Checkpoints (Optional Fast Inference)
If you wish to skip training and directly reproduce the final predictions using our trained checkpoints:
- Download `biencoder_st2_best` and `cross_encoder_hn_best` from: `[Google Drive Link Here]`
- Place them under `checkpoints/` and run:

```bash
python stage4_find_w.py
python stage5_final.py --out studentID_final.csv
```
