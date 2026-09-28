# Business Entity Resolution — Reproduction Guide

## Overview
Multi-key blocking + LightGBM classifier pipeline for matching business entities
across 3 noisy sources. Uses 6 blocking strategies (K1-K6, K8) + optional K7
sentence embeddings, 23 hand-crafted features, and a dual-threshold decision rule.

## Requirements
```
pip install -r requirements.txt
```

## Pipeline Steps

### Step 1: Preprocessing (already done)
The preprocessed parquet files are in `data_parquet/`. If regenerating from raw TSVs:
```
python code/business_entity_resolution/src/preprocessing.py
```

### Step 2: Blocking + Feature Engineering (training only)
Generate candidate pairs and features for model training:
```
python code/business_entity_resolution/src/blocking.py
python code/business_entity_resolution/src/features.py
```
Output: `output/all_candidates.pkl`, `output/train_features.parquet`

### Step 3: Model Training (on Kaggle GPU)
Train LightGBM on the features. Use the Kaggle notebook cells (see documentation).
Output: `output/lgbm_model.txt`, `output/model_config.pkl`

### Step 4: Test Inference
Run the full pipeline (blocking + featurize + predict) on test data:
```
cd student_resource/
python -u code/business_entity_resolution/src/inference_v2.py
```
Output: `output/matching_results.tsv`, `output/candidate_pairs_v2.tsv`

### Step 5 (Optional): K7 Embedding Enhancement
Compute sentence embeddings on Kaggle GPU, then merge:
```
# After downloading k7_candidates.pkl from Kaggle to output/
python -u code/business_entity_resolution/src/merge_k7.py
```
Output: `output/matching_results_v3.tsv`

## File Descriptions

| File | Purpose |
|------|---------|
| `src/blocking.py` | Multi-key blocking (K1-K6) for training data |
| `src/features.py` | 23-feature extraction for candidate pairs |
| `src/inference.py` | Original test inference (with K4 MinHash) |
| `src/inference_v2.py` | Improved inference: no K4, K8 prefix, higher caps |
| `src/merge_k7.py` | Merge K7 embedding candidates with v2 results |

## Key Design Decisions
- **Per-country processing** to avoid memory issues with 10M+ records
- **Priority-ordered blocking** (K1 exact > K1b nospaces > K2 postal > K3 rare tokens > K5 phonetic > K6 address > K8 prefix)
- **Dual threshold** (t_keep=0.90, t_top=0.90) tuned on holdout via grid search
- **Match cap** of 10 per entity (training GT max is 11)
