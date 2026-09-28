# 🏢 Business Entity Resolution — Amazon ML Challenge 2026

> **Matching noisy business records across 3 independent data sources at scale (12.5M+ entities)**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-green?logo=microsoft)](https://lightgbm.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Problem Statement

In large-scale commercial platforms, business identity data arrives from **3 independent sources** — each contributing partial, noisy fragments about the same real-world entities. Given ~12.5M business records with **no common identifiers**, the challenge is to determine which records refer to the **same business** — a problem known as **Entity Resolution (ER)**.

**Key challenges:**
- 🔤 **Name noise** — abbreviations (*Pvt* vs *Private*), typos, transliterations, DBA names, Unicode garbling
- 📍 **Address noise** — missing postal codes, landmark references (*"Near SBI ATM"*), component reordering
- 🌍 **Cross-country** — US, India, and France (unseen in training) with script variations (English + Devanagari)
- 📏 **Scale** — brute-force yields ~22 trillion comparisons; blocking is essential

**Metric:** F₀.₅ (precision-heavy — false merges penalized 2× more than missed matches)

---

## 🏗️ Architecture

```
Raw TSVs (12.5M records)
    │
    ▼
┌─────────────────────┐
│   Preprocessing     │  Normalize names, addresses, extract phonetics,
│                     │  trigrams, legal forms, detect Devanagari
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Blocking (K1-K8)  │  7 complementary strategies → ~250 candidates
│                     │  per entity (from 10M+ pool → 250 comparisons)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│ Feature Engineering │  23 hand-crafted features: string similarity,
│                     │  address overlap, metadata signals
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   LightGBM Model    │  Binary classifier (742 rounds, lr=0.05)
│                     │  Holdout F₀.₅ = 0.983
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Dual Threshold     │  t_keep=0.90, t_top=0.90, max 10 matches
│  Decision Rule      │  Per-country processing for memory efficiency
└────────┬────────────┘
         │
         ▼
   matching_results.tsv
```

---

## 🔑 Blocking Strategy

The blocking stage is the most critical component — it determines the **recall ceiling** of the entire pipeline. We use 7 complementary blocking keys applied in priority order:

| Key | Strategy | What It Catches | Cap |
|:---:|----------|-----------------|:---:|
| **K1** | Exact `name_core` match | Identical normalized names | 80 |
| **K1b** | Spaces removed + accents stripped | `"prime money"` = `"primemoney"` | 80 |
| **K2** | Postal/street + longest token | Same location + similar name | 50 |
| **K3** | Top 3 rarest name tokens | Shared distinctive words | 80 |
| **K5** | Double Metaphone encoding | Phonetically similar names | 40 |
| **K6** | Top 2 rarest address tokens | Same address, different name | 50 |
| **K8** | First 5 chars of name | Prefix-matching names | 40 |

**Priority ordering** ensures high-confidence matches (K1 exact) are never displaced by fuzzy matches (K8 prefix). Total cap: **250 candidates** per entity.

### Optional: K7 Sentence Embeddings

For the hardest cases (cross-script, DBA names, transliterations), we use **[paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)** (384-dim) to embed `name + address` text and retrieve top-20 nearest neighbors via **FAISS**.

---

## 🧠 Features (23 total)

<details>
<summary><b>Name Features (10)</b></summary>

| Feature | Description |
|---------|-------------|
| `name_token_jaccard` | Token-level Jaccard on `name_core` |
| `name_char3_jaccard` | Character trigram Jaccard |
| `name_jw_core` | Jaro-Winkler on `name_core` |
| `name_jw_norm` | Jaro-Winkler on `name_norm` |
| `name_contain_s1` | Containment: S1 tokens in candidate |
| `name_contain_cand` | Containment: candidate tokens in S1 |
| `name_exact` | Binary exact match flag |
| `phonetic_match` | Double Metaphone match |
| `name_len_diff` | Absolute character length difference |
| `name_len_ratio` | Min/max length ratio |

</details>

<details>
<summary><b>Address Features (7)</b></summary>

| Feature | Description |
|---------|-------------|
| `addr_token_jaccard` | Token-level Jaccard on `addr_norm` |
| `addr_long_overlap` | Overlap of tokens ≥5 chars |
| `addr_missing` | Either entity has empty address |
| `postal_match` | Postal codes match |
| `postal_comparable` | Both have postal codes |
| `street_match` | Street numbers match |
| `street_comparable` | Both have street numbers |

</details>

<details>
<summary><b>Context Features (6)</b></summary>

| Feature | Description |
|---------|-------------|
| `cand_source` | Candidate from S2 (=2) or S3 (=3) |
| `country_cat` | US=0, India=1, Other=2 |
| `cand_was_domain` | Candidate name was a domain |
| `cand_has_devanagari` | Candidate has Devanagari script |
| `legal_form_match` | Legal form (Ltd, Pvt, Inc) matches |
| `cand_list_size` | Number of candidates for this S1 |

</details>

---

## 📊 Results

### Model Performance (Holdout)

| Metric | Score |
|--------|-------|
| **F₀.₅** | **0.983** |
| Precision | 0.986 |
| Recall | 0.973 |
| F₁ | 0.978 |

### Per-Slice Analysis

| Slice | F₀.₅ | Notes |
|-------|-------|-------|
| US | 0.986 | Best performance |
| India | 0.979 | Devanagari handled well |
| Devanagari names | 0.986 | Cross-script features help |
| Domain-based names | 0.996 | Easy — exact match |
| Address missing | 0.840 | Weakest — name-only matching |

### Leaderboard

| Version | Changes | F₀.₅ |
|---------|---------|-------|
| v1 | K1-K6 + K4 MinHash, t=0.90 | 0.700 |
| v2 | K1-K6 + K8 prefix, no K4, t=0.90, cap=10 | 0.705 |

> **Gap analysis:** Holdout F₀.₅ (0.983) measures model quality on candidates blocking found. The leaderboard gap is due to **blocking recall (~80%)** — ~20% of true matches are never presented to the model.

---

## 📁 Project Structure

```
business entity resolution/
├── README.md                          # This file
├── code/
│   ├── config.py                      # Path configuration
│   ├── requirements.txt               # Dependencies
│   ├── README.md                      # Reproduction guide
│   └── src/
│       ├── blocking.py                # Multi-key blocking (K1-K6) for training
│       ├── features.py                # 23-feature extraction pipeline
│       ├── inference.py               # Test inference v1 (with K4 MinHash)
│       ├── inference_v2.py            # Test inference v2 (improved, no K4)
│       ├── merge_k7.py               # Merge K7 embedding candidates
│       └── package.py                 # Submission zip builder
├── output/
│   ├── matching_results.tsv           # Final predicted matches
│   ├── candidate_pairs.tsv            # Blocking candidate set
│   ├── lgbm_model.txt                 # Trained LightGBM model (5.3 MB)
│   ├── model_config.pkl               # Threshold config
│   ├── train_features.parquet         # Training features (797 MB)
│   └── all_candidates.pkl             # Training blocking candidates
├── data_parquet/                       # Preprocessed data (not in repo)
└── utils/                             # Validation scripts
```

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas numpy lightgbm jellyfish pyarrow
```

### Reproduce Results

```bash
# 1. Generate training blocking candidates
python code/src/blocking.py

# 2. Extract features for training pairs
python code/src/features.py

# 3. Train model (on Kaggle GPU — see notebooks/)
#    Outputs: output/lgbm_model.txt, output/model_config.pkl

# 4. Run test inference (~2-3 hours on CPU)
python -u code/src/inference_v2.py

# 5. (Optional) Merge K7 embedding candidates
python -u code/src/merge_k7.py
```

---

## 🔧 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Per-country processing** | 10M records in one dict causes memory swapping; splitting by country (US 6M, India 4M) keeps each batch in RAM |
| **Priority-ordered blocking** | Prevents low-quality fuzzy matches from displacing exact matches within the 250-candidate cap |
| **Dual threshold** | `t_top` gates entire entity (if best candidate < 0.90, predict nothing); `t_keep` filters individual matches. Reduces false merges on singletons |
| **No K4 MinHash in v2** | K4 takes 60% of runtime but adds only ~3-5% recall. Dropping it cuts inference from 6h to 2.5h with minimal score impact |
| **Numpy arrays over Pandas** | Feature engineering on 24M pairs optimized from 46 hours to ~35 minutes by avoiding `iterrows()` |
| **Match cap = 10** | Training ground truth max = 11; uncapped v1 had entities with 104 matches (all false positives) |

---

## 📈 What Would Improve the Score

| Improvement | Expected Impact | Effort |
|-------------|----------------|--------|
| **K7 sentence embeddings** (FAISS + multilingual MiniLM) | +10-15% blocking recall | 2-3h on GPU |
| **TF-IDF cosine similarity** as additional feature | Better model discrimination | 1h |
| **Cross-source address normalization** | Catch address-only matches | 2h |
| **Ensemble with XGBoost** | Slight model improvement | 1h |
| **Active learning on hard negatives** | Better decision boundary | 3h |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **ML Model:** LightGBM (MIT License, ~5 MB, well under 8B param limit)
- **String Metrics:** Jellyfish (Jaro-Winkler, Double Metaphone)
- **Embeddings (optional):** sentence-transformers + FAISS
- **Data Processing:** Pandas, NumPy, PyArrow

---

## 📝 Lessons Learned

1. **Blocking recall is the ceiling** — no model improvements matter if blocking misses 20% of true matches. Invest here first.
2. **Per-country processing is essential** — 10M records in one MinHash dict causes exponential slowdown from memory swapping.
3. **Match cap matters** — without it, common names generate 100+ false merges that destroy macro-averaged F₀.₅.
4. **Holdout ≠ Leaderboard** — holdout measures model quality on found candidates; leaderboard measures the full pipeline including blocking misses.
5. **F₀.₅ is unforgiving** — a single false merge on a singleton entity scores 0.0 for that entity, while missing a match only partially reduces the score.

---

## 📄 License

This project was built for the Amazon ML Challenge 2026. The LightGBM model is MIT licensed.
