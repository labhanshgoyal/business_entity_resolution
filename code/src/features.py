"""
features.py — Compute similarity features for SAMPLED training pairs only.
Run AFTER blocking.py finishes.
Run from student_resource/:  python code/business_entity_resolution/src/features.py
No GPU needed. ~10-20 min.
"""
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import compute_pair_features
from config import DATA_DIR as DATA
from config import OUT_DIR as OUT

NEG_RATIO = 3  # 1 positive : 3 hard negatives


FEAT_NAMES = [
    "name_token_jaccard", "name_char3_jaccard", "name_jw_core", "name_jw_norm",
    "name_contain_s1", "name_contain_cand", "name_exact", "phonetic_match",
    "name_len_diff", "name_len_ratio",
    "addr_token_jaccard", "addr_long_overlap", "addr_missing",
    "postal_match", "postal_comparable", "street_match", "street_comparable",
    "cand_source", "country_cat", "cand_was_domain", "cand_has_devanagari",
    "legal_form_match", "cand_list_size"
]


# ═══════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════
if __name__ == "__main__":
    print("Loading data...")
    t0 = time.time()

    s1_all = pd.read_parquet(os.path.join(DATA, "train_source1.parquet"))
    s2_all = pd.read_parquet(os.path.join(DATA, "train_source2.parquet"))
    s3_all = pd.read_parquet(os.path.join(DATA, "train_source3.parquet"))
    gt     = pd.read_csv(os.path.join(DATA, "train_ground_truth.tsv"), sep="\t")

    # Fill NaN
    str_cols = ["name_core", "name_norm", "addr_norm", "postal", "phonetic",
                "street_no", "name_trigrams", "legal_form"]
    bool_cols = ["addr_empty", "name_was_domain", "has_devanagari"]
    for df in [s1_all, s2_all, s3_all]:
        for col in str_cols:
            if col in df.columns: df[col] = df[col].fillna("")
        for col in bool_cols:
            if col in df.columns: df[col] = df[col].fillna(False)

    pool = pd.concat([s2_all, s3_all], ignore_index=True)
    del s2_all, s3_all
    print(f"  S1: {len(s1_all):,}  Pool: {len(pool):,}  ({time.time()-t0:.0f}s)")

    # ── Build fast numpy lookups ──
    print("Building numpy lookups...")
    t0 = time.time()

    s1_idx = {eid: i for i, eid in enumerate(s1_all["entity_id"].values)}
    pool_idx = {eid: i for i, eid in enumerate(pool["entity_id"].values)}

    # S1 arrays
    s1_nc    = s1_all["name_core"].values
    s1_nn    = s1_all["name_norm"].values
    s1_addr  = s1_all["addr_norm"].values
    s1_trig  = s1_all["name_trigrams"].values
    s1_post  = s1_all["postal"].values
    s1_stno  = s1_all["street_no"].values
    s1_phone = s1_all["phonetic"].values
    s1_ae    = s1_all["addr_empty"].values
    s1_lf    = s1_all["legal_form"].values
    s1_ctry  = s1_all["country"].values

    # Pool arrays
    p_nc     = pool["name_core"].values
    p_nn     = pool["name_norm"].values
    p_addr   = pool["addr_norm"].values
    p_trig   = pool["name_trigrams"].values
    p_post   = pool["postal"].values
    p_stno   = pool["street_no"].values
    p_phone  = pool["phonetic"].values
    p_ae     = pool["addr_empty"].values
    p_lf     = pool["legal_form"].values
    p_eid    = pool["entity_id"].values
    p_domain = pool["name_was_domain"].values
    p_devan  = pool["has_devanagari"].values

    del s1_all, pool
    print(f"  Lookups ready ({time.time()-t0:.0f}s)")

    # ── Load candidates + ground truth ──
    with open(os.path.join(OUT, "all_candidates.pkl"), "rb") as f:
        all_candidates = pickle.load(f)

    gt_matches = defaultdict(set)
    for _, row in gt.iterrows():
        sid = row["source1_entity_id"]
        if pd.notna(row["matched_entity_ids"]) and str(row["matched_entity_ids"]).strip():
            gt_matches[sid] = set(str(row["matched_entity_ids"]).split(","))

    total_pairs = sum(len(v) for v in all_candidates.values())
    print(f"  Total candidate pairs: {total_pairs:,}")
    print(f"  GT entities with matches: {len(gt_matches):,}")

    # ═══════════════════════════════════════════
    #  SAMPLE PER-ENTITY: keep ALL positives + N negatives per S1
    #  Never builds a 250M list — samples inline
    # ═══════════════════════════════════════════
    print("\nSampling pairs per entity...")
    t0 = time.time()
    rng = np.random.RandomState(42)

    all_pairs = []  # (s1_id, cand_id, label)
    total_pos = 0
    total_neg = 0

    for s1_id, cand_ids in all_candidates.items():
        if s1_id not in s1_idx:
            continue
        true = gt_matches.get(s1_id, set())

        entity_pos = []
        entity_neg = []
        for cid in cand_ids:
            if cid not in pool_idx:
                continue
            if cid in true:
                entity_pos.append(cid)
            else:
                entity_neg.append(cid)

        # Keep all positives
        for cid in entity_pos:
            all_pairs.append((s1_id, cid, 1))

        # Sample negatives: max(NEG_RATIO * n_pos, 3) per entity
        n_neg = max(len(entity_pos) * NEG_RATIO, 3)
        if len(entity_neg) > n_neg:
            sampled = rng.choice(entity_neg, size=n_neg, replace=False)
        else:
            sampled = entity_neg
        for cid in sampled:
            all_pairs.append((s1_id, cid, 0))

        total_pos += len(entity_pos)
        total_neg += len(sampled)

    rng.shuffle(all_pairs)
    print(f"  Positives: {total_pos:,}")
    print(f"  Negatives: {total_neg:,}")
    print(f"  Total sampled: {len(all_pairs):,} pairs")
    print(f"  Sampling took {time.time()-t0:.0f}s")

    # ═══════════════════════════════════════════
    #  COMPUTE FEATURES (fast numpy lookups)
    # ═══════════════════════════════════════════
    print(f"\nComputing features for {len(all_pairs):,} pairs...")
    t0 = time.time()

    # Pre-compute candidate list sizes
    list_sizes = {sid: len(cands) for sid, cands in all_candidates.items()}

    # Pre-allocate output arrays
    n = len(all_pairs)
    feat_array = np.zeros((n, len(FEAT_NAMES)), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int8)
    s1_ids_out = []
    cand_ids_out = []

    for row_i, (sid, cid, label) in enumerate(all_pairs):
        si = s1_idx[sid]
        pi = pool_idx[cid]

        s1_vals = (s1_nc[si], s1_nn[si], s1_addr[si], s1_trig[si],
                   s1_post[si], s1_stno[si], s1_phone[si],
                   s1_ae[si], s1_lf[si], s1_ctry[si])
        c_vals = (p_nc[pi], p_nn[pi], p_addr[pi], p_trig[pi],
                  p_post[pi], p_stno[pi], p_phone[pi],
                  p_ae[pi], p_lf[pi], p_eid[pi], p_domain[pi], p_devan[pi])
        feats = compute_pair_features(s1_vals, c_vals, list_sizes.get(sid, 0))

        feat_array[row_i] = feats
        labels[row_i] = label
        s1_ids_out.append(sid)
        cand_ids_out.append(cid)

        if (row_i + 1) % 1000000 == 0:
            elapsed = time.time() - t0
            speed = (row_i + 1) / elapsed
            eta = (n - row_i - 1) / speed / 60
            print(f"  {row_i+1:,}/{n:,}  ({elapsed:.0f}s, {speed:.0f} pairs/s, ETA {eta:.1f} min)")

    # ── Build DataFrame + Save ──
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s ({n/elapsed:.0f} pairs/s)")

    df = pd.DataFrame(feat_array, columns=FEAT_NAMES)
    df["s1_id"] = s1_ids_out
    df["cand_id"] = cand_ids_out
    df["label"] = labels

    print(f"  Total pairs:  {len(df):,}")
    print(f"  Positive:     {(df['label']==1).sum():,} ({df['label'].mean()*100:.1f}%)")
    print(f"  Negative:     {(df['label']==0).sum():,}")

    path = os.path.join(OUT, "train_features.parquet")
    df.to_parquet(path, index=False)
    print(f"  Saved: {path} ({os.path.getsize(path)/1e6:.0f} MB)")

    # ── Feature quality check ──
    print("\n=== FEATURE QUALITY (match avg vs no-match avg) ===")
    print(f"  {'Feature':30s} {'Match':>8s} {'No-Match':>10s} {'Gap':>8s}")
    print("  " + "─" * 60)
    for col in FEAT_NAMES:
        pos_mean = df.loc[df["label"]==1, col].mean()
        neg_mean = df.loc[df["label"]==0, col].mean()
        gap = abs(pos_mean - neg_mean)
        marker = " ★" if gap > 0.2 else ""
        print(f"  {col:30s} {pos_mean:8.3f} {neg_mean:10.3f} {gap:8.3f}{marker}")