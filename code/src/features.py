"""
features.py — Compute similarity features for SAMPLED training pairs only.
Run AFTER blocking.py finishes.
Run from student_resource/:  python code/business_entity_resolution/src/features.py
No GPU needed. ~10-20 min.
"""
import pandas as pd
import numpy as np
import jellyfish
from collections import defaultdict
import time, os, pickle

# ═══════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════
BASE = r"c:\Users\labha\OneDrive\Desktop\Amazon ML Challenge\student_resource"
DATA = os.path.join(BASE, "data_parquet")
OUT  = os.path.join(BASE, "output")

# ═══════════════════════════════════════════
#  SAMPLING CONFIG
# ═══════════════════════════════════════════
NEG_RATIO = 3  # 1 positive : 3 hard negatives


# ═══════════════════════════════════════════
#  FEATURE FUNCTIONS (optimized for raw strings, no pandas)
# ═══════════════════════════════════════════
def token_jaccard(a, b):
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def char3_jaccard(trig_a, trig_b):
    sa = set(trig_a.split()) if trig_a else set()
    sb = set(trig_b.split()) if trig_b else set()
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def containment_fwd(a, b):
    sa, sb = set(a.split()), set(b.split())
    if not sa: return 0.0
    return len(sa & sb) / len(sa)

def containment_rev(a, b):
    sa, sb = set(a.split()), set(b.split())
    if not sb: return 0.0
    return len(sa & sb) / len(sb)

def safe_jw(a, b):
    if not a or not b: return 0.0
    return jellyfish.jaro_winkler_similarity(a, b)

def addr_long_overlap(a, b):
    sa = set(t for t in a.split() if len(t) >= 5)
    sb = set(t for t in b.split() if len(t) >= 5)
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)


def compute_features_fast(
    s1_nc, s1_nn, s1_addr, s1_trig, s1_postal, s1_street, s1_phone,
    s1_ae, s1_lf, s1_country,
    c_nc, c_nn, c_addr, c_trig, c_postal, c_street, c_phone,
    c_ae, c_lf, c_eid, c_domain, c_devan,
    list_size
):
    """Compute all features from raw values (no pandas overhead)."""

    # ── Name features ──
    name_jw_core = safe_jw(s1_nc, c_nc)
    name_jw_norm = safe_jw(s1_nn, c_nn)
    name_tok_jac = token_jaccard(s1_nc, c_nc)
    name_c3_jac  = char3_jaccard(s1_trig, c_trig)
    name_cont_s1 = containment_fwd(s1_nc, c_nc)
    name_cont_c  = containment_rev(s1_nc, c_nc)
    name_exact   = int(s1_nc == c_nc and s1_nc != "")
    phone_match  = int(s1_phone == c_phone and s1_phone != "")
    len_s1, len_c = len(s1_nc), len(c_nc)
    name_len_diff = abs(len_s1 - len_c)
    name_len_rat  = min(len_s1, len_c) / max(len_s1, len_c) if max(len_s1, len_c) > 0 else 1.0

    # ── Address features (3-way missing handling) ──
    either_empty = bool(s1_ae) or bool(c_ae) or s1_addr == "" or c_addr == ""
    addr_missing = int(either_empty)
    addr_tok_jac = 0.0 if either_empty else token_jaccard(s1_addr, c_addr)
    addr_long_ov = 0.0 if either_empty else addr_long_overlap(s1_addr, c_addr)

    both_postal = bool(s1_postal) and bool(c_postal)
    postal_comp = int(both_postal)
    postal_match = int(both_postal and s1_postal == c_postal)

    both_street = bool(s1_street) and bool(c_street)
    street_comp = int(both_street)
    street_match = int(both_street and s1_street == c_street)

    # ── Metadata ──
    cand_src = 2 if c_eid.startswith("S2-") else 3
    country_cat = 0 if s1_country == "US" else (1 if s1_country == "India" else 2)
    lf_match = int(s1_lf == c_lf)

    return (
        name_tok_jac, name_c3_jac, name_jw_core, name_jw_norm,
        name_cont_s1, name_cont_c, name_exact, phone_match,
        name_len_diff, name_len_rat,
        addr_tok_jac, addr_long_ov, addr_missing,
        postal_match, postal_comp, street_match, street_comp,
        cand_src, country_cat, int(bool(c_domain)), int(bool(c_devan)),
        lf_match, list_size
    )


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

        feats = compute_features_fast(
            s1_nc[si], s1_nn[si], s1_addr[si], s1_trig[si],
            s1_post[si], s1_stno[si], s1_phone[si],
            s1_ae[si], s1_lf[si], s1_ctry[si],
            p_nc[pi], p_nn[pi], p_addr[pi], p_trig[pi],
            p_post[pi], p_stno[pi], p_phone[pi],
            p_ae[pi], p_lf[pi], p_eid[pi], p_domain[pi], p_devan[pi],
            list_sizes.get(sid, 0)
        )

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