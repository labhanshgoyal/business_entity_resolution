"""
merge_k7.py — Merge K7 embedding candidates with v2 results.
Only processes NEW candidates not already in v2. Much faster than full re-run.
Run from student_resource/:  python -u code/business_entity_resolution/src/merge_k7.py
"""
import pandas as pd
import numpy as np
import jellyfish
import lightgbm as lgb
import pickle, os, time, gc
from collections import Counter

BASE = r"c:\Users\labha\OneDrive\Desktop\Amazon ML Challenge\student_resource"
DATA = os.path.join(BASE, "data_parquet")
OUT  = os.path.join(BASE, "output")

T_KEEP = 0.90
T_TOP  = 0.90
MAX_MATCHES = 10

# ── Feature functions (same as inference) ──
def token_jaccard(a, b):
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def char3_jaccard(a, b):
    sa = set(a.split()) if a else set()
    sb = set(b.split()) if b else set()
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def containment_fwd(a, b):
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa) if sa else 0.0

def containment_rev(a, b):
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sb) if sb else 0.0

def safe_jw(a, b):
    if not a or not b: return 0.0
    return jellyfish.jaro_winkler_similarity(a, b)

def addr_long_overlap(a, b):
    sa = set(t for t in a.split() if len(t) >= 5)
    sb = set(t for t in b.split() if len(t) >= 5)
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def compute_features(s1_vals, c_vals, list_size):
    (s1_nc, s1_nn, s1_addr, s1_trig, s1_post, s1_street, s1_phone,
     s1_ae, s1_lf, s1_country) = s1_vals
    (c_nc, c_nn, c_addr, c_trig, c_post, c_street, c_phone,
     c_ae, c_lf, c_eid, c_domain, c_devan) = c_vals

    len_s1, len_c = len(s1_nc), len(c_nc)
    either_empty = bool(s1_ae) or bool(c_ae) or s1_addr == "" or c_addr == ""
    both_postal = bool(s1_post) and bool(c_post)
    both_street = bool(s1_street) and bool(c_street)

    return [
        token_jaccard(s1_nc, c_nc),
        char3_jaccard(s1_trig, c_trig),
        safe_jw(s1_nc, c_nc),
        safe_jw(s1_nn, c_nn),
        containment_fwd(s1_nc, c_nc),
        containment_rev(s1_nc, c_nc),
        int(s1_nc == c_nc and s1_nc != ""),
        int(s1_phone == c_phone and s1_phone != ""),
        abs(len_s1 - len_c),
        (min(len_s1,len_c)/max(len_s1,len_c) if max(len_s1,len_c)>0 else 1.0),
        0.0 if either_empty else token_jaccard(s1_addr, c_addr),
        0.0 if either_empty else addr_long_overlap(s1_addr, c_addr),
        int(either_empty),
        int(both_postal and s1_post == c_post),
        int(both_postal),
        int(both_street and s1_street == c_street),
        int(both_street),
        2 if c_eid.startswith("S2-") else 3,
        0 if s1_country=="US" else (1 if s1_country=="India" else 2),
        int(bool(c_domain)),
        int(bool(c_devan)),
        int(s1_lf == c_lf),
        list_size,
    ]


if __name__ == "__main__":
    # ── Load model ──
    print("Loading model...")
    model = lgb.Booster(model_file=os.path.join(OUT, "lgbm_model.txt"))

    # ── Load v2 results ──
    print("Loading v2 results...")
    m = pd.read_csv(os.path.join(OUT, "matching_results_v2.tsv"), sep="\t")
    m["matched_entity_ids"] = m["matched_entity_ids"].fillna("")
    v2_matches = {}
    for _, row in m.iterrows():
        sid = row["source1_entity_id"]
        ids = set(row["matched_entity_ids"].split(",")) if row["matched_entity_ids"] else set()
        ids.discard("")
        v2_matches[sid] = ids
    print(f"  V2: {len(m):,} entities, {sum(1 for v in v2_matches.values() if v):,} with matches")

    # ── Load K7 candidates ──
    k7_path = os.path.join(OUT, "k7_candidates.pkl")
    print(f"Loading K7 candidates from {k7_path}...")
    with open(k7_path, "rb") as f:
        k7 = pickle.load(f)
    print(f"  K7: {len(k7):,} entities, {sum(1 for v in k7.values() if v):,} with candidates")

    # ── Find NEW candidates (in K7 but not in v2) ──
    new_pairs = {}  # sid -> list of new candidate eids
    for sid, k7_cands in k7.items():
        existing = v2_matches.get(sid, set())
        new_cands = [c for c in k7_cands if c not in existing]
        if new_cands:
            new_pairs[sid] = new_cands

    total_new = sum(len(v) for v in new_pairs.values())
    print(f"  NEW pairs to score: {len(new_pairs):,} entities, {total_new:,} pairs")

    if total_new == 0:
        print("  No new candidates! K7 didn't find anything blocking missed.")
        print("  Saving v2 as final...")
        m.to_csv(os.path.join(OUT, "matching_results_v3.tsv"), sep="\t", index=False)
        exit()

    # ── Load test data ──
    print("Loading test data...")
    t0 = time.time()
    s1_all = pd.read_parquet(os.path.join(DATA, "test_source1.parquet"))
    s2_all = pd.read_parquet(os.path.join(DATA, "test_source2.parquet"))
    s3_all = pd.read_parquet(os.path.join(DATA, "test_source3.parquet"))

    str_cols = ["name_core","name_norm","addr_norm","postal","phonetic",
                "street_no","name_trigrams","legal_form"]
    bool_cols = ["addr_empty","name_was_domain","has_devanagari"]
    for df in [s1_all, s2_all, s3_all]:
        for col in str_cols:
            if col in df.columns: df[col] = df[col].fillna("")
        for col in bool_cols:
            if col in df.columns: df[col] = df[col].fillna(False)

    pool_all = pd.concat([s2_all, s3_all], ignore_index=True)
    del s2_all, s3_all

    # Build lookups
    s1_lookup = {eid: i for i, eid in enumerate(s1_all["entity_id"].values)}
    pool_lookup = {eid: i for i, eid in enumerate(pool_all["entity_id"].values)}

    # Arrays
    s1_nc = s1_all["name_core"].values;     s1_nn = s1_all["name_norm"].values
    s1_ad = s1_all["addr_norm"].values;     s1_tr = s1_all["name_trigrams"].values
    s1_po = s1_all["postal"].values;        s1_st = s1_all["street_no"].values
    s1_ph = s1_all["phonetic"].values;      s1_ae = s1_all["addr_empty"].values
    s1_lf = s1_all["legal_form"].values;    s1_ct = s1_all["country"].values

    p_nc = pool_all["name_core"].values;    p_nn = pool_all["name_norm"].values
    p_ad = pool_all["addr_norm"].values;    p_tr = pool_all["name_trigrams"].values
    p_po = pool_all["postal"].values;       p_st = pool_all["street_no"].values
    p_ph = pool_all["phonetic"].values;     p_ae = pool_all["addr_empty"].values
    p_lf = pool_all["legal_form"].values;   p_eid = pool_all["entity_id"].values
    p_dom = pool_all["name_was_domain"].values
    p_dev = pool_all["has_devanagari"].values

    print(f"  Data loaded in {time.time()-t0:.0f}s")
    del s1_all, pool_all
    gc.collect()

    # ── Score new candidates ──
    print(f"\nScoring {total_new:,} new pairs...")
    t0 = time.time()
    added = 0
    processed = 0

    for count, (sid, new_cands) in enumerate(new_pairs.items()):
        if sid not in s1_lookup:
            continue
        si = s1_lookup[sid]
        s1_vals = (s1_nc[si], s1_nn[si], s1_ad[si], s1_tr[si],
                   s1_po[si], s1_st[si], s1_ph[si], s1_ae[si], s1_lf[si], s1_ct[si])

        # Get existing matches + scores for this entity
        existing = v2_matches.get(sid, set())
        all_cands = list(existing) + new_cands
        list_size = len(all_cands)

        # Only featurize NEW candidates
        feat_matrix = []
        valid_new = []
        for cid in new_cands:
            if cid not in pool_lookup:
                continue
            pi = pool_lookup[cid]
            c_vals = (p_nc[pi], p_nn[pi], p_ad[pi], p_tr[pi],
                      p_po[pi], p_st[pi], p_ph[pi], p_ae[pi], p_lf[pi],
                      p_eid[pi], p_dom[pi], p_dev[pi])
            feat_matrix.append(compute_features(s1_vals, c_vals, list_size))
            valid_new.append(cid)

        if not feat_matrix:
            continue

        feat_array = np.array(feat_matrix, dtype=np.float32)
        probs = model.predict(feat_array)

        # Add high-scoring new candidates to existing matches
        new_matches = [valid_new[j] for j in range(len(valid_new)) if probs[j] >= T_KEEP]

        if new_matches:
            combined = list(existing) + new_matches
            # Re-check with dual threshold: need at least one >= T_TOP
            # (existing matches already passed this, so if existing is non-empty, it's fine)
            if existing or max(probs) >= T_TOP:
                combined = combined[:MAX_MATCHES]
                combined.sort(key=lambda x: (0 if x.startswith("S2-") else 1, x))
                v2_matches[sid] = set(combined)
                added += len(new_matches)

        processed += 1
        if (count + 1) % 50000 == 0:
            elapsed = time.time() - t0
            speed = (count + 1) / elapsed
            eta = (len(new_pairs) - count - 1) / speed / 60
            print(f"  {count+1:,}/{len(new_pairs):,}  added={added:,}  "
                  f"({elapsed:.0f}s, {speed:.0f}/s, ETA {eta:.1f}min)")

    print(f"\n  Processed {processed:,} entities, added {added:,} new matches in {time.time()-t0:.0f}s")

    # ── Write final results ──
    print("\nWriting final results...")
    s1_ref = pd.read_parquet(os.path.join(DATA, "test_source1.parquet"), columns=["entity_id"])
    rows = []
    for sid in s1_ref["entity_id"].values:
        matched = v2_matches.get(sid, set())
        matched_list = sorted(matched, key=lambda x: (0 if x.startswith("S2-") else 1, x))
        rows.append({
            "source1_entity_id": sid,
            "matched_entity_ids": ",".join(matched_list) if matched_list else ""
        })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUT, "matching_results_v3.tsv")
    out_df.to_csv(out_path, sep="\t", index=False)

    n_with = (out_df["matched_entity_ids"] != "").sum()
    n_counts = out_df["matched_entity_ids"].apply(lambda x: len(x.split(",")) if x else 0)
    print(f"  matching_results_v3.tsv -- {len(out_df):,} rows")
    print(f"  With matches: {n_with:,} ({100*n_with/len(out_df):.1f}%)")
    print(f"  Avg matches: {n_counts[n_counts>0].mean():.1f}")
    print(f"  Added {added:,} new matches from K7 embeddings")
    print(f"\n  Saved: {out_path}")
    print(f"  Rename to matching_results.tsv and upload!")
