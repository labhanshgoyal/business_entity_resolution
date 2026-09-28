"""
inference_v2.py — IMPROVED: No K4 (saves 3+ hours), higher caps, stricter threshold, match cap.
Run from student_resource/:  python -u code/business_entity_resolution/src/inference_v2.py
Expected time: ~2-3 hours locally.
"""
import pandas as pd
import numpy as np
import unicodedata
import jellyfish
import lightgbm as lgb
from collections import defaultdict, Counter
import time, os, pickle, gc

# ═══════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════
BASE = r"c:\Users\labha\OneDrive\Desktop\Amazon ML Challenge\student_resource"
DATA = os.path.join(BASE, "data_parquet")
OUT  = os.path.join(BASE, "output")

# ═══════════════════════════════════════════
#  LOAD MODEL
# ═══════════════════════════════════════════
print("Loading model...")
model = lgb.Booster(model_file=os.path.join(OUT, "lgbm_model.txt"))
with open(os.path.join(OUT, "model_config.pkl"), "rb") as f:
    config = pickle.load(f)
FEAT_COLS = config["feat_cols"]

# ═══════════════════════════════════════════
#  IMPROVED CONSTANTS
# ═══════════════════════════════════════════
# STRICTER threshold to cut false positives (was 0.9)
T_KEEP = 0.90
T_TOP  = 0.90
MAX_MATCHES = 10  # hard cap (training GT max=11)

print(f"  t_keep={T_KEEP}  t_top={T_TOP}  max_matches={MAX_MATCHES}")

STOPLIST = {"hotel", "india", "indian", "services", "solutions", "enterprise",
            "enterprises", "trading", "international", "group", "store", "shop",
            "pvt", "private", "limited", "inc", "llc", "corporation",
            "france", "consulting", "associates", "management", "technologies",
            "tech", "global", "digital", "properties", "investments", "partners",
            "shri", "smt", "sri", "company", "business", "industries", "agency",
            "construction", "builders", "traders", "dealer", "dealers", "exports",
            "imports", "retail", "wholesale", "mart", "centre", "center"}

# HIGHER CAPS (was 50/50/30/40/25/30, total 150)
K1_CAP  = 80
K1B_CAP = 80
K2_CAP  = 50
K3_CAP  = 80   # was 40 — biggest increase
K5_CAP  = 40   # was 25
K6_CAP  = 50   # was 30
K8_CAP  = 40   # NEW key
TOTAL_CAP = 250 # was 150


# ═══════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════
def query(index, key, cap):
    if not key: return set()
    hits = index.get(key, set())
    return set(list(hits)[:cap]) if len(hits) > cap else set(hits)

def strip_accents(text):
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))

def nospaces(name_core):
    return strip_accents(name_core.replace(" ", ""))

def k2_key(name_core, postal, street_no):
    code = postal if postal else street_no
    if not code: return None
    tokens = [t for t in name_core.split() if len(t) >= 4]
    if not tokens: return None
    return f"{code}_{max(tokens, key=len)}"

def k3_top_tokens(name_core, freq, n=3):
    # LOWERED min length from 4 to 3
    tokens = [t for t in name_core.split() if len(t) >= 3 and t not in STOPLIST]
    if not tokens: return []
    ranked = sorted(tokens, key=lambda t: freq.get(t, 0))
    return [t for t in ranked[:n] if freq.get(t, 0) <= 5000]


# ═══════════════════════════════════════════
#  FEATURE FUNCTIONS (same as before)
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

def compute_pair_features(s1_vals, c_vals, list_size):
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


# ═══════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════
if __name__ == "__main__":
    print("Loading test data...")
    t0_global = time.time()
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

    print(f"  S1: {len(s1_all):,}  S2: {len(s2_all):,}  S3: {len(s3_all):,}  ({time.time()-t0_global:.0f}s)")
    countries = sorted(s1_all["country"].unique())
    print(f"  Countries: {countries}")

    all_results = {}
    all_candidates = {}
    grand_total_cands = 0
    grand_total_matches = 0

    for country in countries:
        print(f"\n{'='*60}")
        print(f"  COUNTRY: {country}")
        print(f"{'='*60}")
        tc0 = time.time()

        s1 = s1_all[s1_all["country"] == country].reset_index(drop=True)
        s2_c = s2_all[s2_all["country"] == country].reset_index(drop=True)
        s3_c = s3_all[s3_all["country"] == country].reset_index(drop=True)
        pool = pd.concat([s2_c, s3_c], ignore_index=True)
        del s2_c, s3_c

        N_pool = len(pool)
        N_s1 = len(s1)
        print(f"  S1: {N_s1:,}  Pool: {N_pool:,}")

        if N_s1 == 0:
            del pool
            continue

        # ── Pool arrays ──
        p_eid   = pool["entity_id"].values
        p_core  = pool["name_core"].values
        p_norm  = pool["name_norm"].values
        p_addr  = pool["addr_norm"].values
        p_trig  = pool["name_trigrams"].values
        p_post  = pool["postal"].values
        p_stno  = pool["street_no"].values
        p_phone = pool["phonetic"].values
        p_ae    = pool["addr_empty"].values
        p_lf    = pool["legal_form"].values
        p_domain= pool["name_was_domain"].values
        p_devan = pool["has_devanagari"].values
        pool_idx = {eid: i for i, eid in enumerate(p_eid)}

        # ── Build blocking indices (NO K4 — saves 60% of time) ──
        print(f"  Building indices (no K4)...")
        t0 = time.time()

        k1 = defaultdict(set)
        k1b = defaultdict(set)
        k2 = defaultdict(set)
        k3 = defaultdict(set)
        freq = Counter()
        k5 = defaultdict(set)
        k6 = defaultdict(set)
        addr_freq = Counter()
        k8 = defaultdict(set)    # NEW: first-N-chars key

        for i in range(N_pool):
            eid = p_eid[i]
            nc = p_core[i]

            # K1: exact core name
            if nc: k1[nc].add(eid)

            # K1b: nospaces + strip accents
            ns = nospaces(nc)
            if ns and len(ns) >= 4: k1b[ns].add(eid)

            # K2: postal/street + longest token
            key = k2_key(nc, p_post[i], p_stno[i])
            if key: k2[key].add(eid)

            # K3: rare name tokens (lowered min from 4 to 3)
            toks = set(t for t in nc.split() if len(t) >= 3 and t not in STOPLIST)
            for t in toks:
                k3[t].add(eid)
                freq[t] += 1

            # K5: phonetic
            if p_phone[i]: k5[p_phone[i]].add(eid)

            # K6: rare address tokens
            atoks = set(t for t in p_addr[i].split() if len(t) >= 5)
            for t in atoks:
                k6[t].add(eid)
                addr_freq[t] += 1

            # K8: first 5 chars of name_core (catches prefix matches)
            if len(nc) >= 5:
                k8[nc[:5]].add(eid)

            if (i+1) % 1000000 == 0:
                print(f"      Indexed {i+1:,}/{N_pool:,} ({time.time()-t0:.0f}s)")

        # Prune overly common keys
        for k in [k for k,v in k5.items() if len(v) > 5000]: del k5[k]
        for k in [k for k,v in k6.items() if len(v) > 5000]: del k6[k]
        for k in [k for k,v in k8.items() if len(v) > 500]:  del k8[k]

        print(f"    Indices built in {time.time()-t0:.0f}s")
        print(f"      K1:{len(k1):,} K1b:{len(k1b):,} K2:{len(k2):,} K3:{len(k3):,}")
        print(f"      K5:{len(k5):,} K6:{len(k6):,} K8:{len(k8):,}")

        del pool
        gc.collect()

        # ── S1 arrays ──
        s1_eids  = s1["entity_id"].values
        s1_core  = s1["name_core"].values
        s1_norm  = s1["name_norm"].values
        s1_addr  = s1["addr_norm"].values
        s1_trig  = s1["name_trigrams"].values
        s1_post  = s1["postal"].values
        s1_stno  = s1["street_no"].values
        s1_phone = s1["phonetic"].values
        s1_ae    = s1["addr_empty"].values
        s1_lf    = s1["legal_form"].values
        s1_ctry  = s1["country"].values

        # ── Process each S1 entity ──
        print(f"  Processing {N_s1:,} S1 entities...")
        t0 = time.time()
        country_cands = 0
        country_matches = 0

        for i in range(N_s1):
            sid = s1_eids[i]
            nc  = s1_core[i]

            # ── BLOCKING ──
            c1  = query(k1, nc, K1_CAP)
            c1b = query(k1b, nospaces(nc), K1B_CAP)
            c2  = query(k2, k2_key(nc, s1_post[i], s1_stno[i]), K2_CAP)

            # K3: query top 3 rarest tokens (min len 3)
            c3 = set()
            for tok in k3_top_tokens(nc, freq, n=3):
                c3 |= query(k3, tok, K3_CAP)

            c5  = query(k5, s1_phone[i], K5_CAP)

            # K6: query top 2 rarest address tokens (was 1)
            c6 = set()
            atoks_q = [t for t in s1_addr[i].split() if len(t) >= 5]
            if atoks_q:
                atoks_ranked = sorted(atoks_q, key=lambda t: addr_freq.get(t, 0))
                for at in atoks_ranked[:2]:  # top 2 rarest (was top 1)
                    if addr_freq.get(at, 0) <= 5000:
                        c6 |= query(k6, at, K6_CAP)

            # K8: first 5 chars prefix match
            c8 = set()
            if len(nc) >= 5:
                c8 = query(k8, nc[:5], K8_CAP)

            # Prioritized union (no K4!)
            result = set()
            for bucket in [c1, c1b, c2, c3, c5, c6, c8]:
                result |= bucket
            if len(result) > TOTAL_CAP:
                result = set(list(result)[:TOTAL_CAP])
            result.discard(sid)
            result = {x for x in result if x.startswith(("S2-", "S3-"))}

            cand_ids = list(result)
            list_size = len(cand_ids)
            country_cands += list_size

            all_candidates[sid] = sorted(cand_ids, key=lambda x: (0 if x.startswith("S2-") else 1, x))

            if not cand_ids:
                all_results[sid] = []
                continue

            # ── FEATURIZE + PREDICT ──
            s1_vals = (nc, s1_norm[i], s1_addr[i], s1_trig[i],
                       s1_post[i], s1_stno[i], s1_phone[i],
                       s1_ae[i], s1_lf[i], s1_ctry[i])

            feat_matrix = []
            for cid in cand_ids:
                pi = pool_idx[cid]
                c_vals = (p_core[pi], p_norm[pi], p_addr[pi], p_trig[pi],
                          p_post[pi], p_stno[pi], p_phone[pi],
                          p_ae[pi], p_lf[pi], p_eid[pi], p_domain[pi], p_devan[pi])
                feat_matrix.append(compute_pair_features(s1_vals, c_vals, list_size))

            feat_array = np.array(feat_matrix, dtype=np.float32)
            probs = model.predict(feat_array)

            # DUAL-THRESHOLD + MATCH CAP
            max_prob = probs.max()
            if max_prob >= T_TOP:
                # Sort by score descending, take top MAX_MATCHES above T_KEEP
                scored = sorted(zip(cand_ids, probs), key=lambda x: -x[1])
                matches = [cid for cid, p in scored if p >= T_KEEP][:MAX_MATCHES]
                matches.sort(key=lambda x: (0 if x.startswith("S2-") else 1, x))
            else:
                matches = []

            all_results[sid] = matches
            country_matches += len(matches)

            if (i+1) % 100000 == 0:
                elapsed = time.time() - t0
                speed = (i+1) / elapsed
                eta = (N_s1 - i - 1) / speed / 60
                print(f"    {i+1:,}/{N_s1:,}  cands={country_cands:,}  "
                      f"matches={country_matches:,}  ({elapsed:.0f}s, {speed:.0f}/s, ETA {eta:.0f}min)")

        elapsed_c = time.time() - tc0
        print(f"  {country} done in {elapsed_c/60:.1f} min -- "
              f"cands={country_cands:,}  matches={country_matches:,}")
        grand_total_cands += country_cands
        grand_total_matches += country_matches

        del k1, k1b, k2, k3, k5, k6, k8, freq, addr_freq, pool_idx
        del p_eid, p_core, p_norm, p_addr, p_trig, p_post, p_stno
        del p_phone, p_ae, p_lf, p_domain, p_devan
        gc.collect()

    del s1_all, s2_all, s3_all
    gc.collect()

    elapsed_total = time.time() - t0_global
    print(f"\n{'='*60}")
    print(f"  ALL DONE in {elapsed_total/60:.1f} min")
    print(f"  Total candidates: {grand_total_cands:,}")
    print(f"  Total matches: {grand_total_matches:,}")
    print(f"{'='*60}")

    # ═══════════════════════════════════════════
    #  WRITE SUBMISSION
    # ═══════════════════════════════════════════
    print("\nWriting submission...")
    s1_ref = pd.read_parquet(os.path.join(DATA, "test_source1.parquet"), columns=["entity_id"])
    s1_eids_all = s1_ref["entity_id"].values

    match_rows = []
    for sid in s1_eids_all:
        matched = all_results.get(sid, [])
        match_rows.append({
            "source1_entity_id": sid,
            "matched_entity_ids": ",".join(matched) if matched else ""
        })
    match_df = pd.DataFrame(match_rows)
    match_path = os.path.join(OUT, "matching_results_v2.tsv")
    match_df.to_csv(match_path, sep="\t", index=False)

    n_with = (match_df["matched_entity_ids"] != "").sum()
    n_counts = match_df["matched_entity_ids"].apply(lambda x: len(x.split(",")) if x else 0)
    print(f"  matching_results_v2.tsv -- {len(match_df):,} rows")
    print(f"  With matches: {n_with:,} ({100*n_with/len(match_df):.1f}%)")
    print(f"  Avg matches: {n_counts[n_counts>0].mean():.1f}")
    print(f"  >8: {(n_counts>8).sum():,}  >10: {(n_counts>10).sum():,}  Max: {n_counts.max()}")
    print(f"\n  Saved: {match_path}")

    # Also write candidate_pairs
    cand_rows = []
    for sid in s1_eids_all:
        cands = all_candidates.get(sid, [])
        cand_rows.append({
            "source1_entity_id": sid,
            "candidate_entity_ids": ",".join(cands) if cands else ""
        })
    cand_df = pd.DataFrame(cand_rows)
    cand_path = os.path.join(OUT, "candidate_pairs_v2.tsv")
    cand_df.to_csv(cand_path, sep="\t", index=False)
    print(f"  candidate_pairs_v2.tsv -- {len(cand_df):,} rows")

    print(f"\nDone! Rename matching_results_v2.tsv -> matching_results.tsv and upload.")
