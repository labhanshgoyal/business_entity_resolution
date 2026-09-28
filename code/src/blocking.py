"""
blocking.py — Multi-key blocking (K1-K5).
Run from student_resource/:  python code/business_entity_resolution/src/blocking.py
No GPU needed. Needs ~12-16 GB RAM.
"""
import pandas as pd
import numpy as np
import unicodedata
from collections import defaultdict, Counter
import time, os, pickle, sys

# ═══════════════════════════════════════════
#  PATHS — change if your layout differs
# ═══════════════════════════════════════════
BASE = r"c:\Users\labha\OneDrive\Desktop\Amazon ML Challenge\student_resource"
DATA = os.path.join(BASE, "data_parquet")
OUT  = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════
STOPLIST = {"hotel", "india", "indian", "services", "solutions", "enterprise",
            "enterprises", "trading", "international", "group", "store", "shop",
            "pvt", "private", "limited", "inc", "llc", "corporation",
            "france", "consulting", "associates", "management", "technologies",
            "tech", "global", "digital", "properties", "investments", "partners",
            "shri", "smt", "sri"}

K1_CAP, K1B_CAP, K2_CAP, K3_CAP, K4_CAP, K5_CAP, K6_CAP = 50, 50, 30, 40, 40, 25, 30
TOTAL_CAP = 150

# MinHash parameters — 16 bands × 4 rows (now safe with K4_CAP applied)
N_PERM = 64
N_BANDS = 16
ROWS_PER_BAND = N_PERM // N_BANDS  # 4
PRIME = (1 << 31) - 1
np.random.seed(42)
HASH_A = np.random.randint(1, PRIME, size=N_PERM, dtype=np.int64)
HASH_B = np.random.randint(0, PRIME, size=N_PERM, dtype=np.int64)


# ═══════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════
def query(index, key, cap):
    if not key: return set()
    hits = index.get(key, set())
    return set(list(hits)[:cap]) if len(hits) > cap else set(hits)


def strip_accents(text):
    """Remove accents: 'rétail' → 'retail'"""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def nospaces(name_core):
    """Remove spaces + strip accents: 'prime money' → 'primemoney', 'rétail' → 'retail'"""
    return strip_accents(name_core.replace(" ", ""))


def k2_key(name_core, postal, street_no):
    """Postal (or street number) + longest name token."""
    code = postal if postal else street_no
    if not code: return None
    tokens = [t for t in name_core.split() if len(t) >= 4]
    if not tokens: return None
    return f"{code}_{max(tokens, key=len)}"


def k3_top_tokens(name_core, freq, n=3):
    """Return top N rarest tokens (length >= 4, not in stoplist, freq <= 5000)."""
    tokens = [t for t in name_core.split() if len(t) >= 4 and t not in STOPLIST]
    if not tokens: return []
    # Sort by frequency (rarest first), keep only those with freq <= 5000
    ranked = sorted(tokens, key=lambda t: freq.get(t, 0))
    return [t for t in ranked[:n] if freq.get(t, 0) <= 5000]


def minhash_bands(trigram_str):
    """Compute MinHash LSH band keys from pre-computed trigrams."""
    if not trigram_str: return []
    grams = trigram_str.split()
    if not grams: return []
    gh = np.array([hash(g) & 0x7FFFFFFF for g in grams], dtype=np.int64)
    sig = ((HASH_A[:, None] * gh[None, :] + HASH_B[:, None]) % PRIME).min(axis=1)
    return [(b, tuple(sig[b*ROWS_PER_BAND:(b+1)*ROWS_PER_BAND].tolist()))
            for b in range(N_BANDS)]


# ═══════════════════════════════════════════
#  BLOCKING FOR ONE COUNTRY
# ═══════════════════════════════════════════
def block_country(s1, pool):
    """Run K1-K6 blocking. Returns dict: s1_id → list of candidate ids."""

    # ── Extract numpy arrays (5-10x faster than iterrows) ──
    p_eid   = pool["entity_id"].values
    p_core  = pool["name_core"].values
    p_post  = pool["postal"].values
    p_stno  = pool["street_no"].values
    p_phone = pool["phonetic"].values
    p_trig  = pool["name_trigrams"].values
    p_addr  = pool["addr_norm"].values
    N = len(pool)

    # ── Build K1: exact core name ──
    t0 = time.time()
    k1 = defaultdict(set)
    for i in range(N):
        if p_core[i]: k1[p_core[i]].add(p_eid[i])
    print(f"    K1: {len(k1):,} keys ({time.time()-t0:.0f}s)")

    # ── Build K1b: name without spaces + accent stripped ──
    # Catches: "prime money" vs "primemoney", "retail" vs "rétail"
    t0 = time.time()
    k1b = defaultdict(set)
    for i in range(N):
        ns = nospaces(p_core[i])
        if ns and len(ns) >= 4: k1b[ns].add(p_eid[i])
    print(f"    K1b: {len(k1b):,} keys ({time.time()-t0:.0f}s)")

    # ── Build K2: postal/street_no + longest token ──
    t0 = time.time()
    k2 = defaultdict(set)
    for i in range(N):
        key = k2_key(p_core[i], p_post[i], p_stno[i])
        if key: k2[key].add(p_eid[i])
    print(f"    K2: {len(k2):,} keys ({time.time()-t0:.0f}s)")

    # ── Build K3: rare name tokens ──
    t0 = time.time()
    k3 = defaultdict(set)
    freq = Counter()
    for i in range(N):
        toks = set(t for t in p_core[i].split() if len(t) >= 4 and t not in STOPLIST)
        for t in toks:
            k3[t].add(p_eid[i])
            freq[t] += 1
    print(f"    K3: {len(k3):,} tokens ({time.time()-t0:.0f}s)")

    # ── Build K4: MinHash LSH on trigrams ──
    t0 = time.time()
    k4 = defaultdict(set)
    for i in range(N):
        for bk in minhash_bands(p_trig[i]):
            k4[bk].add(p_eid[i])
        if (i+1) % 500000 == 0:
            print(f"      K4 progress: {i+1:,}/{N:,} ({time.time()-t0:.0f}s)")
    print(f"    K4: {len(k4):,} buckets ({time.time()-t0:.0f}s)")

    # ── Build K5: phonetic ──
    t0 = time.time()
    k5 = defaultdict(set)
    for i in range(N):
        if p_phone[i]: k5[p_phone[i]].add(p_eid[i])
    for k in [k for k, v in k5.items() if len(v) > 5000]: del k5[k]
    print(f"    K5: {len(k5):,} keys ({time.time()-t0:.0f}s)")

    # ── Build K6: address token blocking ──
    # Catches cross-script: S1="dream construction" vs S2="dream కన రక షన"
    # Both might share the same address even if name is in different script
    t0 = time.time()
    k6 = defaultdict(set)
    addr_freq = Counter()
    for i in range(N):
        toks = set(t for t in p_addr[i].split() if len(t) >= 5)
        for t in toks:
            k6[t].add(p_eid[i])
            addr_freq[t] += 1
    # Drop common address tokens (road names, city names)
    for k in [k for k, v in k6.items() if len(v) > 5000]: del k6[k]
    print(f"    K6: {len(k6):,} addr tokens ({time.time()-t0:.0f}s)")

    # ── Query all S1 entities (PRIORITIZED) ──
    print(f"    Querying {len(s1):,} S1 entities...")
    t0 = time.time()

    s_eid   = s1["entity_id"].values
    s_core  = s1["name_core"].values
    s_post  = s1["postal"].values
    s_stno  = s1["street_no"].values
    s_phone = s1["phonetic"].values
    s_trig  = s1["name_trigrams"].values
    s_addr  = s1["addr_norm"].values

    candidates = {}
    for i in range(len(s1)):
        sid = s_eid[i]
        nc  = s_core[i]

        # K1: exact core name
        c1 = query(k1, nc, K1_CAP)

        # K1b: name without spaces + accent stripped
        c1b = query(k1b, nospaces(nc), K1B_CAP)

        # K2: postal + longest token
        c2 = query(k2, k2_key(nc, s_post[i], s_stno[i]), K2_CAP)

        # K3: top 3 rarest tokens (was only 1 before)
        c3 = set()
        for tok in k3_top_tokens(nc, freq, n=3):
            c3 |= query(k3, tok, K3_CAP)

        # K5: phonetic
        c5 = query(k5, s_phone[i], K5_CAP)

        # K6: rarest address token
        c6 = set()
        addr_toks = [t for t in s_addr[i].split() if len(t) >= 5]
        if addr_toks:
            best_addr = min(addr_toks, key=lambda t: addr_freq.get(t, 0))
            if addr_freq.get(best_addr, 0) <= 5000:
                c6 = query(k6, best_addr, K6_CAP)

        # K4: MinHash bands, capped at K4_CAP
        c4 = set()
        for bk in minhash_bands(s_trig[i]):
            c4 |= k4.get(bk, set())
        if len(c4) > K4_CAP:
            c4 = set(list(c4)[:K4_CAP])

        # PRIORITIZED UNION: K1 > K1b > K2 > K3 > K5 > K6 > K4
        result = set()
        for bucket in [c1, c1b, c2, c3, c5, c6]:
            result |= bucket
        # K4 only fills remaining slots
        remaining = TOTAL_CAP - len(result)
        if remaining > 0:
            c4 -= result
            result |= set(list(c4)[:remaining])

        # Cleanup
        result.discard(sid)
        result = {x for x in result if x.startswith(("S2-", "S3-"))}

        candidates[sid] = list(result)

        if (i+1) % 200000 == 0:
            print(f"      {i+1:,}/{len(s1):,} ({time.time()-t0:.0f}s)")

    avg = np.mean([len(v) for v in candidates.values()])
    empty = sum(1 for v in candidates.values() if not v)
    total = sum(len(v) for v in candidates.values())
    print(f"    Done. avg={avg:.1f}  empty={empty:,}  total_pairs={total:,}")

    return candidates


# ═══════════════════════════════════════════
#  MEASURE RECALL
# ═══════════════════════════════════════════
def check_recall(candidates, gt, country_s1_ids):
    gt_dict = {}
    for _, row in gt.iterrows():
        sid = row["source1_entity_id"]
        if pd.notna(row["matched_entity_ids"]) and str(row["matched_entity_ids"]).strip():
            gt_dict[sid] = set(str(row["matched_entity_ids"]).split(","))
        else:
            gt_dict[sid] = set()

    found = missed = total = 0
    missed_ex = []

    for sid in country_s1_ids:
        true = gt_dict.get(sid, set())
        if not true: continue
        cand_set = set(candidates.get(sid, []))
        total += len(true)
        for mid in true:
            if mid in cand_set:
                found += 1
            else:
                missed += 1
                if len(missed_ex) < 5:
                    missed_ex.append((sid, mid))

    recall = found / total if total else 0
    print(f"    Recall: {found:,}/{total:,} = {recall:.4f} ({recall*100:.2f}%)")
    if recall >= 0.97: print("    ✅ Excellent")
    elif recall >= 0.95: print("    ⚠️ Decent — try increasing caps")
    else: print("    ❌ Low — need more strategies")

    return recall, missed_ex


# ═══════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════
if __name__ == "__main__":
    print("Loading data...")
    s1_all = pd.read_parquet(os.path.join(DATA, "train_source1.parquet"))
    s2_all = pd.read_parquet(os.path.join(DATA, "train_source2.parquet"))
    s3_all = pd.read_parquet(os.path.join(DATA, "train_source3.parquet"))
    gt     = pd.read_csv(os.path.join(DATA, "train_ground_truth.tsv"), sep="\t")

    # Fill NaN
    for df in [s1_all, s2_all, s3_all]:
        for col in ["name_core", "postal", "street_no", "phonetic", "name_trigrams", "addr_norm"]:
            df[col] = df[col].fillna("")

    all_candidates = {}
    countries = s1_all["country"].unique()
    print(f"Countries found: {list(countries)}")

    for country in countries:
        print(f"\n{'='*60}")
        print(f"  BLOCKING: {country}")
        print(f"{'='*60}")

        s1   = s1_all[s1_all["country"] == country].reset_index(drop=True)
        s2   = s2_all[s2_all["country"] == country].reset_index(drop=True)
        s3   = s3_all[s3_all["country"] == country].reset_index(drop=True)
        pool = pd.concat([s2, s3], ignore_index=True)
        del s2, s3

        print(f"  S1: {len(s1):,}  Pool: {len(pool):,}")

        cands = block_country(s1, pool)
        all_candidates.update(cands)

        # Check recall
        recall, missed = check_recall(cands, gt, s1["entity_id"].values)
        if missed:
            s1i = s1.set_index("entity_id")
            pi = pool.set_index("entity_id")
            print("    Missed examples:")
            for sid, mid in missed[:3]:
                if sid in s1i.index and mid in pi.index:
                    print(f"      S1:   {s1i.loc[sid, 'name_core']}")
                    print(f"      Miss: {pi.loc[mid, 'name_core']}")

        del pool

    # ── Save ──
    print(f"\n{'='*60}")
    print("  SAVING")
    print(f"{'='*60}")

    with open(os.path.join(OUT, "all_candidates.pkl"), "wb") as f:
        pickle.dump(all_candidates, f)

    rows = []
    for sid, cands in all_candidates.items():
        rows.append({"source1_entity_id": sid,
                     "candidate_entity_ids": ",".join(cands) if cands else ""})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "candidate_pairs.tsv"),
                               sep="\t", index=False)

    total_pairs = sum(len(v) for v in all_candidates.values())
    print(f"\n✅ Done!")
    print(f"   S1 entities: {len(all_candidates):,}")
    print(f"   Total pairs: {total_pairs:,}")
    print(f"   Saved: output/all_candidates.pkl")
    print(f"   Saved: output/candidate_pairs.tsv")