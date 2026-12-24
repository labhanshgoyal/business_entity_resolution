import unicodedata

import jellyfish

STOPLIST = {
    "hotel", "india", "indian", "services", "solutions", "enterprise",
    "enterprises", "trading", "international", "group", "store", "shop",
    "pvt", "private", "limited", "inc", "llc", "corporation", "france",
    "consulting", "associates", "management", "technologies", "tech",
    "global", "digital", "properties", "investments", "partners", "shri",
    "smt", "sri", "company", "business", "industries", "agency",
    "construction", "builders", "traders", "dealer", "dealers", "exports",
    "imports", "retail", "wholesale", "mart", "centre", "center",
}

def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))

def nospaces(text: str) -> str:
    return strip_accents(text.replace(" ", ""))

def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0

def containment(a: str, b: str) -> tuple[float, float]:
    sa, sb = set(a.split()), set(b.split())
    inter = len(sa & sb)
    return (inter / len(sa) if sa else 0.0), (inter / len(sb) if sb else 0.0)

def safe_jw(a: str, b: str) -> float:
    return jellyfish.jaro_winkler_similarity(a, b) if a and b else 0.0

def addr_long_overlap(a: str, b: str) -> float:
    sa = {t for t in a.split() if len(t) >= 5}
    sb = {t for t in b.split() if len(t) >= 5}
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0

def compute_pair_features(s1_vals, c_vals, list_size: int) -> list:
    s1_nc, s1_nn, s1_addr, s1_trig, s1_post, s1_street, s1_phone, s1_ae, s1_lf, s1_country = s1_vals
    c_nc, c_nn, c_addr, c_trig, c_post, c_street, c_phone, c_ae, c_lf, c_eid, c_domain, c_devan = c_vals

    len_s1, len_c = len(s1_nc), len(c_nc)
    c_s1, c_cand = containment(s1_nc, c_nc)
    either_empty = bool(s1_ae) or bool(c_ae) or not s1_addr or not c_addr
    both_post = bool(s1_post) and bool(c_post)
    both_street = bool(s1_street) and bool(c_street)

    return [
        jaccard(s1_nc, c_nc),
        jaccard(s1_trig, c_trig),
        safe_jw(s1_nc, c_nc),
        safe_jw(s1_nn, c_nn),
        c_s1,
        c_cand,
        int(s1_nc == c_nc and s1_nc != ""),
        int(s1_phone == c_phone and s1_phone != ""),
        abs(len_s1 - len_c),
        min(len_s1, len_c) / max(len_s1, len_c) if max(len_s1, len_c) > 0 else 1.0,
        0.0 if either_empty else jaccard(s1_addr, c_addr),
        0.0 if either_empty else addr_long_overlap(s1_addr, c_addr),
        int(either_empty),
        int(both_post and s1_post == c_post),
        int(both_post),
        int(both_street and s1_street == c_street),
        int(both_street),
        2 if c_eid.startswith("S2-") else 3,
        0 if s1_country == "US" else (1 if s1_country == "India" else 2),
        int(bool(c_domain)),
        int(bool(c_devan)),
        int(s1_lf == c_lf),
        list_size,
    ]