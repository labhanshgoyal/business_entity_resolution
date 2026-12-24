import re
import shutil
import sys
from pathlib import Path

import jellyfish
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import strip_accents
from config import DATA_DIR, ROOT

RAW_DIR = Path(ROOT / "data_raw")
LEGAL = {"pvt", "private", "ltd", "limited", "inc", "llc", "corp", "corporation", "co", "llp", "gmbh", "sa", "sarl"}

def clean_text(s: str) -> str:
    s = strip_accents(str(s or "").lower())
    s = re.sub(r"[^a-z0-9\u0900-\u097f\s.]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def parse_row(name: str, addr: str) -> dict:
    nn = clean_text(name)
    was_dom = bool(re.search(r"\b[a-z0-9-]+\.(com|in|org|net|fr|co\.in)\b", nn))
    nn = nn.replace(".", " ")
    toks = nn.split()
    lf = next((t for t in toks if t in LEGAL), "")
    nc = " ".join(t for t in toks if t not in LEGAL)
    nc = re.sub(r"\s+", " ", nc).strip()
    an = clean_text(addr).replace(".", " ")
    postal_m = re.findall(r"\b\d{5,6}\b", an)
    st_m = re.match(r"^(\d+)\b", an)
    trigs = " ".join(nc[i:i+3] for i in range(max(0, len(nc) - 2)))
    return {
        "name_norm": nn, "name_core": nc, "addr_norm": an,
        "postal": postal_m[-1] if postal_m else "",
        "street_no": st_m.group(1) if st_m else "",
        "phonetic": jellyfish.metaphone(nc) if nc else "",
        "name_trigrams": trigs, "legal_form": lf,
        "addr_empty": not bool(an), "name_was_domain": was_dom,
        "has_devanagari": bool(re.search(r"[\u0900-\u097f]", str(name or ""))),
    }

def process_file(tsv_path: Path, out_path: Path):
    df = pd.read_csv(tsv_path, sep="\t", dtype=str).fillna("")
    feats = pd.DataFrame([parse_row(n, a) for n, a in zip(df["business_name"], df["business_address"])])
    pd.concat([df, feats], axis=1).to_parquet(out_path, index=False)
    print(f"Saved {out_path.name}: {len(df):,} rows")

if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for f in RAW_DIR.glob("*.tsv"):
        if "ground_truth" in f.name:
            shutil.copy(f, DATA_DIR / f.name)
        else:
            process_file(f, DATA_DIR / f.name.replace(".tsv", ".parquet"))