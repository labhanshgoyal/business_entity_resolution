import random
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import ROOT

RAW = ROOT / "data_raw"
RAW.mkdir(parents=True, exist_ok=True)
random.seed(42)

BASES = [
    ("Acme Cloud Solutions Pvt Ltd", "42 MG Road Bengaluru 560001", "India"),
    ("Blue Star Logistics Inc", "1200 Market St San Francisco 94102", "US"),
    ("Café Lumière SARL", "15 Rue de Rivoli Paris 75001", "France"),
    ("apexretail.in", "Sector 18 Noida 201301", "India"),
    ("GreenLeaf Organics LLC", "88 Pine Ave Seattle 98101", "US"),
]

def build_split(prefix: str, n: int = 60, with_gt: bool = True):
    s1, s2, s3, gt = [], [], [], []
    for i in range(1, n + 1):
        bname, baddr, ctry = BASES[i % len(BASES)]
        tag = f"{bname} {i}"
        s1_id = f"S1-{prefix}{i:04d}"
        s1.append((s1_id, tag, baddr, ctry))
        if i % 6 == 0:  # ~17% singletons (spread across all base companies)
            gt.append((s1_id, ""))
            continue
        m2 = f"S2-{prefix}{i:04d}"
        m3 = f"S3-{prefix}{i:04d}"
        s2.append((m2, tag.replace("Pvt Ltd", "Private Limited"), baddr, ctry))
        s3.append((m3, tag.replace(" ", "") if i % 2 == 0 else tag, "", ctry))
        gt.append((s1_id, f"{m2},{m3}"))

    cols = ["entity_id", "business_name", "business_address", "country"]
    pd.DataFrame(s1, columns=cols).to_csv(RAW / f"{prefix}_source1.tsv", sep="\t", index=False)
    pd.DataFrame(s2, columns=cols).to_csv(RAW / f"{prefix}_source2.tsv", sep="\t", index=False)
    pd.DataFrame(s3, columns=cols).to_csv(RAW / f"{prefix}_source3.tsv", sep="\t", index=False)
    if with_gt:
        pd.DataFrame(gt, columns=["source1_entity_id", "matched_entity_ids"]).to_csv(
            RAW / f"{prefix}_ground_truth.tsv", sep="\t", index=False
        )

if __name__ == "__main__":
    build_split("train", n=100, with_gt=True)
    build_split("test", n=50, with_gt=False)
    print(f"Sample TSVs created in {RAW}")