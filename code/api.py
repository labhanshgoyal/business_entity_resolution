import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

SRC = Path(__file__).resolve().parent / "src"
sys.path.extend([str(Path(__file__).resolve().parent), str(SRC)])

from common import compute_pair_features
from config import CONFIG_PATH, MAX_MATCHES, MODEL_PATH, T_KEEP, T_TOP
from index_store import HybridIndex
from preprocessing import parse_row

app = FastAPI(title="Business Entity Resolution API", version="1.0.0")
model = lgb.Booster(model_file=str(MODEL_PATH))
with open(CONFIG_PATH, "rb") as f:
    cfg = pickle.load(f)
store = HybridIndex()


class EntityQuery(BaseModel):
    business_name: str
    business_address: str = ""
    country: str = "US"
    top_k: int = 20


def resolve_one(q: EntityQuery) -> dict:
    p = parse_row(q.business_name, q.business_address)
    cands = store.search(q.business_name, q.business_address, p["name_core"], k=q.top_k)
    if not cands:
        return {"query": q.business_name, "matches": [], "candidates_checked": 0}

    s1_vals = (
        p["name_core"], p["name_norm"], p["addr_norm"], p["name_trigrams"],
        p["postal"], p["street_no"], p["phonetic"], p["addr_empty"],
        p["legal_form"], q.country,
    )
    feats = [
        compute_pair_features(
            s1_vals,
            (c["name_core"], c["name_norm"], c["addr_norm"], c["name_trigrams"],
             c["postal"], c["street_no"], c["phonetic"], c["addr_empty"],
             c["legal_form"], c["entity_id"], c["name_was_domain"], c["has_devanagari"]),
            len(cands),
        )
        for c in cands
    ]
    probs = model.predict(np.array(feats, dtype=np.float32))
    matches = []
    if float(probs.max()) >= T_TOP:
        ranked = sorted(zip(cands, feats, probs), key=lambda x: -x[2])
        for c, f, prob in ranked[:MAX_MATCHES]:
            if prob >= T_KEEP:
                matches.append({
                    "entity_id": c["entity_id"],
                    "business_name": c["business_name"],
                    "business_address": c["business_address"],
                    "country": c["country"],
                    "score": round(float(prob), 4),
                    "signals": {"name_jw": round(f[2], 3), "addr_jaccard": round(f[10], 3), "postal_match": int(f[13])},
                })
    return {"query": q.business_name, "matches": matches, "candidates_checked": len(cands)}


@app.get("/")
def root():
    return {"service": "Business Entity Resolution API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "catalog_size": store.total, "model_features": len(cfg["feat_cols"])}


@app.post("/resolve")
def resolve(q: EntityQuery):
    return resolve_one(q)


@app.post("/resolve/batch")
def resolve_batch(items: list[EntityQuery]):
    return [resolve_one(q) for q in items]