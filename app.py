import pickle
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.extend([str(ROOT / "code"), str(ROOT / "code" / "src")])

from config import CONFIG_PATH, DATA_DIR, MAX_MATCHES, MODEL_PATH, T_KEEP, T_TOP
from common import compute_pair_features
from index_store import DB_PATH, FAISS_PATH, HybridIndex, build_index
from make_sample import RAW, build_split
from preprocessing import parse_row, process_file


@st.cache_resource(show_spinner="Loading model & building hybrid index...")
def load_pipeline():
    if not DB_PATH.exists() or not FAISS_PATH.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        build_split("test", n=50, with_gt=False)
        for src in ("test_source2", "test_source3"):
            process_file(RAW / f"{src}.tsv", DATA_DIR / f"{src}.parquet")
        build_index("test")
    model = lgb.Booster(model_file=str(MODEL_PATH))
    with open(CONFIG_PATH, "rb") as f:
        cfg = pickle.load(f)
    return model, cfg, HybridIndex()


st.set_page_config(page_title="Entity Resolution Demo", layout="wide")
st.title("Business Entity Resolution")
st.caption("Hybrid DuckDB + FAISS (K7) Retrieval → 23-Feature LightGBM Matcher")

model, cfg, store = load_pipeline()

with st.form("query"):
    c1, c2, c3 = st.columns([3, 3, 1])
    name = c1.text_input("Business Name", "Café Lumière SARL 2")
    addr = c2.text_input("Address", "15 Rue de Rivoli Paris 75001")
    country = c3.selectbox("Country", ["France", "India", "US"])
    top_k = st.slider("Candidates to retrieve", 5, 50, 20)
    submitted = st.form_submit_button("Resolve Entity")

if submitted:
    p = parse_row(name, addr)
    cands = store.search(name, addr, p["name_core"], k=top_k)
    s1_vals = (
        p["name_core"], p["name_norm"], p["addr_norm"], p["name_trigrams"],
        p["postal"], p["street_no"], p["phonetic"], p["addr_empty"],
        p["legal_form"], country,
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
    probs = model.predict(np.array(feats, dtype=np.float32)) if cands else np.array([])
    matches = []
    if len(probs) and float(probs.max()) >= T_TOP:
        for c, f, prob in sorted(zip(cands, feats, probs), key=lambda x: -x[2])[:MAX_MATCHES]:
            if prob >= T_KEEP:
                matches.append({
                    "ID": c["entity_id"],
                    "Name": c["business_name"],
                    "Address": c["business_address"],
                    "Country": c["country"],
                    "Score": round(float(prob), 4),
                    "name_jw": round(f[2], 3),
                    "addr_jaccard": round(f[10], 3),
                    "postal_match": int(f[13]),
                })

    st.metric("Candidates Checked", len(cands))
    if not matches:
        st.info("No matches above threshold (singleton entity).")
    else:
        st.success(f"Found {len(matches)} match(es)")
        st.dataframe(matches, use_container_width=True)