import requests
import streamlit as st

API_URL = st.sidebar.text_input("API URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Entity Resolution Demo", layout="wide")
st.title("Business Entity Resolution")
st.caption("Hybrid DuckDB + FAISS Retrieval → 23-Feature LightGBM Matcher")

with st.form("query"):
    c1, c2, c3 = st.columns([3, 3, 1])
    name = c1.text_input("Business Name", "Acme Cloud Private Limited 1")
    addr = c2.text_input("Address", "42 MG Road Bengaluru 560001")
    country = c3.selectbox("Country", ["India", "US", "France"])
    top_k = st.slider("Candidates to retrieve", 5, 50, 20)
    submitted = st.form_submit_button("Resolve Entity")

if submitted:
    resp = requests.post(
        f"{API_URL}/resolve",
        json={"business_name": name, "business_address": addr, "country": country, "top_k": top_k},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    st.metric("Candidates Checked", data["candidates_checked"])
    if not data["matches"]:
        st.info("No matches above threshold (singleton entity).")
    else:
        st.success(f"Found {len(data['matches'])} match(es)")
        st.dataframe(
            [
                {
                    "ID": m["entity_id"],
                    "Name": m["business_name"],
                    "Address": m["business_address"],
                    "Score": m["score"],
                    **m["signals"],
                }
                for m in data["matches"]
            ],
            use_container_width=True,
        )