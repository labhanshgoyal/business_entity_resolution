import sys
from pathlib import Path

import duckdb
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, OUT_DIR

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DB_PATH = OUT_DIR / "catalog.duckdb"
FAISS_PATH = OUT_DIR / "catalog.faiss"

COLS = [
    "entity_id", "business_name", "business_address", "country",
    "name_core", "name_norm", "addr_norm", "name_trigrams",
    "postal", "street_no", "phonetic", "addr_empty", "legal_form",
    "name_was_domain", "has_devanagari",
]


def build_index(split: str = "test") -> None:
    s2 = (DATA_DIR / f"{split}_source2.parquet").as_posix()
    s3 = (DATA_DIR / f"{split}_source3.parquet").as_posix()
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS catalog")
    con.execute(f"""
        CREATE TABLE catalog AS
        SELECT row_number() OVER () - 1 AS idx, {', '.join(COLS)}
        FROM (SELECT * FROM read_parquet('{s2}') UNION ALL SELECT * FROM read_parquet('{s3}'))
    """)
    rows = con.execute("SELECT business_name || ' ' || business_address FROM catalog ORDER BY idx").fetchall()
    con.close()

    model = SentenceTransformer(EMBED_MODEL)
    texts = [r[0] for r in rows]
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(FAISS_PATH))
    print(f"Indexed {len(texts):,} records -> {DB_PATH.name}, {FAISS_PATH.name}")


class HybridIndex:
    def __init__(self):
        self.con = duckdb.connect(str(DB_PATH), read_only=True)
        self.index = faiss.read_index(str(FAISS_PATH))
        self.encoder = SentenceTransformer(EMBED_MODEL)
        self.total = self.con.execute("SELECT count(*) FROM catalog").fetchone()[0]

    def search(self, name: str, addr: str, name_core: str, k: int = 20) -> list[dict]:
        q_emb = self.encoder.encode([f"{name} {addr}"], normalize_embeddings=True).astype(np.float32)
        _, ids = self.index.search(q_emb, min(k, self.total))
        idx_list = [int(i) for i in ids[0] if i >= 0]

        # Hybrid: union semantic FAISS hits with exact name_core DuckDB hits
        placeholders = ",".join(str(i) for i in idx_list) or "-1"
        sql = f"""
            SELECT {', '.join(COLS)} FROM catalog
            WHERE idx IN ({placeholders}) OR (name_core != '' AND name_core = ?)
            LIMIT {k * 2}
        """
        rows = self.con.execute(sql, [name_core]).fetchall()
        return [dict(zip(COLS, r)) for r in rows]


if __name__ == "__main__":
    build_index("test")