from __future__ import annotations
import numpy as np
import pandas as pd
import faiss
from pathlib import Path
from typing import List, Tuple

# ------------------------------------
# FAISS Vector Store
# ------------------------------------

class VectorStore:
    def __init__(self, dim: int, store_path: str = "outputs/faiss.index"):
        self.dim = dim
        self.store_path = Path(store_path)
        self.index = faiss.IndexFlatIP(dim)  # cosine-sim after normalization
        self.metadata: pd.DataFrame | None = None

    # ---- building ----
    def build(self, embeddings_path: str, metadata_path: str):
        """Load embeddings + metadata and build FAISS index."""
        embeddings = np.load(embeddings_path)
        print(f"Loaded embeddings: {embeddings.shape}")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        print(f"FAISS index contains {self.index.ntotal} vectors")

        self.metadata = pd.read_csv(metadata_path)
        print(f"Loaded metadata: {len(self.metadata)} records")

        faiss.write_index(self.index, str(self.store_path))
        print(f"✅ Saved FAISS index -> {self.store_path}")

    # ---- loading ----
    def load(self, metadata_path: str):
        """Load saved index and metadata for retrieval."""
        self.index = faiss.read_index(str(self.store_path))
        self.metadata = pd.read_csv(metadata_path)
        print(f"Loaded FAISS index ({self.index.ntotal} vectors)")

    # ---- retrieval ----
    def search(self, query_emb: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """Return top_k (text, score) tuples."""
        if query_emb.ndim == 1:
            query_emb = query_emb[np.newaxis, :]
        faiss.normalize_L2(query_emb)
        scores, idxs = self.index.search(query_emb, top_k)
        idxs, scores = idxs[0], scores[0]
        rows = []
        for i, s in zip(idxs, scores):
            if i == -1:
                continue
            meta_row = self.metadata.iloc[i]
            rows.append((meta_row["text"], float(s)))
        return rows


# ------------------------------------
# Quick test mode
# ------------------------------------
if __name__ == "__main__":
    vs = VectorStore(dim=384)
    vs.build("outputs/embeddings.npy", "outputs/metadata.csv")
    vs.load("outputs/metadata.csv")

    # example: get embedding for query
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    q = "This is a test query"
    q_emb = model.encode(q, normalize_embeddings=True)
    results = vs.search(q_emb, top_k=3)
    print("\nTop Results:")
    for t, s in results:
        print(f"{s:.3f} :: {t[:100]}")
