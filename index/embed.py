from __future__ import annotations
import os
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# -----------------------
# Config
# -----------------------

@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    chunk_chars: int = 800           # ~500 tokens-ish
    chunk_overlap: int = 100         # overlap between chunks
    input_dir: str = "data/processed"
    output_dir: str = "outputs"

# -----------------------
# Chunking
# -----------------------

def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def chunk_text(text: str, chunk_chars: int, chunk_overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    step = max(1, chunk_chars - chunk_overlap)

    while start < n:
        end = min(n, start + chunk_chars)
        # try to end on a boundary (sentence/line) for nicer chunks
        slice_ = text[start:end]
        # prefer last newline or period within last 120 chars
        tail = slice_[-120:]
        last_nl = tail.rfind("\n")
        last_dot = tail.rfind(".")
        if end < n:  # only try to be pretty if not the last chunk
            if last_nl != -1:
                end = start + (len(slice_) - 120 + last_nl + 1)
            elif last_dot != -1:
                end = start + (len(slice_) - 120 + last_dot + 1)

        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = end - chunk_overlap  # overlap

    return [c for c in chunks if c]

def iter_txt_files(input_dir: str) -> Iterable[Path]:
    p = Path(input_dir)
    for path in sorted(p.rglob("*.txt")):
        if path.is_file():
            yield path

# -----------------------
# Embedding
# -----------------------

def embed_texts(
    texts: List[str],
    model: SentenceTransformer,
    batch_size: int
) -> np.ndarray:
    # SentenceTransformer already batches internally; this keeps API explicit
    embs: List[np.ndarray] = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding", unit="batch"):
        batch = texts[i : i + batch_size]
        arr = model.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine-friendly
        )
        embs.append(arr)
    return np.vstack(embs) if embs else np.empty((0, model.get_sentence_embedding_dimension()), dtype=np.float32)

def build_embeddings(cfg: EmbeddingConfig) -> Tuple[Path, Path]:
    input_dir = Path(cfg.input_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = list(iter_txt_files(str(input_dir)))
    if not files:
        raise FileNotFoundError(
            f"No .txt files found in {input_dir}. Put your processed text files there."
        )

    print(f"Loading model: {cfg.model_name}")
    model = SentenceTransformer(cfg.model_name)

    all_texts: List[str] = []
    meta_rows = []

    print(f"Chunking {len(files)} file(s)…")
    for f in tqdm(files, desc="Chunking", unit="file"):
        raw = _read_txt(f)
        chunks = chunk_text(raw, cfg.chunk_chars, cfg.chunk_overlap)
        for idx, ch in enumerate(chunks):
            uid = uuid.uuid4().hex
            meta_rows.append(
                {
                    "uid": uid,
                    "source_path": str(f),
                    "chunk_index": idx,
                    "text": ch,
                }
            )
            all_texts.append(ch)

    if not all_texts:
        raise RuntimeError("No text to embed after chunking. Check your input data.")

    print(f"Embedding {len(all_texts)} chunk(s)…")
    embeddings = embed_texts(all_texts, model, cfg.batch_size)

    emb_path = output_dir / "embeddings.npy"
    meta_path = output_dir / "metadata.csv"

    print(f"Saving embeddings -> {emb_path}")
    np.save(emb_path, embeddings)

    print(f"Saving metadata   -> {meta_path}")
    pd.DataFrame(meta_rows).to_csv(meta_path, index=False)

    print("✅ Done.")
    return emb_path, meta_path

# Allow running this module directly for quick manual testing:
if __name__ == "__main__":
    build_embeddings(EmbeddingConfig())
