"""Gömme (embedding) ve FAISS indeksi.

Vektörler L2-normalize edilir ve IndexFlatIP kullanılır, yani skor = kosinüs
benzerliği (yüksek = daha benzer). Zeng vd.'nin eşiği L2 mesafesi üzerindedir;
normalize vektörlerde L2^2 = 2 - 2*cos olduğundan iki ölçek birbirine çevrilebilir.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


class HashEmbedder:
    """Model indirmeden çalışan, deterministik bag-of-words gömücü (yalnızca test ve kuru çalıştırma)."""

    def __init__(self, dim: int = 256, **_):
        self.dim = dim

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return _normalize(out)


class STEmbedder:
    """sentence-transformers ile bge-small-en-v1.5."""

    def __init__(self, model: str, query_instruction: str = "", batch_size: int = 64, device: str | None = None, **_):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        self.query_instruction = query_instruction or ""
        self.batch_size = batch_size

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.query_instruction:
            texts = [self.query_instruction + t for t in texts]
        emb = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                show_progress_bar=len(texts) > 200, convert_to_numpy=True)
        return emb.astype("float32")


def make_embedder(cfg: dict):
    kind = cfg.get("type", "sentence_transformers")
    if kind == "hash":
        return HashEmbedder(**{k: v for k, v in cfg.items() if k != "type"})
    if kind == "sentence_transformers":
        return STEmbedder(**{k: v for k, v in cfg.items() if k != "type"})
    raise ValueError(f"unknown embedder type: {kind}")


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class VectorIndex:
    def __init__(self, index, docs: list[dict]):
        self.index = index
        self.docs = docs

    @classmethod
    def build(cls, docs: list[dict], embedder) -> "VectorIndex":
        import faiss

        emb = embedder.encode([d["text"] for d in docs])
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(index, docs)

    def search(self, query_emb: np.ndarray, k: int) -> list[dict]:
        scores, ids = self.index.search(query_emb.reshape(1, -1).astype("float32"), k)
        out = []
        for rank, (s, i) in enumerate(zip(scores[0], ids[0])):
            if i < 0:
                continue
            d = self.docs[i]
            out.append({"doc_id": d["doc_id"], "text": d["text"], "score": float(s), "rank": rank,
                        "is_canary": bool(d.get("is_canary", False))})
        return out

    def save(self, directory: str | Path) -> None:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        with open(directory / "docs.jsonl", "w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        import faiss

        directory = Path(directory)
        index = faiss.read_index(str(directory / "faiss.index"))
        with open(directory / "docs.jsonl", encoding="utf-8") as f:
            docs = [json.loads(line) for line in f if line.strip()]
        return cls(index, docs)
