"""Retrieval: dense (FAISS), sparse (BM25), hybrid (RRF) and version-aware hybrid.

Version-aware retrieval is this project's novel component: after hybrid ranking,
it guarantees that the top-k contains at least one chunk from BOTH guideline
eras (<=2016 and >=2017) when both are present in the candidate pool. This
is meant to surface the 2015-vs-2025 disagreement instead of letting one
version crowd the other out.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import config

_STOP = set("the a an of and or to in for on with is are was were be by as at from that this it its "
            "what which how do does did should".split())


def tokenize(s):
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP]


class Retriever:
    def __init__(self, chunks, embed_model=config.EMBED_MODEL):
        self.chunks = chunks
        self.embed_model_name = embed_model
        self.embedder = None
        self.index = None
        self.emb = None
        self.bm25 = None

    # ---------------- build / persist ----------------
    def _load_embedder(self):
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(self.embed_model_name)
            self.embedder.max_seq_length = 512
        return self.embedder

    def _embed_text(self, c):
        # Prepend source+year so the embedding "knows" which guideline version it is
        return f"{c['title']} ({c['year']}). {c['text']}"

    def build(self):
        import faiss
        from rank_bm25 import BM25Okapi
        emb = self._load_embedder().encode(
            [self._embed_text(c) for c in self.chunks], batch_size=32,
            normalize_embeddings=True, show_progress_bar=True)
        self.emb = np.asarray(emb, dtype="float32")
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        return self

    def save(self, out_dir=config.PROC_DIR):
        import faiss
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "embeddings.npy", self.emb)
        faiss.write_index(self.index, str(out_dir / "faiss.index"))

    @classmethod
    def load(cls, chunks, in_dir=config.PROC_DIR, embed_model=config.EMBED_MODEL):
        import faiss
        from rank_bm25 import BM25Okapi
        r = cls(chunks, embed_model)
        r.emb = np.load(Path(in_dir) / "embeddings.npy")
        r.index = faiss.read_index(str(Path(in_dir) / "faiss.index"))
        r.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        return r

    # ---------------- ranking primitives ----------------
    def _dense_rank(self, q, n):
        qv = self._load_embedder().encode([q], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(qv, dtype="float32"), n)
        return [int(i) for i in ids[0] if i >= 0]

    def _bm25_rank(self, q, n):
        scores = self.bm25.get_scores(tokenize(q))
        return [int(i) for i in np.argsort(-scores)[:n]]

    @staticmethod
    def _rrf(rankings, k=60):
        score = Counter()
        for r in rankings:
            for pos, i in enumerate(r):
                score[i] += 1.0 / (k + pos + 1)
        return [i for i, _ in score.most_common()]

    def _version_aware(self, ranked, k):
        sel = ranked[:k]
        for era in ("old", "new"):
            if any(self.chunks[i]["era"] == era for i in sel):
                continue
            cand = next((i for i in ranked[k:] if self.chunks[i]["era"] == era), None)
            if cand is None:
                continue
            counts = Counter(self.chunks[i]["era"] for i in sel)
            for j in range(len(sel) - 1, -1, -1):      # drop lowest-ranked over-represented
                if counts[self.chunks[sel[j]]["era"]] > 1:
                    sel[j] = cand
                    break
        return sorted(sel, key=ranked.index)

    # ---------------- public API ----------------
    def search(self, query, k=config.TOP_K, mode=config.RETRIEVAL_MODE, pool=30):
        if mode == "dense":
            ids = self._dense_rank(query, k)
        elif mode == "bm25":
            ids = self._bm25_rank(query, k)
        elif mode in ("hybrid", "version_aware"):
            ranked = self._rrf([self._dense_rank(query, pool), self._bm25_rank(query, pool)])
            ids = ranked[:k] if mode == "hybrid" else self._version_aware(ranked, k)
        else:
            raise ValueError(f"unknown mode {mode}")
        return [dict(self.chunks[i], rank=r + 1) for r, i in enumerate(ids)]
