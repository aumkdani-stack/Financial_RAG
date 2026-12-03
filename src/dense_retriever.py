"""Dense retriever: bi-encoder embeddings + exact inner-product search.

Embeddings are L2-normalised, so inner product == cosine similarity.
scope="within_doc": score only the question's own report passages (matrix-vector product).
scope="open":       FAISS IndexFlatIP over the whole split corpus (exact search, no approximation).
"""
import os
from collections import defaultdict
import numpy as np

# BGE's recommended instruction for short-query -> passage retrieval (queries only).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    def __init__(self, corpus, encode_fn, cache_path=None, batch_size=128):
        """encode_fn(list[str], batch_size) -> np.ndarray [n, d], L2-normalised."""
        self.corpus = corpus
        self.ids = [p["passage_id"] for p in corpus]
        self.encode_fn = encode_fn
        if cache_path and os.path.isfile(cache_path):
            self.P = np.load(cache_path)
            assert self.P.shape[0] == len(corpus), "Stale embedding cache: delete it and rerun"
        else:
            self.P = encode_fn([p["content"] for p in corpus], batch_size).astype("float32")
            if cache_path:
                np.save(cache_path, self.P)
        self.by_doc = defaultdict(list)
        for i, p in enumerate(corpus):
            self.by_doc[p["document_id"]].append(i)
        self._faiss = None

    def _index(self):
        if self._faiss is None:
            import faiss
            self._faiss = faiss.IndexFlatIP(self.P.shape[1])
            self._faiss.add(self.P)
        return self._faiss

    def encode_queries(self, questions, prefix="", batch_size=128):
        return self.encode_fn([prefix + q for q in questions], batch_size).astype("float32")

    def search_batch(self, Q, document_ids, scope="within_doc", depth=100):
        """Q: [n_queries, d] query embeddings. Returns list of [(passage_id, score), ...]."""
        out = []
        if scope == "open":
            S, I = self._index().search(Q, depth)
            for scores, idx in zip(S, I):
                out.append([(self.ids[i], float(s)) for s, i in zip(scores, idx) if i >= 0])
            return out
        for q, doc in zip(Q, document_ids):
            cand = self.by_doc[doc]
            s = self.P[cand] @ q
            order = np.argsort(-s, kind="stable")[:depth]
            out.append([(self.ids[cand[j]], float(s[j])) for j in order])
        return out
