"""BM25 retriever over the FinQA split corpus.

scope="within_doc": candidates = passages of the question's own report page (FinQA setting).
scope="open":       candidates = every passage in the split corpus.
IDF is always computed over the whole split corpus (per-report IDF over ~29 passages is too noisy).
"""
import json, re
from collections import defaultdict
import numpy as np
from rank_bm25 import BM25Okapi

# lowercase words + numbers kept whole incl. decimals ("3.8", "18.13"); punctuation dropped
TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def load_corpus(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


class BM25Retriever:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.corpus = corpus
        self.ids = [p["passage_id"] for p in corpus]
        self.bm25 = BM25Okapi([tokenize(p["content"]) for p in corpus], k1=k1, b=b)
        self.by_doc = defaultdict(list)
        for i, p in enumerate(corpus):
            self.by_doc[p["document_id"]].append(i)

    def search(self, question, document_id=None, scope="within_doc", depth=100):
        q = tokenize(question)
        if scope == "within_doc":
            cand = self.by_doc[document_id]
            scores = np.asarray(self.bm25.get_batch_scores(q, cand))
            order = np.argsort(-scores, kind="stable")[:depth]
            return [(self.ids[cand[j]], float(scores[j])) for j in order]
        scores = self.bm25.get_scores(q)
        order = np.argsort(-scores, kind="stable")[:depth]
        return [(self.ids[i], float(scores[i])) for i in order]
