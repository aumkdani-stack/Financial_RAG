"""Hybrid retrieval by (weighted) Reciprocal Rank Fusion of saved rankings.

RRF(d) = sum_i  w_i / (k + rank_i(d))      rank_i starts at 1; a passage absent from
                                           ranking i contributes 0 for that ranking.
Plain RRF (Cormack et al., 2009) = equal weights, k = 60. Uses ranks only, so BM25 scores
(unbounded) and cosine scores (-1..1) never need to be put on a common scale.
"""
import json


def load_run(path):
    with open(path) as f:
        return {r["question_id"]: [pid for pid, _ in r["ranking"]] for r in map(json.loads, f)}


def rrf(rankings, k=60, weights=None, depth=100):
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for ranking, w in zip(rankings, weights):
        for r, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + w / (k + r)
    # ties broken by passage id for determinism
    fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return fused[:depth]
