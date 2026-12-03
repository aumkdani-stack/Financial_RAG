"""Retrieval metrics (binary relevance). All functions take a ranked list of passage ids
and the set of gold passage ids for one question."""
import math


def recall_at_k(ranked, gold, k):
    """Fraction of the question's gold passages found in the top-k."""
    return len(set(ranked[:k]) & gold) / len(gold)


def complete_at_k(ranked, gold, k):
    """1 if ALL gold passages are in the top-k (full evidence coverage), else 0."""
    return float(gold <= set(ranked[:k]))


def hit_at_k(ranked, gold, k):
    """1 if AT LEAST ONE gold passage is in the top-k."""
    return float(bool(set(ranked[:k]) & gold))


def mrr_at_k(ranked, gold, k=10):
    """Reciprocal rank of the first gold passage (0 if none in top-k)."""
    for r, pid in enumerate(ranked[:k], start=1):
        if pid in gold:
            return 1.0 / r
    return 0.0


def ndcg_at_k(ranked, gold, k):
    """Binary-gain nDCG: DCG = sum_{r: doc_r relevant} 1/log2(r+1); IDCG puts all
    min(|gold|, k) relevant passages at the top."""
    dcg = sum(1.0 / math.log2(r + 1) for r, pid in enumerate(ranked[:k], 1) if pid in gold)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gold), k) + 1))
    return dcg / idcg


def evaluate_query(ranked, gold, ks=(1, 3, 5, 10)):
    gold = set(gold)
    out = {"MRR@10": mrr_at_k(ranked, gold, 10)}
    for k in ks:
        out[f"Recall@{k}"] = recall_at_k(ranked, gold, k)
        out[f"Complete@{k}"] = complete_at_k(ranked, gold, k)
        out[f"Hit@{k}"] = hit_at_k(ranked, gold, k)
        out[f"nDCG@{k}"] = ndcg_at_k(ranked, gold, k)
    return out


def _self_test():
    gold = {"a", "b"}
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(ranked, gold, 1) == 0 and recall_at_k(ranked, gold, 2) == 0.5
    assert complete_at_k(ranked, gold, 3) == 0 and complete_at_k(ranked, gold, 4) == 1
    assert mrr_at_k(ranked, gold) == 0.5
    exp = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert abs(ndcg_at_k(ranked, gold, 4) - exp) < 1e-12
    assert ndcg_at_k(["a", "b"], gold, 10) == 1.0
    return "metric self-test passed"


def paired_randomization_test(a, b, n_iter=10000, seed=42):
    """Two-sided paired randomization (sign-flip) test on per-query scores a vs b.
    Returns (mean difference a-b, p-value). Standard significance test in IR evaluation."""
    import numpy as np
    d = np.asarray(a, float) - np.asarray(b, float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_iter, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float(d.mean()), float((np.sum(null >= obs - 1e-12) + 1) / (n_iter + 1))
