"""Cross-encoder re-ranking (E4): re-score the top-`depth` passages of a first-stage run.

A cross-encoder reads the question and one passage together in a single transformer pass and
outputs a relevance score. That is slower than a bi-encoder (one pass per pair instead of
pre-computed vectors), so it is applied only to the first stage's top `depth` candidates.
Passages below `depth` keep their first-stage order and are placed after the re-ranked ones.
"""


def rerank_run(first_stage, questions, text, score_fn, depth=50):
    """first_stage: {qid: [pid, ...]} ranked; questions: {qid: question text}.
    score_fn(list[(question, passage)]) -> list[float].
    Returns {qid: [(pid, score), ...]} with re-ranked top `depth` first."""
    pairs, owners = [], []
    for qid, ranked in first_stage.items():
        for pid in ranked[:depth]:
            pairs.append((questions[qid], text[pid]))
            owners.append((qid, pid))
    scores = []
    for s in range(0, len(pairs), 4096):            # chunks keep memory bounded
        scores.extend(float(x) for x in score_fn(pairs[s:s + 4096]))
    by_q = {}
    for (qid, pid), sc in zip(owners, scores):
        by_q.setdefault(qid, []).append((pid, sc))
    out = {}
    for qid, ranked in first_stage.items():
        head = sorted(by_q.get(qid, []), key=lambda x: (-x[1], x[0]))
        floor = min((sc for _, sc in head), default=0.0)
        tail = [(pid, floor - 1.0 - i) for i, pid in enumerate(ranked[depth:])]
        out[qid] = head + tail
    return out
