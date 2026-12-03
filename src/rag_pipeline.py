"""RAG generation: build prompts from retrieval runs, generate with any backend, cache to disk.

Configs (identical prompt, model and decoding for all; only the context differs):
  closed_book            no passages                       (E0)
  oracle                 exactly the gold passages          (upper bound; separates reasoning from retrieval)
  {bm25|dense|hybrid}@K  top-K passages of the saved run    (E1 / E2 / E3), K in {1, 3, 5, 10}
"""
import hashlib, json, os, time

SYSTEM = ("You are a careful financial analyst. Answer the question using only the provided "
          "report excerpts. Excerpts may be sentences or table rows written as "
          "'the <row> of <column> is <value>'.")

INSTRUCTIONS = (
    "Work it out in a few short steps, showing the numbers you use and the calculation.\n"
    "Then finish with exactly one final line in this format:\n"
    "ANSWER: <value>\n"
    "Rules for the final line: give a single number (no words or units except % for "
    "percentages; use a minus sign for negatives), or 'yes' / 'no' for yes-no questions.")



def build_messages(question, passages):
    """passages: list of passage texts in the order shown to the model (best first)."""
    if passages:
        ctx = "\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
        user = f"Report excerpts:\n{ctx}\n\nQuestion: {question}\n\n{INSTRUCTIONS}"
        system = SYSTEM
    else:
        user = f"Question: {question}\n\n{INSTRUCTIONS}"
        system = "You are a careful financial analyst."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def context_ids(config, g, runs):
    """Passage ids shown to the model for question record g under a config name."""
    if config == "closed_book":
        return []
    if config == "oracle":
        # gold passages in report order (text before table, by index) -> no rank hint
        key = lambda pid: (pid.split("::")[1].split("_")[0], int(pid.split("_")[-1]))
        return sorted(g["gold_passage_ids"], key=key)
    retriever, k = config.split("@")
    return runs[retriever][g["question_id"]][: int(k)]


def prompt_hash(messages, model_tag):
    return hashlib.sha1((model_tag + json.dumps(messages)).encode()).hexdigest()[:16]


def run_config(config, questions, runs, text, generate_fn, out_dir, model_tag,
               chunk=128, log=print):
    """Generate answers for `questions` under `config`, appending to out_dir/{config}.jsonl.
    Already-cached (question_id, prompt_hash) pairs are skipped, so the call is resumable."""
    path = os.path.join(out_dir, f"{config}.jsonl")
    done = set()
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["question_id"], r["prompt_hash"]))
    todo = []
    for g in questions:
        ids = context_ids(config, g, runs)
        msgs = build_messages(g["question"], [text[p] for p in ids])
        h = prompt_hash(msgs, model_tag)
        if (g["question_id"], h) not in done:
            todo.append((g, ids, msgs, h))
    if not todo:
        log(f"{config}: all {len(questions)} cached")
        return 0
    t0 = time.time()
    for s in range(0, len(todo), chunk):
        batch = todo[s:s + chunk]
        outs = generate_fn([m for _, _, m, _ in batch])
        with open(path, "a") as f:
            for (g, ids, _, h), o in zip(batch, outs):
                f.write(json.dumps({"question_id": g["question_id"], "config": config,
                                    "model": model_tag, "prompt_hash": h,
                                    "context_ids": ids, "output": o}) + "\n")
        n = s + len(batch)
        log(f"{config}: {n}/{len(todo)} new  ({(time.time()-t0)/n:.2f}s per answer)")
    return len(todo)


def load_outputs(out_dir, config, model_tag=None):
    path = os.path.join(out_dir, f"{config}.jsonl")
    res = {}
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if model_tag is None or r["model"] == model_tag:
                    res[r["question_id"]] = r      # last write wins
    return res
