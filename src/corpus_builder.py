"""
FinQA -> retrieval corpus + evidence ground truth (one set of files per split).

Validated facts this code relies on (see 02_corpus_construction.ipynb):
  * text_i  == (pre_text + post_text)[i]            -> 100% exact on train/dev/test
  * table_i == table[i] (row 0 = header row)         -> 100% same row; FinQA gold text is the
    template "the {row[0]} of {header[j]} is {cell} ;", reproduced here
  * a filename (report page) always has identical text/table across its questions -> safe dedup

Outputs in OUT_DIR:
  {split}_financial_retrieval_corpus.jsonl   one passage per line
  {split}_evidence_ground_truth.json         one record per question
  {split}_qrels.tsv                          TREC qrels: qid 0 passage_id 1
"""
import json, os, re
from collections import Counter

# Fields FinQA ships that contain its own retriever output or gold-derived inputs.
# They must never reach our retrievers or the LLM.
LEAKY_FIELDS = ["table_retrieved", "text_retrieved", "table_retrieved_all",
                "text_retrieved_all"]
LEAKY_QA_FIELDS = ["model_input", "tfidftopn", "ann_table_rows", "ann_text_rows",
                   "gold_inds", "explanation", "steps", "program_re"]


def remove_space(s):
    return re.sub(r"\s+", " ", s).strip()


def table_row_to_text(header, row):
    """FinQA's own row linearisation (keeps header context + units in every cell)."""
    res = ""
    if header[0]:
        res += header[0] + " "
    for head, cell in zip(header[1:], row[1:]):
        res += "the " + row[0] + " of " + head + " is " + cell + " ; "
    return remove_space(res)


def is_trivial(text):
    """Passages with no letters/digits (FinQA has thousands of lone '.' lines)."""
    return re.search(r"[A-Za-z0-9]", text) is None


def norm(s):
    # FinQA gold text sometimes tokenises punctuation differently ("31 ," vs "31,");
    # compare with all whitespace removed.
    return re.sub(r"\s+", "", s).lower()


def build_split(data):
    corpus, seen_docs = {}, {}
    gt, stats = [], Counter()

    for s in data:
        doc = s["filename"]
        texts = s["pre_text"] + s["post_text"]
        table = s["table"]
        sig = (tuple(texts), tuple(map(tuple, table)))

        if doc in seen_docs:
            assert seen_docs[doc] == sig, f"Content conflict for {doc}"
        else:
            seen_docs[doc] = sig
            for i, t in enumerate(texts):
                if is_trivial(t):
                    stats["dropped_trivial_text"] += 1
                    continue
                pid = f"{doc}::text_{i}"
                corpus[pid] = {"passage_id": pid, "document_id": doc,
                               "passage_type": "text", "source_key": f"text_{i}",
                               "content": remove_space(t)}
            for i, row in enumerate(table):
                text = table_row_to_text(table[0], row)
                if is_trivial(text):
                    stats["dropped_trivial_row"] += 1
                    continue
                pid = f"{doc}::table_{i}"
                corpus[pid] = {"passage_id": pid, "document_id": doc,
                               "passage_type": "table_header" if i == 0 else "table_row",
                               "source_key": f"table_{i}", "content": text}

        qa = s["qa"]
        gold_ids, noisy_gold = [], []
        for key, gold_text in qa["gold_inds"].items():
            typ, idx = key.split("_")
            idx = int(idx)
            if idx < 0:
                # 1 case in train (RE/2010/page_120 text_-1): Python-style index to the last
                # passage; its text matches the last passage, so resolve it.
                idx += len(texts) if typ == "text" else len(table)
                key = f"{typ}_{idx}"
                stats["negative_gold_index_resolved"] += 1
            pid = f"{doc}::{key}"
            if is_trivial(gold_text):
                # Annotation noise: gold points at a lone '.' (5 links, all in train).
                noisy_gold.append(pid)
                stats["noisy_gold_links_excluded"] += 1
                continue
            assert pid in corpus, f"Gold passage missing from corpus: {pid}"
            # sanity: our passage text must equal FinQA's gold text (modulo spacing)
            assert norm(corpus[pid]["content"]) == norm(gold_text), f"Text mismatch {pid}"
            gold_ids.append(pid)

        answer = str(qa.get("answer", "")).strip()
        exe = qa.get("exe_ans")
        gt.append({
            "question_id": s["id"],
            "document_id": doc,
            "question": qa["question"],
            "gold_passage_ids": gold_ids,
            "n_gold": len(gold_ids),
            "noisy_gold_ids": noisy_gold,
            "gold_types": sorted({k.split("_")[0] for k in qa["gold_inds"]}),
            "answer": answer,
            "exe_ans": exe,
            "answer_type": "boolean" if isinstance(exe, str) else "numeric",
            "answer_empty": answer == "",
            "program": qa.get("program"),
        })

    return list(corpus.values()), gt, stats, len(seen_docs)


def run(dataset_dir, out_dir, splits=("train", "dev", "test")):
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for split in splits:
        data = json.load(open(os.path.join(dataset_dir, f"{split}.json")))
        ids = [s["id"] for s in data]
        assert len(ids) == len(set(ids)), f"Duplicate question ids in {split}"

        corpus, gt, stats, n_docs = build_split(data)

        with open(os.path.join(out_dir, f"{split}_financial_retrieval_corpus.jsonl"), "w") as f:
            for p in corpus:
                f.write(json.dumps(p) + "\n")
        with open(os.path.join(out_dir, f"{split}_evidence_ground_truth.json"), "w") as f:
            json.dump(gt, f, indent=1)
        with open(os.path.join(out_dir, f"{split}_qrels.tsv"), "w") as f:
            for g in gt:
                for pid in g["gold_passage_ids"]:
                    f.write(f"{g['question_id']}\t0\t{pid}\t1\n")

        types = Counter(p["passage_type"] for p in corpus)
        per_doc = Counter(p["document_id"] for p in corpus)
        summary[split] = {
            "questions": len(gt), "reports": n_docs, "passages": len(corpus),
            **{f"passages_{k}": v for k, v in types.items()},
            "passages_per_report_mean": round(len(corpus) / n_docs, 1),
            "passages_per_report_max": max(per_doc.values()),
            "gold_links": sum(g["n_gold"] for g in gt),
            "multi_evidence_questions": sum(g["n_gold"] > 1 for g in gt),
            "questions_without_gold": sum(g["n_gold"] == 0 for g in gt),
            "boolean_questions": sum(g["answer_type"] == "boolean" for g in gt),
            "empty_answer_questions": sum(g["answer_empty"] for g in gt),
            **dict(stats),
        }
    with open(os.path.join(out_dir, "corpus_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == "__main__":
    import sys
    s = run(sys.argv[1], sys.argv[2])
    print(json.dumps(s, indent=1))
