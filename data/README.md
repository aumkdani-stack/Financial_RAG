# Data

The FinQA dataset is not redistributed in this repository. Get it from the official repository:

```
git clone https://github.com/czyssrs/FinQA.git
```

The files used are `FinQA/dataset/train.json`, `dev.json` and `test.json` (the official splits;
`private_test.json` is not used). Notebook 02 clones the repository automatically when it is missing.

Generated files (written by the notebooks to `MyDrive/finrag/` on Google Drive):

| Path | Content |
|---|---|
| `data/processed/{split}_financial_retrieval_corpus.jsonl` | one passage per line: text sentence or table row |
| `data/processed/{split}_evidence_ground_truth.json` | question, gold passage ids, `answer`, `exe_ans`, `program` |
| `data/processed/{split}_qrels.tsv` | TREC-format relevance labels |
| `runs/{split}_{retriever}_{scope}.jsonl` | top-100 ranking per question |
| `outputs/test/{config}.jsonl` | LLM answers per configuration |
