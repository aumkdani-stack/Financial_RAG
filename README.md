# Evaluating the Propagation of Retrieval Quality to Answer Correctness in Financial Question Answering

**Course:** IT550 – Information Retrieval (course project, December 2026)

**Authors:** Aum Dani (202303002), Virat Shrimali (202303061)

Does a better retriever give a retrieval-augmented generation (RAG) system more correct answers? We test this on
[FinQA](https://github.com/czyssrs/FinQA), a financial QA benchmark whose answers need numbers from report text
and tables plus arithmetic. We compare a **BM25 baseline** with a **dense retriever**, our proposed **hybrid
(BM25 + dense, Reciprocal Rank Fusion)** and a **hybrid + cross-encoder reranker**. We then feed the top-K
passages to **Qwen2.5-7B-Instruct** and measure answer correctness.

## Research questions
| | Question |
|---|---|
| RQ1 | Which retrieval approach retrieves the most relevant financial evidence? |
| RQ2 | How well do retrieval metrics (Recall@K, nDCG@K, MRR, Hit@K, our **Complete@K**) predict answer correctness? |
| RQ3 | Why are answers still wrong when all gold evidence was retrieved? |
| RQ4 | How does the number of retrieved passages K ∈ {1, 3, 5, 10} affect answer correctness? |

## Experiments
| ID | Configuration | Role |
|---|---|---|
| E0 | LLM, no retrieval (closed book) | Lower bound |
| E1 | BM25 + LLM | Baseline |
| E2 | Dense (BAAI/bge-small-en-v1.5) + LLM | Semantic retrieval |
| E3 | Hybrid RRF (BM25 + Dense) + LLM | **Proposed improvement** |
| E4 | Hybrid + cross-encoder reranker (BAAI/bge-reranker-base) + LLM | Extension |
| Oracle | LLM given exactly the gold passages | Upper bound |

Retrieval is evaluated on all 1,147 FinQA test questions; generation on a fixed random sample of test questions
(seed 42). All tuning uses the dev set only, with a selection criterion fixed in advance (Complete@5).

**Complete@K** (our addition) = 1 if *all* of a question's gold passages are in the top K, else 0. Over half of FinQA
questions need two or more facts, and Recall@K alone hides whether the model received all of them.

## Key retrieval results (test, 1,147 questions, retrieval within the question's report page)
| Retriever | Recall@3 | Complete@3 | Complete@5 | Complete@10 | nDCG@5 | MRR@10 |
|---|---|---|---|---|---|---|
| BM25 (E1) | 0.738 | 0.601 | 0.698 | 0.834 | 0.739 | 0.779 |
| Dense (E2) | 0.737 | 0.602 | 0.705 | 0.860 | 0.735 | 0.765 |
| Hybrid RRF (E3) | 0.759 | 0.620 | 0.727 | 0.860 | 0.762 | 0.797 |
| Hybrid + Reranker (E4) | 0.768 | 0.624 | 0.732 | 0.873 | 0.786 | 0.835 |

The hybrid beats BM25 significantly on all six metrics (paired randomization test, p ≤ 0.012). The reranker
mainly improves ranking order (MRR, nDCG, Recall@1), not coverage (Complete@K vs hybrid: not significant).
For reference, the FinQA paper reports 82.91% top-5 recall for a TF-IDF retriever in the same within-page setting
(our BM25: 81.4%).

## Key answer-accuracy results (Qwen2.5-7B-Instruct, 500 test questions, 9,000 answers)
| Retriever | K = 1 | K = 3 | K = 5 | K = 10 |
|---|---|---|---|---|
| BM25 (E1) | 0.258 | 0.446 | 0.538 | 0.598 |
| Dense (E2) | 0.250 | 0.462 | 0.550 | 0.604 |
| Hybrid RRF (E3) | 0.268 | 0.466 | 0.550 | 0.590 |
| Hybrid + Reranker (E4) | 0.290 | 0.476 | 0.560 | 0.612 |

Closed book (E0): 0.020. Oracle (gold passages only): 0.598.

- **Retrieval gains reach the answers only weakly.** The hybrid is never significantly more accurate than BM25;
  the reranker only at K = 1 (+2.2 points, p = 0.043), where its better Recall@1 decides coverage.
- **Accuracy follows evidence coverage.** 0.647 when all gold passages are in the context, 0.212 when some are,
  0.062 when none are. Recall@K (AUROC 0.741) and Complete@K (0.726) predict correctness better than nDCG
  (0.666), MRR (0.620) and Hit@K (0.606).
- **More context helps (K = 10 beats K = 3 by 5–7.5 points on questions already complete at K = 3).**
- **With complete evidence the model is still wrong 33–41% of the time**, mostly from misreading what to compute
  or which table cell to use (see `results/T6_failure_taxonomy.csv`).

![Accuracy vs K](results/figures/F1_accuracy_vs_K.png)

All tables, per-question metrics and significance tests are in `results/` (written by notebooks 03–08).

## Repository layout
```
notebooks/
  01_dataset_exploration.ipynb   FinQA audit: splits, evidence types, multi-evidence, label issues
  02_corpus_construction.ipynb   passage corpus + gold labels (qrels), with validation
  03_bm25_baseline.ipynb         E1 retrieval (dev tuning, test evaluation)
  04_dense_retrieval.ipynb       E2 retrieval (GPU)
  05_hybrid_retrieval.ipynb      E3 retrieval + significance tests
  08_reranker.ipynb              E4 retrieval (GPU) - run BEFORE 06
  06_rag_generation.ipynb        LLM answers for E0-E4 + oracle (GPU, vLLM)
  07_analysis.ipynb              grading, accuracy tables, figures, RQ2-RQ4, RQ3 failure analysis
src/
  corpus_builder.py   evaluation.py   bm25_retriever.py   dense_retriever.py
  hybrid_retriever.py reranker.py     rag_pipeline.py     grading.py
data/README.md        how to obtain FinQA (not redistributed here)
results/              metric tables (CSV) and figures written by the notebooks
report/               final report (PDF)
presentation/         slides
```
The notebooks write the latest `src/` files themselves (`%%writefile` cells), so each notebook is self-contained.

## How to reproduce (Google Colab)
1. Put the notebooks in Colab. Every notebook mounts Google Drive and works in `MyDrive/finrag/`
   (created automatically; data, runs, outputs and results all live there).
2. Run in this order: **02 → 03 → 04 → 05 → 08 → 06 → 07** (01 is optional exploration).
   - 02 clones the FinQA repository automatically if it is not already present.
   - 03, 05, 07: CPU runtime is enough.
   - 04, 08, 06: **T4 GPU** runtime.
3. Notebook 06 installs vLLM and patches one vLLM 0.34 warm-up file that imports an unrelated MiniMax-M3 kernel
   (missing `cutlass` package); see the comment in its model-loading cell. Every answer is appended to Drive as it is
   generated, so an interrupted run resumes where it stopped.

Approximate cost on a free Colab T4: dense embedding ≈ 3 min, reranking ≈ 1 min, generation ≈ 0.3–0.6 s per answer.

## Reproducibility
- Fixed seeds (question sample order and randomization tests: 42; bootstrap CIs: 0); greedy decoding (temperature 0).
- One fixed prompt for every configuration; only the passages change.
- Answers graded against FinQA's `exe_ans` (the executed gold program, FinQA's execution-accuracy convention):
  numeric match within 1% relative tolerance, or equal after rounding to the decimals the model wrote (≥ 2
  significant digits); percent/fraction scale accepted; yes/no exact.
- FinQA's own retriever outputs stored in its JSON (`table_retrieved`, `text_retrieved`, `model_input`, …) are never
  used, and gold evidence is never shown to the retrievers.

## Main limitations
Generation on a sample of the test set (not all 1,147 questions); one generator model; FinQA label noise (about 6% of
test questions have inconsistent labels); RQ3 failure categories were assigned with LLM assistance on 40 sampled cases.

## References
- Chen et al. (2021). FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP. https://github.com/czyssrs/FinQA
- Tian et al. (2025). Is Relevance Propagated from Retriever to Generator in RAG? ECIR. https://arxiv.org/abs/2502.15025
- Liu et al. (2026). CAST: An Interpretable Evidence-Based Confidence Estimation Tool for RAG. FinNLP. https://aclanthology.org/2026.finnlp-1.26/
- Cormack, Clarke & Büttcher (2009). Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. SIGIR.
