# Day 20 - Advanced RAG Retrieval, Re-ranking and Evaluation

## Purpose
Day 20 improves the Day-19 RAG system with hybrid retrieval, cross-encoder reranking and measured evaluation. It compares the new retrieval path with the existing vector-only baseline and persists the best measured configuration.

## Hybrid retrieval
The advanced retriever has two independent candidate generators:

### Dense retrieval
The trusted Day-18 FAISS index uses normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings. Dense search is strong on semantic paraphrases.

### Keyword retrieval
A local BM25-style implementation scores exact query terms using term frequency, inverse document frequency and document-length normalization. Keyword search protects exact product/category/policy terminology that may be diluted in embedding space.

## Reciprocal Rank Fusion
Dense distances and BM25 scores are not numerically comparable. Reciprocal Rank Fusion merges rankings using:

```text
score(document) = sum(1 / (RRF_K + rank))
```

The default `RRF_K` is 60. Candidates appearing near the top of both retrievers receive stronger fused rankings.

## Cross-encoder reranking
The default reranker is:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

A cross-encoder jointly reads query + candidate passage and produces a relevance score. It is more computationally expensive than embedding lookup, so RetailMind uses it only on the fused candidate set.

Default flow:

```text
12 dense candidates
+ 12 keyword candidates
-> RRF merge
-> cross-encoder
-> top 5 contexts
```

## Evaluation set
`eval/day20_rag_eval.json` contains:

- stable question ID;
- question;
- reference answer;
- relevant source filenames or chunk IDs.

The provided file is a starter template. Policy filenames must be updated to exactly match the user's Day-18 corpus before running metrics. Evaluation questions should be grounded in real corpus facts and should include policy, catalog, paraphrase and hard negative cases.

## Retrieval metrics
Day 20 reports:

- Hit@5: relevant evidence appears within top five;
- MRR: Mean Reciprocal Rank, rewarding the first relevant result being closer to rank 1.

The same evaluation set is applied to vector-only and advanced retrieval.

## Answer evaluation with RAGAS
After generating answers using the same Day-19 LLM configuration, RAGAS can compare:

- faithfulness;
- answer relevancy.

RAGAS versions vary in evaluator configuration. Record the evaluator LLM, embeddings, dataset version and package version with every experimental result. Generated RAGAS values must come from execution, never from expected target values.

## Configuration selection
`models/day20_best_retrieval_config.json` stores the selected retrieval configuration and measured metrics. The current rule chooses the hybrid+rereanker path only when it is at least as good as baseline on both Hit@5 and MRR.

This rule can later be extended with faithfulness, latency and cost constraints.

## Outputs

```text
eval/day20_rag_eval.json
models/day20_advanced_rag_results.json
models/day20_best_retrieval_config.json
```

## Run

```bash
python3 src/day20_advanced_rag_evaluation.py
```

The Day-18 vector store is required. The MiniLM embedding and MS MARCO cross-encoder models must be accessible or cached. RAGAS answer-level evaluation additionally needs the evaluator configuration required by the installed RAGAS version.

## Practitioner cautions
- Do not tune retrieval parameters on the same tiny set used for final reporting without acknowledging overfitting.
- Exact source filenames/chunk IDs must match the persisted corpus.
- BM25-style retrieval is lexical; it complements rather than replaces semantic retrieval.
- Cross-encoder scores are ranking scores, not calibrated probabilities.
- RAGAS is an evaluation signal, not a replacement for manual review of high-impact policy answers.
- Record latency because reranking increases CPU cost even when quality improves.

## RAG progression

```text
Day 18 - ingest, chunk, embed, persist
Day 19 - retrieve, prompt, generate, cite
Day 20 - hybrid search, rerank, evaluate, select
```

The next improvement should build on the locked retrieval configuration rather than changing multiple pipeline components without controlled evaluation.
