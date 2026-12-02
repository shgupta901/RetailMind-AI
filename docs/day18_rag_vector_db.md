# Day 18 - RAG Foundations and Vector Knowledge Base

## Purpose
Day 18 establishes the retrieval layer that later RAG increments will use. RetailMind converts product metadata and approved store policies into semantically searchable chunks, embeds them with a sentence-transformer, stores them in FAISS and persists the index.

No LLM answer generation is added yet. This separation makes retrieval quality observable before generation can hide weaknesses behind fluent text.

## Knowledge sources

### Product catalog
Source: Fashion Product Images Small `styles.csv`.

Useful fields include:

- `id`;
- `productDisplayName`;
- `masterCategory`;
- `subCategory`;
- `articleType`;
- `baseColour`;
- `gender` / catalog segment;
- `season`;
- `usage`;
- `year`.

Each row becomes a natural-language product document with metadata retained for filtering and traceability.

### Policy/FAQ corpus
Approved project documents live in:

```text
data/policies/*.txt
data/policies/*.md
```

Typical topics are returns, refunds, shipping, damaged items, warranty and customer-support processes. Only approved policy text should enter the production knowledge base.

## Chunking strategy
RetailMind uses `RecursiveCharacterTextSplitter` with:

```text
chunk_size = 700 characters
chunk_overlap = 120 characters
```

Short product records are kept intact. Long policy passages are split hierarchically by paragraph, newline, sentence boundary and then whitespace. Overlap carries context across boundaries.

There is no universally correct chunk size. Too large increases irrelevant context and retrieval cost; too small breaks coherent policy clauses. The values should be tuned using retrieval evaluation rather than intuition alone.

## Embedding model
The default is:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The model is CPU-friendly and produces semantic embeddings through `HuggingFaceEmbeddings`. Embeddings are normalized. Model identity is recorded in the vector-store manifest because changing the embedding model requires re-embedding the corpus.

## FAISS vector store
`FAISS.from_documents()` creates the vector index and LangChain docstore. Every chunk retains metadata including source path, source type, product identity where relevant and a stable Day-18 chunk ID.

Persisted artifacts:

```text
vector_store/day18_faiss/
vector_store/day18_faiss_manifest.json
```

The manifest records embedding model, chunk parameters and chunk counts.

## Semantic retrieval
`similarity_search_with_score()` retrieves top-K documents for a natural-language query. RetailMind also supports metadata filters for `source_type=product` and `source_type=policy`.

Representative tests:

- `What can I do if my product arrived damaged?`
- `black casual shoes for everyday use`
- `When should I receive my money back?`

Inspect the retrieved passage, metadata source and rank. A returned result is not automatically a relevant result.

## Retrieval evaluation
Before Day 19, create a small golden query set with known relevant sources. Useful measures are:

- Precision@1;
- Hit@3;
- Recall@K when multiple passages are relevant;
- manual context-sufficiency assessment;
- source/metadata correctness.

Failures should be classified as ingestion, chunking, embedding, ranking or filtering errors. This makes retrieval tuning systematic.

## Run

```bash
python3 src/day18_rag_vector_knowledge_base.py
```

Required packages are LangChain, the LangChain Hugging Face/community integrations, sentence-transformers and FAISS. The embedding model must be accessible from Hugging Face or already cached.

## Security note
LangChain FAISS local persistence uses a pickle-backed docstore. `allow_dangerous_deserialization=True` is therefore acceptable only when reopening the store generated locally by this trusted project. Never load an untrusted FAISS/LangChain directory this way.

## Day 19 handoff
Day 19 should load the persisted Day-18 vector store, retrieve evidence for each question, construct a grounded prompt from the retrieved chunks, generate the answer and retain citations/source metadata. Retrieval should remain independently measurable even after generation is introduced.
