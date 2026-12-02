# Day 19 - Grounded RAG Question Answering

## Purpose
Day 19 connects the Day-18 FAISS knowledge base to an LLM and produces source-backed product/policy answers. The application returns the answer, retrieved passages, source metadata and a citation audit.

## Architecture

```text
Customer/staff question
        ↓
Day-18 FAISS semantic retrieval
        ↓
Top-K product/policy passages + metadata
        ↓
Strict context-only prompt
        ↓
OpenAI or Anthropic LLM API
        ↓
Grounded answer with [S1], [S2] citations
        ↓
Supporting passages for staff verification
```

## Day-18 dependency
The assistant loads:

```text
vector_store/day18_faiss/
```

It must use `sentence-transformers/all-MiniLM-L6-v2`, matching the embedding model that created the index. Changing embeddings without rebuilding the store makes retrieval invalid.

## Retrieval
The default retrieves five passages. Optional `source_type` filters separate policy and product searches. Retrieved documents contain application-generated source IDs plus original metadata such as path, type, title, product ID and chunk ID.

Similarity distance is a ranking signal, not proof of relevance. Retrieval quality remains independently testable.

## Grounding prompt
The LLM is told to:

- use only retrieved context;
- avoid outside knowledge;
- not invent prices, stock, dates, warranty, refund or policy facts;
- use a fixed refusal sentence when evidence is insufficient;
- cite source IDs inline;
- answer concisely.

Prompt rules reduce hallucination risk but cannot guarantee correctness.

## LLM providers and secrets
The thin client supports OpenAI and Anthropic. Configure secrets only through environment variables:

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"
```

or:

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY="..."
export ANTHROPIC_MODEL="claude-3-5-haiku-latest"
```

Never commit real API keys, `.env` secrets, chat transcripts containing personal data or provider responses containing confidential content.

## Output contract
Each answer returns:

```text
question
answer
passages[]
  source_id
  text
  distance
  metadata
citation_audit
```

This supports a user interface where staff can expand the evidence under an answer.

## Citation audit
The audit checks whether the answer cites a valid retrieved ID. It does not prove that the cited text entails the answer. Full evaluation must check claim-level faithfulness.

## Missing-context behavior
The target refusal is:

```text
I don't have enough information in the RetailMind knowledge base.
```

Because vector search always finds nearest neighbors, result count alone cannot identify missing knowledge. Production improvements should add distance calibration, reranking, contextual compression or an evidence-sufficiency classifier.

## Evaluation
Use a golden test set containing:

- answerable policy questions;
- answerable catalog questions;
- paraphrases;
- partially answerable questions;
- unanswerable questions;
- prompt-injection attempts;
- conflicting/outdated-source cases.

Measure retrieval Hit@K, answer correctness, groundedness, citation validity, refusal correctness, unsupported-claim rate, latency and API cost.

## Run

```bash
python3 src/day19_grounded_rag_assistant.py
```

The Day-18 FAISS store must exist. The embedding model must be cached/available, and the selected LLM provider needs network access and a valid key.

## Day-14 replacement
Day 14 used simple lexical context selection. Day 19 replaces this with semantic FAISS retrieval and returns source-backed answers. Day-17 TTS may render the Day-19 answer to audio, but it should use the exact grounded answer rather than asking a separate model to answer again.

## Security note
The vector store's LangChain docstore uses pickle persistence. Load only the trusted store created by this project. Product/policy access controls must be applied before retrieval if future knowledge contains restricted material.
