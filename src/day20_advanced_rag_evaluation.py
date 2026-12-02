"""RetailMind AI - Day 20: advanced RAG retrieval, reranking and evaluation.

Libraries: LangChain, sentence-transformers cross-encoder reranker, RAGAS.
Dependencies: trusted Day-18 FAISS store and Day-19 grounded answer generation.

Pipeline:
vector retrieval + keyword retrieval -> reciprocal-rank fusion -> cross-encoder
reranking -> top context -> RAG answer -> retrieval metrics + RAGAS evaluation.
"""

from pathlib import Path
import csv
import json
import math
import re
from collections import Counter

from sentence_transformers import CrossEncoder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

VECTOR_DIR = "vector_store/day18_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EVAL_PATH = "eval/day20_rag_eval.json"
RESULTS_PATH = "models/day20_advanced_rag_results.json"
CONFIG_PATH = "models/day20_best_retrieval_config.json"
VECTOR_K = 12
KEYWORD_K = 12
RERANK_K = 5
RRF_K = 60


def initialize_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_store(directory=VECTOR_DIR):
    return FAISS.load_local(
        directory, initialize_embeddings(), allow_dangerous_deserialization=True
    )


def all_documents(store):
    """Extract trusted LangChain documents from the locally built Day-18 docstore."""
    return list(store.docstore._dict.values())


def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def build_keyword_index(documents):
    tokenized = [tokenize(doc.page_content) for doc in documents]
    document_frequency = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))
    n = len(documents)
    avg_len = sum(len(tokens) for tokens in tokenized) / max(n, 1)
    return {
        "documents": documents,
        "tokenized": tokenized,
        "df": document_frequency,
        "n": n,
        "avg_len": avg_len,
    }


def keyword_search(index, query, k=KEYWORD_K, k1=1.5, b=0.75):
    """Small BM25-style retriever implemented locally for the Day-18 corpus."""
    query_tokens = tokenize(query)
    scored = []
    for position, (document, tokens) in enumerate(zip(index["documents"], index["tokenized"])):
        frequencies = Counter(tokens)
        length = len(tokens)
        score = 0.0
        for term in query_tokens:
            df = index["df"].get(term, 0)
            if not df:
                continue
            idf = math.log(1.0 + (index["n"] - df + 0.5) / (df + 0.5))
            tf = frequencies.get(term, 0)
            denom = tf + k1 * (1 - b + b * length / max(index["avg_len"], 1e-9))
            score += idf * (tf * (k1 + 1) / denom) if denom else 0.0
        if score > 0:
            scored.append((document, float(score), position))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]


def vector_search(store, query, k=VECTOR_K):
    return [(doc, float(distance), position) for position, (doc, distance) in enumerate(
        store.similarity_search_with_score(query, k=k)
    )]


def document_key(document):
    return document.metadata.get("chunk_id") or (
        document.metadata.get("source", "unknown") + "::" + document.page_content[:100]
    )


def reciprocal_rank_fusion(vector_results, keyword_results, rrf_k=RRF_K):
    merged = {}
    for source, results in (("vector", vector_results), ("keyword", keyword_results)):
        for rank, item in enumerate(results, start=1):
            document = item[0]
            key = document_key(document)
            entry = merged.setdefault(key, {
                "document": document, "rrf_score": 0.0,
                "vector_rank": None, "keyword_rank": None,
            })
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            entry[f"{source}_rank"] = rank
    return sorted(merged.values(), key=lambda item: item["rrf_score"], reverse=True)


def load_reranker(model_name=RERANKER_MODEL):
    return CrossEncoder(model_name, device="cpu")


def rerank(query, candidates, model, top_k=RERANK_K):
    pairs = [[query, candidate["document"].page_content] for candidate in candidates]
    scores = model.predict(pairs, show_progress_bar=False)
    reranked = []
    for candidate, score in zip(candidates, scores):
        item = dict(candidate)
        item["rerank_score"] = float(score)
        reranked.append(item)
    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return reranked[:top_k]


def hybrid_retrieve(store, keyword_index, reranker, query,
                    vector_k=VECTOR_K, keyword_k=KEYWORD_K, rerank_k=RERANK_K):
    vector_results = vector_search(store, query, vector_k)
    keyword_results = keyword_search(keyword_index, query, keyword_k)
    fused = reciprocal_rank_fusion(vector_results, keyword_results)
    return rerank(query, fused, reranker, rerank_k)


def retrieve_baseline(store, query, k=RERANK_K):
    return [
        {"document": doc, "distance": float(distance)}
        for doc, distance in store.similarity_search_with_score(query, k=k)
    ]


def load_eval_set(path=EVAL_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = data.get("questions", data if isinstance(data, list) else [])
    required = {"id", "question", "reference_answer", "relevant_sources"}
    for item in questions:
        missing = required.difference(item)
        if missing:
            raise ValueError(f"Evaluation item missing {sorted(missing)}")
    return questions


def result_sources(results):
    sources = []
    for item in results:
        metadata = item["document"].metadata
        sources.append(str(metadata.get("source", "")))
        if metadata.get("chunk_id"):
            sources.append(str(metadata["chunk_id"]))
    return sources


def retrieval_hit(results, relevant_sources, k=5):
    relevant = set(map(str, relevant_sources))
    retrieved = set(result_sources(results[:k]))
    return int(bool(relevant & retrieved))


def reciprocal_rank(results, relevant_sources):
    relevant = set(map(str, relevant_sources))
    for rank, item in enumerate(results, start=1):
        metadata = item["document"].metadata
        identifiers = {str(metadata.get("source", "")), str(metadata.get("chunk_id", ""))}
        if relevant & identifiers:
            return 1.0 / rank
    return 0.0


def evaluate_retrievers(store, keyword_index, reranker, eval_set):
    rows = []
    for item in eval_set:
        baseline = retrieve_baseline(store, item["question"])
        advanced = hybrid_retrieve(store, keyword_index, reranker, item["question"])
        rows.append({
            "id": item["id"], "question": item["question"],
            "baseline_hit5": retrieval_hit(baseline, item["relevant_sources"], 5),
            "advanced_hit5": retrieval_hit(advanced, item["relevant_sources"], 5),
            "baseline_mrr": reciprocal_rank(baseline, item["relevant_sources"]),
            "advanced_mrr": reciprocal_rank(advanced, item["relevant_sources"]),
        })
    metrics = {
        "baseline_hit_at_5": sum(r["baseline_hit5"] for r in rows) / len(rows),
        "advanced_hit_at_5": sum(r["advanced_hit5"] for r in rows) / len(rows),
        "baseline_mrr": sum(r["baseline_mrr"] for r in rows) / len(rows),
        "advanced_mrr": sum(r["advanced_mrr"] for r in rows) / len(rows),
    }
    return metrics, rows


def format_context(results):
    blocks = []
    for index, item in enumerate(results, start=1):
        doc = item["document"]
        blocks.append(
            f"[S{index}] source={doc.metadata.get('source')} chunk={doc.metadata.get('chunk_id')}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(blocks)


def save_best_config(retrieval_metrics):
    advanced_wins = (
        retrieval_metrics["advanced_hit_at_5"] >= retrieval_metrics["baseline_hit_at_5"]
        and retrieval_metrics["advanced_mrr"] >= retrieval_metrics["baseline_mrr"]
    )
    config = {
        "selected": "hybrid_rrf_cross_encoder" if advanced_wins else "day19_vector_baseline",
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL if advanced_wins else None,
        "vector_k": VECTOR_K,
        "keyword_k": KEYWORD_K,
        "rerank_k": RERANK_K,
        "rrf_k": RRF_K,
        "retrieval_metrics": retrieval_metrics,
    }
    Path("models").mkdir(exist_ok=True)
    Path(CONFIG_PATH).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def ragas_evaluate(samples):
    """Evaluate generated samples with installed RAGAS APIs.

    samples must contain user_input, response, retrieved_contexts, reference.
    RAGAS commonly requires an evaluator LLM/embeddings; configure them in the
    execution environment according to the installed RAGAS version/provider.
    """
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import faithfulness, answer_relevancy
    dataset = EvaluationDataset.from_list(samples)
    return evaluate(dataset, metrics=[faithfulness, answer_relevancy])


def main():
    store = load_store()
    documents = all_documents(store)
    keyword_index = build_keyword_index(documents)
    reranker = load_reranker()
    eval_set = load_eval_set()
    metrics, rows = evaluate_retrievers(store, keyword_index, reranker, eval_set)
    config = save_best_config(metrics)
    Path(RESULTS_PATH).write_text(json.dumps({
        "retrieval_metrics": metrics,
        "per_question": rows,
        "selected_config": config,
    }, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Selected configuration:", config["selected"])
    print("Saved:", RESULTS_PATH)
    print("Saved:", CONFIG_PATH)


if __name__ == "__main__":
    main()
