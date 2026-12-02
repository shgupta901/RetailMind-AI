"""RetailMind AI - Day 19: grounded RAG question answering.

Libraries: LangChain, LLM API, FAISS.
Knowledge source: the persisted Day-18 FAISS vector store.

The assistant retrieves source passages, builds a strict grounded prompt, calls
OpenAI or Anthropic using an environment variable, and returns both answer and
supporting passages. It refuses when useful evidence is missing.
"""

from pathlib import Path
import json
import os
import urllib.error
import urllib.request
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableLambda

VECTOR_DIR = "vector_store/day18_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
MAX_CONTEXT_CHARS = 6000
MIN_RELEVANT_RESULTS = 1
LOG_PATH = "models/day19_rag_test_results.json"

SYSTEM_INSTRUCTION = """You are RetailMind's grounded support assistant.
Answer using ONLY the retrieved context. Do not use outside knowledge or invent
product details, prices, stock, delivery dates, returns, refunds, warranties, or
policies. If the context does not contain enough evidence, respond exactly with:
"I don't have enough information in the RetailMind knowledge base."
Cite supporting passages inline using [S1], [S2], and so on. Keep the answer
concise and factual."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_INSTRUCTION),
    ("human", "Question:\n{question}\n\nRetrieved context:\n{context}\n\nGrounded answer:"),
])


def initialize_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_day18_store(directory=VECTOR_DIR):
    embeddings = initialize_embeddings()
    # Load only the trusted store created locally by Day 18.
    return FAISS.load_local(directory, embeddings, allow_dangerous_deserialization=True)


def retrieve(store, question, k=TOP_K, source_type=None):
    filter_value = {"source_type": source_type} if source_type else None
    docs_scores = store.similarity_search_with_score(question, k=k, filter=filter_value)
    return [
        {
            "source_id": f"S{index + 1}",
            "distance": float(score),
            "text": document.page_content,
            "metadata": document.metadata,
        }
        for index, (document, score) in enumerate(docs_scores)
    ]


def format_context(passages, max_chars=MAX_CONTEXT_CHARS):
    parts, used = [], 0
    for passage in passages:
        metadata = passage["metadata"]
        header = (
            f"[{passage['source_id']}] source={metadata.get('source')} "
            f"type={metadata.get('source_type')} chunk={metadata.get('chunk_id')}"
        )
        block = f"{header}\n{passage['text']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def openai_completion(prompt_text):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0.0,
        "max_tokens": 350,
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"].strip()


def anthropic_completion(prompt_text):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    payload = {
        "model": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
        "max_tokens": 350,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    request = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)
    return data["content"][0]["text"].strip()


def call_llm(prompt_text, provider=None):
    provider = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
    try:
        if provider == "openai":
            return openai_completion(prompt_text)
        if provider == "anthropic":
            return anthropic_completion(prompt_text)
        raise ValueError("LLM_PROVIDER must be openai or anthropic")
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM request failed ({error.code}): {details}") from error


def citation_audit(answer, passages):
    used = [p["source_id"] for p in passages if f"[{p['source_id']}]" in answer]
    return {
        "available_source_ids": [p["source_id"] for p in passages],
        "cited_source_ids": used,
        "has_citation": bool(used),
    }


def build_rag_chain(store, provider=None, source_type=None):
    """LangChain LCEL-style chain: question -> retrieval -> prompt -> LLM -> bundle."""
    def run(question):
        passages = retrieve(store, question, k=TOP_K, source_type=source_type)
        if len(passages) < MIN_RELEVANT_RESULTS:
            return {
                "question": question,
                "answer": "I don't have enough information in the RetailMind knowledge base.",
                "passages": [],
                "citation_audit": {"available_source_ids": [], "cited_source_ids": [], "has_citation": False},
            }
        context = format_context(passages)
        rendered = PROMPT.invoke({"question": question, "context": context}).to_string()
        answer = call_llm(rendered, provider)
        return {
            "question": question,
            "answer": answer,
            "passages": passages,
            "citation_audit": citation_audit(answer, passages),
        }
    return RunnableLambda(run)


def ask(chain, question):
    return chain.invoke(question)


def print_answer(result):
    print("\nQUESTION:", result["question"])
    print("ANSWER:", result["answer"])
    print("SUPPORTING PASSAGES:")
    for passage in result["passages"]:
        print(
            f"[{passage['source_id']}] distance={passage['distance']:.4f} "
            f"source={passage['metadata'].get('source')}"
        )
        print(passage["text"][:350].replace("\n", " "))
    print("CITATION AUDIT:", result["citation_audit"])


def run_test_set(chain):
    questions = [
        {"question": "What should I do if a product arrives damaged?", "expected": "answerable"},
        {"question": "Find a black casual shoe for everyday use.", "expected": "answerable"},
        {"question": "When will RetailMind open a store on Mars?", "expected": "unanswerable"},
    ]
    outputs = []
    for item in questions:
        result = ask(chain, item["question"])
        result["expected"] = item["expected"]
        result["refused"] = "don't have enough information" in result["answer"].lower()
        outputs.append(result)
    Path("models").mkdir(exist_ok=True)
    Path(LOG_PATH).write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    return outputs


def main():
    store = load_day18_store()
    chain = build_rag_chain(store)
    outputs = run_test_set(chain)
    for output in outputs:
        print_answer(output)
    print("Saved test results:", LOG_PATH)


if __name__ == "__main__":
    main()
