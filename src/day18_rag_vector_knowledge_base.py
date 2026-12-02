"""RetailMind AI - Day 18: RAG foundations and persistent vector knowledge base.

Libraries: LangChain, sentence-transformers, FAISS.
Corpus: Fashion Product Images styles.csv metadata + local policy/FAQ documents.

Expected inputs:
- data/styles.csv
- data/policies/*.txt or *.md

This increment performs ingestion, chunking, embedding, indexing, persistence,
and semantic-search inspection. Answer generation is intentionally left for Day 19.
"""

from pathlib import Path
import csv
import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

STYLES_PATH = "data/styles.csv"
POLICY_DIR = "data/policies"
VECTOR_DIR = "vector_store/day18_faiss"
MANIFEST_PATH = "vector_store/day18_faiss_manifest.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
TOP_K = 5


def _safe(row, name, default="unknown"):
    value = str(row.get(name, "")).strip()
    return value if value else default


def load_product_documents(path=STYLES_PATH, limit=None):
    """Turn Fashion Product Images styles.csv rows into readable Documents."""
    documents = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as file:
        reader = csv.DictReader(file)
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            product_id = _safe(row, "id", str(index))
            product_name = _safe(row, "productDisplayName", f"Product {product_id}")
            master = _safe(row, "masterCategory")
            sub = _safe(row, "subCategory")
            article = _safe(row, "articleType")
            color = _safe(row, "baseColour")
            gender = _safe(row, "gender")
            season = _safe(row, "season")
            usage = _safe(row, "usage")
            year = _safe(row, "year")
            text = (
                f"Product: {product_name}. Product ID: {product_id}. "
                f"Category: {master}. Subcategory: {sub}. Article type: {article}. "
                f"Base colour: {color}. Catalog segment: {gender}. Season: {season}. "
                f"Usage: {usage}. Year: {year}."
            )
            documents.append(Document(
                page_content=text,
                metadata={
                    "source": str(path), "source_type": "product",
                    "product_id": product_id, "product_name": product_name,
                    "category": master, "subcategory": sub, "article_type": article,
                },
            ))
    if not documents:
        raise ValueError("No product documents were created from styles.csv")
    return documents


def load_policy_documents(directory=POLICY_DIR):
    """Load approved local Markdown/TXT policy and FAQ documents."""
    root = Path(directory)
    documents = []
    for path in sorted(list(root.glob("*.txt")) + list(root.glob("*.md"))):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            documents.append(Document(
                page_content=text,
                metadata={"source": str(path), "source_type": "policy", "title": path.stem},
            ))
    if not documents:
        raise ValueError(f"No .txt/.md policy documents found in {directory}")
    return documents


def build_corpus(styles_path=STYLES_PATH, policy_dir=POLICY_DIR, product_limit=None):
    products = load_product_documents(styles_path, product_limit)
    policies = load_policy_documents(policy_dir)
    return products + policies


def chunk_documents(documents, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Chunk long policy text while keeping product rows coherent."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for document in documents:
        if document.metadata.get("source_type") == "product" and len(document.page_content) <= chunk_size:
            chunks.append(document)
        else:
            chunks.extend(splitter.split_documents([document]))
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk-{index:06d}"
    return chunks


def initialize_embeddings(model_name=EMBEDDING_MODEL):
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(chunks, embeddings=None):
    embeddings = embeddings or initialize_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def save_vector_store(store, chunks, directory=VECTOR_DIR):
    Path(directory).mkdir(parents=True, exist_ok=True)
    store.save_local(directory)
    source_counts = {}
    for chunk in chunks:
        key = chunk.metadata.get("source_type", "unknown")
        source_counts[key] = source_counts.get(key, 0) + 1
    manifest = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_count": len(chunks),
        "chunks_by_source_type": source_counts,
        "vector_store": "FAISS",
        "directory": directory,
    }
    Path(MANIFEST_PATH).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_vector_store(directory=VECTOR_DIR, embeddings=None):
    embeddings = embeddings or initialize_embeddings()
    # FAISS persistence contains a local LangChain docstore pickle. Load only a store
    # created by this trusted project, never one received from an untrusted source.
    return FAISS.load_local(directory, embeddings, allow_dangerous_deserialization=True)


def semantic_search(store, query, k=TOP_K, source_type=None):
    filter_value = {"source_type": source_type} if source_type else None
    results = store.similarity_search_with_score(query, k=k, filter=filter_value)
    return [
        {
            "rank": rank + 1,
            "distance": float(score),
            "text": document.page_content,
            "metadata": document.metadata,
        }
        for rank, (document, score) in enumerate(results)
    ]


def print_results(query, results):
    print(f"\nQUERY: {query}")
    for result in results:
        metadata = result["metadata"]
        print(
            f"#{result['rank']} distance={result['distance']:.4f} "
            f"type={metadata.get('source_type')} source={metadata.get('source')}"
        )
        print(result["text"][:280].replace("\n", " "))
        print("-")


def main():
    corpus = build_corpus()
    chunks = chunk_documents(corpus)
    print("Documents:", len(corpus), "Chunks:", len(chunks))
    embeddings = initialize_embeddings()
    store = build_vector_store(chunks, embeddings)
    manifest = save_vector_store(store, chunks)
    print("Saved vector store:", VECTOR_DIR)
    print("Manifest:", manifest)

    queries = [
        "What is the return policy for a damaged product?",
        "black casual shoes for everyday use",
        "How long does a refund take?",
    ]
    for query in queries:
        print_results(query, semantic_search(store, query, k=TOP_K))


if __name__ == "__main__":
    main()
