"""
PitchBot — Live-call retrieval (the hot path).

ARCHITECTURAL RULE: this module must stay AutoGen-free. It's called on
every client utterance during a live pitch, so it needs to be as close
to a single function call as possible to hit the 2-3s latency target.
No agent orchestration, no multi-turn chat — just embed -> query -> return.
"""

from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

import config


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    # Cached so the model loads once per process, not once per query.
    return SentenceTransformer(config.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return client.get_or_create_collection(config.CHROMA_COLLECTION_NAME)


def retrieve(query: str, top_k: int = config.TOP_K) -> list[dict]:
    """
    Direct RAG lookup. Returns a list of {fact, source_type, source_name, distance}
    ordered by relevance. This is the ONLY call ConflictAgent/synthesis needs
    on the hot path.
    """
    embedder = _get_embedder()
    collection = _get_collection()

    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    hits = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        hits.append({
            "fact": doc,
            "source_type": meta.get("source_type"),
            "source_name": meta.get("source_name"),
            "distance": dist,
        })
    return hits


if __name__ == "__main__":
    # quick manual smoke test: python -m rag.retriever "your test question"
    import sys
    q = " ".join(sys.argv[1:]) or "What is the pricing model?"
    for hit in retrieve(q):
        print(f"[{hit['distance']:.3f}] {hit['fact']}  ({hit['source_name']})")
