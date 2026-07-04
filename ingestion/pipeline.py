"""
PitchBot — Ingestion pipeline (batch, offline).

Flow:  TranscriptionAgent -> ChunkingAgent -> ExtractionAgent (AutoGen) -> EmbeddingAgent -> ChromaDB

Run:  python -m ingestion.pipeline

Phase 1 scope: assumes transcripts are already text (drop .txt files into
data/transcripts/). Swap TranscriptionAgent's body for real Whisper output
in Phase 2 — nothing downstream needs to change.
"""

import hashlib
import os
import glob

import chromadb
from sentence_transformers import SentenceTransformer

import config
from ingestion.agents import extract_facts, validate_facts, crosscheck_facts

# ---------------------------------------------------------------------------
# 1. TranscriptionAgent
# ---------------------------------------------------------------------------
def transcription_agent() -> list[dict]:
    """
    Phase 1 stub: reads already-transcribed .txt files from
    data/transcripts/ and data/product_docs/.

    Phase 2 TODO: replace file-read with Whisper output, keep the same
    return shape so ChunkingAgent doesn't need to change.
    """
    documents = []

    for path in glob.glob(os.path.join(config.TRANSCRIPTS_DIR, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "text": f.read(),
                "source_type": "pitch_recording",
                "source_name": os.path.basename(path),
            })

    for path in glob.glob(os.path.join(config.PRODUCT_DOCS_DIR, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "text": f.read(),
                "source_type": "product_doc",
                "source_name": os.path.basename(path),
            })

    print(f"[TranscriptionAgent] loaded {len(documents)} documents")
    return documents


# ---------------------------------------------------------------------------
# 2. ChunkingAgent
# ---------------------------------------------------------------------------
def chunking_agent(documents: list[dict]) -> list[dict]:
    """Simple fixed-size sliding-window chunking. Deterministic — no LLM needed."""
    chunks = []
    size, overlap = config.CHUNK_SIZE, config.CHUNK_OVERLAP

    for doc in documents:
        text = doc["text"]
        start = 0
        while start < len(text):
            end = start + size
            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "source_type": doc["source_type"],
                    "source_name": doc["source_name"],
                })
            start += size - overlap

    print(f"[ChunkingAgent] produced {len(chunks)} chunks")
    return chunks


# ---------------------------------------------------------------------------
# 3. ExtractionAgent (AutoGen) — see ingestion/agents.py
# ---------------------------------------------------------------------------
def extraction_agent(chunks: list[dict]) -> list[dict]:
    """Runs each chunk through the AutoGen ExtractionAgent, then the ValidatorAgent."""
    facts = []
    for i, chunk in enumerate(chunks):
        extracted = extract_facts(chunk["text"], chunk["source_type"])
        validated = validate_facts(extracted)
        for f in validated:
            facts.append({
                "fact": f.get("fact", "").strip(),
                "source_type": f.get("source_type", chunk["source_type"]),
                "source_name": chunk["source_name"],
            })
        print(f"[ExtractionAgent] chunk {i+1}/{len(chunks)} -> {len(extracted)} extracted, "
              f"[ValidatorAgent] -> {len(validated)} kept")

    print(f"[ExtractionAgent+ValidatorAgent] total facts kept: {len(facts)}")
    return facts


# ---------------------------------------------------------------------------
# 4. EmbeddingAgent
# ---------------------------------------------------------------------------
def embedding_agent(facts: list[dict]) -> None:
    """Embeds each fact and upserts into the persistent ChromaDB collection."""
    if not facts:
        print("[EmbeddingAgent] no facts to embed, skipping")
        return

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    collection = client.get_or_create_collection(config.CHROMA_COLLECTION_NAME)

    texts = [f["fact"] for f in facts]
    embeddings = model.encode(texts).tolist()
    import hashlib
    ids = [hashlib.sha256(f"{f['fact']}|{f['source_name']}".encode()).hexdigest() for f in facts]
    metadatas = [
        {"source_type": f["source_type"], "source_name": f["source_name"]}
        for f in facts
    ]

    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    print(f"[EmbeddingAgent] upserted {len(facts)} facts into '{config.CHROMA_COLLECTION_NAME}'")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_ingestion_pipeline():
    print("=== PitchBot ingestion pipeline (AutoGen, batch) ===")
    documents = transcription_agent()
    if not documents:
        print(f"No documents found. Drop .txt files into "
              f"{config.TRANSCRIPTS_DIR} and {config.PRODUCT_DOCS_DIR} first.")
        return

    chunks = chunking_agent(documents)
    facts = extraction_agent(chunks)

    print("\n[CrossCheckAgent] scanning full fact set for contradictions...")
    conflicts = crosscheck_facts(facts)
    if conflicts:
        print(f"[CrossCheckAgent] found {len(conflicts)} conflict(s):")
        for c in conflicts:
            print(f"  ⚠ '{c.get('fact_a')}'  vs.  '{c.get('fact_b')}'")
            print(f"    authoritative: {c.get('authoritative')} — {c.get('reason')}")
    else:
        print("[CrossCheckAgent] no conflicts found")

    embedding_agent(facts)
    print("=== done ===")


if __name__ == "__main__":
    run_ingestion_pipeline()
