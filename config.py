"""
PitchBot — Phase 1 config
Central place for paths, model names, and constants.
Change these instead of hardcoding values in the pipeline/rag modules.
"""

import os

# ---- Paths -----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "data", "transcripts")     # raw pitch call transcripts (.txt)
PRODUCT_DOCS_DIR = os.path.join(BASE_DIR, "data", "product_docs")   # product/feature docs (.txt / .md)
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")                    # persistent vector store

# ---- Chroma ------------------------------------------------------------
CHROMA_COLLECTION_NAME = "pitchbot_corpus"

# ---- Chunking ----------------------------------------------------------
CHUNK_SIZE = 500       # characters per chunk (tune after you see real transcripts)
CHUNK_OVERLAP = 80

# ---- Embeddings ----------------------------------------------------------
# sentence-transformers model, runs locally — no API key needed.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---- LLM (synthesis) -----------------------------------------------------
# Local Ollama model used for both ingestion-time extraction (AutoGen agents)
# and live-call synthesis (direct RAG hot path). Swap the tag for whatever
# you've pulled, e.g. "llama3.1", "mistral", "qwen2.5".
OLLAMA_MODEL = "llama3.2"        # used by ingestion (ExtractionAgent, ValidatorAgent, CrossCheckAgent) — quality matters more than speed here
LIVE_MODEL = "llama3.2:1b"       # used only on the live-call hot path — speed matters more than nuance here
OLLAMA_BASE_URL = "http://localhost:11434"

# ---- Retrieval -----------------------------------------------------------
TOP_K = 4   # chunks retrieved per live query

# ---- Claim types (used by ClaimDetectorAgent) -----------------------------
CLAIM_TYPES = ["question", "objection", "statement", "other"]

MAX_RELEVANT_DISTANCE = 1.0  # facts farther than this are treated as "nothing relevant found"