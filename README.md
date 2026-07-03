# PitchBot — Phase 1 (Text-Only RAG Prototype)

This is the scaffold for **Phase 1** of the build roadmap: Week 1-2, text-only,
no audio yet. Goal: prove the AutoGen ingestion pipeline + direct RAG hot path
work end to end on a small real corpus.

## Architecture reminder

```
BATCH (offline, AutoGen)              LIVE (hot path, no AutoGen)
─────────────────────────             ───────────────────────────
Transcription → Chunking              ClaimDetector (classify)
  → Extraction (AutoGen agent)          → Retriever (direct Chroma query)
  → Embedding → ChromaDB                  → ConflictAgent (synthesis + citation)
```

AutoGen never appears under `rag/` — that's the latency-critical path.
It only runs in `ingestion/`, where quality matters more than speed.

## 1. Setup

```bash
cd pitchbot
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Install & start Ollama, then pull a model:
#   https://ollama.com/download
ollama pull llama3.1
```

## 2. Add real data

Replace the placeholder files with real content:
- `data/transcripts/*.txt` — get 2-3 real pitch call transcripts from Aditya
- `data/product_docs/*.txt` — export the SimpleWorks product/feature doc(s) as plain text

The sample files already in those folders let you test the pipeline right now
without waiting on real data.

## 3. Run the ingestion pipeline (AutoGen, batch)

```bash
python -m ingestion.pipeline
```

This reads every `.txt` in `data/transcripts/` and `data/product_docs/`,
chunks it, runs each chunk through the AutoGen `ExtractionAgent` to pull out
clean atomic facts, embeds them, and upserts into a persistent ChromaDB
collection at `chroma_db/`.

## 4. Sanity-check retrieval (no AutoGen — the hot path)

```bash
python -m rag.retriever "does the Pro plan include SSO"
```

Should print the top-k matching facts with distances.

## 5. Run the live Q&A demo

```bash
streamlit run app.py
```

Type something a client might say on a call (e.g. *"I heard your product
doesn't support SSO"*) and watch it go: classify → retrieve → synthesize,
with a latency badge against the 2-3s target.

## What's deliberately stubbed for Phase 1

- **Audio**: `transcription_agent()` in `ingestion/pipeline.py` reads `.txt`
  files instead of running Whisper. Phase 2 swaps this out; nothing
  downstream (chunking/extraction/embedding) needs to change.
- **Voice output**: text only, no ElevenLabs/TTS yet (per the company's cost
  feedback — custom TTS is a later phase, not MVP).
- **AuditAgent / multi-rep dashboard**: Phase 4 scope, not here yet.

## Next steps once this runs end-to-end

1. Swap in real transcripts + product docs, re-run ingestion, sanity check
   the extracted facts actually look right (this is worth eyeballing —
   garbage extraction quietly ruins everything downstream).
2. Tune `CHUNK_SIZE`/`CHUNK_OVERLAP` in `config.py` against real transcript
   length and style.
3. Write down 5-10 realistic client objections/questions and test them
   through the Streamlit app — this becomes your demo script.
4. Once retrieval quality looks solid, move to Phase 2 (Whisper streaming).
