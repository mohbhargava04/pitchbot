"""
PitchBot — Ingestion-side AutoGen agents.

IMPORTANT ARCHITECTURAL RULE:
AutoGen lives ONLY here (the batch ingestion pipeline). It never runs on
the live-call hot path — that path is a direct RAG call (see rag/retriever.py)
to stay under the 2-3s latency budget. Do not import autogen anywhere
under rag/.

This file defines the ExtractionAgent: an AutoGen ConversableAgent that
turns a raw, chatty transcript chunk into clean structured facts before
embedding. Chunking/Embedding are deterministic and live in pipeline.py
as plain functions — no LLM needed there, so no agent overhead.
"""

import autogen
from config import OLLAMA_MODEL, OLLAMA_BASE_URL

# AutoGen talks to Ollama through its OpenAI-compatible endpoint.
# Pull the model first: `ollama pull llama3.1`
llm_config = {
    "config_list": [
        {
            "model": OLLAMA_MODEL,
            "base_url": f"{OLLAMA_BASE_URL}/v1",
            "api_key": "ollama",  # unused but required by the client
        }
    ],
    "temperature": 0.1,  # low temp — we want faithful extraction, not creativity
    "max_tokens": 1000,  # give it room to finish the full JSON list without getting cut off
}

EXTRACTION_SYSTEM_PROMPT = """You are the ExtractionAgent in PitchBot's ingestion pipeline.

You receive a raw chunk of a sales pitch transcript, sales email, product doc,
competitor comparison, or CRM note. Your job is to extract clean, atomic,
verifiable facts — the kind PitchBot will later retrieve during a live call
to answer client questions or catch false claims.

Rules:
- If a statement is a question, a guess, or hedged ("I think", "I believe", "let me check"), do NOT extract it as a fact — skip it.
- Output ONLY a JSON list of objects, no prose, no markdown fences.
- Each object: {"fact": "<one clear claim or fact>", "source_type": "<pitch_recording|sales_email|product_doc|competitor_comparison|crm_note>"}
- Split compound sentences into separate atomic facts.
- Drop filler, small talk, and anything that isn't a checkable claim about
  the product, pricing, competitors, or process.
- Preserve numbers, dates, and named entities exactly as written.
- If the chunk has nothing extractable, return [].
"""

extraction_agent = autogen.ConversableAgent(
    name="ExtractionAgent",
    system_message=EXTRACTION_SYSTEM_PROMPT,
    llm_config=llm_config,
    human_input_mode="NEVER",
)

# A silent "user proxy" is required by AutoGen to drive the conversation
# turn — it never actually asks a human, it just relays the chunk in and
# takes the JSON reply out.
ingestion_proxy = autogen.UserProxyAgent(
    name="IngestionProxy",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=0,
    code_execution_config=False,
)


def extract_facts(chunk_text: str, source_type: str) -> list[dict]:
    """
    Run one chunk through the ExtractionAgent and parse its JSON reply.
    Returns [] on any parse failure rather than crashing the batch job —
    log it and move on; one bad chunk shouldn't kill the ingestion run.
    """
    import json

    prompt = f"source_type: {source_type}\n\nchunk:\n{chunk_text}"
    reply = ingestion_proxy.initiate_chat(
        extraction_agent,
        message=prompt,
        max_turns=1,
        silent=True,
    )
    raw = reply.chat_history[-1]["content"].strip()

    try:
        facts = json.loads(raw)
        assert isinstance(facts, list)
        return facts
    except Exception:
        # Local models sometimes list every fact correctly but forget the
        # closing bracket, or wrap the array in markdown fences. Rather than
        # discard a whole chunk of good facts over one missing "]", fall
        # back to pulling out each {"fact": ..., "source_type": ...} object
        # individually with a regex — resilient to malformed array syntax.
        import re
        pattern = r'\{\s*"fact"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"source_type"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}'
        matches = re.findall(pattern, raw)
        if matches:
            facts = [{"fact": f, "source_type": st} for f, st in matches]
            print(f"[ExtractionAgent] WARN: malformed JSON, recovered {len(facts)} facts via regex fallback")
            return facts
        print(f"[ExtractionAgent] WARN: could not parse reply, skipping chunk. Raw:\n{raw}")
        return []
