"""
PitchBot — Ingestion-side AutoGen agents.

IMPORTANT ARCHITECTURAL RULE:
AutoGen lives ONLY here (the batch ingestion pipeline). It never runs on
the live-call hot path — that path is a direct RAG call (see rag/retriever.py)
to stay under the 2-3s latency budget. Do not import autogen anywhere
under rag/.

Three real AutoGen agents, chained with structured handoffs:

  ExtractionAgent  -> pulls raw atomic facts out of a messy transcript/doc chunk
  ValidatorAgent   -> rejects facts that are hedged, speculative, or questions
                       (this is what stops "I think we need SSO" from being
                       stored as if it were a real product fact)
  CrossCheckAgent  -> scans the full validated fact set for contradictions
                       between sources, treating product_doc as authoritative
                       over pitch_recording (reps can be wrong, docs shouldn't be)

Chunking/Embedding stay as plain functions in pipeline.py — deterministic,
no LLM reasoning needed there, so no agent overhead.
"""

import json
import re
import autogen
from config import OLLAMA_MODEL, OLLAMA_BASE_URL

llm_config = {
    "config_list": [
        {
            "model": OLLAMA_MODEL,
            "base_url": f"{OLLAMA_BASE_URL}/v1",
            "api_key": "ollama",
        }
    ],
    "temperature": 0.1,
    "max_tokens": 1000,
}

ingestion_proxy = autogen.UserProxyAgent(
    name="IngestionProxy",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=0,
    code_execution_config=False,
)


def _extract_json_array(raw: str) -> str:
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end != -1 and end > start:
        return raw[start:end + 1]
    return raw


def _parse_fact_list(raw: str, agent_name: str) -> list[dict]:
    raw = raw.strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    raw = _extract_json_array(raw)
    try:
        parsed = json.loads(raw)
        assert isinstance(parsed, list)
        return parsed
    except Exception:
        pattern = r'\{\s*"fact"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"source_type"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}'
        matches = re.findall(pattern, raw)
        if matches:
            print(f"[{agent_name}] WARN: malformed JSON, recovered {len(matches)} items via regex fallback")
            return [{"fact": f, "source_type": st} for f, st in matches]
        print(f"[{agent_name}] WARN: could not parse reply, skipping. Raw:\n{raw}")
        return []


EXTRACTION_SYSTEM_PROMPT = """You are the ExtractionAgent in PitchBot's ingestion pipeline.

You receive a raw chunk of a sales pitch transcript, sales email, product doc,
competitor comparison, or CRM note. Your job is to extract clean, atomic,
verifiable facts — the kind PitchBot will later retrieve during a live call
to answer client questions or catch false claims.

Rules:
- Output ONLY a JSON list of objects, no prose, no markdown fences.
- Each object: {"fact": "<one clear claim or fact>", "source_type": "<pitch_recording|sales_email|product_doc|competitor_comparison|crm_note>"}
- Split compound sentences into separate atomic facts.
- Drop filler, small talk, and anything that isn't a checkable claim about
  the product, pricing, competitors, or process.
- If a statement is a question, a guess, or hedged ("I think", "I believe",
  "let me check", "not sure"), still extract it if relevant, but leave that
  judgment to the ValidatorAgent downstream — your job is just to surface it.
- Preserve numbers, dates, and named entities exactly as written.
- If the chunk has nothing extractable, return [].
"""

extraction_agent = autogen.ConversableAgent(
    name="ExtractionAgent",
    system_message=EXTRACTION_SYSTEM_PROMPT,
    llm_config=llm_config,
    human_input_mode="NEVER",
)


def extract_facts(chunk_text: str, source_type: str) -> list[dict]:
    prompt = f"source_type: {source_type}\n\nchunk:\n{chunk_text}"
    reply = ingestion_proxy.initiate_chat(
        extraction_agent, message=prompt, max_turns=1, silent=True,
    )
    raw = reply.chat_history[-1]["content"]
    return _parse_fact_list(raw, "ExtractionAgent")


VALIDATOR_SYSTEM_PROMPT = """You are the ValidatorAgent in PitchBot's ingestion pipeline.

You review facts the ExtractionAgent just pulled out of a single transcript
or document chunk, BEFORE they get embedded into the knowledge base that
live sales calls will later be checked against. Getting this wrong means
PitchBot could tell a rep something false with full confidence — the exact
failure mode this whole project exists to prevent.

You will receive a JSON list of candidate facts. For each one, decide:

REJECT a fact ONLY if it is:
- Hedged or speculative in its OWN wording ("I think", "I believe", "let me check", "maybe", "not sure")
- Phrased as a question rather than a stated claim
- A rep's guess rather than a confirmed product/company fact
- Vague opinion or filler, not independently checkable

KEEP a fact if it is a concrete, checkable claim about product, pricing,
features, competitors, or process — regardless of whether you think it's
true or false; correctness is CrossCheckAgent's job downstream, not yours.

IMPORTANT: most facts from product docs, pricing sheets, and SLAs are
concrete statements and should be KEPT. Do not reject a fact just because
it concerns pricing, plans, or features — only reject it if the wording
ITSELF is hedged or speculative. When uncertain, KEEP.

Examples:
- {"fact": "The Pro plan is $49 per seat per month, billed annually.", "source_type": "product_doc"} -> KEEP (concrete stated fact)
- {"fact": "SSO via SAML 2.0 is supported on the Enterprise plan only.", "source_type": "product_doc"} -> KEEP (concrete stated fact)
- {"fact": "I think our IT team mentioned they'd need SSO", "source_type": "pitch_recording"} -> REJECT (hedged, phrased as a guess)
- {"fact": "The Pro plan includes SSO support.", "source_type": "pitch_recording"} -> REJECT only if it originated from a rep's uncertain guess in context; if stated as a plain assertion with no hedge language, KEEP and let CrossCheckAgent catch any contradiction with product_doc.

Output ONLY a JSON list of the facts you decided to KEEP, same format as
input: {"fact": "...", "source_type": "..."}. No prose, no markdown fences,
no explanation before or after the list.
If nothing survives, return [].
"""

validator_agent = autogen.ConversableAgent(
    name="ValidatorAgent",
    system_message=VALIDATOR_SYSTEM_PROMPT,
    llm_config=llm_config,
    human_input_mode="NEVER",
)


def validate_facts(facts: list[dict]) -> list[dict]:
    if not facts:
        return []
    prompt = "Candidate facts:\n" + json.dumps(facts)
    reply = ingestion_proxy.initiate_chat(
        validator_agent, message=prompt, max_turns=1, silent=True,
    )
    raw = reply.chat_history[-1]["content"]
    return _parse_fact_list(raw, "ValidatorAgent")


CROSSCHECK_SYSTEM_PROMPT = """You are the CrossCheckAgent, the final quality gate in
PitchBot's ingestion pipeline. You receive the FULL set of validated facts
pulled from a customer's corpus (pitch transcripts, product docs, competitor
comparisons, SLAs, etc) and look for facts that CONTRADICT each other.

Rules:
- product_doc facts are authoritative. If a pitch_recording (or sales_email,
  crm_note) fact contradicts a product_doc fact, flag it — this is exactly
  the kind of rep mistake PitchBot exists to catch before it reaches a client.
- Only flag genuine factual contradictions, not merely related facts.
- Output ONLY a JSON list of objects:
  {"fact_a": "...", "fact_b": "...", "authoritative": "fact_a" or "fact_b", "reason": "<one sentence>"}
- If no conflicts are found, output [].
"""

crosscheck_agent = autogen.ConversableAgent(
    name="CrossCheckAgent",
    system_message=CROSSCHECK_SYSTEM_PROMPT,
    llm_config=llm_config,
    human_input_mode="NEVER",
)


def crosscheck_facts(all_facts: list[dict]) -> list[dict]:
    if not all_facts:
        return []
    prompt = "Full validated fact set:\n" + json.dumps(all_facts)
    reply = ingestion_proxy.initiate_chat(
        crosscheck_agent, message=prompt, max_turns=1, silent=True,
    )
    raw = reply.chat_history[-1]["content"].strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    raw = _extract_json_array(raw)
    try:
        conflicts = json.loads(raw)
        assert isinstance(conflicts, list)
        return conflicts
    except Exception:
        print(f"[CrossCheckAgent] WARN: could not parse conflict report. Raw:\n{raw}")
        return []
