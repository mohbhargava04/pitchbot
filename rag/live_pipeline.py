"""
PitchBot — merged live hot-path pipeline.

Combines what used to be two sequential LLM calls (claim_detector.classify()
then conflict_agent.respond()) into ONE call. Safe to merge because
retrieval itself costs ~nothing (a ChromaDB similarity search, no LLM) —
so we always retrieve first, cheaply, then ask the model to classify AND
synthesize a response in a single round trip.

needs_lookup is computed in Python, not trusted from the model — a small
model can get that boolean wrong even when its own type classification is
right (seen in testing: type="objection" but model separately said
needs_lookup=false, which contradicts its own classification).
"""

import json
import re
import ollama

import config
from rag.retriever import retrieve

COMBINED_PROMPT = """You are PitchBot, an assistant whispering into a sales rep's ear during
a live pitch call. You are given the client's exact words and a set of
facts retrieved from the company's private corpus.

Step 1 — classify the client's utterance into exactly one type:
question, objection, statement, other.

Examples:
- "Does your platform require a separate data warehouse subscription like CompetitorX?" -> question
- "Do you offer a free trial?" -> question
- "What's the price per seat?" -> question
- "I heard your product doesn't support SSO" -> objection
- "Sounds good, thanks for explaining that" -> other
- "Ok, that makes sense" -> statement

Only use "other" or "statement" for small talk, acknowledgments, or filler —
any utterance asking about product, pricing, features, or competitors is
"question" or "objection", even if phrased casually or without a question mark.

Step 2 — write a response using ONLY the retrieved facts below:
- If the client's statement contradicts a fact, start the response with "CONFLICT:"
  and state the correct fact plainly — get the polarity exactly right, don't invert it.
- If the facts don't cover the question, response should be "No confident answer in the corpus."
- Otherwise, give a short, direct 1-3 sentence answer.
- Always name the source in the response.
- If the type is "statement" or "other", response should be "".

Client said: "{utterance}"

Retrieved facts:
{facts_block}

Output ONLY this JSON object, no prose, no markdown fences:
{"type": "...", "response": "..."}
"""


def _extract_json_object(raw: str) -> str:
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start:end + 1]
    return raw


def _regex_fallback(raw: str) -> dict:
    type_match = re.search(r'"type"\s*:\s*"(\w+)"', raw)
    response_match = re.search(r'"response"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    return {
        "type": type_match.group(1) if type_match else "other",
        "response": response_match.group(1) if response_match else "",
    }


def handle_utterance(utterance: str, top_k: int = config.TOP_K) -> dict:
    hits = retrieve(utterance, top_k=top_k)

    # Hard gate: if even the closest fact is too far away, nothing relevant
    # exists in the corpus. Don't let the LLM try to stitch unrelated facts
    # into a confident-sounding answer — that's the exact failure mode
    # this project exists to prevent.
    if not hits or hits[0]["distance"] > config.MAX_RELEVANT_DISTANCE:
        return {
            "type": "question",
            "needs_lookup": True,
            "response": "No confident answer in the corpus.",
            "retrieved_facts": hits,
        }

    facts_block = "\n".join(
        f"- {h['fact']}  [source: {h['source_name']} / {h['source_type']}]"
        for h in hits
    ) or "(no facts retrieved)"

    prompt = COMBINED_PROMPT.replace("{utterance}", utterance).replace("{facts_block}", facts_block)

    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1, "num_predict": 200},
    )
    raw = response["message"]["content"].strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    raw = _extract_json_object(raw)

    try:
        parsed = json.loads(raw)
    except Exception:
        print(f"[handle_utterance] WARN: could not parse reply as JSON, using regex fallback. Raw:\n{raw}")
        parsed = _regex_fallback(raw)

    claim_type = parsed.get("type", "other")
    needs_lookup = claim_type in ("question", "objection")
    answer = parsed.get("response", "") if needs_lookup else ""

    return {
        "type": claim_type,
        "needs_lookup": needs_lookup,
        "response": answer,
        "retrieved_facts": hits,
    }
