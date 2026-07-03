"""
PitchBot — ClaimDetectorAgent (live hot path, direct LLM call — no AutoGen).

Classifies what the client just said so the pipeline knows whether to
bother retrieving at all. Small talk ("sounds good", "let's continue")
shouldn't trigger a RAG lookup.
"""

import json
import ollama

import config

CLASSIFY_PROMPT = """Classify the following statement from a client on a B2B sales call
into exactly one category: question, objection, statement, other.

- question: client is asking for information
- objection: client is pushing back, expressing doubt, or stating something
  that may be factually wrong about the product/pricing/competitors
- statement: neutral remark, doesn't need a response from the rep's tools
- other: small talk, filler, unrelated

Respond with ONLY a JSON object: {"type": "<category>", "needs_lookup": true|false}
needs_lookup should be true for "question" and "objection", false otherwise.

Client said: "{utterance}"
"""


def classify(utterance: str) -> dict:
    prompt = CLASSIFY_PROMPT.replace("{utterance}", utterance)
    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0, "num_predict": 60},  # classification only needs a short JSON object
    )
    raw = response["message"]["content"].strip()

    try:
        result = json.loads(raw)
        assert result.get("type") in config.CLAIM_TYPES
        return result
    except Exception:
        print(f"[ClaimDetectorAgent] WARN: could not parse '{raw[:120]}', defaulting to 'other'")
        return {"type": "other", "needs_lookup": False}


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "I thought your product didn't support SSO?"
    print(classify(text))
