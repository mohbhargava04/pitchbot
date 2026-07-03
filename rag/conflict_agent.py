"""
PitchBot — ConflictAgent (live hot path, direct LLM call — no AutoGen).

Given the client's utterance and the top-k retrieved facts, this either:
  (a) answers the question directly from the corpus, or
  (b) flags a conflict when the client's stated belief contradicts a
      retrieved fact, and gives the rep the correction with a citation.

Strict RAG prompting: only answer from provided context, say so if the
corpus doesn't cover it — never hallucinate a confident wrong answer,
since that's exactly the failure mode PitchBot exists to prevent.
"""

import ollama
import config

SYNTHESIS_PROMPT = """You are PitchBot, an assistant whispering into a sales rep's ear during
a live pitch call. You are given the client's exact words and a set of
verified facts retrieved from the company's private corpus.

Rules:
- Answer ONLY using the provided facts. If they don't cover the question,
  say "No confident answer in the corpus" — never guess.
- If retrieved facts conflict with each other, treat product_doc as the authoritative source over pitch_recording — a transcript may contain a rep's mistaken claim, which is exactly what you're here to catch.
- If the client's statement contradicts a fact, open with "CONFLICT:" and
  state the correct fact plainly, so the rep can correct it on the call.
- Otherwise, give a short, direct answer (1-3 sentences) the rep can say out loud.
- Always name which source the answer/correction comes from.

Client said: "{utterance}"

Retrieved facts:
{facts_block}

Your response (concise, spoken-language, cite the source):
"""


def respond(utterance: str, retrieved_facts: list[dict]) -> str:
    if not retrieved_facts:
        return "No confident answer in the corpus — nothing relevant retrieved."

    facts_block = "\n".join(
        f"- {f['fact']}  [source: {f['source_name']} / {f['source_type']}]"
        for f in retrieved_facts
    )
    prompt = SYNTHESIS_PROMPT.replace("{utterance}", utterance).replace("{facts_block}", facts_block)

    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1, "num_predict": 150},  # cap synthesis length — a rep needs 1-3 spoken sentences, not an essay
    )
    return response["message"]["content"].strip()
