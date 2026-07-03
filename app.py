"""
PitchBot — Phase 1 Streamlit demo.

Simulates the earpiece mode's live hot path with typed input instead of
audio (Phase 2 swaps typed input for Whisper streaming — everything
below this point stays the same).

Run:  streamlit run app.py
"""

import time
import streamlit as st

from rag.claim_detector import classify
from rag.retriever import retrieve
from rag.conflict_agent import respond

st.set_page_config(page_title="PitchBot — Phase 1", layout="centered")
st.title("PitchBot — Live Q&A Prototype")
st.caption("Type what the client just said, as if you were on a live call.")

utterance = st.text_input("Client said:", placeholder="e.g. I heard your product doesn't support SSO")

if st.button("Run PitchBot") and utterance.strip():
    t0 = time.time()

    with st.spinner("Classifying..."):
        claim = classify(utterance)
    st.write(f"**Claim type:** `{claim['type']}`  (needs_lookup: `{claim['needs_lookup']}`)")

    if not claim["needs_lookup"]:
        st.info("No retrieval needed for this type of utterance.")
    else:
        with st.spinner("Retrieving from corpus..."):
            hits = retrieve(utterance)

        with st.expander(f"Retrieved {len(hits)} facts"):
            for h in hits:
                st.write(f"- {h['fact']}  _(source: {h['source_name']}, dist: {h['distance']:.3f})_")

        with st.spinner("Synthesizing response..."):
            answer = respond(utterance, hits)

        elapsed = time.time() - t0
        badge = "🟢" if elapsed < 3 else "🔴"

        st.subheader("PitchBot response")
        if answer.startswith("CONFLICT:"):
            st.error(answer)
        else:
            st.success(answer)

        st.caption(f"{badge} latency: {elapsed:.2f}s (target: <3s)")
