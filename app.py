"""
PitchBot — Phase 1 Streamlit demo (merged single-call version).
Run:  streamlit run app.py
"""

import time
import streamlit as st

from rag.live_pipeline import handle_utterance

st.set_page_config(page_title="PitchBot — Phase 1", layout="centered")
st.title("PitchBot — Live Q&A Prototype")
st.caption("Type what the client just said, as if you were on a live call.")

utterance = st.text_input("Client said:", placeholder="e.g. I heard your product doesn't support SSO")

if st.button("Run PitchBot") and utterance.strip():
    t0 = time.time()

    with st.spinner("Thinking..."):
        result = handle_utterance(utterance)

    elapsed = time.time() - t0

    st.write(f"**Claim type:** `{result['type']}`  (needs_lookup: `{result['needs_lookup']}`)")

    if not result["needs_lookup"]:
        st.info("No retrieval needed for this type of utterance.")
    else:
        hits = result["retrieved_facts"]
        with st.expander(f"Retrieved {len(hits)} facts"):
            for h in hits:
                st.write(f"- {h['fact']}  _(source: {h['source_name']}, dist: {h['distance']:.3f})_")

        st.subheader("PitchBot response")
        answer = result["response"]
        if answer.startswith("CONFLICT:"):
            st.error(answer)
        else:
            st.success(answer)

    badge = "🟢" if elapsed < 3 else "🔴"
    st.caption(f"{badge} latency: {elapsed:.2f}s (target: <3s)")
