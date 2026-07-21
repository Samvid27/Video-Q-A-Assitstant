import streamlit as st
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from audio_pipeline import process_video, get_video_metadata
from summarizer import summarize_transcript
from qa_engine import chunk_transcript, embed_chunks, answer_question
from utils import friendly_error_message

st.set_page_config(page_title="Video Q&A Assistant")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1 {
    font-weight: 700;
    letter-spacing: -0.5px;
}

.stCaption {
    font-size: 0.95rem;
    opacity: 0.75;
}

div[data-testid="stTextInput"] input {
    border-radius: 10px;
    padding: 10px 14px;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.2rem;
    transition: all 0.15s ease;
}

div.stButton > button:hover {
    transform: translateY(-1px);
    border-color: #7C6BFF;
    color: #7C6BFF;
}

div[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 4px 8px;
}

.stMarkdown h3 {
    border-bottom: 1px solid rgba(250,250,250,0.1);
    padding-bottom: 8px;
    margin-bottom: 16px;
}
</style>
""", unsafe_allow_html=True)
st.title("Video Q&A Assistant")
st.caption("Paste a YouTube link, get a summary, then ask questions about the video.")

if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "metadata" not in st.session_state:
    st.session_state.metadata = None

url = st.text_input("YouTube URL")

if st.button("Process Video"):
    if not url:
        st.warning("Please paste a YouTube URL first.")
    else:
        try:
            # Fetch metadata first (fast) so we can give an honest time estimate
            with st.spinner("Checking video details..."):
                preview_metadata = get_video_metadata(url)
                duration_min = preview_metadata["duration_seconds"] / 60
                est_low = max(1, round(duration_min * 0.25))
                est_high = max(2, round(duration_min * 0.4))

            spinner_msg = f"Downloading and transcribing audio... estimated {est_low}-{est_high} min for this {round(duration_min)}-min video."

            with st.spinner(spinner_msg):
                transcript_data = process_video(url)
                st.session_state.transcript = transcript_data["full_text"]
                st.session_state.metadata = transcript_data["metadata"]

                flagged = transcript_data.get("flagged_segment_count", 0)
                if flagged > 0:
                    st.info(f" {flagged} segment(s) flagged as low-confidence by Whisper. Transcript may be slightly inaccurate there.")

            with st.spinner("Generating summary..."):
                st.session_state.summary = summarize_transcript(st.session_state.transcript)

            with st.spinner("Preparing for Q&A..."):
                chunks = chunk_transcript(st.session_state.transcript)
                embeddings = embed_chunks(chunks)
                st.session_state.chunks = chunks
                st.session_state.embeddings = embeddings

            st.session_state.chat_history = []
            st.success("Done! Scroll down for the summary and to ask questions.")

        except Exception as e:
            st.error(friendly_error_message(e))
            with st.expander("Technical details (for debugging)"):
                st.code(str(e))

if st.session_state.metadata:
    meta = st.session_state.metadata
    minutes, seconds = divmod(meta["duration_seconds"], 60)
    st.caption(f" **{meta['title']}** by {meta['channel']} · {minutes}m {seconds}s")

if st.session_state.summary:
    st.subheader("Summary")
    st.markdown(st.session_state.summary)

if st.session_state.chunks is not None:
    st.subheader("Ask a question about the video")

    for role, message in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(message)

    question = st.chat_input("Type your question here...")
    if question:
        st.session_state.chat_history.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = answer_question(question, st.session_state.chunks, st.session_state.embeddings)
                    if result["low_confidence"]:
                        st.warning("This video may not contain a strong answer to that question — treat this with caution.")
                    st.markdown(result["answer"])
                    st.session_state.chat_history.append(("assistant", result["answer"]))
                except Exception as e:
                    error_msg = friendly_error_message(e)
                    st.error(error_msg)
                    st.session_state.chat_history.append(("assistant", f" {error_msg}"))