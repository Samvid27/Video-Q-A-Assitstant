\# Video Q\&A Assistant



An AI assistant that transcribes YouTube videos and lets you ask questions about the content — built entirely with free, open-source tools.



\## What it does

\- Paste a YouTube URL

\- Get an accurate transcript (via local Whisper speech-to-text)

\- Get a concise summary of the video

\- Ask specific questions and get answers grounded in the actual transcript — not hallucinated



\## Why it's interesting

This project chains together multiple AI techniques into one pipeline:

\- \*\*Speech-to-text\*\*: `faster-whisper` running locally on CPU

\- \*\*Retrieval-Augmented Generation (RAG)\*\*: transcript is chunked, embedded, and retrieved by relevance before answering questions — so answers are grounded in what was actually said, not guessed

\- \*\*Confidence-aware design\*\*: both transcription confidence (per-segment) and retrieval confidence (similarity scores) are surfaced to the user instead of hidden, so answers come with an honest sense of reliability



\## Tech stack

\- `yt-dlp` — YouTube audio extraction

\- `faster-whisper` — local speech-to-text

\- `sentence-transformers` — text embeddings for retrieval

\- `Cerebras API` — LLM for summarization and Q\&A (free tier)

\- `Streamlit` — web interface



\## Running it locally

1\. Clone the repo and create a virtual environment

2\. `pip install -r requirements.txt`

3\. Add your Cerebras API key to a `.env` file: `CEREBRAS\_API\_KEY=your\_key\_here`

4\. `streamlit run app.py`



\## Notes

\- Runs entirely on free-tier tools — no paid APIs

\- CPU-only transcription (no GPU required), so processing time scales with video length

