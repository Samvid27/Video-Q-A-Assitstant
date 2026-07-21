import os
import json
from pathlib import Path

import numpy as np
import streamlit as st
from cerebras.cloud.sdk import Cerebras
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

client = Cerebras(api_key=os.environ.get("CEREBRAS_API_KEY"))
QA_MODEL = "gpt-oss-120b"


@st.cache_resource
def get_embedding_model():
    """Loads the embedding model once per app session, not on every call."""
    from sentence_transformers import SentenceTransformer
    print("Loading embedding model...")
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def chunk_transcript(full_text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Splits transcript text into overlapping chunks (measured in characters)."""
    chunks = []
    start = 0
    text_length = len(full_text)

    while start < text_length:
        end = start + chunk_size
        chunk = full_text[start:end]
        chunks.append(chunk.strip())
        start += (chunk_size - overlap)

    return [c for c in chunks if c]


def embed_chunks(chunks: list[str]):
    """Converts a list of text chunks into embedding vectors."""
    model = get_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=True)
    return embeddings


def find_relevant_chunks(question: str, chunks: list[str], chunk_embeddings, top_k: int = 4):
    """Finds the top_k most relevant chunks to a question, with similarity scores."""
    model = get_embedding_model()
    question_embedding = model.encode([question])[0]

    similarities = np.dot(chunk_embeddings, question_embedding) / (
        np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(question_embedding)
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_chunks = [chunks[i] for i in top_indices]
    top_scores = [float(similarities[i]) for i in top_indices]

    return top_chunks, top_scores


def answer_question(question: str, chunks: list[str], chunk_embeddings, low_confidence_threshold: float = 0.3) -> dict:
    """Full Q&A flow: retrieve relevant chunks, ask Cerebras, return answer + confidence."""
    relevant_chunks, scores = find_relevant_chunks(question, chunks, chunk_embeddings)
    best_score = max(scores)
    is_low_confidence = best_score < low_confidence_threshold

    context = "\n\n---\n\n".join(relevant_chunks)

    response = client.chat.completions.create(
        model=QA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant answering questions about a video transcript. "
                    "Only use the provided transcript excerpts to answer. If the answer isn't in "
                    "the excerpts, say you don't have enough information from the video to answer that."
                )
            },
            {
                "role": "user",
                "content": f"Transcript excerpts:\n\n{context}\n\nQuestion: {question}"
            }
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "best_similarity": best_score,
        "low_confidence": is_low_confidence
    }


if __name__ == "__main__":
    TRANSCRIPTS_DIR = PROJECT_ROOT / "transcripts"
    files = list(TRANSCRIPTS_DIR.glob("*.json"))
    latest_file = max(files, key=lambda f: f.stat().st_mtime)

    with open(latest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded transcript: {latest_file.name}")

    chunks = chunk_transcript(data["full_text"])
    print(f"Split into {len(chunks)} chunks. Embedding...")
    embeddings = embed_chunks(chunks)
    print("Ready. Ask questions about the video (type 'quit' to stop).\n")

    while True:
        question = input("Your question: ")
        if question.lower() == "quit":
            break
        result = answer_question(question, chunks, embeddings)
        if result["low_confidence"]:
            print("(Low confidence — this video may not contain a strong answer)")
        print(f"\nAnswer: {result['answer']}\n")