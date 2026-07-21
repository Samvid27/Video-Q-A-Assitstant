import os
from cerebras.cloud.sdk import Cerebras
from dotenv import load_dotenv

load_dotenv()

client = Cerebras(api_key=os.environ.get("CEREBRAS_API_KEY"))
MODEL = "gpt-oss-120b"


def summarize_transcript(transcript_text: str) -> str:
    """Takes the full transcript text and returns a summary."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that summarizes lecture/video transcripts. "
                    "Summarize accurately based only on the given text. Do not add information "
                    "that isn't in the transcript. Structure the summary with a short overview "
                    "paragraph, followed by 3-6 key points as bullet points."
                )
            },
            {
                "role": "user",
                "content": f"Summarize this transcript:\n\n{transcript_text}"
            }
        ],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    import json
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    TRANSCRIPTS_DIR = PROJECT_ROOT / "transcripts"

    files = list(TRANSCRIPTS_DIR.glob("*.json"))
    if not files:
        print("No cached transcripts found. Run audio_pipeline.py first.")
    else:
        latest_file = max(files, key=lambda f: f.stat().st_mtime)
        with open(latest_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"Summarizing: {latest_file.name}\n")
        summary = summarize_transcript(data["full_text"])
        print("--- SUMMARY ---\n")
        print(summary)