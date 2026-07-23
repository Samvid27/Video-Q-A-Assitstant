import os
import re
import json
import time
from pathlib import Path

import streamlit as st
import requests
import yt_dlp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
TRANSCRIPTS_DIR = PROJECT_ROOT / "transcripts"


@st.cache_resource
def get_whisper_model():
    """Loads the Whisper model once per app session, not on every call."""
    from faster_whisper import WhisperModel
    print("Loading Whisper model...")
    return WhisperModel("base", device="cpu", compute_type="int8")


def build_ydl_opts(extra_opts: dict, use_cookies: bool = False) -> dict:
    """Builds yt-dlp options, optionally adding cookies if a cookies.txt file exists."""
    opts = {
        **extra_opts,
        "noplaylist": True,
        "quiet": True,
        "retries": 10,
        "fragment_retries": 10,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }
    if use_cookies:
        cookies_path = PROJECT_ROOT / "cookies.txt"
        if cookies_path.exists():
            opts["cookiefile"] = str(cookies_path)
    return opts


def get_video_metadata(url: str) -> dict:
    """Fetches title, channel, and duration without downloading the video."""
    try:
        ydl_opts = build_ydl_opts({}, use_cookies=False)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as e:
        if "sign in" in str(e).lower() or "not a bot" in str(e).lower():
            print("Blocked without cookies, retrying with cookies.txt...")
            ydl_opts = build_ydl_opts({}, use_cookies=True)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        else:
            raise

    return {
        "video_id": info["id"],
        "title": info.get("title", "Unknown title"),
        "channel": info.get("uploader", "Unknown channel"),
        "duration_seconds": info.get("duration", 0),
    }


def download_audio(url: str, video_id: str) -> str:
    """Downloads only the audio track of a YouTube video, no re-encoding."""
    existing = list(DOWNLOADS_DIR.glob(f"{video_id}.*"))
    if existing:
        print("Audio already downloaded, skipping download.")
        return str(existing[0])

    base_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(DOWNLOADS_DIR / f"{video_id}.%(ext)s"),
    }

    try:
        try:
            ydl_opts = build_ydl_opts(base_opts, use_cookies=False)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
        except yt_dlp.utils.DownloadError as e:
            if "sign in" in str(e).lower() or "not a bot" in str(e).lower():
                print("Blocked without cookies, retrying with cookies.txt...")
                ydl_opts = build_ydl_opts(base_opts, use_cookies=True)
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
            else:
                raise
    except Exception:
        for leftover in DOWNLOADS_DIR.glob(f"{video_id}.*"):
            leftover.unlink()
        raise

    return yt_dlp.YoutubeDL(ydl_opts).prepare_filename(info)


def transcribe_audio(audio_path: str, video_id: str, confidence_threshold: float = -1.0) -> dict:
    """
    Runs Whisper on the audio file, or loads a cached transcript if it exists.
    Each segment includes a confidence score so low-quality transcriptions can be flagged.
    """
    cache_path = TRANSCRIPTS_DIR / f"{video_id}.json"

    if cache_path.exists():
        print("Transcript already cached, loading from disk.")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("Transcribing audio... this may take a minute or two on CPU.")
    model = get_whisper_model()

    segments, info = model.transcribe(audio_path, beam_size=5, vad_filter=True)

    full_text = ""
    segment_list = []
    flagged_count = 0

    for segment in segments:
        full_text += segment.text + " "

        is_low_confidence = segment.avg_logprob < confidence_threshold or segment.no_speech_prob > 0.5

        if is_low_confidence:
            flagged_count += 1

        segment_list.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text,
            "avg_logprob": segment.avg_logprob,
            "no_speech_prob": segment.no_speech_prob,
            "low_confidence": is_low_confidence
        })

    if flagged_count > 0:
        print(f"Note: {flagged_count} of {len(segment_list)} segments flagged as low-confidence.")

    result = {
        "language": info.language,
        "full_text": full_text.strip(),
        "segments": segment_list,
        "flagged_segment_count": flagged_count,
        "source": "whisper",
    }

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def parse_vtt(vtt_text: str) -> str:
    """Strips VTT caption formatting down to plain, deduplicated text."""
    lines = vtt_text.splitlines()
    text_lines = []
    for line in lines:
        line = line.strip()
        if not line or line == "WEBVTT" or "-->" in line or line.isdigit():
            continue
        clean = re.sub(r"<[^>]+>", "", line)
        if clean:
            text_lines.append(clean)

    deduped = []
    for line in text_lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return " ".join(deduped)


def get_captions_transcript(url: str) -> dict | None:
    """Fallback: use YouTube's own captions instead of downloading audio, when audio is blocked."""
    try:
        ydl_opts = build_ydl_opts(
            {"writeautomaticsub": True, "subtitleslangs": ["en"], "skip_download": True},
            use_cookies=False,
        )
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception:
        return None

    tracks = (info.get("subtitles") or {}).get("en") or (info.get("automatic_captions") or {}).get("en")
    if not tracks:
        return None

    vtt_track = next((t for t in tracks if t.get("ext") == "vtt"), tracks[0])

    try:
        resp = requests.get(vtt_track["url"], timeout=30)
        resp.raise_for_status()
    except Exception:
        return None

    full_text = parse_vtt(resp.text)
    if not full_text.strip():
        return None

    return {
        "language": "en",
        "full_text": full_text,
        "segments": [],
        "flagged_segment_count": 0,
        "source": "youtube_captions",
    }


def process_video(url: str) -> dict:
    """Full pipeline: URL -> audio -> transcript, plus video metadata."""
    DOWNLOADS_DIR.mkdir(exist_ok=True)
    TRANSCRIPTS_DIR.mkdir(exist_ok=True)

    metadata = get_video_metadata(url)
    video_id = metadata["video_id"]
    cache_path = TRANSCRIPTS_DIR / f"{video_id}.json"

    if cache_path.exists():
        print("Transcript already cached, loading from disk.")
        with open(cache_path, "r", encoding="utf-8") as f:
            transcript = json.load(f)
    else:
        try:
            download_start = time.time()
            audio_path = download_audio(url, video_id)
            print(f"Download took {time.time() - download_start:.1f} seconds")

            transcribe_start = time.time()
            transcript = transcribe_audio(audio_path, video_id)
            print(f"Transcription took {time.time() - transcribe_start:.1f} seconds")

        except Exception as e:
            error_text = str(e).lower()
            if "unable to download video data" in error_text or "403" in error_text:
                print("Audio download blocked, falling back to YouTube's own captions...")
                transcript = get_captions_transcript(url)
                if transcript is None:
                    raise
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(transcript, f, ensure_ascii=False, indent=2)
            else:
                raise

    transcript["metadata"] = metadata
    return transcript


if __name__ == "__main__":
    test_url = input("Paste a YouTube URL to test: ")
    result = process_video(test_url)
    print("\n--- METADATA ---")
    print(result["metadata"])
    print("\n--- TRANSCRIPT ---\n")
    print(result["full_text"][:1000], "...")