def friendly_error_message(exception: Exception) -> str:
    """Converts technical exceptions into short, user-facing explanations."""
    error_text = str(exception)
    lower = error_text.lower()

    if "sign in to confirm" in lower or "not a bot" in lower:
        return "YouTube is blocking this request, thinking it's a bot. Try again in a few minutes, or a different video."
    if "cookie" in lower:
        return "There's a problem reading YouTube login cookies used as a fallback for blocked videos."
    if "video is not available" in lower or "video unavailable" in lower:
        return "This video isn't available — it may be private, deleted, or region-restricted."
    if "age" in lower and "sign in" in lower:
        return "This video is age-restricted and needs a signed-in, age-verified account to access."
    if "429" in error_text or "rate limit" in lower:
        return "Too many requests sent recently. Wait a bit before trying again."
    if "unauthorized" in lower or "401" in error_text or "invalid api key" in lower or "authentication" in lower:
        return "There's a problem with your Cerebras API key — double check it's correctly set in your .env file."
    if "more expected" in lower or "bytes read" in lower:
        return "The download was interrupted (connection issue). Try again — it usually works on a retry."

    return f"Something went wrong: {error_text[:200]}"