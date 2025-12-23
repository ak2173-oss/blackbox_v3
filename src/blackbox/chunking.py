from typing import Any, Dict, List

from .utils import sanitize_text


def chunk_by_seconds(segments: List[Dict[str, Any]], max_seconds: float) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}

    for seg in segments:
        if not current:
            current = {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
            continue

        if seg["end"] - current["start"] <= max_seconds:
            current["end"] = seg["end"]
            current["text"] = f"{current['text']} {seg['text']}"
        else:
            current["text"] = sanitize_text(current["text"])
            chunks.append(current)
            current = {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }

    if current:
        current["text"] = sanitize_text(current["text"])
        chunks.append(current)

    return chunks
