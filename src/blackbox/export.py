from typing import Any, Dict, List

from .utils import format_timestamp, sanitize_text


def export_markdown(segments: List[Dict[str, Any]], title: str) -> str:
    lines = [f"# {title}", ""]
    for seg in segments:
        ts = f"{format_timestamp(seg['start'])}-{format_timestamp(seg['end'])}"
        lines.append(f"- {ts} {sanitize_text(seg['text'])}")
    return "\n".join(lines) + "\n"


def export_vtt(segments: List[Dict[str, Any]]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = _vtt_timestamp(seg["start"])
        end = _vtt_timestamp(seg["end"])
        lines.append(f"{start} --> {end}")
        lines.append(sanitize_text(seg["text"]))
        lines.append("")
    return "\n".join(lines)


def export_srt(segments: List[Dict[str, Any]]) -> str:
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = _srt_timestamp(seg["start"])
        end = _srt_timestamp(seg["end"])
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(sanitize_text(seg["text"]))
        lines.append("")
    return "\n".join(lines)


def _vtt_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ".")


def _srt_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ",")
