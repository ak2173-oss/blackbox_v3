import inspect
import os
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Tuple

from faster_whisper import WhisperModel

from .utils import get_logger


logger = get_logger()


def detect_device(preferred: str) -> Dict[str, str]:
    device = "cpu"
    compute_type = "int8"
    allow_fallback = os.getenv("BLACKBOX_ALLOW_CPU_FALLBACK") == "1"

    if preferred == "cuda":
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
                compute_type = "float16"
            else:
                if allow_fallback:
                    logger.warning("CUDA requested but not available; falling back to CPU.")
                else:
                    raise RuntimeError(
                        "CUDA requested but not available. "
                        "Set BLACKBOX_ALLOW_CPU_FALLBACK=1 to allow CPU fallback."
                    )
        except Exception as exc:
            if allow_fallback:
                logger.warning(
                    "CUDA detection failed; falling back to CPU. Error: %s",
                    exc,
                )
            else:
                raise RuntimeError(
                    "CUDA detection failed. Possible causes: missing NVIDIA driver, "
                    "no GPU exposed, or incompatible ctranslate2 build. "
                    "Set BLACKBOX_ALLOW_CPU_FALLBACK=1 to allow CPU fallback."
                ) from exc
    return {"device": device, "compute_type": compute_type}


def transcribe(
    audio_path: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    asr_cfg = config["asr"]
    device_pref = asr_cfg.get("device", "cuda")
    device_info = detect_device(device_pref)

    device = device_info["device"]
    compute_type = asr_cfg.get("compute_type", device_info["compute_type"])
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    if device == "cpu":
        logger.warning("ASR running on CPU. Consider enabling CUDA for faster transcription.")

    model_name = asr_cfg.get("model", "small")
    cpu_threads = asr_cfg.get("cpu_threads", os.cpu_count())
    num_workers = asr_cfg.get("num_workers", 4)

    logger.info(
        "Loading Whisper model %s (device=%s, compute_type=%s)",
        model_name,
        device,
        compute_type,
    )

    allow_fallback = os.getenv("BLACKBOX_ALLOW_CPU_FALLBACK") == "1"
    try:
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )
    except Exception as exc:
        if not allow_fallback or device != "cuda":
            raise RuntimeError(
                "Failed to initialize Whisper model on CUDA. Possible causes: "
                "missing NVIDIA driver, no GPU exposed, or incompatible ctranslate2 build. "
                "Set BLACKBOX_ALLOW_CPU_FALLBACK=1 to allow CPU fallback."
            ) from exc
        logger.warning("ASR model init failed on %s: %s. Falling back to CPU.", device, exc)
        device = "cpu"
        compute_type = "int8"
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )

    vad_cfg = asr_cfg.get("vad", {})
    chunk_seconds = asr_cfg.get("chunk_seconds", 0)
    overlap_seconds = asr_cfg.get("chunk_overlap_seconds", 2)
    if chunk_seconds and overlap_seconds >= chunk_seconds:
        overlap_seconds = max(1, chunk_seconds // 4)

    start_time = time.monotonic()
    segments, info = _transcribe_with_chunking(
        model,
        audio_path,
        chunk_seconds,
        overlap_seconds,
        _filter_transcribe_kwargs(
            model,
            {
            "beam_size": asr_cfg.get("beam_size", 1),
            "best_of": asr_cfg.get("best_of", 1),
            "temperature": asr_cfg.get("temperature", 0.0),
            "batch_size": asr_cfg.get("batch_size", 16),
            "vad_filter": vad_cfg.get("enabled", True),
            "vad_parameters": {
                "threshold": vad_cfg.get("threshold", 0.5),
                "min_speech_duration_ms": vad_cfg.get("min_speech_duration_ms", 250),
                "min_silence_duration_ms": vad_cfg.get("min_silence_duration_ms", 500),
            },
            },
        ),
    )
    elapsed = time.monotonic() - start_time
    duration = getattr(info, "duration", None)
    if duration and duration > 0:
        rtf = elapsed / duration
        logger.info("ASR finished in %.1fs (RTF %.2f)", elapsed, rtf)
    else:
        logger.info("ASR finished in %.1fs", elapsed)

    results: List[Dict[str, Any]] = []
    for segment in segments:
        results.append(
            {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip(),
            }
        )

    return {
        "segments": results,
        "language": getattr(info, "language", None),
        "duration": getattr(info, "duration", None),
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
    }


def _transcribe_with_chunking(
    model: WhisperModel,
    audio_path: str,
    chunk_seconds: float,
    overlap_seconds: float,
    transcribe_kwargs: Dict[str, Any],
) -> Tuple[List[Any], Any]:
    if not chunk_seconds or chunk_seconds <= 0:
        segments, info = model.transcribe(audio_path, **transcribe_kwargs)
        return list(segments), info

    duration = _probe_duration(audio_path)
    if duration <= chunk_seconds:
        segments, info = model.transcribe(audio_path, **transcribe_kwargs)
        return list(segments), info

    logger.info(
        "Chunking audio for ASR: %.1fs chunks with %.1fs overlap (duration %.1fs)",
        chunk_seconds,
        overlap_seconds,
        duration,
    )
    step = max(1.0, chunk_seconds - overlap_seconds)
    all_segments: List[Any] = []
    info = None
    with tempfile.TemporaryDirectory() as tmp_dir:
        current = 0.0
        chunk_index = 0
        while current < duration:
            chunk_path = os.path.join(tmp_dir, f"chunk_{chunk_index}.wav")
            _extract_chunk(audio_path, chunk_path, current, chunk_seconds)
            chunk_segments, info = model.transcribe(chunk_path, **transcribe_kwargs)
            for seg in chunk_segments:
                seg.start += current
                seg.end += current
                all_segments.append(seg)
            current += step
            chunk_index += 1

    all_segments.sort(key=lambda seg: seg.start)
    return _dedupe_segments(all_segments), info


def _filter_transcribe_kwargs(model: WhisperModel, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        params = inspect.signature(model.transcribe).parameters
    except Exception:
        return kwargs
    return {key: value for key, value in kwargs.items() if key in params}


def _probe_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        return float(result.stdout.strip())
    except ValueError:
        logger.warning("ffprobe failed to read duration; falling back to no chunking.")
        return 0.0


def _extract_chunk(source_path: str, target_path: str, start: float, duration: float) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start}",
        "-t",
        f"{duration}",
        "-i",
        source_path,
        "-ar",
        "16000",
        "-ac",
        "1",
        target_path,
    ]
    subprocess.run(cmd, capture_output=True, check=False)


def _dedupe_segments(segments: List[Any]) -> List[Any]:
    deduped: List[Any] = []
    last_end = -1.0
    last_text = ""
    for seg in segments:
        if seg.start < last_end and seg.text.strip() == last_text:
            continue
        deduped.append(seg)
        last_end = seg.end
        last_text = seg.text.strip()
    return deduped
