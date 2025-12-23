import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional

from . import asr
from .chunking import chunk_by_seconds
from .export import export_markdown, export_srt, export_vtt
from .llm import LLMClient, build_prompt
from .prompts import CHAT_INSTRUCTIONS, CHAT_SYSTEM, SUMMARY_INSTRUCTIONS, SUMMARY_SYSTEM
from .retrieval import build_bm25, score_bm25, tokenize
from .storage import Storage
from .utils import (
    ensure_dir,
    encode_details,
    fingerprint,
    format_citation,
    get_logger,
    maybe_vram_tracker,
    sanitize_text,
    sha256_file,
    utc_now,
)


logger = get_logger()


def ingest_path(storage: Storage, path: str) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    recordings_dir = os.path.join(storage.data_dir, "recordings")
    ensure_dir(recordings_dir)

    recording_ids: List[str] = []
    files: List[str] = []
    if os.path.isdir(path):
        for root, _, filenames in os.walk(path):
            for name in filenames:
                files.append(os.path.join(root, name))
    else:
        files.append(path)

    for file_path in files:
        start_time = time.monotonic()
        file_hash = sha256_file(file_path)
        recording_id = f"rec_{file_hash[:12]}"
        target_dir = os.path.join(recordings_dir, recording_id)
        ensure_dir(target_dir)
        target_path = os.path.join(target_dir, os.path.basename(file_path))
        if not os.path.exists(target_path):
            shutil.copy2(file_path, target_path)

        storage.add_recording(
            {
                "id": recording_id,
                "source_path": os.path.abspath(file_path),
                "stored_path": os.path.abspath(target_path),
                "sha256": file_hash,
                "added_at": utc_now(),
            }
        )
        elapsed = time.monotonic() - start_time
        storage.record_stage(
            recording_id,
            "ingest",
            "done",
            target_path,
            fingerprint({"stage": "ingest", "sha256": file_hash}),
            message="ingest complete",
            duration_seconds=elapsed,
            details=encode_details({"source": os.path.abspath(file_path)}),
        )
        logger.info("Ingested %s in %.2fs", recording_id, elapsed)
        recording_ids.append(recording_id)

    return recording_ids


def _load_transcript(transcript_path: str) -> Dict[str, Any]:
    with open(transcript_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_transcribe(storage: Storage, config: Dict[str, Any], recording_id: str) -> str:
    recording = storage.get_recording(recording_id)
    if not recording:
        raise ValueError(f"Recording not found: {recording_id}")

    transcript_dir = os.path.join(storage.artifacts_dir, "transcripts")
    ensure_dir(transcript_dir)
    transcript_path = os.path.join(transcript_dir, f"{recording_id}.json")

    fingerprint_payload = {
        "stage": "transcribe",
        "model": config["asr"].get("model", "small"),
        "device": config["asr"].get("device", "cuda"),
        "compute_type": config["asr"].get("compute_type", "float16"),
        "beam_size": config["asr"].get("beam_size", 1),
        "chunk_seconds": config["asr"].get("chunk_seconds", 0),
        "chunk_overlap_seconds": config["asr"].get("chunk_overlap_seconds", 0),
        "vad": config["asr"].get("vad", {}),
    }
    stage_fingerprint = fingerprint(fingerprint_payload)

    if storage.stage_is_done(recording_id, "transcribe", stage_fingerprint, transcript_path):
        logger.info("Skipping transcription for %s (fingerprint match)", recording_id)
        return transcript_path

    logger.info(
        "Transcribing %s (model=%s, device=%s, compute_type=%s)",
        recording_id,
        config["asr"].get("model", "small"),
        config["asr"].get("device", "cuda"),
        config["asr"].get("compute_type", "float16"),
    )
    tracker = maybe_vram_tracker()
    start_time = time.monotonic()
    if tracker:
        with tracker:
            result = asr.transcribe(recording["stored_path"], config)
    else:
        result = asr.transcribe(recording["stored_path"], config)
    elapsed = time.monotonic() - start_time
    vram_peak = tracker.peak_mb if tracker else None
    payload = {
        "recording_id": recording_id,
        "created_at": utc_now(),
        "segments": result["segments"],
        "metadata": {
            "language": result.get("language"),
            "duration": result.get("duration"),
            "model": result.get("model"),
            "device": result.get("device"),
            "compute_type": result.get("compute_type"),
        },
    }

    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    details = {
        "device": result.get("device"),
        "model": result.get("model"),
        "compute_type": result.get("compute_type"),
    }
    if vram_peak is not None:
        details["vram_peak_mb"] = round(vram_peak, 1)

    storage.record_stage(
        recording_id,
        "transcribe",
        "done",
        transcript_path,
        stage_fingerprint,
        message="transcription complete",
        duration_seconds=elapsed,
        details=encode_details(details),
    )
    logger.info("Transcription done in %.2fs", elapsed)
    return transcript_path


def run_summarize(storage: Storage, config: Dict[str, Any], recording_id: str) -> str:
    transcript_path = os.path.join(storage.artifacts_dir, "transcripts", f"{recording_id}.json")
    if not os.path.exists(transcript_path):
        raise FileNotFoundError("Transcript not found; run transcribe first.")

    summary_dir = os.path.join(storage.artifacts_dir, "summaries")
    ensure_dir(summary_dir)
    summary_path = os.path.join(summary_dir, f"{recording_id}.json")

    fingerprint_payload = {
        "stage": "summarize",
        "backend": config["llm"]["backend"],
        "model": config["llm"]["model"],
        "n_ctx": config["llm"].get("n_ctx", 4096),
        "temperature": config["llm"].get("temperature", 0.2),
        "prompt_version": config["llm"].get("prompt_version", "v1"),
    }
    stage_fingerprint = fingerprint(fingerprint_payload)

    if storage.stage_is_done(recording_id, "summarize", stage_fingerprint, summary_path):
        logger.info("Skipping summary for %s (fingerprint match)", recording_id)
        return summary_path

    transcript = _load_transcript(transcript_path)
    segments = transcript["segments"]
    transcript_text = "\n".join(
        f"[{seg['start']:.2f}-{seg['end']:.2f}] {sanitize_text(seg['text'])}" for seg in segments
    )

    client = LLMClient(config)
    logger.info(
        "Summarizing %s (backend=%s, model=%s)",
        recording_id,
        config["llm"].get("backend"),
        config["llm"].get("model"),
    )
    tracker = maybe_vram_tracker()
    start_time = time.monotonic()
    prompt = build_prompt(SUMMARY_INSTRUCTIONS, transcript_text)
    if tracker:
        with tracker:
            summary = client.generate(prompt, SUMMARY_SYSTEM)
    else:
        summary = client.generate(prompt, SUMMARY_SYSTEM)
    elapsed = time.monotonic() - start_time
    vram_peak = tracker.peak_mb if tracker else None

    payload = {
        "recording_id": recording_id,
        "created_at": utc_now(),
        "summary": summary,
        "metadata": fingerprint_payload,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    details = {
        "backend": config["llm"].get("backend"),
        "model": config["llm"].get("model"),
    }
    if vram_peak is not None:
        details["vram_peak_mb"] = round(vram_peak, 1)

    storage.record_stage(
        recording_id,
        "summarize",
        "done",
        summary_path,
        stage_fingerprint,
        message="summary complete",
        duration_seconds=elapsed,
        details=encode_details(details),
    )
    logger.info("Summary done in %.2fs", elapsed)
    return summary_path


def run_index(storage: Storage, config: Dict[str, Any], recording_id: str) -> str:
    transcript_path = os.path.join(storage.artifacts_dir, "transcripts", f"{recording_id}.json")
    if not os.path.exists(transcript_path):
        raise FileNotFoundError("Transcript not found; run transcribe first.")

    index_dir = os.path.join(storage.artifacts_dir, "index", recording_id)
    ensure_dir(index_dir)
    index_path = os.path.join(index_dir, "index.json")

    chunk_cfg = config["chunking"]
    fingerprint_payload = {
        "stage": "index",
        "chunk_seconds": chunk_cfg.get("max_seconds", 45),
        "strategy": chunk_cfg.get("strategy", "seconds"),
    }
    stage_fingerprint = fingerprint(fingerprint_payload)

    if storage.stage_is_done(recording_id, "index", stage_fingerprint, index_path):
        logger.info("Skipping index for %s (fingerprint match)", recording_id)
        return index_path

    start_time = time.monotonic()
    transcript = _load_transcript(transcript_path)
    segments = transcript["segments"]
    chunks = chunk_by_seconds(segments, chunk_cfg.get("max_seconds", 45))
    index = build_bm25(chunks)
    elapsed = time.monotonic() - start_time

    payload = {
        "recording_id": recording_id,
        "created_at": utc_now(),
        "chunks": chunks,
        "index": {
            "idf": index["idf"],
            "avg_doc_len": index["avg_doc_len"],
            "k1": index["k1"],
            "b": index["b"],
        },
    }

    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    storage.record_stage(
        recording_id,
        "index",
        "done",
        index_path,
        stage_fingerprint,
        message="index complete",
        duration_seconds=elapsed,
        details=encode_details({"chunks": len(chunks)}),
    )
    logger.info("Index built in %.2fs", elapsed)
    return index_path


def chat_over_transcript(
    storage: Storage,
    config: Dict[str, Any],
    recording_id: str,
    question: str,
) -> Dict[str, Any]:
    index_path = os.path.join(storage.artifacts_dir, "index", recording_id, "index.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError("Index not found; run index first.")

    with open(index_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    chunks = payload["chunks"]
    index = {
        "corpus": [tokenize(chunk["text"]) for chunk in chunks],
        "idf": payload["index"]["idf"],
        "avg_doc_len": payload["index"]["avg_doc_len"],
        "k1": payload["index"]["k1"],
        "b": payload["index"]["b"],
    }

    top_k = config["chat"].get("top_k", 4)
    scored = score_bm25(question, chunks, index)[:top_k]
    context_lines = []
    for _, chunk in scored:
        citation = format_citation(chunk["start"], chunk["end"])
        context_lines.append(f"{citation} {chunk['text']}")
    context = "\n".join(context_lines)

    client = LLMClient(config)
    prompt = build_prompt(CHAT_INSTRUCTIONS, context + f"\n\nQUESTION: {question}")
    response = client.generate(prompt, CHAT_SYSTEM)

    return response


def run_export(storage: Storage, recording_id: str, title: Optional[str] = None) -> Dict[str, str]:
    transcript_path = os.path.join(storage.artifacts_dir, "transcripts", f"{recording_id}.json")
    if not os.path.exists(transcript_path):
        raise FileNotFoundError("Transcript not found; run transcribe first.")

    export_dir = os.path.join(storage.artifacts_dir, "exports", recording_id)
    ensure_dir(export_dir)

    transcript = _load_transcript(transcript_path)
    segments = transcript["segments"]

    if not title:
        title = recording_id

    md_path = os.path.join(export_dir, f"{recording_id}.md")
    vtt_path = os.path.join(export_dir, f"{recording_id}.vtt")
    srt_path = os.path.join(export_dir, f"{recording_id}.srt")

    start_time = time.monotonic()
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(export_markdown(segments, title))
    with open(vtt_path, "w", encoding="utf-8") as f:
        f.write(export_vtt(segments))
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(export_srt(segments))
    elapsed = time.monotonic() - start_time

    storage.record_stage(
        recording_id,
        "export",
        "done",
        export_dir,
        fingerprint({"stage": "export", "version": "v1"}),
        message="export complete",
        duration_seconds=elapsed,
        details=encode_details({"formats": ["md", "vtt", "srt"]}),
    )
    logger.info("Export done in %.2fs", elapsed)

    return {"markdown": md_path, "vtt": vtt_path, "srt": srt_path}
