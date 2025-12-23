import hashlib
import json
import os

from blackbox.pipeline import (
    chat_over_transcript,
    ingest_path,
    run_export,
    run_index,
    run_summarize,
    run_transcribe,
)
from blackbox.storage import Storage


FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
GOLDEN = os.path.join(FIXTURES, "golden")
SAMPLE_AUDIO = os.path.join(FIXTURES, "sample.wav")


def _recording_id_for_sample() -> str:
    with open(SAMPLE_AUDIO, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return f"rec_{sha[:12]}"


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_created_at(payload):
    if isinstance(payload, dict) and "created_at" in payload:
        payload = dict(payload)
        payload["created_at"] = "FIXED"
    return payload


def test_end_to_end_smoke(tmp_path, monkeypatch):
    recording_id = _recording_id_for_sample()

    config = {
        "asr": {
            "model": "small.en",
            "device": "cuda",
            "compute_type": "float16",
            "beam_size": 1,
            "best_of": 1,
            "temperature": 0.0,
            "cpu_threads": 2,
            "num_workers": 1,
            "chunk_seconds": 45,
            "chunk_overlap_seconds": 3,
            "vad": {
                "enabled": True,
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 500,
            },
        },
        "llm": {
            "backend": "llamacpp",
            "model": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "base_url": "http://localhost:8080",
            "n_ctx": 4096,
            "temperature": 0.2,
            "max_tokens": 512,
            "timeout": 5,
            "prompt_version": "v1",
        },
        "chat": {"top_k": 8, "max_chunks_tokens": 1500, "citation_format": "[mm:ss–mm:ss]"},
        "chunking": {"strategy": "seconds", "max_seconds": 45},
    }

    golden_transcript = _load_json(os.path.join(GOLDEN, "transcripts", f"{recording_id}.json"))
    golden_summary = _load_json(os.path.join(GOLDEN, "summaries", f"{recording_id}.json"))
    golden_index = _load_json(os.path.join(GOLDEN, "index", recording_id, "index.json"))

    def fake_transcribe(_path, _config):
        return {
            "segments": golden_transcript["segments"],
            "language": "en",
            "duration": 4.5,
            "model": "small.en",
            "device": "cuda",
            "compute_type": "float16",
        }

    def fake_generate(self, prompt, _system=None):
        if "action_items" in prompt:
            return golden_summary["summary"]
        return {
            "answer": "This is a test response.",
            "evidence": [{"citation": "[00:00–00:02]", "quote": "Hello world from Blackbox."}],
        }

    monkeypatch.setattr("blackbox.asr.transcribe", fake_transcribe)
    monkeypatch.setattr("blackbox.llm.LLMClient.generate", fake_generate)

    storage = Storage(str(tmp_path))
    ids = ingest_path(storage, SAMPLE_AUDIO)
    assert recording_id in ids

    transcript_path = run_transcribe(storage, config, recording_id)
    summary_path = run_summarize(storage, config, recording_id)
    index_path = run_index(storage, config, recording_id)
    chat_response = chat_over_transcript(storage, config, recording_id, "What is this about?")
    export_paths = run_export(storage, recording_id)

    transcript = _normalize_created_at(_load_json(transcript_path))
    summary = _normalize_created_at(_load_json(summary_path))
    index_payload = _normalize_created_at(_load_json(index_path))

    assert transcript == _normalize_created_at(golden_transcript)
    assert summary == _normalize_created_at(golden_summary)
    assert index_payload == _normalize_created_at(golden_index)

    assert "answer" in chat_response
    assert chat_response["evidence"][0]["citation"].startswith("[")

    with open(os.path.join(GOLDEN, "exports", recording_id, f"{recording_id}.md"), "r", encoding="utf-8") as f:
        golden_md = f.read()
    with open(export_paths["markdown"], "r", encoding="utf-8") as f:
        assert f.read() == golden_md

    with open(os.path.join(GOLDEN, "exports", recording_id, f"{recording_id}.vtt"), "r", encoding="utf-8") as f:
        golden_vtt = f.read()
    with open(export_paths["vtt"], "r", encoding="utf-8") as f:
        assert f.read() == golden_vtt

    with open(os.path.join(GOLDEN, "exports", recording_id, f"{recording_id}.srt"), "r", encoding="utf-8") as f:
        golden_srt = f.read()
    with open(export_paths["srt"], "r", encoding="utf-8") as f:
        assert f.read() == golden_srt
