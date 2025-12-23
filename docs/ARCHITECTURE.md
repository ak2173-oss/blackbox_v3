# Blackbox V3 Architecture

## Overview
Blackbox is an offline, artifact-first pipeline. Each stage writes deterministic artifacts, records a fingerprint in SQLite, and can be resumed without rerunning completed work.

## Stages
1. Ingest
   - Copies audio into `data/recordings/<id>/`.
   - Records metadata in SQLite.
2. Transcribe
   - GPU-first faster-whisper (CUDA if available, CPU fallback).
   - Optional chunking (30-60s with overlap) for stable latency and VRAM.
   - Writes `artifacts/transcripts/<id>.json`.
3. Summarize
   - Local LLM backend (llama.cpp server default; Ollama optional).
   - llama.cpp is called via OpenAI-compatible `/v1/chat/completions` when available.
   - Writes `artifacts/summaries/<id>.json` with strict JSON content.
4. Index
   - Chunking + BM25 retrieval.
   - Writes `artifacts/index/<id>/index.json`.
5. Chat
   - Retrieves top-k chunks, calls LLM with strict grounding rules.
   - Produces JSON response with citations.
6. Export
   - Markdown + VTT + SRT exports in `artifacts/exports/<id>/`.

## Resumability
- State is stored in `artifacts/state/blackbox.sqlite`.
- Each stage records a fingerprint with config + model settings.
- If the artifact exists and the fingerprint matches, the stage is skipped.

## GPU Strategy
- ASR defaults to CUDA with float16 for 8GB VRAM.
- LLM defaults to llama.cpp server for GPU-guaranteed inference, with Ollama as optional.
- Stages are sequential to avoid VRAM contention.

## Artifact Layout
- `data/recordings/<id>/` (original audio)
- `artifacts/transcripts/<id>.json`
- `artifacts/summaries/<id>.json`
- `artifacts/index/<id>/index.json`
- `artifacts/exports/<id>/` (markdown, vtt, srt)
- `artifacts/state/blackbox.sqlite`
