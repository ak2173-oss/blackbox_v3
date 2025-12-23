# Quickstart

## Requirements
- Python 3.11+
- CUDA-enabled GPU (optional, but recommended)
- llama.cpp server (default) or Ollama
- ffmpeg + ffprobe (for ASR chunking)

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Configure
Edit `configs/default.yaml` for model names and backends. Defaults target llama.cpp for GPU-backed inference.

## Run llama.cpp server (GPU)
Build llama.cpp with CUDA and run the server in OpenAI-compatible mode:
```bash
./server -m /path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf -c 4096 --host 127.0.0.1 --port 8080 -ngl 999
```
Set `llm.base_url` to `http://localhost:8080` and `llm.backend` to `llamacpp`.
If the server is not running, `blackbox` will exit with an error and instructions to start it.

## Run
```bash
# Ingest audio
blackbox ingest /path/to/audio.wav

# Transcribe
blackbox transcribe rec_<id>

# Summarize
blackbox summarize rec_<id>

# Index
blackbox index rec_<id>

# Chat
blackbox chat rec_<id>

# Export
blackbox export rec_<id>

# Bench
blackbox bench rec_<id>
```

## Notes
- For Ollama, set `llm.backend: ollama` and ensure `ollama serve` is running at `http://localhost:11434`.
- For llama.cpp server, keep `llm.backend: llamacpp` and `llm.base_url` in `configs/default.yaml`.

## Tests
```bash
pytest
```

Or:
```bash
make test
```
