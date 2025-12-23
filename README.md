# Blackbox V3 - Improved Pipeline

Blackbox is an offline, artifact-first voice transcription and analysis pipeline designed for privacy-sensitive and edge-based workflows. It enables a fully local process for recording, transcribing, summarising, and querying audio without using cloud APIs or requiring an internet connection.

Blackbox is inspired by open-source projects such as Meetily, YouLama, AI-Video-Transcriber, Podcast-Transcriber, Pensieve, and AudioSumma, which demonstrate local speech-to-text and summarisation pipelines. While these tools prove the feasibility of offline voice intelligence, most are live-session-first, non-resumable, or shaped like self-hosted SaaS applications rather than durable, device-centric systems.

Blackbox focuses on long-form audio artifacts as first-class objects. Audio files are processed through a checkpointed pipeline that produces persistent transcription and summary artifacts. Each stage of processing is resumable, allowing the system to recover from interruptions, power loss, or crashes without repeating completed work. Transcripts can be reused to regenerate summaries, change models or prompts, or re-export outputs without reprocessing audio.

All inference runs locally using open-source models. Speech-to-text is handled with Whisper-based engines such as faster-whisper or whisper.cpp, while summarisation and question answering are performed using local large language models via Ollama or llama.cpp. Blackbox is designed to run on consumer hardware and to scale down to embedded devices over time.

In addition to transcription and summarisation, Blackbox provides a local chatbot interface that allows users to ask questions about recordings. Answers are generated only from the transcript and are grounded in specific timestamped sections of the audio. If information is not present in the recording, the system is designed to explicitly say so, prioritising trust and auditability over generative convenience.

Blackbox supports batch processing workflows such as folder or SD-card ingestion, structured exports to Markdown, JSON, and subtitle formats, and optional speaker segmentation. The system is intended as a reference implementation and foundation for building offline voice recording devices and secure voice intelligence tools rather than a cloud-connected application or SaaS platform.

## Repository Layout
- `src/`: pipeline modules and CLI
- `configs/`: YAML configuration files
- `data/`: ingested audio storage
- `artifacts/`: deterministic outputs (transcripts, summaries, indexes, exports)
- `docs/`: architecture and quickstart notes
- `tests/`: unit tests
