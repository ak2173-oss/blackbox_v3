import argparse
import importlib.metadata
import json
import os
import subprocess

from .config import load_config
from .pipeline import (
    chat_over_transcript,
    ingest_path,
    run_export,
    run_index,
    run_summarize,
    run_transcribe,
)
from .storage import Storage
from .utils import get_logger


logger = get_logger()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="blackbox")
    parser.add_argument("--root", default=os.getcwd(), help="Repo root (default: cwd)")
    parser.add_argument("--config", default="", help="Path to config YAML")

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest audio file or folder")
    ingest.add_argument("path", help="Path to audio file or folder")

    transcribe = subparsers.add_parser("transcribe", help="Transcribe recordings")
    transcribe.add_argument("recording_id", nargs="?", help="Recording ID")
    transcribe.add_argument("--all", action="store_true", help="Transcribe all recordings")

    summarize = subparsers.add_parser("summarize", help="Summarize recordings")
    summarize.add_argument("recording_id", nargs="?", help="Recording ID")
    summarize.add_argument("--all", action="store_true", help="Summarize all recordings")

    index = subparsers.add_parser("index", help="Index recordings for retrieval")
    index.add_argument("recording_id", nargs="?", help="Recording ID")
    index.add_argument("--all", action="store_true", help="Index all recordings")

    chat = subparsers.add_parser("chat", help="Chat over transcript")
    chat.add_argument("recording_id", help="Recording ID")

    ask = subparsers.add_parser("ask", help="Ask a single question")
    ask.add_argument("recording_id", help="Recording ID")
    ask.add_argument("question", help="Question to ask")

    export = subparsers.add_parser("export", help="Export transcript formats")
    export.add_argument("recording_id", nargs="?", help="Recording ID")
    export.add_argument("--all", action="store_true", help="Export all recordings")

    bench = subparsers.add_parser("bench", help="Show stage timings")
    bench.add_argument("recording_id", nargs="?", help="Recording ID")
    bench.add_argument("--all", action="store_true", help="Show timings for all recordings")

    doctor = subparsers.add_parser("doctor", help="Show GPU/runtime readiness")

    return parser.parse_args()


def _resolve_ids(storage: Storage, recording_id: str, use_all: bool) -> list:
    if use_all:
        return list(storage.list_recordings().keys())
    if not recording_id:
        raise ValueError("Recording ID required unless --all is set")
    return [recording_id]


def main() -> int:
    args = _parse_args()
    storage = Storage(args.root)
    config = load_config(args.root, args.config)

    if args.command == "ingest":
        ids = ingest_path(storage, args.path)
        for rec_id in ids:
            print(rec_id)
        return 0

    if args.command == "transcribe":
        for rec_id in _resolve_ids(storage, args.recording_id, args.all):
            run_transcribe(storage, config, rec_id)
        return 0

    if args.command == "summarize":
        for rec_id in _resolve_ids(storage, args.recording_id, args.all):
            run_summarize(storage, config, rec_id)
        return 0

    if args.command == "index":
        for rec_id in _resolve_ids(storage, args.recording_id, args.all):
            run_index(storage, config, rec_id)
        return 0

    if args.command == "chat":
        rec_id = args.recording_id
        print("Enter questions. Type 'exit' to quit.")
        while True:
            try:
                question = input("> ").strip()
            except EOFError:
                break
            if question.lower() in {"exit", "quit"}:
                break
            response = chat_over_transcript(storage, config, rec_id, question)
            answer = response.get("answer", "")
            evidence = response.get("evidence", [])
            print(f"Answer: {answer}")
            if evidence:
                print("Evidence:")
                for item in evidence:
                    citation = item.get("citation", "")
                    quote = item.get("quote", "")
                    print(f"- {citation} {quote}")
        return 0

    if args.command == "ask":
        response = chat_over_transcript(storage, config, args.recording_id, args.question)
        answer = response.get("answer", "")
        evidence = response.get("evidence", [])
        print(f"Answer: {answer}")
        if evidence:
            print("Evidence:")
            for item in evidence:
                citation = item.get("citation", "")
                quote = item.get("quote", "")
                print(f"- {citation} {quote}")
        return 0

    if args.command == "export":
        for rec_id in _resolve_ids(storage, args.recording_id, args.all):
            paths = run_export(storage, rec_id)
            for key, path in paths.items():
                print(f"{rec_id} {key}: {path}")
        return 0

    if args.command == "bench":
        ids = _resolve_ids(storage, args.recording_id, args.all)
        vram_available = True
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total_mb = info.total / (1024 * 1024)
            pynvml.nvmlShutdown()
        except Exception:
            vram_available = False
            total_mb = None

        for rec_id in ids:
            runs = storage.list_stage_runs(rec_id)
            print(f"{rec_id}:")
            for stage in ["ingest", "transcribe", "summarize", "index", "export"]:
                entry = runs.get(stage)
                if not entry:
                    print(f"  {stage}: n/a")
                    continue
                duration = entry.get("duration_seconds")
                details = entry.get("details")
                vram_peak = None
                if details:
                    try:
                        parsed = json.loads(details)
                        vram_peak = parsed.get("vram_peak_mb")
                    except json.JSONDecodeError:
                        pass
                if duration is None:
                    print(f"  {stage}: done")
                else:
                    if vram_peak is not None:
                        print(f"  {stage}: {duration:.2f}s (vram_peak={vram_peak:.1f} MB)")
                    else:
                        print(f"  {stage}: {duration:.2f}s")
            if not vram_available:
                print("  VRAM stats unavailable")
            else:
                print(f"  GPU total VRAM: {total_mb:.0f} MB")
        return 0

    if args.command == "doctor":
        print("== Blackbox Doctor ==")
        try:
            result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
            if result.returncode == 0:
                print("-- nvidia-smi --")
                print(result.stdout.strip())
            else:
                print("nvidia-smi: not available")
        except FileNotFoundError:
            print("nvidia-smi: not found")

        def _pkg_version(name: str) -> str:
            try:
                return importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                return "not installed"

        print("-- Python packages --")
        print(f"torch: {_pkg_version('torch')}")
        print(f"ctranslate2: {_pkg_version('ctranslate2')}")
        print(f"faster-whisper: {_pkg_version('faster-whisper')}")

        try:
            import ctranslate2

            cuda_count = ctranslate2.get_cuda_device_count()
            print(f"ctranslate2 CUDA devices: {cuda_count}")
        except Exception as exc:
            print(f"ctranslate2 CUDA devices: error ({exc})")

        try:
            import pynvml  # noqa: F401

            print("pynvml: available")
        except Exception:
            print("pynvml: not installed")

        print("-- Config --")
        print(json.dumps(config.get("asr", {}), indent=2))
        print(json.dumps(config.get("llm", {}), indent=2))
        return 0

    logger.error("Unknown command")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
