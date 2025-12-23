import os

import pytest

from blackbox import asr


SAMPLE_AUDIO = os.path.join(os.path.dirname(__file__), "fixtures", "sample.wav")


def test_gpu_smoke():
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            pytest.skip("CUDA device not available")
    except Exception:
        pytest.skip("ctranslate2 not available")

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
            "batch_size": 8,
            "chunk_seconds": 0,
            "chunk_overlap_seconds": 0,
            "vad": {
                "enabled": True,
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 500,
            },
        }
    }

    os.environ.pop("BLACKBOX_ALLOW_CPU_FALLBACK", None)
    result = asr.transcribe(SAMPLE_AUDIO, config)
    assert result["device"] == "cuda"
