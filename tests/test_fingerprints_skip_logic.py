import os
import tempfile

from blackbox.storage import Storage


def test_stage_skip_logic():
    with tempfile.TemporaryDirectory() as tmp:
        storage = Storage(tmp)
        recording_id = "rec_test"
        storage.add_recording(
            {
                "id": recording_id,
                "source_path": "/tmp/source.wav",
                "stored_path": "/tmp/stored.wav",
                "sha256": "abc",
                "added_at": "now",
            }
        )

        artifact_path = os.path.join(tmp, "artifacts", "transcripts", "rec_test.json")
        os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
        with open(artifact_path, "w", encoding="utf-8") as f:
            f.write("{}")

        fingerprint = "fp1"
        storage.record_stage(
            recording_id,
            "transcribe",
            "done",
            artifact_path,
            fingerprint,
        )

        assert storage.stage_is_done(recording_id, "transcribe", fingerprint, artifact_path)
        assert not storage.stage_is_done(recording_id, "transcribe", "fp2", artifact_path)
