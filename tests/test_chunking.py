from blackbox.chunking import chunk_by_seconds


def test_chunk_by_seconds():
    segments = [
        {"start": 0.0, "end": 10.0, "text": "hello"},
        {"start": 10.0, "end": 20.0, "text": "world"},
        {"start": 30.0, "end": 40.0, "text": "next"},
    ]

    chunks = chunk_by_seconds(segments, max_seconds=25)
    assert len(chunks) == 2
    assert chunks[0]["start"] == 0.0
    assert chunks[0]["end"] == 20.0
    assert "hello world" in chunks[0]["text"]
    assert chunks[1]["start"] == 30.0
