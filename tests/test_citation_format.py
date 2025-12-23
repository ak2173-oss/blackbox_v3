from blackbox.utils import format_citation


def test_citation_format():
    citation = format_citation(65.0, 125.0)
    assert citation == "[01:05–02:05]"
