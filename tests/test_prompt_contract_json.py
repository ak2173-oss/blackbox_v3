from blackbox.llm import _extract_json


def test_extract_json():
    payload = '{"title": "Test", "summary": "ok", "action_items": [], "key_decisions": [], "main_topics": [], "follow_ups": []}'
    parsed = _extract_json(payload)
    assert parsed["title"] == "Test"


def test_extract_json_with_noise():
    response = (
        "Here is your result:\n"
        "{"
        "\"title\": \"Demo\","
        "\"summary\": \"done\","
        "\"action_items\": [],"
        "\"key_decisions\": [],"
        "\"main_topics\": [],"
        "\"follow_ups\": []"
        "}"
    )
    parsed = _extract_json(response)
    assert parsed["title"] == "Demo"
