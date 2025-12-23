import json
import os

import pytest
import requests

from blackbox.config import load_config
from blackbox.llm import LLMClient
from blackbox.prompts import SUMMARY_INSTRUCTIONS, SUMMARY_SYSTEM


def test_llamacpp_integration():
    root = os.path.dirname(os.path.dirname(__file__))
    config = load_config(root)
    if config["llm"]["backend"] != "llamacpp":
        pytest.skip("llamacpp not configured")

    base_url = config["llm"].get("base_url", "http://localhost:8080").rstrip("/")
    try:
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={"model": config["llm"].get("model", ""), "messages": [{"role": "user", "content": "ping"}]},
            timeout=3,
        )
        if resp.status_code >= 500:
            pytest.skip("llamacpp server error")
    except requests.exceptions.RequestException:
        pytest.skip("llamacpp server not reachable")

    client = LLMClient(config)
    context = "[00:00-00:01] Hello world."
    prompt = f"{SUMMARY_INSTRUCTIONS}\n\nCONTEXT:\n{context}\n"
    result = client.generate(prompt, SUMMARY_SYSTEM)
    assert isinstance(result, dict)
    assert "summary" in result
    json.dumps(result)
