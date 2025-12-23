import json
from typing import Any, Dict, Optional

import requests

from .utils import get_logger


logger = get_logger()


def _extract_json(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in response")
    payload = text[start : end + 1]
    return json.loads(payload)


class LLMClient:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.backend = config["llm"]["backend"]

    def generate(self, prompt: str, system: Optional[str] = None) -> Dict[str, Any]:
        if self.backend == "ollama":
            return self._ollama(prompt, system)
        if self.backend == "llamacpp":
            return self._llamacpp(prompt, system)
        if self.backend == "mock":
            return self._mock(prompt)
        raise ValueError(f"Unknown backend: {self.backend}")

    def _ollama(self, prompt: str, system: Optional[str]) -> Dict[str, Any]:
        cfg = self.config["llm"]
        url = cfg.get("base_url", "http://localhost:11434") + "/api/generate"
        if cfg.get("n_ctx"):
            logger.info("LLM context window requested: %s tokens", cfg["n_ctx"])
        payload = {
            "model": cfg["model"],
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": cfg.get("temperature", 0.2),
                "num_predict": cfg.get("max_tokens", 512),
                "num_ctx": cfg.get("n_ctx", 4096),
            },
        }
        if system:
            payload["system"] = system
        resp = requests.post(url, json=payload, timeout=cfg.get("timeout", 300))
        resp.raise_for_status()
        return _extract_json(resp.json().get("response", ""))

    def _llamacpp(self, prompt: str, system: Optional[str]) -> Dict[str, Any]:
        cfg = self.config["llm"]
        base_url = cfg.get("base_url", "http://localhost:8080").rstrip("/")
        logger.info("LLM llama.cpp request (base_url=%s, model=%s)", base_url, cfg.get("model"))
        chat_url = f"{base_url}/v1/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": cfg.get("model", ""),
            "messages": messages,
            "temperature": cfg.get("temperature", 0.2),
            "max_tokens": cfg.get("max_tokens", 512),
        }
        try:
            resp = requests.post(chat_url, json=payload, timeout=cfg.get("timeout", 300))
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return _extract_json(content)
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response else None
            if status not in {404, 405}:
                raise RuntimeError(
                    f"llama.cpp server error at {base_url}. Start the server before running."
                ) from exc
            logger.warning("OpenAI-compatible llama.cpp endpoint not found; trying native /completion.")
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"llama.cpp server not reachable at {base_url}. "
                "Start it with: ./server -m /path/to/model.gguf -c 4096 --host 127.0.0.1 --port 8080 -ngl 999"
            ) from exc

        native_url = f"{base_url}/completion"
        full_prompt = prompt
        if system:
            full_prompt = f"{system}\n\n{prompt}"
        payload = {
            "prompt": full_prompt,
            "n_predict": cfg.get("max_tokens", 512),
            "temperature": cfg.get("temperature", 0.2),
            "n_ctx": cfg.get("n_ctx", 4096),
        }
        try:
            resp = requests.post(native_url, json=payload, timeout=cfg.get("timeout", 300))
            resp.raise_for_status()
            content = resp.json().get("content", "")
            return _extract_json(content)
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"llama.cpp server not reachable at {base_url}. "
                "Start it with: ./server -m /path/to/model.gguf -c 4096 --host 127.0.0.1 --port 8080 -ngl 999"
            ) from exc

    def _mock(self, prompt: str) -> Dict[str, Any]:
        if "action_items" in prompt and "summary" in prompt:
            return {
                "title": "Mock Summary",
                "summary": "Mock summary output for offline testing.",
                "action_items": [],
                "key_decisions": [],
                "main_topics": ["mock"],
                "follow_ups": [],
            }
        citation = None
        quote = None
        for line in prompt.splitlines():
            if line.startswith("[") and "]" in line:
                citation = line.split("]", 1)[0] + "]"
                quote = line.split("]", 1)[1].strip()
                break
        if citation and quote:
            return {
                "answer": "Mock answer based on provided context.",
                "evidence": [{"citation": citation, "quote": quote}],
            }
        return {
            "answer": "This information is not present in the recording.",
            "evidence": [],
        }


def build_prompt(instructions: str, context: str) -> str:
    return f"{instructions}\n\nCONTEXT:\n{context}\n"
