"""Minimal LLM client shared by the three LLM experiments.

Providers (choose with --provider):
  openai     needs OPENAI_API_KEY      default model gpt-4o-mini
  anthropic  needs ANTHROPIC_API_KEY   default model claude-haiku-5-5
  ollama     free, runs locally        default model llama3.1:8b  (install Ollama, then: ollama pull llama3.1:8b)
  mock       no network; fake answers, only for checking that everything is installed

Put API keys in a file called .env in the project folder, e.g.
  OPENAI_API_KEY=sk-...
They are read automatically and never printed or saved with results.
"""
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5",
                  "ollama": "llama3.1:8b", "mock": "mock"}


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLM:
    def __init__(self, provider: str, model: str | None = None, max_tokens: int = 800):
        _load_env()
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.max_tokens = max_tokens
        self.calls = 0
        if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set (add it to the .env file).")
        if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set (add it to the .env file).")

    @property
    def tag(self):
        return re.sub(r"[^A-Za-z0-9]+", "-", f"llm-{self.provider}-{self.model}").strip("-").lower()

    def chat(self, system: str, user: str) -> str:
        for attempt in range(5):
            try:
                self.calls += 1
                return getattr(self, f"_{self.provider}")(system, user)
            except requests.RequestException as e:  # rate limits, timeouts: back off and retry
                if attempt == 4:
                    raise
                wait = 2 ** attempt * 2
                print(f"  request failed ({e.__class__.__name__}); retrying in {wait}s")
                time.sleep(wait)

    def _openai(self, system, user):
        r = requests.post("https://api.openai.com/v1/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                          json={"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _anthropic(self, system, user):
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "system": system, "messages": [{"role": "user", "content": user}]}
        if getattr(self, "_anthropic_temperature", True):
            body["temperature"] = 0
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=120,
                          headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                                   "anthropic-version": "2023-06-01"}, json=body)
        if r.status_code == 400 and "temperature" in body and "temperature" in r.text:
            # some newer models fix sampling settings and reject temperature; resend without it
            print("  note: this model does not accept a temperature setting; continuing without it")
            self._anthropic_temperature = False
            return self._anthropic(system, user)
        if not r.ok:
            print(f"  API error {r.status_code}: {r.text[:500]}")
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])

    def _ollama(self, system, user):
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        r = requests.post(f"{host}/api/chat", timeout=600,
                          json={"model": self.model, "stream": False, "options": {"temperature": 0},
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _mock(self, system, user):
        if "JSON" in system and "personal information" in system:
            found = re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", user)
            return json.dumps([{"value": v, "type": "EMAIL_ADDRESS"} for v in found])
        if "Rate" in system:
            return '{"score": 4, "reason": "mock"}'
        if "candidate" in system.lower():
            return '{"candidate_id": "P01", "confidence": "low"}'
        return "Mock answer. " + user[:200]


def extract_json(text: str, prefer: str = "["):
    """Return the first JSON array or object found in a model reply (models often add prose).
    prefer="{" looks for an object first, for replies that should be a single JSON object."""
    text = re.sub(r"```(?:json)?", "", text or "")
    pairs = (("[", "]"), ("{", "}")) if prefer == "[" else (("{", "}"), ("[", "]"))
    for opener, closer in pairs:
        start = text.find(opener)
        while start != -1:
            depth = 0
            for i in range(start, len(text)):
                if text[i] == opener:
                    depth += 1
                elif text[i] == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    return None
