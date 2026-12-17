"""Minimal client for any OpenAI-compatible chat-completions API (OpenAI, vLLM, llama.cpp server, LM Studio, Ollama's /v1 endpoint, hosted providers, ...).

Configuration through environment variables (the standard ones of the openai SDK):
  OPENAI_BASE_URL   e.g. https://api.openai.com/v1  or  http://localhost:8000/v1
  OPENAI_API_KEY    any non-empty string for servers that do not check it
"""
import json, os, re, time

from openai import OpenAI

_CLIENT = None


def client():
    global _CLIENT
    if _CLIENT is None: _CLIENT = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"), api_key=os.environ.get("OPENAI_API_KEY", "none"), timeout=600)
    return _CLIENT


def chat(prompt, model, temperature=0.7, max_tokens=2048, retries=3):
    """Single-turn chat. `prompt` is a string (or a list of {role, content} messages); returns the text reply ('' after repeated failures)."""
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    for k in range(retries):
        try:
            r = client().chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
            return r.choices[0].message.content or ""
        except Exception as e:
            print(f"error ({model}): {e}")
            if k < retries - 1: time.sleep(2)
    return ""


def extract_json(text):
    """Best-effort parse of a JSON array/object from a model reply (handles ```json fences, leading prose and <think>...</think> preambles); None if nothing parses."""
    if not text: return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for chunk in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL) + [text]:
        for opener, closer in (("[", "]"), ("{", "}")):
            start, end = chunk.find(opener), chunk.rfind(closer)
            if start != -1 and end > start:
                try: return json.loads(chunk[start:end + 1])
                except json.JSONDecodeError: continue
    return None
