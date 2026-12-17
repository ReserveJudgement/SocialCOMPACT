"""LLM client used by the agents (Agent.py calls `llm(messages)` and reads `llm.model_name`): any OpenAI-compatible chat-completions endpoint.

  OPENAI_BASE_URL  base URL of the API, e.g. https://api.openai.com/v1 or http://localhost:8000/v1 (vLLM, llama.cpp, LM Studio, Ollama's /v1, hosted providers)
  OPENAI_API_KEY   API key (any non-empty string for servers that do not check it)
`model_name` is the name under which the endpoint serves the model.
"""
import os, time

from openai import OpenAI


class Model:
    def __init__(self, model_name, base_url=None, api_key=None, max_tokens=2048, timeout=600):
        self.model_name = model_name; self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"), api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"), timeout=timeout)

    def __call__(self, prompt):
        """prompt: list of {role, content} messages (or a string); returns the reply text, 'Error: ...' after 3 failed attempts."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        text = ""
        for k in range(3):
            try:
                return self.client.chat.completions.create(model=self.model_name, messages=messages, max_tokens=self.max_tokens).choices[0].message.content or ""
            except Exception as e:
                print(f"Error: {self.model_name}: {e}")
                if k < 2: time.sleep(2)
                else: text = f"Error: {e}"
        return text
