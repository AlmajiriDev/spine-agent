import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "gemini": "gemini-3.5-flash-lite",
    "ollama": "llama3.2",
}


def _anthropic(messages, system, temperature, max_tokens, model) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    kw = dict(model=model, max_tokens=max_tokens,
              temperature=temperature, messages=messages)
    if system:
        kw["system"] = system
    msg = client.messages.create(**kw)
    return {"text": msg.content[0].text,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens}


def _gemini(messages, system, temperature, max_tokens, model) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client()  # reads GEMINI_API_KEY
    contents = [{"role": "model" if m["role"] == "assistant" else "user",
                 "parts": [{"text": m["content"]}]} for m in messages]
    cfg = types.GenerateContentConfig(system_instruction=system,
                                      temperature=temperature,
                                      max_output_tokens=max_tokens)
    r = client.models.generate_content(model=model, contents=contents, config=cfg)
    u = r.usage_metadata
    return {"text": r.text,
            "input_tokens": u.prompt_token_count,
            "output_tokens": u.candidates_token_count}


def _ollama(messages, system, temperature, max_tokens, model) -> dict:
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    r = requests.post("http://localhost:11434/api/chat", json={
        "model": model, "messages": msgs, "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens}})
    r.raise_for_status()
    d = r.json()
    return {"text": d["message"]["content"],
            "input_tokens": d.get("prompt_eval_count", 0),
            "output_tokens": d.get("eval_count", 0)}


BACKENDS = {"anthropic": _anthropic, "gemini": _gemini, "ollama": _ollama}


def chat(messages: list[dict], system: str | None = None,
         temperature: float = 0.7, max_tokens: int = 500,
         provider: str | None = None, model: str | None = None) -> dict:
    provider = provider or os.getenv("PROVIDER", "anthropic")
    model = model or DEFAULT_MODELS[provider]
    start = time.perf_counter()
    out = BACKENDS[provider](messages, system, temperature, max_tokens, model)
    out.update(latency_s=round(time.perf_counter() - start, 2),
               provider=provider, model=model)
    return out


def ask(prompt: str, **kw) -> str:
    return chat([{"role": "user", "content": prompt}], **kw)["text"]
