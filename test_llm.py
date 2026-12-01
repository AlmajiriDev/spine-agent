import llm


def test_ask_returns_text(monkeypatch):
    def fake(messages, system, temperature, max_tokens, model):
        return {"text": "hi", "input_tokens": 1, "output_tokens": 1}

    monkeypatch.setitem(llm.BACKENDS, "anthropic", fake)
    monkeypatch.setenv("PROVIDER", "anthropic")
    assert llm.ask("hello") == "hi"
