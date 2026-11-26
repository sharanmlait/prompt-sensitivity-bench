"""Exercise the HTTP providers against a tiny fake server (no real models needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from psbench import models as M
from psbench.config import ModelConfig
from psbench.templates import render

Q = {"id": "q", "question": "2+2?", "choices": ["3", "4", "5", "6"], "answer": 1}


class Fake(BaseHTTPRequestHandler):
    script: list = []      # list of (status, body) returned in order
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        status, payload = Fake.script.pop(0)
        out = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Fake.script, Fake.seen = [], []
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_ollama_request_and_response(server):
    Fake.script = [(200, {"message": {"content": "B"}, "eval_count": 1, "prompt_eval_count": 40})]
    cfg = ModelConfig(name="x", provider="ollama", model="llama3.1:8b", base_url=server,
                      extra={"think": False})
    g = M.OllamaModel(cfg).generate(render("T5", Q), {})
    assert g.text == "B"
    req = Fake.seen[0]
    assert req["path"] == "/api/chat"
    assert req["body"]["options"] == {"temperature": 0.0, "num_predict": 64, "seed": 42}
    assert req["body"]["think"] is False and req["body"]["stream"] is False
    assert req["body"]["messages"][0]["role"] == "system"   # T5 has a system prompt


def test_openai_compatible_with_key_and_extra_body(server, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-123")
    Fake.script = [(200, {"choices": [{"message": {"content": '{"answer": "B"}'}}],
                          "usage": {"total_tokens": 9}})]
    cfg = ModelConfig(name="x", provider="openai_compatible", model="m", base_url=server + "/v1",
                      api_key_env="TEST_KEY", seed=None, extra={"body": {"reasoning_effort": "none"}})
    g = M.OpenAICompatibleModel(cfg).generate(render("T4", Q), {})
    assert g.text == '{"answer": "B"}'
    req = Fake.seen[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer sk-123"
    assert "seed" not in req["body"] and req["body"]["reasoning_effort"] == "none"


def test_rate_limit_is_retryable_and_400_is_fatal(server):
    cfg = ModelConfig(name="x", provider="openai_compatible", model="m", base_url=server)
    m = M.OpenAICompatibleModel(cfg)
    Fake.script = [(429, {"error": "slow down"})]
    with pytest.raises(M.RetryableError):
        m.generate(render("T1", Q), {})
    Fake.script = [(400, {"error": "no such model"})]
    with pytest.raises(M.FatalError):
        m.generate(render("T1", Q), {})


def test_runner_retries_then_succeeds(server, monkeypatch):
    from psbench import runner
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    Fake.script = [(503, {}), (429, {}), (200, {"choices": [{"message": {"content": "B"}}]})]
    cfg = ModelConfig(name="x", provider="openai_compatible", model="m", base_url=server)
    gen, err = runner._call_with_retries(M.OpenAICompatibleModel(cfg), render("T1", Q), {})
    assert err is None and gen.text == "B" and len(Fake.seen) == 3


def test_missing_api_key_is_clear(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    cfg = ModelConfig(name="x", provider="openai_compatible", model="m",
                      base_url="http://x", api_key_env="NOPE_KEY")
    with pytest.raises(RuntimeError, match="NOPE_KEY"):
        M.OpenAICompatibleModel(cfg)
