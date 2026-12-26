# Self-check for the own-AI proxy. Run: python test_ai_proxy.py
import os
import app as radar

def raises(fn):
    try:
        fn()
    except radar.AIError as error:
        return error
    raise AssertionError("expected AIError")

os.environ.pop("ALLOW_PRIVATE_AI_ENDPOINTS", None)
assert raises(lambda: radar.check_endpoint("http://localhost:11434/v1")).status == 400
assert raises(lambda: radar.check_endpoint("http://169.254.169.254/latest")).status == 400
assert raises(lambda: radar.check_endpoint("file:///etc/passwd")).status == 400
radar.check_endpoint("https://8.8.8.8/v1")  # public: allowed

os.environ["ALLOW_PRIVATE_AI_ENDPOINTS"] = "true"
radar.check_endpoint("http://localhost:11434/v1")
raises(lambda: radar.check_endpoint("file:///etc/passwd"))  # scheme still checked

client = radar.app.test_client()
assert client.get("/ai-models").status_code == 400
assert client.get("/ai-local").get_json() == {"allowed": True}
os.environ.pop("ALLOW_PRIVATE_AI_ENDPOINTS")
assert client.get("/ai-local").get_json() == {"allowed": False}
os.environ["ALLOW_PRIVATE_AI_ENDPOINTS"] = "true"

# a reasoning model's thinking is stripped; the provider's message comes through
radar.call_ai = lambda *a, **k: {"choices": [{"message": {"content": "<think>hmm\n</think>\nData Engineer"}}]}
with radar.app.test_request_context(headers={"X-AI-Endpoint": "http://localhost:11434/v1", "X-AI-Model": "qwen3"}):
    assert radar.ask("x") == "Data Engineer"
radar.call_ai = lambda *a, **k: {"error": "nope"}
with radar.app.test_request_context(headers={"X-AI-Endpoint": "http://localhost:11434/v1"}):
    raises(lambda: radar.ask("x"))

print("ok")
