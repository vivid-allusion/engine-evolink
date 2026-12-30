import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import refresh_models  # noqa: E402
from engine_evolink import Engine, InputFile  # noqa: E402

DOC = {
    "paths": {"/v1/messages": {"post": {"requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/P"}}}}}}},
    "components": {"schemas": {
        "P": {"properties": {
            "model": {"type": "string", "enum": ["claude-a", "claude-b"]},
            "max_tokens": {"type": "integer", "minimum": 1},
            "temperature": {"type": "number", "minimum": 0, "maximum": 1},
            "top_p": {"type": "number", "minimum": 0, "maximum": 1},
            "top_k": {"type": "integer", "minimum": 0},
            "output_config": {"properties": {"effort": {"enum": ["low", "high", None], "type": ["string", "null"]}}},
        }},
    }},
}


def _run(tmp_path, endpoint, media_type, urls, reply):
    session = MagicMock()
    session.post.return_value = MagicMock(ok=True, **{"json.return_value": reply})
    requests = MagicMock(Session=MagicMock(return_value=session))
    profile = {"endpoint": endpoint, "media_type": media_type, "parameters": {"temperature": 0.5, "top_k": None}}
    src = tmp_path / "shot.md"
    src.write_text("x")
    with patch.dict("sys.modules", {"requests": requests}):
        out = Engine(profile, tmp_path, api_key="k").run([InputFile(path=src, prompt="a fox", reference_urls=urls)])
    return session.post.call_args, out[0]


def test_claude_vision_goes_to_messages_and_saves_only_text(tmp_path):
    reply = {"content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "A fox."}]}
    call, out = _run(tmp_path, "claude-opus-5", "vision", ["https://x/p.png"], reply)
    assert call.args[0].endswith("/v1/messages")
    body = call.kwargs["json"]
    assert body["model"] == "claude-opus-5"
    assert body["max_tokens"] == 4096
    assert body["temperature"] == 0.5
    assert "top_k" not in body
    assert body["messages"] == [{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://x/p.png"}},
        {"type": "text", "text": "a fox"},
    ]}]
    assert out.status == "ok" and out.path.suffix == ".txt"
    assert out.path.read_text(encoding="utf-8") == "A fox."


def test_claude_text_prompt_is_plain_user_text(tmp_path):
    call, out = _run(tmp_path, "claude-opus-5", "text", [], {"content": [{"type": "text", "text": "ok"}]})
    assert call.kwargs["json"]["messages"] == [{"role": "user", "content": "a fox"}]
    assert out.status == "ok"


def test_claude_models_are_in_both_folders_with_unique_ids():
    ids = []
    for folder in ("TXT-Models", "Vision-Models"):
        for f in (ROOT / "engine_evolink/endpoints" / folder).glob("claude-*.toml"):
            t = tomllib.loads(f.read_text(encoding="utf-8"))
            assert t["endpoint"] == f.stem
            assert "max_tokens" in t["params"]
            ids.append(t["id"])
    assert len(ids) == 32 and len(set(ids)) == 32


def test_refresh_renders_claude_settings_from_the_docs():
    _, text = refresh_models.render_claude("VISION", "claude-a", DOC, {})
    t = tomllib.loads(text)
    assert t["id"] == "claude-a-vision" and t["endpoint"] == "claude-a"
    assert list(t["params"]) == ["max_tokens", "temperature", "top_p", "top_k", "output_config.effort"]
    assert [o["value"] for o in t["params"]["output_config.effort"]["options"]] == ["low", "high"]
    assert refresh_models.render_claude("VISION", "claude-a", DOC, t)[1] == text


def test_refresh_offers_only_sold_claude_models():
    assert refresh_models.claude_models(lambda rel: __import__("json").dumps(DOC), {"claude-b"})[1] == ["claude-b"]
