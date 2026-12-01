"""A blank profile setting (None, '' or whitespace) is left out of what is sent to Evolink."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine_evolink import Engine, InputFile  # noqa: E402


def _sent(params, concurrency, media="image", tmp_path=None):
    class _Resp:
        ok = False
        status_code = 400
        headers = {}

        def json(self):
            return {"error": {"message": "x"}}

    session = MagicMock()
    session.post.return_value = _Resp()
    session.request.return_value = _Resp()
    profile = {"endpoint": "m", "media_type": media, "parameters": params,
               "concurrency": concurrency, "retry_on_429": 0}
    engine = Engine(profile, str(tmp_path), api_key="k")
    items = [InputFile(path=Path(f"b{i}.md"), prompt="p") for i in range(2)]
    fake = MagicMock()
    fake.Session.return_value = session
    with patch.dict("sys.modules", {"requests": fake}):
        engine.run(items)
    calls = session.post.call_args_list + session.request.call_args_list
    return [c.kwargs["json"] for c in calls]


@pytest.mark.parametrize("conc", [1, 2])
def test_blank_settings_left_out(conc, tmp_path):
    bodies = _sent({"seed": "", "negative_prompt": "   ", "size": None,
                    "extra.quality": "", "aspect_ratio": "16:9"}, conc, tmp_path=tmp_path)
    assert bodies
    for body in bodies:
        for key in ("seed", "negative_prompt", "size", "extra"):
            assert key not in body
        assert body["aspect_ratio"] == "16:9"


@pytest.mark.parametrize("conc", [1, 2])
def test_zero_and_false_still_sent(conc, tmp_path):
    bodies = _sent({"seed": 0, "watermark": False, "extra.n": 0}, conc, tmp_path=tmp_path)
    assert bodies
    for body in bodies:
        assert body["seed"] == 0 and body["watermark"] is False
        assert body["extra"] == {"n": 0}


@pytest.mark.parametrize("conc", [1, 2])
def test_chat_blank_left_out(conc, tmp_path):
    bodies = _sent({"temperature": "", "max_tokens": 200}, conc, media="text", tmp_path=tmp_path)
    assert bodies
    for body in bodies:
        assert "temperature" not in body
        assert body["max_tokens"] == 200
