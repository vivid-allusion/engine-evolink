"""Rewrite IMG-Models and VID-Models from Evolink's image and video API reference, TXT-Models and Vision-Models
from its language references (chat completions, and the Claude files from the Anthropic Messages API reference).

    python scripts/refresh_models.py                # fetches evolink.ai's public docs (no key); models already listed count as sold
    python scripts/refresh_models.py --docs DIR     # reads DIR/docs/llms.txt, DIR/pricing.json and the files it lists
"""

from __future__ import annotations

import argparse
import json
import re
import ssl
import sys
import tomllib
import urllib.request
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parent.parent
ENDPOINTS = ROOT / "engine_evolink" / "endpoints"
SITE = "https://evolink.ai"
PLAIN = {"string", "integer", "number", "boolean"}
NOT_SETTINGS = {"model", "prompt", "callback_url", "model_params", "task_id", "image_start", "image_end"}
CLIP_FIELDS = ("video_urls", "video_url")
SOUND_FIELDS = ("audio_urls", "audio_url")
PICTURE_FIELDS = ("image_urls", "image_start", "ref_image_url")
KEPT = ("hidden", "optional", "description", "note")
CLAUDE_DOC = "docs/en/api-manual/language-series/claude/claude-messages-api.json"
CLAUDE_DIRS = {"TXT": ENDPOINTS / "TXT-Models", "VISION": ENDPOINTS / "Vision-Models"}
CHAT = "/v1/chat/completions"
# Not part of one saved answer.
CHAT_NOT_SETTINGS = {"model", "messages", "stream", "stream_options", "n", "tools", "tool_choice", "parallel_tool_calls",
                     "logprobs", "top_logprobs", "logit_bias", "response_format", "extra_body"}
# Evolink's words: deepseek-v4-chat "All models except `deepseek-v4-pro` support image input."; glm chat-completions
# "Multimodal input: Not supported" for glm-5.3 and glm-5.2; minimax "`MiniMax-M2.5` accepts text only."
NO_PICTURES = {"deepseek-v4-pro", "glm-5.3", "glm-5.2", "MiniMax-M2.5"}
# Evolink's words (kimi chat-completions, reasoning_effort): "`kimi-k3`: only `max` is supported" (its list names every effort).
ONLY_CHOICES = {("kimi-k3", "reasoning_effort"): ["max"]}
# Only these settings make one saved answer; max_tokens is required by Evolink, so it starts filled.
CLAUDE_SETTINGS = {
    "max_tokens": {"label": "Max Output Tokens", "default": 4096},
    "temperature": {"label": "Temperature", "optional": True},
    "top_p": {"label": "Top P", "optional": True},
    "top_k": {"label": "Top K", "optional": True},
    "output_config.effort": {"label": "Effort", "default": "high", "optional": True},
}


def reader(folder: Path | None):
    def read(rel: str) -> str:
        if folder:
            return (folder / rel).read_text(encoding="utf-8")
        url = f"{SITE}/{rel}"
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, timeout=60, context=context) as stream:
            return stream.read().decode("utf-8")
    return read


def resolve(doc: dict, schema: dict) -> dict:
    while "$ref" in schema or ("properties" not in schema and len(schema.get("allOf", ())) == 1):
        schema = doc["components"]["schemas"][schema["$ref"].split("/")[-1]] if "$ref" in schema else schema["allOf"][0]
    return schema


def body(doc: dict) -> dict:
    return resolve(doc, list(doc["paths"].values())[0]["post"]["requestBody"]["content"]["application/json"]["schema"])


def request(doc: dict) -> tuple[dict, dict]:
    """Properties of the request and of its model_params."""
    top = body(doc)
    props = {k: resolve(doc, v) for k, v in top.get("properties", {}).items()}
    nested = props.get("model_params", {})
    return props, {k: resolve(doc, v) for k, v in nested.get("properties", {}).items()}


def settings(props: dict, nested: dict) -> dict:
    """The plain settings a person can choose: no links, no prompt."""
    found = {}
    for prefix, group in (("", props), ("model_params.", nested)):
        for name, spec in group.items():
            if name not in NOT_SETTINGS and not name.endswith(("_url", "_urls")) and (spec.get("type") in PLAIN or "enum" in spec):
                found[prefix + name] = spec
    return found


def models(read, series: str, sold: set[str], wanted) -> dict[str, dict]:
    """{model: reference file} of every model of a series Evolink sells (or names as its file's default) that wanted(link, doc) accepts."""
    found = {}
    for link in re.findall(rf"\((/docs/en/api-manual/{series}-series/[^)]*\.json)\)", read("docs/llms.txt")):
        if link.endswith("-overview.json"):
            continue
        doc = json.loads(read(link.lstrip("/")))
        if not wanted(link, doc):
            continue
        model = resolve(doc, body(doc)["properties"]["model"])
        for name in model.get("enum") or [model.get("default")]:
            if name == model.get("default") or name in sold:
                found.setdefault(name, doc)
    return dict(sorted(found.items()))


def required(doc: dict) -> tuple[set, list]:
    """What the request requires, and what its model_params require."""
    top = body(doc)
    return set(top.get("required", ())), resolve(doc, top["properties"].get("model_params", {})).get("required", [])


def edits(link: str) -> bool:
    return bool(re.search(r"video-edit|video-extend|upscale|remix", link))


def words_and_pictures(link: str, doc: dict) -> bool:
    req, nested = required(doc)
    return not edits(link) and not nested and not req - {"model", "prompt", "image_urls", "image_start", "image_end"}


def from_clip_or_sound(link: str, doc: dict) -> bool:
    """Edit, extend, upscale and similar files, or files that need a clip or a sound; never one that needs an earlier job."""
    req = required(doc)[0]
    links = {*CLIP_FIELDS, *SOUND_FIELDS}
    return not req & {"source_task_id", "task_id"} and (edits(link) or bool(req & links)) and bool(request(doc)[0].keys() & links)


def value(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def param(name: str, spec: dict, old: dict) -> dict:
    """One setting: Evolink's type, choices, range and default; the old file's words."""
    if "enum" not in spec and old.get("type") == "select":
        return old  # Evolink gives no list; the hand-made one stays
    new = {"label": old.get("label") or name.removeprefix("model_params.").replace("_", " ").title()}
    default = spec.get("default", old.get("default"))
    if "enum" in spec:
        labels = {o["value"]: o.get("label") for o in old.get("options", ())}
        new["type"] = "select"
        new["options"] = [{"value": v, "label": labels.get(v) or str(v)} for v in spec["enum"]]
        if default not in spec["enum"]:
            default = spec["enum"][0]
    elif spec["type"] == "boolean":
        new["type"] = "boolean"
        default = default if isinstance(default, bool) else False
    elif spec["type"] == "string":
        new["type"] = "text"
    else:
        new["type"] = spec["type"]
        for key, bound in (("min", "minimum"), ("max", "maximum")):
            if bound in spec:
                new[key] = spec[bound]
        if isinstance(default, bool) or not isinstance(default, int | float) or not (
                new.get("min", default) <= default <= new.get("max", default)):
            default = None
    if default is not None:
        new["default"] = default
    for key in KEPT:
        if key in old:
            new[key] = old[key]
    return new


def render(category: str, endpoint: str, doc: dict, old: dict, clip: bool = False) -> tuple[str, str]:
    props, nested = request(doc)
    ident = old.get("id") or endpoint
    general = dict(old.get("general", {}))
    if "prompt" not in props:
        general["prompt"] = "none"
    # Where each kind of the shot's links goes, for models that take a clip or a sound.
    route = {}
    if clip:
        for kind, fields in (("video", CLIP_FIELDS), ("audio", SOUND_FIELDS), ("image", PICTURE_FIELDS)):
            route[kind] = next((f for f in fields if f in props), None)
    if "image_start" in props and not route:
        general["reference_param"] = "image_start"
    lines = [f"id = {value(ident)}", f"label = {value(old.get('label') or endpoint)}", f"category = {value(category)}",
             'platform = "evolink"', f"endpoint = {value(endpoint)}",
             f"description = {value(old.get('description') or f'Evolink {endpoint}. Asynchronous task API.')}"]
    if general:
        lines += ["", "[general]", *(f"{k} = {value(v)}" for k, v in general.items())]
    if route:
        lines += ["", "[reference]", *(f"{k} = {value(v)}" for k, v in route.items() if v)]
    for name, spec in settings(props, nested).items():
        lines += param_lines(name, param(name, spec, old.get("params", {}).get(name, {})))
    return ident, "\n".join(lines) + "\n"


def param_lines(name: str, p: dict) -> list[str]:
    lines = ["", f"[params.{value(name) if '.' in name else name}]"]
    for key, v in p.items():
        if key == "options":
            lines += ["options = [", *(f"  {{ value = {value(o['value'])}, label = {value(o['label'])} }}," for o in v), "]"]
        else:
            lines.append(f"{key} = {value(v)}")
    return lines


def chat_models(read, sold: set[str]) -> dict[str, dict]:
    """{model: reference file} of the models Evolink sells that answer on /v1/chat/completions; of a model in several files, the one with most settings."""
    found = {}
    for link in re.findall(r"\((/docs/en/api-manual/language-series/[^)]*\.json)\)", read("docs/llms.txt")):
        try:
            doc = json.loads(read(link.lstrip("/")))
        except FileNotFoundError:
            continue
        if CHAT not in doc.get("paths", {}):
            continue
        model = chat_request(doc)["model"]
        for name in model.get("enum") or [model.get("default")]:
            if name in sold and (name not in found or len(chat_settings(doc)) > len(chat_settings(found[name]))):
                found[name] = doc
    return dict(sorted(found.items()))


def chat_request(doc: dict) -> dict:
    schema = resolve(doc, doc["paths"][CHAT]["post"]["requestBody"]["content"]["application/json"]["schema"])
    return {k: resolve(doc, v) for k, v in schema.get("properties", {}).items()}


def chat_settings(doc: dict) -> dict:
    """The plain settings of a chat request; an object's fields as "a.b"."""
    found = {}
    for name, spec in chat_request(doc).items():
        if name in CHAT_NOT_SETTINGS:
            continue
        for key, one in ((name, spec), *((f"{name}.{k}", resolve(doc, v)) for k, v in spec.get("properties", {}).items())):
            if one.get("type") in PLAIN or "enum" in one:
                found[key] = one
    return found


def render_chat(category: str, endpoint: str, doc: dict, old: dict, taken: set[str]) -> tuple[str, str]:
    vision = category == "VISION"
    ident = old.get("id") or (f"{endpoint}-vision" if vision else endpoint if endpoint not in taken else f"{endpoint}-text")
    lines = [f"id = {value(ident)}", f"label = {value(old.get('label') or endpoint)}", f"category = {value(category)}",
             'platform = "evolink"', f"endpoint = {value(endpoint)}",
             f"description = {value(old.get('description') or f'{endpoint} via Evolink.AI. OpenAI-compatible chat completions (synchronous)' + (', accepts pictures.' if vision else '.'))}"]
    if old.get("general"):
        lines += ["", "[general]", *(f"{k} = {value(v)}" for k, v in old["general"].items())]
    for name, spec in chat_settings(doc).items():
        if (endpoint, name) in ONLY_CHOICES:
            spec = {**spec, "enum": ONLY_CHOICES[endpoint, name]}
        lines += param_lines(name, param(name, spec, old.get("params", {}).get(name, {})))
    return ident, "\n".join(lines) + "\n"


def claude_models(read, sold: set[str]) -> tuple[dict, list[str]]:
    """(the Messages API reference, its models Evolink sells)."""
    doc = json.loads(read(CLAUDE_DOC))
    return doc, [m for m in resolve(doc, body(doc)["properties"]["model"])["enum"] if m in sold]


def render_claude(category: str, endpoint: str, doc: dict, old: dict) -> tuple[str, str]:
    props = {k: resolve(doc, v) for k, v in body(doc)["properties"].items()}
    effort = resolve(doc, props["output_config"]["properties"]["effort"])
    specs = {**props, "output_config.effort": {**effort, "enum": [e for e in effort["enum"] if e]}}
    vision = category == "VISION"
    ident = old.get("id") or (f"{endpoint}-vision" if vision else endpoint)
    lines = [f"id = {value(ident)}", f"label = {value(old.get('label') or endpoint)}", f"category = {value(category)}",
             'platform = "evolink"', f"endpoint = {value(endpoint)}",
             f"description = {value(old.get('description') or f'Anthropic {endpoint} via Evolink.AI. Messages API (synchronous)' + (', accepts pictures.' if vision else '.'))}"]
    for name, mine in CLAUDE_SETTINGS.items():
        lines += param_lines(name, param(name, specs[name], old.get("params", {}).get(name, mine)))
    return endpoint, "\n".join(lines) + "\n"


def olds_of(folder: Path) -> list[dict]:
    return [tomllib.loads(f.read_text(encoding="utf-8")) for f in folder.glob("*.toml")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", type=Path, metavar="DIR", help="folder holding docs/llms.txt, pricing.json and the reference files")
    folder = parser.parse_args().docs
    read = reader(folder)
    dirs = {c: ENDPOINTS / f"{c}-Models" for c in ("IMG", "VID")}
    olds = {c: {d["endpoint"]: d for d in (tomllib.loads(f.read_text(encoding="utf-8")) for f in dirs[c].glob("*.toml"))} for c in dirs}
    # The price list sits behind a host that needs a key, so without --docs the models already listed count as sold.
    if folder:
        sold = {r["model_name"] for r in json.loads(read("pricing.json"))["data"] if not r.get("alias_of")}
    else:
        sold = {e for c in olds for e in olds[c]}
    plain = models(read, "video", sold, words_and_pictures)
    from_clip = models(read, "video", sold, from_clip_or_sound)
    clips = from_clip.keys() - plain.keys()
    wanted = {
        "IMG": models(read, "image", sold, lambda link, doc: not {"task_id", "canvas"} & set(required(doc)[1])),
        "VID": {**from_clip, **plain},
    }
    if not all(wanted.values()):
        sys.exit("no models found; nothing changed")
    claude_olds = {c: {d["endpoint"]: d for d in olds_of(CLAUDE_DIRS[c]) if d["endpoint"].startswith("claude-")} for c in CLAUDE_DIRS}
    if folder:
        text_sold = {r["model_name"] for r in json.loads(read("pricing.json"))["data"] if r.get("model_type") == "text" and not r.get("alias_of")}
    else:
        text_sold = {d["endpoint"] for d in olds_of(CLAUDE_DIRS["TXT"])}
    claude_doc, claude = claude_models(read, text_sold)
    if not claude:
        sys.exit("no Claude models found; nothing changed")
    chat = chat_models(read, text_sold)
    chat_olds = {c: {d["endpoint"]: d for d in olds_of(CLAUDE_DIRS[c]) if not d["endpoint"].startswith("claude-")} for c in CLAUDE_DIRS}
    taken = {d["id"] for c in chat_olds for d in chat_olds[c].values()}
    chat_files = {c: dict(render_chat(c, e, doc, chat_olds[c].get(e, {}), taken)
                          for e, doc in chat.items() if c == "TXT" or e not in NO_PICTURES) for c in CLAUDE_DIRS}
    # Everything is rendered before anything is removed, so a failed run leaves the lists as they were.
    files = {c: dict(render(c, e, doc, olds[c].get(e, {}), e in clips) for e, doc in wanted[c].items()) for c in wanted}
    claude_files = {c: dict(render_claude(c, e, claude_doc, claude_olds[c].get(e, {})) for e in claude) for c in CLAUDE_DIRS}
    for c, texts in files.items():
        for old in dirs[c].glob("*.toml"):
            old.unlink()
        for ident, text in texts.items():
            (dirs[c] / f"{ident}.toml").write_text(text, encoding="utf-8", newline="\n")
        print(f"{len(texts)} {c} models written")
    for c, texts in claude_files.items():
        for old in CLAUDE_DIRS[c].glob("*.toml" if chat else "claude-*.toml"):
            old.unlink()
        for ident, text in chat_files[c].items():
            (CLAUDE_DIRS[c] / f"{ident}.toml").write_text(text, encoding="utf-8", newline="\n")
        for name, text in texts.items():
            (CLAUDE_DIRS[c] / f"{name}.toml").write_text(text, encoding="utf-8", newline="\n")
        print(f"{len(texts)} Claude {c} models written")


if __name__ == "__main__":
    main()
