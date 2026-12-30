"""Evolink payload and message shaping.
"""

import functools
import posixpath
import tomllib
from pathlib import Path
from urllib.parse import urlparse

from .datatypes import InputFile

_REFERENCE_LISTS = {
    ".mp4": "video_urls", ".mov": "video_urls",
    ".mp3": "audio_urls", ".wav": "audio_urls",
}


@functools.cache
def _reference_fields(endpoint: str) -> dict:
    """The request fields the model's catalog file names for its clip, sound and picture links."""
    for path in (Path(__file__).parent / "endpoints" / "VID-Models").glob("*.toml"):
        entry = tomllib.loads(path.read_text(encoding="utf-8"))
        if entry.get("endpoint") == endpoint:
            return entry.get("reference", {})
    return {}


class EvolinkPayloadBuilder:
    """Shape provider requests from engine profiles and inputs."""

    def _build_messages(self, prompt: str, item: InputFile, media_type: str) -> list[dict]:
        system = self._profile.get("system_prompt", "")
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        if media_type == "vision" and item.reference_urls:
            content_blocks: list[dict] = [{"type": "text", "text": prompt}]
            for url in item.reference_urls:
                content_blocks.append({"type": "image_url", "image_url": {"url": url}})
            messages.append({"role": "user", "content": content_blocks})
        else:
            messages.append({"role": "user", "content": prompt})
        return messages

    def _build_claude_messages(self, prompt: str, item: InputFile, media_type: str) -> list[dict]:
        if media_type != "vision" or not item.reference_urls:
            return [{"role": "user", "content": prompt}]
        blocks: list[dict] = [{"type": "image", "source": {"type": "url", "url": url}} for url in item.reference_urls]
        return [{"role": "user", "content": [*blocks, {"type": "text", "text": prompt}]}]

    def _build_task_payload(self, params: dict, prompt: str, item: InputFile, endpoint: str) -> dict:
        payload = self._split_nested(params, {"prompt_prefix", "prompt_suffix"})
        payload["model"] = endpoint
        if self._profile.get("prompt") != "none":
            payload["prompt"] = prompt
        ref_key = self._reference_param(endpoint)
        fields = _reference_fields(endpoint)
        if item.reference_urls and fields:
            for url in item.reference_urls:
                ext = posixpath.splitext(urlparse(url).path.lower())[1]
                field = fields.get(_REFERENCE_LISTS.get(ext, "image_urls").removesuffix("_urls"))
                if field and field.endswith("_urls"):
                    payload.setdefault(field, []).append(url)
                elif field:
                    payload.setdefault(field, url)
        elif item.reference_urls and ref_key == "image_start":
            payload["image_start"] = item.reference_urls[0]
            if len(item.reference_urls) > 1:
                payload["image_end"] = item.reference_urls[1]
        elif item.reference_urls and endpoint == "seedance-2.5-reference-to-video":
            for url in item.reference_urls:
                ext = posixpath.splitext(urlparse(url).path.lower())[1]
                payload.setdefault(_REFERENCE_LISTS.get(ext, "image_urls"), []).append(url)
        elif item.reference_urls and ref_key:
            payload[ref_key] = item.reference_urls
        return payload

    def _reference_param(self, endpoint: str) -> str:
        explicit = self._profile.get("reference_param")
        if explicit:
            return explicit
        return "image_urls"

    def _split_nested(self, params: dict, skips: set) -> dict:
        out: dict = {}
        for key, value in params.items():
            if key in skips:
                continue
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if isinstance(key, str) and "." in key:
                head, tail = key.split(".", 1)
                bucket = out.setdefault(head, {})
                if isinstance(bucket, dict):
                    bucket[tail] = value
            else:
                out[key] = value
        return out
