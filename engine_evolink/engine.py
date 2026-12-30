import importlib
import os
import ssl
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import certifi

from .datatypes import EngineError, InputFile, OutputFile, ProgressEvent
from .error_log import error_result
from .payload_builder import EvolinkPayloadBuilder

_TASK_PATHS = {
    "image": "/v1/images/generations",
    "video": "/v1/videos/generations",
    "audio": "/v1/audios/generations",
}

_CHAT_MEDIA_TYPES = {"text", "vision"}

_DEFAULT_EXTENSIONS = {"image": ".png", "video": ".mp4", "audio": ".mp3", "text": ".txt", "vision": ".txt"}


class Engine(EvolinkPayloadBuilder):
    PLATFORM: str = "evolink"
    PROVIDER_NAME: str = "Evolink.AI"
    PROVIDER_HOMEPAGE: str = "https://evolink.ai"
    API_KEY_ENV_VAR: str = "EVOLINK_API_KEY"
    API_KEY_PATTERN: str = r".+"
    BASE_URL: str = "https://api.evolink.ai"

    def __init__(
        self,
        profile: dict,
        output_dir: str | Path,
        api_key: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ):
        self._profile = profile
        self._output_dir = Path(output_dir)
        self._api_key = api_key
        self._on_progress = on_progress
        self._prefix = profile.get("prompt_prefix", "")
        self._suffix = profile.get("prompt_suffix", "")
        self._base_url = (
            profile.get("base_url") or profile.get("api_base_url") or self.BASE_URL
        ).rstrip("/")
        try:
            self._poll_interval = float(profile.get("poll_interval", 2) or 2)
        except (TypeError, ValueError):
            self._poll_interval = 2.0
        try:
            self._timeout = float(profile.get("timeout_seconds") or 0)
        except (TypeError, ValueError):
            self._timeout = 0.0
        self._concurrency = profile.get("concurrency", 1)

    def run(self, inputs: list[InputFile]) -> list[OutputFile]:
        self._validate_preflight()

        import requests

        if self._concurrency > 1:
            from . import runner

            return runner.run_batch(self, inputs)

        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {self._resolve_api_key()}"

        endpoint = self._profile["endpoint"]
        params = dict(self._profile.get("parameters", {}))
        media_type = self._profile.get("media_type", "") or "image"
        self._output_dir.mkdir(parents=True, exist_ok=True)

        results: list[OutputFile] = []
        total = len(inputs)

        for idx, item in enumerate(inputs):
            stem = item.path.stem
            current = idx + 1
            prefix = f"[{current}/{total}]"
            rel_dir = str(item.metadata.get("relative_dir", "") or "")
            dest_dir = self._output_dir / rel_dir if rel_dir else self._output_dir
            ts = self._now_string()
            ext = self._default_extension(media_type)
            expected = dest_dir / f"{ts}-{stem}-{idx}{ext}"

            prompt = f"{self._prefix}{item.prompt}{self._suffix}".strip()
            if not prompt and self._profile.get("prompt") != "none":
                results.append(error_result(
                    self, item, idx, total, media_type, expected, "empty_prompt",
                    "Empty prompt after applying prefix/suffix", prompt=prompt,
                ))
                continue

            self._emit(f"{prefix} 📝 Prompt: {prompt}")

            payload = None
            made: dict = {}
            try:
                if media_type in _CHAT_MEDIA_TYPES:
                    self._emit(f"{prefix} 📡 Calling Evolink.AI chat API...")
                    content = self._run_chat(session, endpoint, params, prompt, item, media_type, made)
                    dest = dest_dir / f"{ts}-{stem}-{idx}.txt"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(content, encoding="utf-8")
                    self._emit(f"{prefix} 💾 Saved: {dest.name}", current=current, total=total, saved_path=dest)
                    results.append(
                        OutputFile(
                            source_path=item.path,
                            path=dest,
                            status="ok",
                            media_type=media_type,
                        )
                    )
                    continue

                self._emit(f"{prefix} 📡 Calling Evolink.AI API...")
                payload = self._build_task_payload(params, prompt, item, endpoint)
                saved = self._run_task(session, payload, media_type, stem, idx, prefix, current, total, rel_dir, expected, made)
                if not saved:
                    results.append(error_result(
                        self, item, idx, total, media_type, expected, "no_output",
                        "No output returned from Evolink.AI", prompt=prompt, payload=payload, made=made,
                    ))
                else:
                    for saved_path in saved:
                        results.append(
                            OutputFile(
                                source_path=item.path,
                                path=saved_path,
                                status="ok",
                                media_type=media_type,
                                metadata={"api_payload": payload},
                            )
                        )
                    continue

            except Exception as exc:
                self._emit(f"{prefix} Error: {exc}", level="error", current=current, total=total)
                results.append(error_result(
                    self, item, idx, total, media_type, expected, "provider_call",
                    str(exc), prompt=prompt, payload=payload, made=made, error=exc,
                ))

        return results

    def _now_string(self) -> str:
        return datetime.now().strftime("%y%m%d_%H%M%S")

    def _run_task(
        self,
        session,
        payload: dict,
        media_type: str,
        stem: str,
        idx: int,
        prefix: str,
        current: int,
        total: int,
        rel_dir: str,
        expected: Path,
        made: dict | None = None,
    ) -> list[Path]:
        made = {} if made is None else made
        task_path = _TASK_PATHS.get(media_type, _TASK_PATHS["image"])
        response = session.post(f"{self._base_url}{task_path}", json=payload, timeout=60)
        if not response.ok:
            raise RuntimeError(self._error_text(response, f"Evolink.AI HTTP {response.status_code}"))
        body = response.json()
        task_id = body.get("id") or body.get("task_id")
        if not task_id:
            raise RuntimeError("No task ID in Evolink.AI response")
        made["task_id"] = task_id
        self._emit(f"{prefix} ⏳ Task created: {task_id}")

        started = time.monotonic()
        last_progress = None
        while True:
            if self._timeout and time.monotonic() - started > self._timeout:
                raise RuntimeError(f"Task {task_id} timed out after {self._timeout}s")
            task_response = session.get(f"{self._base_url}/v1/tasks/{task_id}", timeout=60)
            if not task_response.ok:
                raise RuntimeError(self._error_text(task_response, f"Task poll HTTP {task_response.status_code}"))
            task = task_response.json()
            status = task.get("status", "")
            made["task"] = task
            progress = task.get("progress")
            if progress != last_progress:
                last_progress = progress
                self._emit(f"{prefix} ⏳ Task {status} ({progress}%)")
            if status == "completed":
                self._emit(f"{prefix} ✅ Task completed")
                urls = task.get("results") or []
                return self._save_results(urls, media_type, stem, idx, prefix, current, total, rel_dir, payload)
            if status == "failed":
                error = task.get("error") or {}
                raise RuntimeError(f"Task failed: {error.get('message') or error.get('code') or 'unknown error'}")
            time.sleep(self._poll_interval)

    def _run_chat(
        self,
        session,
        endpoint: str,
        params: dict,
        prompt: str,
        item: InputFile,
        media_type: str,
        made: dict | None = None,
    ) -> str:
        body = self._split_nested(params, {"prompt_prefix", "prompt_suffix"})
        body["model"] = endpoint
        claude = endpoint.startswith("claude-")
        body["messages"] = self._build_claude_messages(prompt, item, media_type) if claude else self._build_messages(prompt, item, media_type)
        if claude:
            body.setdefault("max_tokens", 4096)
        if made is not None:
            made["request"] = body
        if claude:
            return self._post_claude(session, body)
        response = session.post(f"{self._base_url}/v1/chat/completions", json=body, timeout=120)
        if not response.ok:
            raise RuntimeError(self._error_text(response, f"Evolink.AI HTTP {response.status_code}"))
        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("No content in Evolink.AI chat response") from None
        if not content:
            raise RuntimeError("Empty content in Evolink.AI chat response")
        return content

    def _post_claude(self, session, body: dict) -> str:
        response = session.post(f"{self._base_url}/v1/messages", json=body, timeout=120)
        if not response.ok:
            raise RuntimeError(self._error_text(response, f"Evolink.AI HTTP {response.status_code}"))
        blocks = response.json().get("content") or []
        content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if not content:
            raise RuntimeError("No text in Evolink.AI messages response")
        return content

    def _save_results(
        self,
        urls,
        media_type: str,
        stem: str,
        idx: int,
        prefix: str,
        current: int,
        total: int,
        rel_dir: str,
        api_payload: dict | None = None,
    ) -> list[Path]:
        if not urls:
            return []
        dest_dir = self._output_dir / rel_dir if rel_dir else self._output_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%y%m%d_%H%M%S")
        saved = []
        for i, url in enumerate(urls):
            if not isinstance(url, str):
                continue
            self._emit(f"{prefix} ⬇️  Downloading...")
            with urllib.request.urlopen(url, timeout=300, context=ssl.create_default_context(cafile=certifi.where())) as stream:
                data = stream.read()
            ext = self._sniff_extension(data, media_type)
            suffix = "" if len(urls) == 1 else f"_{i}"
            dest = dest_dir / f"{ts}-{stem}-{idx}{suffix}{ext}"
            part = dest.with_name(f".{dest.name}.part")
            try:
                with open(part, "wb") as f:
                    f.write(data)
                os.replace(part, dest)
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            self._emit(
                f"{prefix} 💾 Saved: {dest.name}",
                current=current,
                total=total,
                saved_path=dest,
                api_payload=api_payload,
            )
            saved.append(dest)
        return saved

    def _sniff_extension(self, data: bytes, media_type: str) -> str:
        for magic, ext in (
            (b"\xff\xd8\xff", ".jpg"),
            (b"\x89PNG\r\n\x1a\n", ".png"),
            (b"GIF87a", ".gif"),
            (b"GIF89a", ".gif"),
            (b"ID3", ".mp3"),
            (b"OggS", ".ogg"),
            (b"fLaC", ".flac"),
            (b"<svg", ".svg"),
            (b"<?xml", ".svg"),
        ):
            if data.startswith(magic):
                return ext
        if data[:4] == b"RIFF" and data[8:12] in (b"WEBP", b"WAVE"):
            return ".webp" if data[8:12] == b"WEBP" else ".wav"
        if data[4:8] == b"ftyp":
            return ".mp4"
        output_format = (
            str(self._profile.get("parameters", {}).get("output_format", "") or "")
            .strip()
            .lstrip(".")
            .lower()
        )
        if output_format and all(c.isalnum() for c in output_format):
            return f".{output_format}"
        return _DEFAULT_EXTENSIONS.get(media_type, ".png")

    def _default_extension(self, media_type: str) -> str:
        output_format = (
            str(self._profile.get("parameters", {}).get("output_format", "") or "")
            .strip()
            .lstrip(".")
            .lower()
        )
        if output_format and all(c.isalnum() for c in output_format):
            return f".{output_format}"
        return _DEFAULT_EXTENSIONS.get(media_type, ".png")

    def _error_text(self, response, fallback: str) -> str:
        try:
            data = response.json()
            error = data.get("error") or {}
            message = error.get("message") or data.get("message") or ""
            return message or fallback
        except ValueError:
            return fallback

    def _validate_preflight(self):
        if not self._profile.get("endpoint"):
            raise EngineError("Missing or empty 'endpoint' in profile")
        if (
            isinstance(self._concurrency, bool)
            or not isinstance(self._concurrency, int)
            or self._concurrency < 1
        ):
            raise EngineError(
                f"Invalid 'concurrency' in profile: {self._concurrency!r} — "
                "must be a whole number >= 1"
            )
        try:
            importlib.import_module("requests")
        except ImportError:
            raise EngineError("requests not installed. Run: pip install requests") from None
        if not self._resolve_api_key():
            raise EngineError(f"{self.API_KEY_ENV_VAR} not set in environment or .env file")

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        return os.environ.get(self.API_KEY_ENV_VAR, "")

    def _emit(
        self,
        message: str,
        level: str = "info",
        current: int = 0,
        total: int = 0,
        saved_path: Path | None = None,
        api_payload: dict | None = None,
    ):
        if self._on_progress:
            self._on_progress(
                ProgressEvent(
                    message=message,
                    level=level,
                    current=current,
                    total=total,
                    saved_path=saved_path,
                    api_payload=api_payload,
                )
            )
