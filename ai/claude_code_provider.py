"""Claude through the user's own Claude Code login (their Claude plan).

The tutor never touches a token. It starts the unmodified `claude` program in
print mode with streaming JSON on stdin and stdout, keeps that process open
while the tutor is on, and sends each question (text plus screenshots) as one
user message. Claude Code holds the conversation, so Clicky's own history is
not re-sent.

Why one long-lived process: a fresh `claude -p` per question pays several
seconds of startup every time. A kept session pays it once.

Safety choices:
  * ``--tools ""`` gives Claude no tools at all, so it can only answer in text.
  * ``--strict-mcp-config`` and ``--disable-slash-commands`` keep the user's
    MCP servers and skills out of the tutor session.
  * The process runs in its own empty folder, so no project CLAUDE.md or
    project hooks load.
  * ANTHROPIC_API_KEY is removed from the child's environment, so usage
    always goes to the plan login and never to a paid API key by accident.
"""
from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import AsyncIterator, List, Optional

from ai.base_provider import BaseLLMProvider, Message
from storage import setting

_log = logging.getLogger("clicky.claude_code")

DEFAULT_MODEL = "sonnet"
# A long session piles screenshots into the context. Starting fresh after this
# many questions keeps answers fast; the learner profile reloads each time.
MAX_TURNS_PER_SESSION = 25
# A turn that never sends its final event is treated as a dead process.
TURN_TIMEOUT_S = 120
_STREAM_LIMIT = 32 * 1024 * 1024   # one JSON line can carry a long answer


def _session_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    path = Path(base) / "ClickyTutor" / "claude-session"
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_claude() -> Optional[str]:
    """Path of the claude executable, or None when Claude Code is missing."""
    configured = setting("claude_code_path", "")
    if configured and Path(configured).exists():
        return configured
    return shutil.which("claude")


class ClaudeCodeError(RuntimeError):
    pass


class _Session:
    """One running `claude -p` process with a fixed system prompt."""

    def __init__(self, exe: str, system_prompt: str, model: str):
        self.exe = exe
        self.system_prompt = system_prompt
        self.model = model
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.turns = 0
        self.dirty = False          # a turn was abandoned before its result
        self.lock = asyncio.Lock()
        self._prompt_file: Optional[Path] = None

    async def start(self):
        folder = _session_dir()
        fd, name = tempfile.mkstemp(prefix="system-", suffix=".md", dir=folder)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(self.system_prompt)
        self._prompt_file = Path(name)
        args = [
            self.exe, "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--system-prompt-file", str(self._prompt_file),
            "--tools", "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--model", self.model,
        ]
        effort = setting("claude_code_effort", "low")
        if effort:
            args += ["--effort", effort]
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
        _log.info("starting Claude Code session (model=%s)", self.model)
        self.proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(folder),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_LIMIT,
        )
        self.turns = 0
        self.dirty = False

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def stop(self):
        proc, self.proc = self.proc, None
        if proc and proc.returncode is None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(proc.wait(), 3)
            except asyncio.TimeoutError:
                proc.kill()
        if self._prompt_file:
            try:
                self._prompt_file.unlink()
            except OSError:
                pass
            self._prompt_file = None

    def kill_now(self):
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.kill()
            except Exception:
                pass

    async def _stderr_tail(self) -> str:
        if not self.proc or not self.proc.stderr:
            return ""
        try:
            data = await asyncio.wait_for(self.proc.stderr.read(4000), 1)
            return data.decode("utf-8", "replace").strip()
        except Exception:
            return ""

    async def drain(self):
        """Read and drop the rest of an abandoned turn, up to its result."""
        try:
            while True:
                line = await asyncio.wait_for(self.proc.stdout.readline(), 30)
                if not line:
                    raise ClaudeCodeError("Claude Code closed")
                if json.loads(line).get("type") == "result":
                    break
            self.dirty = False
        except Exception:
            await self.stop()

    async def ask(self, content: list) -> AsyncIterator[str]:
        message = {"type": "user", "message": {"role": "user", "content": content}}
        self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        await self.proc.stdin.drain()
        self.turns += 1
        self.dirty = True
        got_text = False
        while True:
            try:
                line = await asyncio.wait_for(self.proc.stdout.readline(), TURN_TIMEOUT_S)
            except asyncio.TimeoutError:
                await self.stop()
                raise ClaudeCodeError("Claude Code did not answer in time")
            if not line:
                tail = await self._stderr_tail()
                await self.stop()
                raise ClaudeCodeError(
                    "Claude Code stopped unexpectedly" + (f": {tail}" if tail else "")
                )
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "stream_event":
                delta = event.get("event", {}).get("delta", {})
                if delta.get("type") == "text_delta" and delta.get("text"):
                    got_text = True
                    yield delta["text"]
            elif kind == "assistant" and not got_text:
                # Partial messages missing (older Claude Code): fall back to
                # the whole message once it arrives.
                for block in event.get("message", {}).get("content", []):
                    if block.get("type") == "text" and block.get("text"):
                        got_text = True
                        yield block["text"]
            elif kind == "result":
                self.dirty = False
                if event.get("is_error"):
                    detail = event.get("result") or event.get("subtype") or "unknown error"
                    raise ClaudeCodeError(f"Claude Code reported an error: {detail}")
                if not got_text and event.get("result"):
                    yield event["result"]
                return
            elif kind == "system" and event.get("subtype") == "api_retry":
                _log.info("Claude Code retrying (%s)", event.get("error"))


class ClaudeCodeProvider(BaseLLMProvider):
    """Streams answers from Claude Code using the user's own plan login."""

    def __init__(self):
        self._sessions: dict[str, _Session] = {}
        atexit.register(self._kill_all)

    @staticmethod
    def _key(system_prompt: str) -> str:
        # The tutor and the pointing locator use different system prompts.
        # Keying on the prompt's first line (its role sentence) keeps each in
        # its own session, so locator questions never land in the tutoring
        # conversation, while per-turn context further down (window title,
        # date) does not restart the session.
        first = system_prompt.strip().split("\n", 1)[0][:200]
        return hashlib.sha1(first.encode("utf-8")).hexdigest()

    @staticmethod
    def _turn_context(base: str, current: str) -> str:
        """Lines of this turn's system prompt that the session has not seen."""
        if current == base:
            return ""
        seen = set(base.splitlines())
        new = [ln for ln in current.splitlines() if ln.strip() and ln not in seen]
        return "\n".join(new)

    async def _session_for(self, system_prompt: str, model: str) -> _Session:
        exe = find_claude()
        if not exe:
            raise ClaudeCodeError(
                "Claude Code is not installed or not on PATH. Install it and sign "
                "in once by running `claude` in a terminal."
            )
        key = self._key(system_prompt)
        session = self._sessions.get(key)
        stale = (
            session is None
            or not session.alive
            or session.model != model
            or session.turns >= MAX_TURNS_PER_SESSION
        )
        if session and not stale and session.dirty:
            async with session.lock:
                await session.drain()
            stale = not session.alive
        if stale:
            if session:
                await session.stop()
            session = _Session(exe, system_prompt, model)
            await session.start()
            self._sessions[key] = session
        return session

    async def stream_response(
        self,
        user_text: str,
        screenshots_b64: List[str],
        history: List[Message],
        system_prompt: str,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        model = (model if model and not model.startswith("gpt") else None) \
            or setting("claude_code_model", DEFAULT_MODEL)
        session = await self._session_for(system_prompt, model)
        content: list = [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/jpeg", "data": img}}
            for img in screenshots_b64
        ]
        extra = self._turn_context(session.system_prompt, system_prompt)
        text = user_text
        if extra:
            text = f"<context for this question>\n{extra}\n</context>\n\n{user_text}"
        content.append({"type": "text", "text": text})
        async with session.lock:
            async for chunk in session.ask(content):
                yield chunk

    async def health_check(self) -> bool:
        return find_claude() is not None

    async def shutdown(self):
        for session in list(self._sessions.values()):
            await session.stop()
        self._sessions.clear()

    def _kill_all(self):
        for session in self._sessions.values():
            session.kill_now()

    # Clicky calls close() when it retires a provider.
    close = shutdown
