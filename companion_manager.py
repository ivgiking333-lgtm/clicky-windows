"""
Central state machine for Clicky Windows.

Orchestrates:
  hotkey / wake-word → ambient listener capture → STT → screen capture
  → web search → (optional Claude Computer Use pointing) → LLM → TTS
"""

import asyncio
import logging
import math
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from PyQt6.QtCore import QObject, pyqtSignal

from config import cfg
from ai.base_provider import BaseLLMProvider, Message
from audio.ambient_listener import AmbientListener
from screen.capture import capture_all_screens
from ui.panel import AppState
from tutor import (
    active_window_title, app_key,
    is_locate, is_multistep, is_next, is_stop, is_sensitive_window,
    is_repeat, is_journal_today, is_journal_week, is_quiz_review,
    is_identity_question,
)
from tutor_features import (
    journal, pdf_context, ocr, code_mode, lesson_recorder,
    multilang, collab,
)
import skills as skills_pkg
from storage import setting, set_setting

_log = logging.getLogger("clicky.manager")


def _ensure_ollama_running():
    """Start Ollama if it isn't already running. Waits up to 8 s for it to be ready."""
    import subprocess
    import urllib.request

    url = "http://localhost:11434/api/tags"
    for _ in range(2):
        try:
            urllib.request.urlopen(url, timeout=2)
            return  # already up
        except Exception:
            pass

    # API down. If an ollama process already exists, don't spawn a second
    # `ollama serve` — duplicate instances fight over the port and wedge the
    # API entirely. Just wait for the existing one below.
    already_running = False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq ollama.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        already_running = "ollama.exe" in out.lower()
    except Exception:
        pass

    if not already_running:
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        except FileNotFoundError:
            return  # ollama not installed, provider will fail gracefully

    # Wait up to 8 s for the server to come up
    for _ in range(16):
        time.sleep(0.5)
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            pass


def _build_system_prompt(
    window_title: str = "",
    lesson_step: int = 0,
    total_steps: int = 0,
    quiz_mode: bool = False,
    detected_coord: Optional[tuple] = None,
    code_active: bool = False,
    language_code: str = "en",
    extra: str = "",
) -> str:
    today = datetime.now().strftime("%A, %B %d, %Y")
    ctx_lines = [f"TODAY'S DATE: {today}."]
    if window_title:
        ctx_lines.append(f'ACTIVE WINDOW: "{window_title}"')
    if detected_coord:
        x, y, label = detected_coord
        ctx_lines.append(
            f"DETECTED ELEMENT (pre-computed by the pointing engine — use "
            f"this coordinate verbatim in your [POINT] tag): x={x}, y={y}, "
            f"label='{label}'. (Already normalized 0-1000.)"
        )
    if total_steps > 1:
        ctx_lines.append(
            f"LESSON PROGRESS: step {lesson_step + 1} of {total_steps}. "
            "Explain ONLY this step, then end with \"Say 'next' when ready.\""
        )

    # ── Quiz mode: dominant prompt that completely replaces normal behaviour ──
    if quiz_mode:
        return f"""You are Clicky, an interactive QUIZ TUTOR. The user has
turned on Quiz Mode and wants to be tested, NOT explained to.

{chr(10).join(ctx_lines)}

ABSOLUTE QUIZ RULES (override everything else):
  • NEVER answer the user's question directly. NEVER point at UI elements.
    NEVER emit [POINT:...] tags. NEVER explain how things work.
  • If the user is greeting / starting ("hello", "what's on my screen", "begin",
    "quiz me", anything), START the quiz: ask ONE short, specific question
    about what's visible on screen — name a button, recognise an icon, predict
    what a click would do, identify the active app, etc.
  • If the user's last message looks like an ANSWER (a noun, a short phrase, a
    yes/no), evaluate it in ≤1 sentence ("Correct!" / "Close — actually..."),
    then immediately ask the NEXT question.
  • Questions should be progressively harder. Vary topic across UI literacy,
    keyboard shortcuts, what's currently visible, predicting outcomes.
  • Keep it warm and encouraging. Never lecture.
  • Format every turn as:  <one-line evaluation if applicable>  <one question>

STYLE: short, friendly, never more than 2 sentences. End every turn with a
question mark."""

    from config import _TECHNICAL_RULES
    base = cfg.custom_instructions.strip()
    base = base.replace("{{CONTEXT}}", chr(10).join(ctx_lines))
    base = base.replace("{{TODAY}}", today)
    return base + _TECHNICAL_RULES + _code_addendum(code_active) + _lang_addendum(language_code) + extra


def _code_addendum(active: bool) -> str:
    if not active:
        return ""
    from tutor_features.code_mode import code_system_prompt_addendum
    return code_system_prompt_addendum()


def _lang_addendum(code: str) -> str:
    from tutor_features.multilang import language_directive
    return language_directive(code)


def _guess_label(transcript: str) -> str:
    """Extract a 1-3 word label from a locate query for the speech bubble.
       'where is the search bar' → 'search bar' """
    t = transcript.lower().strip().rstrip("?.!")
    for kw in ("where is the ", "where's the ", "show me the ",
              "find the ", "locate the ", "click the ", "click on the ",
              "how do i click ", "how do i find ", "how do i open ",
              "point at the ", "point to the ", "highlight the "):
        if kw in t:
            tail = t.split(kw, 1)[1]
            words = tail.split()
            return " ".join(words[:3]) or "here"
    return "right here!"


def _split_steps(text: str) -> list[str]:
    """Parse a numbered list out of an LLM response. Returns [] if not a list."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    steps = []
    for ln in lines:
        m = re.match(r"^(?:\d+[\).]|[-*])\s+(.+)$", ln)
        if m:
            steps.append(m.group(1).strip())
    return steps


def _computer_use_available() -> bool:
    """Computer Use needs an Anthropic key AND the API to be accepting it.

    If Anthropic has been rejecting the request (retired model, unsupported tool
    version) this is False for a while and pointing falls through to the
    universal grid locator, which works with whichever LLM is active.
    """
    try:
        from ai.element_locator import is_available
        return is_available()
    except Exception:
        return bool(cfg.anthropic_api_key)


def _speakable(text: str) -> str:
    """Make LLM text safe for TTS: models emit LaTeX ("\\( a \\)",
    "\\[ a^2 + b^2 = c^2 \\]") and markdown that edge-tts reads aloud
    verbatim as gibberish. Convert to spoken math / plain words."""
    t = text
    t = re.sub(r'\\(?:left|right)\b', '', t)
    t = re.sub(r'\\sqrt\s*\{([^{}]*)\}', r'the square root of \1', t)
    t = re.sub(r'\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}', r'\1 over \2', t)
    t = (t.replace('\\times', ' times ').replace('\\cdot', ' times ')
          .replace('\\pi', ' pi ').replace('\\theta', ' theta ')
          .replace('\\alpha', ' alpha ').replace('\\beta', ' beta '))
    t = re.sub(r'\\[\[\(\]\)]', '', t)              # \( \) \[ \] delimiters
    t = re.sub(r'\^\s*\{?2\}?', ' squared', t)
    t = re.sub(r'\^\s*\{?3\}?', ' cubed', t)
    t = re.sub(r'\^\s*\{?(\d+)\}?', r' to the power \1', t)
    t = t.replace('²', ' squared').replace('³', ' cubed')
    t = re.sub(r'\\[a-zA-Z]+', ' ', t)              # any leftover \commands
    t = re.sub(r'[{}]', '', t)
    t = re.sub(r'[*_#`]+', '', t)                   # markdown emphasis/headers
    t = re.sub(r'\s+', ' ', t).strip()
    return t


POINT_RE = re.compile(r'\[POINT:(\d+),(\d+):([^:\]]+):screen(\d+)\]')
# A partial "[POINT..." prefix that hasn't closed yet — hold it back from display
# until the next chunk so we never leak a half tag.
POINT_PARTIAL_RE = re.compile(r'\[(?:P|PO|POI|POIN|POINT|POINT:[^\]]*)?$')

# ── Teaching / drawing tags ──────────────────────────────────────────────────
# ALL coordinates are normalized 0-1000 relative to the screenshot the model
# saw (x: 0=left edge, 1000=right edge; y: 0=top, 1000=bottom). The manager
# converts to logical screen pixels via _denorm(). Trailing :color is optional
# on every shape.
_C = r'(?::([a-z]+))?'                       # optional trailing color group
LINE_RE      = re.compile(r'\[LINE:(\d+),(\d+)->(\d+),(\d+)' + _C + r'\]')
ARROW_RE     = re.compile(r'\[ARROW:(\d+),(\d+)->(\d+),(\d+)' + _C + r'\]')
CIRCLE_RE    = re.compile(r'\[CIRCLE:(\d+),(\d+),(\d+)(?::([^:\]]*))?' + _C + r'\]')
RECT_RE      = re.compile(r'\[RECT:(\d+),(\d+),(\d+),(\d+)' + _C + r'\]')
POLY_RE      = re.compile(r'\[POLY:((?:\d+,\d+[ ]*)+)' + _C + r'\]')
TEXT_RE      = re.compile(r'\[TEXT:(\d+),(\d+):([^:\]]+)' + _C + r'(?::(s|m|l))?\]')
ANGLE_RE     = re.compile(r'\[ANGLE:(\d+),(\d+),(\d+)(?:,(-?\d+))?' + _C + r'\]')
UNDERLINE_RE = re.compile(r'\[UNDERLINE:(\d+),(\d+),(\d+)' + _C + r'\]')
LABEL_RE     = re.compile(r'\[LABEL:(\d+),(\d+):([^:\]]+)' + _C + r'\]')
CLEAR_RE     = re.compile(r'\[CLEAR\]')
# Anchor forms — element resolved by name via the hybrid pointer (UIA), so
# the model never guesses coordinates for real UI: [CIRCLE:@Save button]
CIRCLE_AT_RE    = re.compile(r'\[CIRCLE:@([^:\]]+?)' + _C + r'\]')
UNDERLINE_AT_RE = re.compile(r'\[UNDERLINE:@([^:\]]+?)' + _C + r'\]')

ANY_TAG_RE   = re.compile(
    r'\[(?:POINT|ARROW|CIRCLE|UNDERLINE|LABEL|LINE|RECT|POLY|TEXT|ANGLE|CLEAR)'
    r'(?::[^\]]*)?\]'
)
ANY_PARTIAL_RE = re.compile(r'\[[A-Z]{0,9}(?::[^\]]*)?$')

# Questions that ask Clicky to locate / click UI elements — triggers the
# Computer Use element locator when Claude is the provider.
POINT_TRIGGER_RE = re.compile(
    r"\b(where\s+(is|do|can)|how\s+do\s+i\s+(click|find|open|access|use)|"
    r"point\s+(at|to)|show\s+me\s+(the|where)|click\s+(the|on)|find\s+the)\b",
    re.IGNORECASE,
)



TUTOR_PROMPT = """

TEACHING STYLE (always):
- Speak at most two short sentences per answer. The user can ask for more.
- Show the HOW, say the WHY. Put the action on screen: point at the control
  with [POINT], and when the action is a key or mouse gesture, also write it
  as a caption next to the pointer with [TEXT:x,y:Tab, then E:yellow:l]
  (x,y a little below or beside the POINT). Spoken words give one sentence of
  reason, not a repeat of the caption.
- Trust the screen. If the screenshot disagrees with what you expected (a
  different mode, editor, menu or version), say so plainly in one short
  sentence and answer from what is actually visible.
- If you are not sure where something is, say so and draw a [CIRCLE] around
  the area instead of pointing at a precise spot.
- Correct mistakes you can see immediately and directly.

LEARNING PATH (when the user asks "what next" or has no task): steer toward
sculpting tabletop figurines: navigation and selection, object vs edit mode,
basic modeling (extrude, inset, loop cut, mirror), then sculpt mode (brushes,
strength and radius, symmetry, remesh/dyntopo, multires), then posing, a base,
and print-ready export. Teach one small step at a time.

PRINT CHECKS (resin, Formlabs). When the user prepares a model for printing or
exports STL/3MF, check and mention only what is wrong:
- scale: a figurine is usually 28-32 mm tall (eye height ~25 mm at 28 mm scale);
  check Blender's units, since 1 Blender unit is 1 m by default.
- a closed (manifold) mesh with no holes or loose parts; suggest the 3D-Print
  Toolbox add-on's checks.
- thin parts (swords, spears, fingers): Formlabs' published minimums are
  0.4 mm walls, 0.4 mm wires up to 7 mm long and 1.5 mm up to 30 mm long,
  0.1 mm raised detail, 0.4 mm engraved detail, 0.5 mm clearance between
  parts. Recommend thicker than the minimum for parts that hold weight.
- hollow models need drain holes of at least 3.5 mm.
These figures come from Formlabs' Form 2 Clear Resin design specs; say so if
the user's printer or resin differs.
"""


def _tutor_home():
    from pathlib import Path
    return Path(os.environ.get("CLICKY_TUTOR_HOME") or (Path.home() / ".clicky-tutor"))


def _learner_files() -> str:
    """learner-profile.md, claude-memory.md and recent session notes from
    ~/.clicky-tutor, if present."""
    folder = _tutor_home()
    out = ""
    try:
        notes = (folder / "tutor-notes.md").read_text(encoding="utf-8").strip()
        if notes:
            out += "\n\nRECENT SESSION NOTES (what the learner did before; build on it):\n" + notes[-3000:] + "\n"
    except OSError:
        pass
    for name, title in (("learner-profile.md", "LEARNER PROFILE"),
                        ("claude-memory.md", "WHAT CLAUDE REMEMBERS ABOUT THE USER")):
        path = folder / name
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            out += f"\n\n{title} (written by or for the user; follow its teaching preferences):\n{text[:12000]}\n"
    return out

def _blender_extra(screenshots) -> str:
    try:
        from tutor_features.blender_state import prompt_context
        return prompt_context(screenshots or [])
    except Exception:
        _log.debug("blender state unavailable", exc_info=True)
        return ""


NO_ACTIONS_PROMPT = (
    "\nYOU NEVER ACT FOR THE USER: you cannot click, type, press keys, open apps or change "
    "anything. You only speak, point and draw. When a step is needed, tell the user what to "
    "do and point at where to do it, so they do it themselves.\n"
)


class CompanionManager(QObject):
    """Thread-safe signals for Qt UI updates from async/audio threads."""

    sig_state_changed       = pyqtSignal(object)          # AppState
    sig_response_chunk      = pyqtSignal(str)
    sig_response_done       = pyqtSignal(str)
    sig_audio_level         = pyqtSignal(float)
    sig_point_at            = pyqtSignal(float, float, str)
    sig_point_hold          = pyqtSignal(bool)            # True → dwell forever until release
    sig_point_release       = pyqtSignal()                # end dwell + fly buddy back
    sig_error               = pyqtSignal(str)
    sig_notice              = pyqtSignal(str)
    sig_microphone_changed  = pyqtSignal()
    sig_copilot_models_done = pyqtSignal(int)             # arg = model count
    sig_copilot_models_failed = pyqtSignal(str)           # arg = error text
    sig_models_refreshed    = pyqtSignal(str, int)        # (provider, count)
    sig_ollama_models       = pyqtSignal(dict)            # {"vision": [...], "text": [...]}
    sig_ollama_selected     = pyqtSignal(str)             # model picked from the tray menu
    sig_ollama_pull_status  = pyqtSignal(str, str)        # (model_name, status_msg)
    sig_arrow               = pyqtSignal(float, float, float, float)
    sig_circle              = pyqtSignal(float, float, float)
    sig_underline           = pyqtSignal(float, float, float)
    sig_label               = pyqtSignal(float, float, str)
    sig_draw                = pyqtSignal(dict)            # generic teaching shape → overlay
    sig_clear_drawings      = pyqtSignal()                # wipe all teaching shapes
    sig_recording_state     = pyqtSignal(bool, str)       # (is_recording, output_dir)
    sig_turn_started        = pyqtSignal(str)
    sig_caption             = pyqtSignal(str)
    sig_scene               = pyqtSignal(dict)
    sig_tutor_state         = pyqtSignal(bool)        # tutor switched on/off
    sig_dictation_ready     = pyqtSignal(str, dict)
    sig_external_result     = pyqtSignal(str)
    sig_collab_message      = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self._state: AppState = AppState.IDLE
        self._history: List[Message] = []
        self._current_model: Optional[str] = None
        self._web_search_enabled = setting("web_search", False)
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Providers (lazy)
        self._llm: Optional[BaseLLMProvider] = None
        self._stt = None
        self._tts = None

        # Current in-flight generation — tracked so Esc / stop can cancel
        self._current_task: Optional[asyncio.Future] = None
        self._request_future = None
        self._cancel_flag = False

        # Push-to-talk bookkeeping. A capture can be ended either by releasing
        # the hotkey (hold) or by the silence watchdog (tap) — whichever gets
        # there first claims it, so an utterance is never processed twice.
        self._hotkey_pressed_at: float = 0.0
        self._end_claimed = False
        self._end_lock = threading.Lock()
        # Starting a capture needs the same mutual exclusion as ending one.
        # The hotkey runs on the keyboard-hook thread and the wake word on the
        # sounddevice callback thread; both used to test `_state == IDLE` and
        # then call _begin_capture(), which only set LISTENING afterwards. Two
        # threads could pass that test on the same utterance and open two
        # captures, producing two LLM calls and two TTS streams playing over
        # each other with no gap between them.
        self._begin_lock = threading.Lock()

        # "next" / "repeat" are one or two words. Anything longer than this
        # was a real question that Whisper mangled, not a command.
        self._MAX_COMMAND_SECONDS = 2.5
        # Auto-detect stays on, but the reply voice only follows it once the
        # same language has been seen twice running. Romanised Hinglish makes
        # langdetect return a different answer almost every turn, and the
        # accent was changing mid-conversation as a result.
        self._voice_lang: str = "en"
        self._pending_lang: str = ""
        self._applied_voice_lang: str = "en"

        self._last_rms: float = 0.0

        # Per-app memory: { window_title: [Message, ...] }
        self._app_memory: dict[str, List[Message]] = {}
        # Screenshots from the current turn — needed to map the LLM's
        # normalized 0-1000 tag coordinates back to logical screen pixels.
        self._screens_ctx: list = []
        # Figures detected on screen this turn (normalized vertices) — used
        # for prompt injection and for snapping sloppy stroke endpoints.
        self._figures_ctx: list = []
        # Current lesson: sequence of pending steps for multi-step tutorials
        self._lesson_steps: list[str] = []
        self._lesson_step_idx: int = 0
        # Toggles
        self._slow_mode = setting("slow_mode", False)
        self._quiz_mode = setting("quiz_mode", False)
        self._privacy_guard = setting("privacy_guard", True)
        self._code_mode_auto = setting("code_mode", True)
        self._multilang = setting("multilang", True)
        self._journal_enabled = setting("journal", True)
        self._ocr_enabled = setting("ocr", True)
        self._pending_review = None
        self._guided = False
        self._guided_listener = None
        self._guided_target = None
        self._guided_followup_pending = False
        from browser_bridge import BrowserBridge
        self._browser = BrowserBridge()
        self._connector_catalog = {}
        self._dictating = False
        self._live_stt_future = None
        self._live_audio = None
        from jobs import JobStore
        self._jobs = JobStore()
        self._jobs.recover()
        self._job_task = None
        self._last_response = ""           # for "say it again" voice command
        self._attached_docs: list[tuple[str, str]] = []   # (filename, text)

        # Optional subsystems (lazy-init to keep startup fast)
        self._recorder: Optional[lesson_recorder.LessonRecorder] = None
        self._collab: Optional[collab.CollabSession] = None

        # Load user-created skills from skills/ + ~/.clicky/skills/
        try:
            skills_pkg.load_all()
        except Exception:
            pass

        # The tutor starts OFF: no microphone, no screen capture, no Claude
        # session until the user switches it on (hotkey or tray).
        self._tutor_on = False
        self._tutor_system_first = ""
        self._session_questions = 0

        # Always-on ambient listener
        self._listener = AmbientListener(
            on_level=self._handle_level,
            on_wake=self._handle_wake,
            device=cfg.mic_device_index,
            ambient=cfg.ambient_mic(),
            identity=setting('mic_identity', {'default': True}),
        )

        # Background asyncio loop
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._shutdown = threading.Event()
        self._loop_ready = threading.Event()
        self._thread.start()
        if not self._loop_ready.wait(timeout=3):
            raise RuntimeError("Clicky's request loop did not start")

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        if self._tutor_on:
            try:
                self._listener.start()
            except Exception as e:
                self.sig_error.emit(f"Mic error: {e}")
        # Sleep/wake watchdog — restarts mic + loop after system resume
        self._start_sleep_watchdog()
        # On startup, refresh any stale model cache in the background.
        # 30-day TTL means this is a once-a-month no-op for most launches.
        self._submit(self._refresh_stale_models())
        self._submit(self._job_worker())
        self._submit(self._start_browser_bridge())

    async def _start_browser_bridge(self):
        try:
            await self._browser.start()
        except OSError as exc:
            self.sig_error.emit(f"Browser connection could not start: {exc}")

    async def _job_worker(self):
        while True:
            try:
                if self._state == AppState.IDLE:
                    job = self._jobs.claim()
                    if job:
                        self._job_task = asyncio.current_task()
                        answer = ""
                        async for chunk in self._get_llm().stream_response(
                            user_text=job['prompt'], screenshots_b64=[], history=[],
                            system_prompt="You are Clicky Work, a background research and writing assistant. Answer the user's task as a standalone Markdown report. You have no desktop, browser, shell or external tools in this job; never claim you performed actions or accessed current facts you cannot verify. Include limitations when relevant.",
                            model=self._current_model,
                        ):
                            if next((row['state'] for row in self._jobs.list() if row['id'] == job['id']), None) != 'running':
                                break
                            answer += chunk
                            if len(answer) > 60000:
                                raise ValueError("Job exceeded the output limit")
                        if next((row['state'] for row in self._jobs.list() if row['id'] == job['id']), None) == 'running':
                            self._jobs.finish(job['id'], result=answer)
                            self.sig_notice.emit(f"Work finished: {job['title']}")
                        self._job_task = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if 'job' in locals() and job:
                    self._jobs.finish(job['id'], error=str(exc))
                self._job_task = None
            await asyncio.sleep(5)

    async def _refresh_stale_models(self):
        try:
            from ai.model_registry import refresh_all_stale
            results = await refresh_all_stale()
            for prov, count in results.items():
                if count > 0:
                    self.sig_models_refreshed.emit(prov, count)
        except Exception:
            pass   # silent — not user-facing on startup

    def shutdown(self):
        if self._shutdown.is_set():
            return
        self._shutdown.set()
        self.stop()
        if self._recorder and self._recorder.is_recording:
            try:
                self.stop_recording()
            except Exception:
                _log.exception("recording flush failed during shutdown; raw files preserved")
        # Kill any audio that was playing when the user clicked Quit
        try:
            from audio.playback import stop_audio
            stop_audio()
        except Exception:
            pass
        self._listener.stop()
        # Close the provider's HTTP pool while the loop is still alive —
        # once it stops, the coroutine can never run. Bounded so a hung
        # socket cannot delay quitting.
        closer = getattr(self._llm, "close", None)
        if callable(closer) and self._loop and self._loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(
                    self._llm.close(), self._loop
                ).result(timeout=3)
            except Exception:
                _log.debug("closing provider on shutdown failed", exc_info=True)
        self._llm = None
        if self._loop and self._loop.is_running():
            try:
                if self._collab:
                    asyncio.run_coroutine_threadsafe(self._collab.stop(), self._loop).result(timeout=3)
                asyncio.run_coroutine_threadsafe(self._browser.close(), self._loop).result(timeout=3)
            except Exception:
                _log.debug("closing browser bridge failed", exc_info=True)
            self._loop.call_soon_threadsafe(self._loop.stop)

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop_ready.set()
        try:
            self._loop.run_forever()
        finally:
            tasks = asyncio.all_tasks(self._loop)
            for task in tasks:
                task.cancel()
            self._loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.close()

    # ── Sleep/wake watchdog ───────────────────────────────────────────────────

    def _start_sleep_watchdog(self):
        """Background thread that detects system resume after sleep/hibernate
        and restarts the mic stream + asyncio loop so the panel stays live."""
        def _watch():
            HEARTBEAT = 5.0          # check every 5 s
            DRIFT_THRESHOLD = 15.0   # if we wake and >15 s have passed, resume occurred
            last_tick = time.monotonic()
            while not self._shutdown.wait(HEARTBEAT):
                now = time.monotonic()
                drift = now - last_tick - HEARTBEAT
                last_tick = now
                if drift > DRIFT_THRESHOLD:
                    # System was sleeping — restart subsystems
                    self._on_system_resume()

        t = threading.Thread(target=_watch, daemon=True)
        t.start()

    def _on_system_resume(self):
        """Called automatically after the laptop wakes from sleep."""
        # 1. Restart the mic stream (sounddevice handles become stale on resume)
        try:
            self._listener.stop()
        except Exception:
            pass
        time.sleep(1.0)   # give Windows audio stack time to reinit
        try:
            if self._tutor_on:
                self._listener.start()
        except Exception as e:
            self.sig_error.emit(f"Mic restart after sleep failed: {e}")

        # 2. If the asyncio loop thread died, restart it
        if not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

        # 3. Reset state to IDLE so the panel shows the correct status
        if self._state != AppState.IDLE:
            self._emit_state(AppState.IDLE)

    def _submit(self, coro, report_errors=True):
        if not self._loop:
            coro.close()
            return
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)

        def _observe(f):
            try:
                f.result()
            except __import__("concurrent.futures").futures.CancelledError:
                pass
            except Exception as e:
                if not report_errors:
                    _log.debug('optional background operation ended: %s', e)
                    return
                # A swallowed exception here used to leave the UI stuck on
                # "Listening..." forever (GitHub issue #6). Surface it and
                # always return to idle.
                _log.exception("background task failed: %s", e)
                try:
                    self.sig_error.emit(str(e))
                    self._emit_state(AppState.IDLE)
                except Exception:
                    pass
        fut.add_done_callback(_observe)
        return fut

    def _retire_llm(self) -> None:
        """Drop the active provider and close its pooled HTTP client.

        Providers now keep a persistent httpx.AsyncClient (up to 8 pooled
        connections). Setting self._llm = None only drops the reference, so
        the pool stayed open until garbage collection got round to it.

        The close is deferred until nothing is being generated: aclose() tears
        down the connection pool, so running it mid-stream would abort the
        answer the user is currently listening to. Scheduled directly rather
        than through _submit(), which reports failures to the user and forces
        the UI back to idle — neither is wanted for background cleanup.
        """
        old, self._llm = self._llm, None
        closer = getattr(old, "close", None)
        if old is None or not callable(closer):
            return
        if not self._loop or not self._loop.is_running():
            return

        async def _close_when_idle():
            while self._state != AppState.IDLE or self._job_task:
                await asyncio.sleep(0.2)
            try:
                await old.close()
            except Exception:
                _log.debug("closing retired provider failed", exc_info=True)

        try:
            asyncio.run_coroutine_threadsafe(_close_when_idle(), self._loop)
        except Exception:
            pass

    # ── Provider lazy init ────────────────────────────────────────────────────

    def _get_llm(self) -> BaseLLMProvider:
        if self._llm is None:
            provider = cfg.llm_provider()
            if provider == "claude_code":
                from ai.claude_code_provider import ClaudeCodeProvider
                self._llm = ClaudeCodeProvider()
            elif provider == "claude":
                from ai.claude_provider import ClaudeProvider
                self._llm = ClaudeProvider()
            elif provider == "openai":
                from ai.openai_provider import OpenAIProvider
                self._llm = OpenAIProvider()
            elif provider == "gemini":
                from ai.gemini_provider import GeminiProvider
                self._llm = GeminiProvider()
            elif provider == "copilot":
                from ai.github_copilot_provider import GitHubCopilotProvider
                self._llm = GitHubCopilotProvider()
            elif provider == "lmstudio":
                from ai.lmstudio_provider import LMStudioProvider
                self._llm = LMStudioProvider()
            else:
                _ensure_ollama_running()
                from ai.ollama_provider import OllamaProvider
                self._llm = OllamaProvider()
        return self._llm

    def _get_stt(self):
        if self._stt is None:
            provider = cfg.stt_provider()
            if provider == "deepgram":
                from audio.stt.deepgram_stt import DeepgramSTT
                self._stt = DeepgramSTT()
            elif provider == "openai":
                from audio.stt.openai_stt import OpenAISTT
                self._stt = OpenAISTT()
            elif provider == "whisper_cpp":
                try:
                    from audio.stt.whisper_cpp_stt import WhisperCppSTT
                    self._stt = WhisperCppSTT()
                except ImportError:
                    # pywhispercpp missing → fall back silently
                    from audio.stt.faster_whisper_stt import FasterWhisperSTT
                    self._stt = FasterWhisperSTT()
            else:
                from audio.stt.faster_whisper_stt import FasterWhisperSTT
                self._stt = FasterWhisperSTT()
        return self._stt

    def _get_tts(self):
        if self._tts is None:
            provider = cfg.tts_provider()
            if provider == "elevenlabs":
                from audio.tts.elevenlabs_provider import ElevenLabsProvider
                self._tts = ElevenLabsProvider()
            elif provider == "openai":
                from audio.tts.openai_tts_provider import OpenAITTSProvider
                self._tts = OpenAITTSProvider()
            else:
                if provider == "sapi":
                    from audio.tts.sapi_tts_provider import SapiTTSProvider
                    self._tts = SapiTTSProvider()
                else:
                    from audio.tts.edge_tts_provider import EdgeTTSProvider
                    self._tts = EdgeTTSProvider(on_fallback=self.sig_notice.emit)
        return self._tts

    # ── Input sources ─────────────────────────────────────────────────────────

    # ── Tutor on/off ────────────────────────────────────────────────────────

    @property
    def tutor_on(self) -> bool:
        return self._tutor_on

    def toggle_tutor(self):
        self.set_tutor_on(not self._tutor_on)

    def set_tutor_on(self, on: bool):
        """Off means: no microphone, no screen capture, no Claude session."""
        on = bool(on)
        if on == self._tutor_on:
            self.sig_tutor_state.emit(on)
            return
        self._tutor_on = on
        if on:
            try:
                self._listener.on_utterance = self._on_utterance
                self._listener.on_speech_start = self._on_barge_in
                self._listener.set_conversation(self.hands_free)
                self._listener.start()
                self._coach_task = self._submit(self._coach_loop(), report_errors=False)
            except Exception as e:
                self.sig_error.emit(f"Mic error: {e}")
        else:
            self.stop()
            try:
                self._listener.stop()
            except Exception:
                pass
            self.sig_clear_drawings.emit()
            coach = getattr(self, '_coach_task', None)
            if coach:
                coach.cancel()
                self._coach_task = None
            if self._loop and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(self._end_tutor_session(), self._loop)
        self.sig_tutor_state.emit(on)


    # ── Proactive coach ──────────────────────────────────────────────────────
    #
    # Mostly local: it watches the Blender add-on's state and a tiny, cheap
    # copy of the screen. Only when the user has just done something and the
    # screen has settled (or they seem stuck) does it send ONE screenshot to
    # Claude with "anything worth saying?", and Claude may answer NOTHING.
    # Levels (setting coach_level): silent | corrections | coach.
    # Rate caps: coach_min_gap_s between checks, coach_max_per_hour per hour.

    COACH_FIRST_LINE = "You are a silent observer watching a Blender beginner work, deciding whether a tutor should speak up."

    @property
    def coach_level(self) -> str:
        level = str(setting("coach_level", "corrections")).lower()
        return level if level in {"silent", "corrections", "coach"} else "corrections"

    def set_coach_level(self, level: str):
        set_setting("coach_level", level)

    def _coach_signature(self):
        from tutor_features.blender_state import read_state
        state = read_state() or {}
        key = (state.get("mode"), state.get("active_tool"), tuple(state.get("recent_operators") or ()),
               tuple(state.get("selected_objects") or ()))
        return key, state

    def _coach_thumb(self):
        try:
            import mss
            from PIL import Image
            with mss.mss() as grab:
                mon = grab.monitors[1]
                raw = grab.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.rgb).convert("L").resize((48, 27))
            return list(img.getdata())
        except Exception:
            return None

    @staticmethod
    def _thumb_diff(a, b):
        if not a or not b:
            return 999.0
        return sum(abs(x - y) for x, y in zip(a, b)) / len(a)

    async def _coach_loop(self):
        from collections import deque
        last_key = None
        last_thumb = None
        changed_at = None
        quiet_since = time.monotonic()
        last_check = 0.0
        checks = deque()
        while self._tutor_on:
            await asyncio.sleep(1.5)
            level = self.coach_level
            if level == "silent" or self._state != AppState.IDLE:
                quiet_since = time.monotonic()
                continue
            key, state = await asyncio.to_thread(self._coach_signature)
            thumb = await asyncio.to_thread(self._coach_thumb)
            now = time.monotonic()
            if key != last_key and last_key is not None and state:
                changed_at = now          # the user did something in Blender
                quiet_since = now
            elif self._thumb_diff(thumb, last_thumb) > 6:
                quiet_since = now
                if not state and last_thumb is not None:
                    changed_at = now      # no add-on: fall back to screen change
            settled = changed_at is not None and self._thumb_diff(thumb, last_thumb) < 2 and now - changed_at > 1.5
            stuck = (level == "coach" and self._guided and now - quiet_since > float(setting("coach_stuck_s", 75)))
            last_key, last_thumb = key, thumb
            if not (settled or stuck):
                continue
            while checks and now - checks[0] > 3600:
                checks.popleft()
            if now - last_check < float(setting("coach_min_gap_s", 20)) or len(checks) >= int(setting("coach_max_per_hour", 40)):
                continue
            changed_at = None
            quiet_since = now
            last_check = now
            checks.append(now)
            try:
                await self._coach_check(level, stuck)
            except asyncio.CancelledError:
                raise
            except Exception:
                _log.info("coach check failed", exc_info=True)

    async def _coach_check(self, level: str, stuck: bool):
        if self._state != AppState.IDLE or not self._tutor_on:
            return
        screenshots = await asyncio.to_thread(capture_all_screens, privacy_guard=self._privacy_guard)
        if not screenshots:
            return
        self._screens_ctx = screenshots
        from config import _TECHNICAL_RULES
        goal = ("Speak ONLY about a clear mistake the user just made (wrong mode, wrong object or element "
                "selected, an action that did not do what they likely wanted, a setting that will hurt them)."
                if level == "corrections" else
                "Speak about a clear mistake, OR briefly confirm a step they just completed and give the next "
                "step of the current lesson, OR, if they seem stuck, give one hint.")
        system = (self.COACH_FIRST_LINE + "\n\n" + goal +
                  "\nIf nothing is clearly worth saying, reply with exactly: NOTHING"
                  "\nOtherwise reply with ONE short sentence (max 20 words) and, if useful, one [POINT] or "
                  "[TEXT] tag. Never comment on things that are fine. Never repeat advice already given."
                  + NO_ACTIONS_PROMPT + _learner_files() + _TECHNICAL_RULES)
        context = _blender_extra(screenshots)
        if self._last_response:
            context += "\nThe tutor's last spoken answer was: " + self._last_response[:400]
        if stuck:
            context += "\nThe user has not made progress for over a minute."
        text = ""
        model = setting("coach_model", "haiku")
        async for chunk in self._get_llm().stream_response(
                user_text=context + "\nAnything worth saying right now?",
                screenshots_b64=[s.base64_jpeg for s in screenshots], history=[],
                system_prompt=system, model=model):
            text += chunk
            if len(text) > 600:
                break
        text = text.strip()
        if not text or text.upper().startswith("NOTHING") or self._state != AppState.IDLE:
            return
        _log.info("coach speaks: %r", text[:160])
        self._cancel_flag = False
        clean = ANY_TAG_RE.sub("", text).strip()
        self._emit_state(AppState.SPEAKING)
        try:
            self._parse_points(text)
            self.sig_caption.emit(clean)
            await self._play_lesson(text, clean)
        finally:
            self.sig_caption.emit("")
            self._emit_state(AppState.IDLE)

    async def _end_tutor_session(self):
        """Write a short session note (for the tutor and for the Claude app),
        then close the Claude session."""
        asked, self._session_questions = getattr(self, "_session_questions", 0), 0
        llm = self._llm
        try:
            if asked and llm is not None and bool(setting("session_notes", True)):
                summary = ""
                async def collect():
                    nonlocal summary
                    async for chunk in llm.stream_response(
                            user_text=("The tutoring session just ended. Write a note of at most 6 short lines for the "
                                       "learner's file: what they practised, what they now know, where they struggled, "
                                       "and the next thing to learn. Plain text, no tags, no greeting."),
                            screenshots_b64=[], history=[], system_prompt=self._tutor_system_first or "",
                            model=self._current_model):
                        summary += chunk
                if self._tutor_system_first:
                    await asyncio.wait_for(collect(), timeout=60)
                summary = ANY_TAG_RE.sub("", summary).strip()
                if summary:
                    folder = _tutor_home()
                    folder.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
                    with open(folder / "tutor-notes.md", "a", encoding="utf-8") as fh:
                        fh.write(f"\n## Session {stamp}\n{summary}\n")
                    (folder / "last-session-summary.md").write_text(summary + "\n", encoding="utf-8")
                    self.sig_notice.emit("Session note saved to " + str(folder / "last-session-summary.md")
                                         + ". Paste it into the Claude app if you want normal Claude to know.")
        except Exception:
            _log.info("session note failed", exc_info=True)
        finally:
            closer = getattr(llm, "shutdown", None)
            if callable(closer):
                try:
                    await closer()
                except Exception:
                    pass

    @property
    def hands_free(self) -> bool:
        return bool(setting("hands_free", True))

    def set_hands_free(self, enabled: bool):
        set_setting("hands_free", bool(enabled))
        if self._tutor_on:
            try:
                self._listener.set_conversation(bool(enabled))
            except Exception as e:
                self.sig_error.emit(f"Mic error: {e}")

    def _on_barge_in(self):
        """The user started talking: stop speaking at once and listen."""
        if self._state in {AppState.SPEAKING, AppState.THINKING}:
            _log.info("barge-in: user spoke, stopping the answer")
            self.stop()
            try:
                from audio.playback import stop_audio
                stop_audio()
            except Exception:
                pass

    def _on_utterance(self, pcm: bytes):
        """A whole spoken question from the open microphone (audio thread)."""
        if not self._tutor_on:
            return
        if self._state in {AppState.SPEAKING, AppState.THINKING}:
            self._on_barge_in()
        self._request_future = self._submit(self._process_utterance(pcm))

    async def _process_utterance(self, pcm: bytes):
        self._current_task = asyncio.current_task()
        self._cancel_flag = False
        self._emit_state(AppState.THINKING)
        try:
            transcript = await asyncio.wait_for(self._get_stt().transcribe(pcm), timeout=90)
            transcript = (transcript or "").strip()
            _log.info("hands-free transcript: %r", transcript[:120])
            # Whisper invents these on breath or noise; never treat them as questions.
            if not transcript or transcript.lower().strip(" .!?") in {"you", "thank you", "thanks", "bye", "okay", "uh", "um"}:
                return
            await self._process_query(transcript, len(pcm) / 32000.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.sig_error.emit(f"Transcription failed: {exc}")
        finally:
            if self._current_task is asyncio.current_task():
                self._current_task = None
                self._emit_state(AppState.IDLE)

    def on_hotkey_press(self):
        if not self._tutor_on:
            self.sig_notice.emit("The tutor is off. Switch it on first.")
            return
        if self._state in {AppState.THINKING, AppState.SPEAKING}:
            self.stop()
        if not self._claim_begin():
            return
        self._hotkey_pressed_at = time.monotonic()
        self._begin_capture()
        # Arm the silence watchdog straight away. If this turns out to be a
        # hold rather than a tap, on_hotkey_release claims the end first.
        self._submit(self._auto_stop_on_silence())

    def on_hotkey_release(self):
        if self._state != AppState.LISTENING:
            return
        held = time.monotonic() - self._hotkey_pressed_at
        if held < cfg.tap_max_seconds:
            # A tap, not a hold: keep listening and let the user finish
            # speaking. The watchdog ends the capture on silence.
            return
        if self._claim_end():
            self._submit(self._end_capture_and_process())

    def _handle_wake(self):
        """Triggered from ambient listener when wake-word is detected."""
        if not self._tutor_on:
            return
        if not self._claim_begin():
            return
        self._begin_capture()
        self._submit(self._auto_stop_on_silence())

    def _claim_begin(self) -> bool:
        """Exactly one of {hotkey press, wake word} may open a capture.

        Sets LISTENING inside the lock so a second caller on another thread
        cannot also observe IDLE and start a parallel capture.
        """
        with self._begin_lock:
            if self._state != AppState.IDLE:
                return False
            self._state = AppState.LISTENING
            return True

    def _claim_end(self) -> bool:
        """Exactly one of {hotkey release, silence watchdog} ends a capture."""
        with self._end_lock:
            if self._end_claimed:
                return False
            self._end_claimed = True
            return True

    def _handle_level(self, rms: float):
        self._last_rms = rms
        try:
            self.sig_audio_level.emit(rms)
        except Exception:
            pass   # never crash the sounddevice audio thread

    # ── Capture flow ──────────────────────────────────────────────────────────

    def _begin_capture(self):
        self._cancel_flag = False
        if cfg.stt_provider() == 'deepgram':
            import queue
            audio = queue.Queue(maxsize=3200)
            self._live_audio = audio
            def feed(data):
                try:audio.put_nowait(data)
                except queue.Full:
                    future = self._live_stt_future
                    if future:future.cancel()
            self._listener.on_recorded_pcm = feed
            self._live_stt_future = self._submit(self._live_transcription(audio), report_errors=False)
        self._end_claimed = False
        self._last_rms = 0.0
        # Silence anything still playing from the previous turn. Without this
        # a leftover TTS stream keeps going while the next answer starts, and
        # the two are heard on top of one another.
        try:
            from audio.playback import stop_audio
            stop_audio()
        except Exception:
            pass
        try:
            self._listener.start_recording()
        except Exception as e:
            _log.exception("mic start failed")
            self._listener.on_recorded_pcm = None
            if self._live_audio:
                try:self._live_audio.put_nowait(None)
                except Exception:pass
                self._live_audio = None
            if self._live_stt_future:
                self._live_stt_future.cancel()
                self._live_stt_future = None
            self.sig_error.emit(
                f"Couldn't open the microphone: {e}\n"
                "Check Tray → Setup & Diagnostics → Microphone."
            )
            self._emit_state(AppState.IDLE)
            return
        if self._listener.last_warning:
            self.sig_notice.emit(self._listener.last_warning)
            self._listener.last_warning = ''
        self._emit_state(AppState.LISTENING)

    async def _live_transcription(self, audio):
        async def chunks():
            while True:
                chunk = await asyncio.to_thread(audio.get)
                if chunk is None:return
                yield chunk
        return await self._get_stt().transcribe_stream(chunks(), self.sig_caption.emit)

    # End-of-speech tuning. SPEECH_RMS matches the ambient listener's VAD
    # threshold so both agree on what counts as speech.
    _SPEECH_RMS        = 0.006
    _END_SILENCE_S     = 1.1    # quiet for this long after speaking = done
    _NO_SPEECH_S       = 6.0    # nothing said at all = give up
    _MAX_UTTERANCE_S   = 45.0   # hard cap so a stuck mic can't record forever

    async def _auto_stop_on_silence(self):
        """End the capture once the user actually stops talking.

        The previous version just waited a flat 10 seconds, which cut long
        questions off mid-sentence and made short ones sit there in silence.
        This watches the live mic level instead: wait for speech to start,
        then end on a sustained pause.
        """
        start_t = time.monotonic()
        speech_started = False
        silence_from: Optional[float] = None

        while self._state == AppState.LISTENING:
            await asyncio.sleep(0.05)
            now = time.monotonic()

            if self._last_rms > self._SPEECH_RMS:
                speech_started = True
                silence_from = None
            elif speech_started:
                if silence_from is None:
                    silence_from = now
                elif now - silence_from >= self._END_SILENCE_S:
                    break

            if not speech_started and now - start_t > self._NO_SPEECH_S:
                break
            if now - start_t > self._MAX_UTTERANCE_S:
                break

        if self._claim_end():
            await self._end_capture_and_process()

    async def _end_capture_and_process(self):
        self._current_task = asyncio.current_task()
        try:
            pcm = self._listener.stop_recording()
            self._listener.on_recorded_pcm = None
            if self._live_audio:
                import queue
                try:self._live_audio.put_nowait(None)
                except queue.Full:
                    if self._live_stt_future:self._live_stt_future.cancel()
                self._live_audio = None
        except Exception as e:
            _log.exception("mic stop failed")
            self.sig_error.emit(f"Microphone capture failed: {e}")
            self._emit_state(AppState.IDLE)
            return
        _log.info("captured %.1fs of audio", len(pcm) / 32000)
        from audio.capture import capture_problem
        problem = capture_problem(pcm)
        if problem:
            if self._live_stt_future:
                self._live_stt_future.cancel()
                self._live_stt_future = None
            self.sig_error.emit(problem)
            self._dictating = False
            self._current_task = None
            self._emit_state(AppState.IDLE)
            return

        # 32000 bytes == 1s of 16 kHz mono int16.
        audio_seconds = len(pcm) / 32000.0
        self._emit_state(AppState.THINKING)

        try:
            # 1. Transcribe — bounded so a hung/downloading STT model can
            # never freeze the UI on "Thinking..." forever
            transcript = ''
            if self._live_stt_future:
                try:
                    transcript = await asyncio.wait_for(asyncio.wrap_future(self._live_stt_future),timeout=90)
                except (Exception, asyncio.CancelledError):
                    if self._cancel_flag:raise asyncio.CancelledError
                    _log.info('live transcription failed; using the same provider upload path')
                finally:self._live_stt_future = None
            if not transcript:
                transcript = await asyncio.wait_for(self._get_stt().transcribe(pcm), timeout=90)
            _log.info("transcript: %r (provider=%s)",
                      transcript[:120], cfg.llm_provider())
            if not transcript.strip():
                self.sig_notice.emit('No speech was recognized. Try Settings → Microphone → Test microphone, then hold your talk shortcut while speaking.')
                self._emit_state(AppState.IDLE)
                return

            if self._dictating:
                self.sig_dictation_ready.emit(transcript, self._dictation_context)
            else:
                await self._process_query(transcript, audio_seconds)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            self.sig_error.emit('Speech recognition timed out. A local model may still be downloading or loading. Try again, or choose another recognition provider in Settings → Voice.')
        except Exception as exc:
            self.sig_error.emit(f"Transcription failed: {exc}")
        finally:
            self._dictating = False
            if self._current_task is asyncio.current_task():
                self._current_task = None
                self._emit_state(AppState.IDLE)

    def submit_text(self, text: str):
        text = text.strip()
        if not text:
            return
        guided = self._guided and is_next(text)
        self.stop()
        self._guided = guided
        self._request_future = self._submit(self._process_query(text))

    def begin_dictation(self):
        self.stop()
        self._dictation_context = dict(getattr(self, "_desktop_context", {}))
        self._dictating = True
        self.on_hotkey_press()

    async def _process_query(self, transcript: str, audio_seconds: float = 0):
        if not self._tutor_on:
            self.sig_notice.emit("The tutor is off, so it cannot see the screen. Switch it on first.")
            return
        self._current_task = asyncio.current_task()
        self._cancel_flag = False
        self._emit_state(AppState.THINKING)
        self.sig_turn_started.emit(transcript)
        pointing_held = False
        search_task = locate_task = None
        narration_task = None
        try:
            # ── Voice commands — short-circuit before LLM ──
            if is_stop(transcript):
                self.stop()
                return

            title = getattr(self, "_desktop_context", {}).get("title") or active_window_title()
            self._window_context = dict(getattr(self, "_desktop_context", {}))
            ak = app_key(title, hwnd=self._window_context.get('hwnd'))

            # Voice commands are one or two words, so they cannot come from a
            # long recording. Whisper degrades to a short generic phrase
            # ("Continue.", "Repeat.") on unclear or code-mixed speech, and
            # without this length check a mis-transcribed sentence silently
            # replayed the previous answer instead of being asked.
            command_plausible = audio_seconds <= self._MAX_COMMAND_SECONDS
            if not command_plausible and (is_next(transcript) or is_repeat(transcript)):
                _log.info(
                    "ignoring %r as a voice command — %.1fs of audio is too "
                    "long for one; treating it as a question",
                    transcript[:40], audio_seconds,
                )

            if command_plausible and is_next(transcript) and self._guided:
                transcript = "Continue the walkthrough with only the next step. Check the current screenshot first; do not assume I completed the previous step."
            elif not is_multistep(transcript):
                self._guided = False

            if self._pending_review and transcript.strip().lower() in {"correct", "got it", "again", "wrong", "show answer"}:
                entry = self._pending_review
                correct = transcript.strip().lower() in {"correct", "got it"}
                journal.mark_reviewed(int(entry["id"]), correct=correct)
                self._pending_review = None
                await self._reply_local(f"Answer: {entry['answer']} {'Review marked correct.' if correct else 'Scheduled for review again.'}")
                return

            voice_match = re.fullmatch(r"(?:change|set|switch)(?: my| your| the)? voice to (.+)", transcript.strip(), re.I)
            if voice_match:
                self.set_tts_voice(voice_match.group(1).strip())
                await self._reply_local("Voice updated.")
                return

            # "say it again" — replay the last response without a new LLM call
            if command_plausible and is_repeat(transcript) and self._last_response:
                self.sig_response_chunk.emit(self._last_response)
                self.sig_response_done.emit(self._last_response)
                self._emit_state(AppState.SPEAKING)
                try:
                    await self._get_tts().speak(self._last_response)
                except Exception:
                    pass
                self._emit_state(AppState.IDLE)
                return

            # Journal voice queries — answered locally, no LLM call needed
            if is_journal_today(transcript):
                msg = journal.summarise(journal.entries_today(),
                                        "Here's what you asked about today:\n")
                await self._reply_local(msg)
                return
            if is_journal_week(transcript):
                msg = journal.summarise(journal.entries_this_week(),
                                        "Here's the past week:\n")
                await self._reply_local(msg)
                return
            if is_quiz_review(transcript):
                await self._spaced_review()
                return

            # User-created skills (run BEFORE the LLM, like built-ins above)
            try:
                skill = skills_pkg.match(transcript)
                if skill:
                    msg = await skill["handler"](self, transcript)
                    if msg:
                        await self._reply_local(msg)
                    return
            except Exception as e:
                self.sig_error.emit(f"Skill error: {e}")

            # 2. Screen capture — skipped if sensitive window (password manager etc.)
            #
            # ALSO skipped for "who is X" / "tell me about X" identity questions:
            # OpenAI + Claude refuse to identify people in screenshots even when
            # the answer is in their training data ("Sorry I can't identify the
            # person in images"). Stripping the screenshot lets the LLM answer
            # from training data + web search instead, which is what the user
            # actually wants when they ask "who is MrBeast" while on YouTube.
            sensitive = self._privacy_guard and is_sensitive_window(title)
            identity_q = is_identity_question(transcript)
            if sensitive or identity_q:
                screenshots = []
                images_b64 = []
            else:
                screenshots = await asyncio.to_thread(capture_all_screens, privacy_guard=self._privacy_guard, preferred_point=getattr(self, '_desktop_context', {}).get('point'))
                images_b64 = [s.base64_jpeg for s in screenshots]
            # Fresh question → wipe the previous lesson's drawings and remember
            # this turn's screenshots for coordinate mapping.
            self._screens_ctx = screenshots
            if not sensitive:
                images_b64 += getattr(self, "_attached_images", [])
            self.sig_clear_drawings.emit()

            # Local figure detection (OpenCV) — finds triangles/rects/circles
            # with EXACT normalized vertices so any LLM (even small Ollama
            # models) can draw on them accurately by echoing the numbers.
            self._figures_ctx = []
            fig_extra = ""
            if screenshots:
                try:
                    from ai.figure_detector import detect_figures, figures_prompt
                    self._figures_ctx = await asyncio.to_thread(
                        detect_figures, screenshots[0].base64_jpeg,
                    )
                    fig_extra = figures_prompt(self._figures_ctx)
                except Exception:
                    self._figures_ctx = []

            # 3. Parallel side-work: web search + element locator
            #
            # Pointing now works for EVERY provider:
            #   • If ANTHROPIC_API_KEY is set → use Claude Computer Use
            #     (~5px accuracy, gold standard).
            #   • Otherwise → universal grid-based locator with the active
            #     vision LLM (Copilot GPT-4o, OpenAI, Gemini, Ollama llava).
            #     ~25-50px accuracy. Good enough for buttons/menus/icons.
            locate_triggered = is_locate(transcript)
            multistep = is_multistep(transcript)

            search_task = None
            locate_task = None
            if self._web_search_enabled and not sensitive and (identity_q or re.search(r"\b(search|look up|latest|today|news|weather|price)\b", transcript, re.I)):
                from ai.web_search import search
                search_task = asyncio.create_task(search(transcript))

            if screenshots and locate_triggered:
                shot = screenshots[0]
                # Pointing accuracy upgrade: try the hybrid pointer first.
                # Tier 1 (UIA tree) is ~5ms and pixel-perfect; tier 2 (OCR)
                # handles canvas apps. Falls through to the vision LLM grid
                # below only when both whiff.
                try:
                    from ai.hybrid_pointer import find_target as _hybrid_find
                    target = await asyncio.to_thread(_hybrid_find,
                        transcript,
                        screenshot=shot,
                        skip_vision=True,
                        window_handle=self._window_context.get('hwnd'),
                    )
                except Exception:
                    target = None

                if target is not None and target.source in ("uia", "ocr"):
                    # UIA / OCR coordinates are PHYSICAL pixels; the overlay
                    # draws in LOGICAL pixels — divide by the DPI scale.
                    # (Also: return an object with .x/.y — downstream code
                    # accesses attributes, a bare tuple would crash it.)
                    from types import SimpleNamespace
                    _scale = shot.dpi_scale or 1.0
                    _pt = SimpleNamespace(x=shot.logical_left + (target.x - shot.physical_left) / _scale,
                                          y=shot.logical_top + (target.y - shot.physical_top) / _scale)
                    async def _ready(pt=_pt):
                        return pt
                    locate_task = asyncio.create_task(_ready())
                elif _computer_use_available():
                    # Path A — Anthropic Computer Use (best accuracy)
                    from ai.element_locator import detect_element
                    locate_task = asyncio.create_task(detect_element(
                        screenshot_jpeg_b64=shot.base64_jpeg,
                        original_width=shot.width,
                        original_height=shot.height,
                        physical_width=shot.physical_width,
                        physical_height=shot.physical_height,
                        physical_left=shot.physical_left,
                        physical_top=shot.physical_top,
                        dpi_scale=shot.dpi_scale,
                        screen_index=shot.index,
                        user_question=transcript,
                    ))
                elif cfg.llm_provider() != "claude_code":
                    # Path B — Universal grid locator (any vision LLM).
                    # Skipped for Claude Code in Milestone 1: Claude's own
                    # [POINT] estimate is measured on its own first, and two
                    # extra Claude calls per question would double the wait.
                    try:
                        from ai.universal_locator import detect_element_universal
                        llm = self._get_llm()
                        locate_task = asyncio.create_task(detect_element_universal(
                            llm=llm,
                            screenshot_jpeg_b64=shot.base64_jpeg,
                            original_width=shot.width,
                            original_height=shot.height,
                            physical_width=shot.physical_width,
                            physical_height=shot.physical_height,
                            physical_left=shot.physical_left,
                            physical_top=shot.physical_top,
                            dpi_scale=shot.dpi_scale,
                            screen_index=shot.index,
                            user_question=transcript,
                            model=self._current_model,
                        ))
                    except Exception:
                        # Universal locator should never crash the main flow
                        locate_task = None

            search_results = ""
            if search_task:
                try:
                    search_results = await search_task or ""
                except Exception:
                    search_results = ""

            detected = None
            detected_coord = None
            if locate_task:
                try:
                    detected = await locate_task
                except Exception:
                    detected = None
            if detected:
                # Short label guess — first noun phrase after "the"/"where"
                label = _guess_label(transcript)
                # Prompt wants NORMALIZED 0-1000 coords (the model echoes them
                # into [POINT:...] which _parse_points denormalizes back).
                ndx, ndy = self._norm(detected.x, detected.y)
                detected_coord = (ndx, ndy, label)
                # Fire the overlay NOW so the buddy flies over while the LLM
                # still thinks. Hold dwell until TTS completes.
                self.sig_point_hold.emit(True)
                pointing_held = True
                self.sig_point_at.emit(
                    float(detected.x), float(detected.y), label,
                )

            # ── Per-turn enrichment: code mode, language, OCR, attached docs ──
            code_active = self._code_mode_auto and code_mode.is_code_window(title)
            if cfg.response_language:
                lang_code = cfg.response_language   # user-forced — always wins
            else:
                lang_code = (multilang.detect_language(transcript)
                             if self._multilang else "en")

            # OCR fallback for fine print (only if user actually asks to read)
            ocr_extra = ""
            if self._ocr_enabled and screenshots and ocr.needs_ocr(transcript):
                try:
                    import base64
                    jpeg = base64.b64decode(screenshots[0].base64_jpeg)
                    txt = await asyncio.to_thread(ocr.run_ocr, jpeg)
                    if txt:
                        ocr_extra = ocr.format_for_prompt(txt)
                except Exception:
                    pass

            # Attached documents (drag-dropped PDFs etc.)
            doc_extra = ""
            for fname, text in self._attached_docs:
                remaining = 16000 - len(doc_extra)
                if remaining <= 0:
                    break
                doc_extra += pdf_context.format_for_prompt(fname, text[:remaining])

            # 4. Build system prompt with all context
            system = _build_system_prompt(
                window_title=title,
                lesson_step=self._lesson_step_idx,
                total_steps=len(self._lesson_steps),
                quiz_mode=self._quiz_mode,
                detected_coord=detected_coord,
                code_active=code_active,
                language_code=lang_code,
                extra=ocr_extra + doc_extra + fig_extra + _blender_extra(screenshots),
            )
            if sensitive:
                system += (
                    "\n\nPRIVACY GUARD: the user's active window looks sensitive "
                    "(password manager, banking, login). I did NOT take a "
                    "screenshot. Answer from memory only, and tell the user you "
                    "skipped the screenshot for safety.\n"
                )
            if search_results:
                from ai.web_search import build_search_context
                system += build_search_context(search_results)
            from drawing import SKETCH_PROMPT
            system += SKETCH_PROMPT + NO_ACTIONS_PROMPT + TUTOR_PROMPT + _learner_files()
            self._tutor_system_first = system
            self._session_questions = getattr(self, '_session_questions', 0) + 1

            # Use per-app history so context doesn't bleed between apps
            if ak not in self._app_memory and self._journal_enabled:
                import session_store
                self._app_memory[ak] = [Message(**row) for row in session_store.load(ak)]
            history = self._app_memory.setdefault(ak, [])

            # 5. Stream LLM — buffer partial [POINT:...] tags so they never leak
            full_response = ""
            display_buf = ""
            from response_blocks import ResponseBlocks
            structured = ResponseBlocks()
            from audio.narration import SentenceBuffer
            sentences = SentenceBuffer()
            narration = asyncio.Queue(maxsize=8)

            async def speak_queued():
                while True:
                    sentence = await narration.get()
                    if sentence is None:
                        return
                    if self._cancel_flag:
                        raise asyncio.CancelledError
                    clean_sentence = ANY_TAG_RE.sub("", sentence).strip()
                    self.sig_caption.emit(clean_sentence)
                    self._emit_state(AppState.SPEAKING)
                    try:
                        await self._play_lesson(sentence, clean_sentence)
                    except Exception as exc:
                        self.sig_error.emit(f"Voice unavailable; the answer is shown in the panel. {exc}")

            narration_task = asyncio.create_task(speak_queued())
            async for chunk in self._get_llm().stream_response(
                user_text=transcript,
                screenshots_b64=images_b64,
                history=history,
                system_prompt=system,
                model=self._current_model,
            ):
                if self._cancel_flag:
                    break
                chunk, blocks = structured.feed(chunk)
                for kind, value in blocks:
                    if kind == "scene":
                        from drawing import validate_scene
                        scene = validate_scene(value)
                        self.sig_scene.emit(scene)
                        if self._collab and self._collab.code:
                            await self._collab.send({'type':'scene','scene':scene})
                full_response += chunk
                for sentence in sentences.feed(chunk):
                    await narration.put(sentence)
                display_buf += chunk
                self._parse_points(display_buf)
                display_buf = ANY_TAG_RE.sub("", display_buf)
                m = ANY_PARTIAL_RE.search(display_buf)
                if m:
                    flush = display_buf[: m.start()]
                    display_buf = display_buf[m.start():]
                else:
                    flush = display_buf
                    display_buf = ""
                if flush:
                    self.sig_response_chunk.emit(flush)
            if display_buf:
                self.sig_response_chunk.emit(ANY_TAG_RE.sub("", display_buf))
            tail = structured.finish()
            if tail:
                full_response += tail
                self.sig_response_chunk.emit(tail)
                for sentence in sentences.feed(tail):
                    await narration.put(sentence)
            for sentence in sentences.finish():
                await narration.put(sentence)
            await narration.put(None)

            if self._cancel_flag:
                raise asyncio.CancelledError
            # 6. Update per-app history
            history.append(Message(role="user", content=transcript))
            history.append(Message(role="assistant", content=full_response))
            self._app_memory[ak] = history[-20:]
            if self._journal_enabled:
                import session_store
                self._app_memory[ak] = [Message(**row) for row in session_store.save(ak, history)]

            # Multistep: parse numbered steps for later "next" invocations
            if multistep:
                self._guided = True

            clean = ANY_TAG_RE.sub("", full_response).strip()
            self.sig_response_done.emit(clean)
            self._last_response = clean   # for "say it again"

            # Log to knowledge journal (skipped in quiz mode — those Q&As aren't
            # study material)
            if self._journal_enabled and not self._quiz_mode:
                try:
                    journal.log_qa(
                        question=transcript, answer=clean,
                        app_key=ak, window_title=title,
                        provider=cfg.llm_provider(),
                        model=self._current_model or "",
                    )
                except Exception:
                    pass

            # Lesson recorder gets the Q&A in transcript.md
            if self._recorder and self._recorder.is_recording:
                self._recorder.log_question(transcript)
                self._recorder.log_answer(clean)

            # Live-collab broadcast
            if self._collab and self._collab.code:
                try:
                    await self._collab.send({
                        "type": "qa", "q": transcript, "a": clean,
                    })
                except Exception:
                    pass

            # 7. TTS — hold the point visible while we speak. Switch voice
            # to match the user's language for multilingual mode.
            if self._cancel_flag:
                return
            if self._multilang and cfg.tts_provider() == "edge_tts":
                try:
                    stable = self._stable_voice_language(lang_code)
                    if stable != self._applied_voice_lang:
                        tts = self._get_tts()
                        if hasattr(tts, "set_voice"):
                            tts.set_voice(multilang.voice_for(stable))
                            self._applied_voice_lang = stable
                            _log.info("reply voice switched to %r", stable)
                except Exception:
                    pass
            await narration_task
            self.sig_caption.emit("")
            if self._guided and self._guided_target:
                self._arm_guided_watch()

        except Exception as e:
            # Log the traceback, not just the message. The toast shows one
            # line, so discarding the stack here left bug reporters with
            # nothing to go on — issue #15 was reported as a bare
            # "'NoneType' object has no attribute 'write'" with no way to
            # tell which call produced it.
            _log.exception("request failed: %s", e)
            self.sig_error.emit(str(e))

        finally:
            for task in (search_task, locate_task, narration_task):
                if task and not task.done():
                    task.cancel()
            if narration_task:
                await asyncio.gather(narration_task, return_exceptions=True)
            self.sig_caption.emit("")
            if pointing_held:
                self.sig_point_release.emit()
            if self._current_task is asyncio.current_task():
                self._current_task = None
                self._emit_state(AppState.IDLE)

    async def _reply_local(self, msg: str):
        """Show + speak a message that doesn't need an LLM round-trip."""
        self.sig_response_chunk.emit(msg)
        self.sig_response_done.emit(msg)
        self._last_response = msg
        self._emit_state(AppState.SPEAKING)
        try:
            await self._get_tts().speak(msg)
        except Exception:
            pass
        self._emit_state(AppState.IDLE)

    async def _spaced_review(self):
        """SR-style review: pick due entries from the journal, ask one back."""
        due = journal.due_for_review(limit=1)
        if not due:
            await self._reply_local(
                "Nothing due for review right now — keep learning, I'll quiz "
                "you in a few days."
            )
            return
        entry = due[0]
        msg = f"Review: {entry['question']}"
        self._pending_review = entry
        await self._reply_local(msg + " Think of your answer, then say 'correct' or 'show answer' to review it.")

    async def _advance_lesson_step(self, ak: str):
        """User said 'next' — re-render the stored next lesson step via TTS,
        no new LLM round-trip needed."""
        self._lesson_step_idx += 1
        if self._lesson_step_idx >= len(self._lesson_steps):
            msg = "That's the last step — you're done!"
            self._lesson_steps = []
            self._lesson_step_idx = 0
        else:
            step = self._lesson_steps[self._lesson_step_idx]
            total = len(self._lesson_steps)
            msg = f"Step {self._lesson_step_idx + 1} of {total}: {step}"

        self.sig_response_chunk.emit(msg)
        self.sig_response_done.emit(msg)
        self._emit_state(AppState.SPEAKING)
        try:
            await self._get_tts().speak(msg)
        except Exception:
            pass
        self._emit_state(AppState.IDLE)

    # ── Coordinate mapping ────────────────────────────────────────────────────
    #
    # The LLM emits NORMALIZED 0-1000 coordinates relative to the screenshot
    # it saw. The overlay draws in LOGICAL screen pixels. These helpers convert
    # between the two using the ScreenShot metadata captured this turn.

    def _shot(self, screen_idx: int = 1):
        for s in self._screens_ctx:
            if s.index == screen_idx:
                return s
        return self._screens_ctx[0] if self._screens_ctx else None

    def _denorm(self, nx: float, ny: float, screen_idx: int = 1):
        """Normalized 0-1000 (screenshot space) → logical screen pixels."""
        shot = self._shot(screen_idx)
        if shot is None:
            return float(nx), float(ny)
        log_w = shot.physical_width / shot.dpi_scale
        log_h = shot.physical_height / shot.dpi_scale
        # Legacy safety: values beyond 1000 are raw pixels in the downscaled
        # JPEG the model saw — scale by the JPEG dimensions instead.
        bx = 1000.0 if (nx <= 1000 and ny <= 1000) else float(max(shot.width, 1))
        by = 1000.0 if (nx <= 1000 and ny <= 1000) else float(max(shot.height, 1))
        x = shot.logical_left + (nx / bx) * log_w
        y = shot.logical_top + (ny / by) * log_h
        return x, y

    def _denorm_len(self, n: float, screen_idx: int = 1) -> float:
        """Normalized length (0-1000 x-units) → logical pixels."""
        shot = self._shot(screen_idx)
        if shot is None:
            return float(n)
        return (n / 1000.0) * (shot.physical_width / shot.dpi_scale)

    def _norm(self, x: float, y: float, screen_idx: int = 1):
        """Logical screen pixels → normalized 0-1000 (for prompt injection)."""
        shot = self._shot(screen_idx)
        if shot is None:
            return int(x), int(y)
        log_w = shot.physical_width / shot.dpi_scale
        log_h = shot.physical_height / shot.dpi_scale
        nx = (x - shot.logical_left) / max(log_w, 1) * 1000
        ny = (y - shot.logical_top) / max(log_h, 1) * 1000
        return int(round(nx)), int(round(ny))

    def _resolve_anchor(self, name: str):
        """Resolve '@element name' → logical bbox via UIA (fast tier only)."""
        try:
            from ai.hybrid_pointer import find_target
            t = find_target(name, skip_ocr=True, skip_vision=True, window_handle=getattr(self, '_window_context', {}).get('hwnd'))
            if t is None:
                return None
            shot = self._shot(1)
            scale = (shot.dpi_scale if shot else 1.0) or 1.0
            l, tp, r, b = t.bbox
            if not shot:
                return None
            return (shot.logical_left + (l - shot.physical_left) / scale,
                    shot.logical_top + (tp - shot.physical_top) / scale,
                    shot.logical_left + (r - shot.physical_left) / scale,
                    shot.logical_top + (b - shot.physical_top) / scale)
        except Exception:
            return None

    def _parse_points(self, text: str):
        """Live-during-stream tags: pointing and board-clear only. Drawing
        tags are deferred and played back in sync with narration."""
        for match in POINT_RE.finditer(text):
            x, y, label, scr = match.groups()
            lx, ly = self._denorm(float(x), float(y), int(scr))
            shot = self._shot(int(scr))
            if shot:
                self._guided_target = (shot.physical_left + (lx - shot.logical_left) * shot.dpi_scale,
                                       shot.physical_top + (ly - shot.logical_top) * shot.dpi_scale)
            self.sig_point_at.emit(lx, ly, label.strip())
            if shot and bool(setting("ocr_snap", True)):
                self._submit(self._snap_point_to_text(label.strip(), lx, ly, shot), report_errors=False)
        if CLEAR_RE.search(text):
            self.sig_clear_drawings.emit()

    async def _snap_point_to_text(self, label, lx, ly, shot):
        """Claude's estimate can be off by a button or two. If the label is
        text that Windows/rapid OCR can read near that spot, move the pointer
        onto the text itself. Icons without text keep Claude's estimate."""
        if len(label) < 2 or label.lower() in {"here", "this", "there", "right here!"}:
            return
        def find():
            import mss
            from PIL import Image
            from ai.hybrid_pointer import find_target
            with mss.mss() as grab:
                raw = grab.grab({"left": shot.physical_left, "top": shot.physical_top,
                                 "width": shot.physical_width, "height": shot.physical_height})
            img = Image.frombytes("RGB", raw.size, raw.rgb)
            t = find_target(label, pil_image=img, skip_uia=True, skip_vision=True)
            return t
        try:
            t = await asyncio.wait_for(asyncio.to_thread(find), 4)
        except Exception:
            return
        if t is None:
            return
        px = t.x + shot.physical_left
        py = t.y + shot.physical_top
        scale = shot.dpi_scale or 1.0
        nlx = shot.logical_left + (px - shot.physical_left) / scale
        nly = shot.logical_top + (py - shot.physical_top) / scale
        # Only a nearby match counts: the same word elsewhere on screen is a
        # different control.
        if math.dist((nlx, nly), (lx, ly)) > float(setting("ocr_snap_radius", 140)):
            return
        _log.info("pointer snapped to OCR text %r (%.0f px)", label, math.dist((nlx, nly), (lx, ly)))
        self.sig_point_at.emit(nlx, nly, label)

    def _arm_guided_watch(self):
        if self._guided_listener:
            self._guided_listener.stop()
        from pynput.mouse import Listener, Button
        target = self._guided_target
        def clicked(x, y, button, pressed):
            if not pressed or button != Button.left or not self._guided or self._state != AppState.IDLE:
                return
            if math.dist((x,y), target) > 45:
                self._guided = False
                return False
            if not self._guided_followup_pending:
                self._guided_followup_pending = True
                self._submit(self._advance_after_click(), report_errors=False)
            return False
        self._guided_listener = Listener(on_click=clicked)
        self._guided_listener.start()

    async def _advance_after_click(self):
        try:
            before = self._shot(1)
            await asyncio.sleep(.6)
            if not self._guided or before is None or self._state != AppState.IDLE:
                return
            shots = await asyncio.to_thread(capture_all_screens, privacy_guard=self._privacy_guard)
            after = next((s for s in shots if (s.physical_left,s.physical_top)==(before.physical_left,before.physical_top)),None)
            if after is None:
                return
            from PIL import Image, ImageChops, ImageStat
            import io,base64
            a=Image.open(io.BytesIO(base64.b64decode(before.base64_jpeg))).convert('L').resize((64,64))
            b=Image.open(io.BytesIO(base64.b64decode(after.base64_jpeg))).convert('L').resize((64,64))
            if self._guided and self._state == AppState.IDLE and self._shot(1) is before and ImageStat.Stat(ImageChops.difference(a,b)).mean[0]>2:
                self.submit_text('next')
        finally:self._guided_followup_pending = False

    # ── Vertex snapping (figure-detector assisted accuracy) ─────────────────

    def _snap_pt(self, nx: float, ny: float, thresh: float = 35.0):
        """Snap a normalized point to the nearest detected-figure vertex."""
        best, bd = None, thresh
        for fig in self._figures_ctx:
            for (vx, vy) in fig.vertices:
                d = math.hypot(nx - vx, ny - vy)
                if d < bd:
                    bd, best = d, (float(vx), float(vy))
        return best if best is not None else (nx, ny)

    def _angle_rot_for_vertex(self, nx: float, ny: float):
        """Rotation (deg) that puts a right-angle marker INSIDE the detected
        polygon at vertex (nx,ny), aligned with its two edges. None if the
        point is not a detected vertex."""
        for fig in self._figures_ctx:
            verts = fig.vertices
            if len(verts) < 3:
                continue
            for i, (vx, vy) in enumerate(verts):
                if math.hypot(nx - vx, ny - vy) > 6:
                    continue
                P = self._denorm(vx, vy)
                A = self._denorm(*verts[i - 1])
                B = self._denorm(*verts[(i + 1) % len(verts)])
                a1 = math.degrees(math.atan2(A[1] - P[1], A[0] - P[0]))
                a2 = math.degrees(math.atan2(B[1] - P[1], B[0] - P[0]))
                rot = a1
                # Marker spans [rot, rot+90]; flip if the second edge sits on
                # the other side so the square lies between the two edges.
                if (a2 - rot) % 360 > 180:
                    rot -= 90
                return rot
        return None

    # ── Drawing-tag extraction (deferred, order-preserving) ──────────────────

    def _shape_from_tag(self, tag: str):
        m = CIRCLE_AT_RE.fullmatch(tag)
        if m:
            name, color = m.groups()
            bbox = self._resolve_anchor(name.strip())
            if not bbox:
                return None
            l, t, r, b = bbox
            return {"kind": "circle", "x": (l + r) / 2, "y": (t + b) / 2,
                    "r": max(r - l, b - t) / 2 + 10, "label": "",
                    "color": color or "blue"}
        m = UNDERLINE_AT_RE.fullmatch(tag)
        if m:
            name, color = m.groups()
            bbox = self._resolve_anchor(name.strip())
            if not bbox:
                return None
            l, t, r, b = bbox
            return {"kind": "underline", "x": l, "y": b + 3, "w": r - l,
                    "color": color or "blue"}
        m = LINE_RE.fullmatch(tag) or ARROW_RE.fullmatch(tag)
        if m:
            kind = "line" if tag.startswith("[LINE") else "arrow"
            x1, y1, x2, y2, color = m.groups()
            n1 = self._snap_pt(float(x1), float(y1))
            n2 = self._snap_pt(float(x2), float(y2))
            return {"kind": kind, "pts": [self._denorm(*n1), self._denorm(*n2)],
                    "color": color or "blue"}
        m = CIRCLE_RE.fullmatch(tag)
        if m:
            x, y, r, label, color = m.groups()
            cx, cy = self._denorm(float(x), float(y))
            return {"kind": "circle", "x": cx, "y": cy,
                    "r": max(12.0, self._denorm_len(float(r))),
                    "label": (label or "").strip(), "color": color or "blue"}
        m = RECT_RE.fullmatch(tag)
        if m:
            x1, y1, x2, y2, color = m.groups()
            p1 = self._denorm(*self._snap_pt(float(x1), float(y1)))
            p2 = self._denorm(*self._snap_pt(float(x2), float(y2)))
            return {"kind": "rect", "x1": p1[0], "y1": p1[1],
                    "x2": p2[0], "y2": p2[1], "color": color or "blue"}
        m = POLY_RE.fullmatch(tag)
        if m:
            pts_str, color = m.groups()
            pts = [self._denorm(*self._snap_pt(float(a), float(b)))
                   for a, b in re.findall(r'(\d+),(\d+)', pts_str)]
            if len(pts) < 3:
                return None
            return {"kind": "poly", "pts": pts, "color": color or "blue"}
        m = TEXT_RE.fullmatch(tag)
        if m:
            x, y, content, color, size = m.groups()
            lx, ly = self._denorm(float(x), float(y))
            return {"kind": "text", "x": lx, "y": ly, "text": content.strip(),
                    "color": color or "blue", "size": size or "m"}
        m = ANGLE_RE.fullmatch(tag)
        if m:
            x, y, s, rot, color = m.groups()
            nx, ny = self._snap_pt(float(x), float(y))
            auto_rot = self._angle_rot_for_vertex(nx, ny)
            lx, ly = self._denorm(nx, ny)
            return {"kind": "angle", "x": lx, "y": ly,
                    "s": max(10.0, self._denorm_len(float(s))),
                    "rot": auto_rot if auto_rot is not None else float(rot or 0),
                    "color": color or "blue"}
        m = UNDERLINE_RE.fullmatch(tag)
        if m:
            x, y, w, color = m.groups()
            lx, ly = self._denorm(float(x), float(y))
            return {"kind": "underline", "x": lx, "y": ly,
                    "w": max(8.0, self._denorm_len(float(w))),
                    "color": color or "blue"}
        m = LABEL_RE.fullmatch(tag)
        if m:
            x, y, txt, color = m.groups()
            lx, ly = self._denorm(float(x), float(y))
            return {"kind": "text", "x": lx, "y": ly, "text": txt.strip(),
                    "color": color or "blue", "size": "s"}
        return None

    def _extract_shapes(self, text: str) -> list:
        """All drawing shapes in a piece of text, in document order."""
        shapes = []
        for m in ANY_TAG_RE.finditer(text):
            try:
                sh = self._shape_from_tag(m.group(0))
            except Exception:
                sh = None
            if sh:
                shapes.append(sh)
        return shapes

    # ── Teacher-style narrated playback ──────────────────────────────────────

    def _segment_lesson(self, full_response: str) -> list:
        """Split a response into (sentence, [shapes]) pairs, preserving which
        sentence each drawing tag belongs to."""
        tags: list[str] = []

        def _stash(m):
            tags.append(m.group(0))
            return f"\x00{len(tags) - 1}\x00"

        masked = ANY_TAG_RE.sub(_stash, full_response)
        parts = re.split(r'(?<=[.!?])\s+', masked)
        out = []
        for part in parts:
            ids = [int(i) for i in re.findall(r'\x00(\d+)\x00', part)]
            shapes = self._extract_shapes("".join(tags[i] for i in ids))
            clean = re.sub(r'\s+', ' ', re.sub(r'\x00\d+\x00', ' ', part)).strip()
            if clean or shapes:
                out.append((clean, shapes))
        return out

    async def _play_lesson(self, full_response: str, clean: str):
        """Narrate sentence by sentence, drawing each sentence's shapes as it
        is spoken — the cadence of a teacher at a whiteboard. Falls back to
        plain TTS when the response contains no drawings."""
        segments = await asyncio.to_thread(self._segment_lesson, full_response)
        if not any(shapes for _, shapes in segments):
            await self._get_tts().speak(_speakable(clean))
            return

        try:
            from ui.overlay import (
                _shape_length, STROKE_SPEED_PX_S,
                SHAPE_DRAW_MIN_S, SHAPE_DRAW_MAX_S, SHAPE_GAP_SECONDS,
            )
        except Exception:
            _shape_length = None

        draw_end = time.monotonic()
        for text, shapes in segments:
            if self._cancel_flag:
                break
            draw_end = max(draw_end, time.monotonic())
            for sh in shapes:
                self.sig_draw.emit(sh)
                if _shape_length is not None:
                    dur = _shape_length(sh) / STROKE_SPEED_PX_S
                    dur = max(SHAPE_DRAW_MIN_S, min(SHAPE_DRAW_MAX_S, dur))
                    draw_end += dur + SHAPE_GAP_SECONDS
                else:
                    draw_end += 1.0
            if text:
                try:
                    await self._get_tts().speak(_speakable(text))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
            # A real teacher finishes the stroke before the next sentence —
            # wait out any drawing time the narration didn't cover.
            remaining = draw_end - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(remaining, 4.0) + 0.1)

    def _stable_voice_language(self, detected: str) -> str:
        """Debounce language detection before it is allowed to change the voice.

        A pinned reply language always wins. Otherwise a new language has to
        show up twice in a row to take effect, so a single misdetection — very
        common on code-mixed speech like Hinglish — no longer swaps the accent
        for one answer and swaps it back on the next.
        """
        if cfg.response_language:
            return cfg.response_language
        if detected == self._voice_lang:
            self._pending_lang = ""
        elif self._pending_lang == detected:
            self._voice_lang = detected   # seen twice running — adopt it
            self._pending_lang = ""
        else:
            self._pending_lang = detected  # first sighting — hold the voice
        return self._voice_lang

    def _emit_state(self, state: AppState):
        self._state = state
        self.sig_state_changed.emit(state)

    # ── Settings ──────────────────────────────────────────────────────────────

    def set_model(self, model: str):
        self._current_model = model

    def set_active_provider(self, name: str):
        self.stop()
        self._stt = None
        self._tts = None
        """Runtime switch between claude / openai / copilot / gemini / ollama."""
        cfg.set_active_llm(name)
        self._retire_llm()         # force re-init on next query, close old pool
        self._current_model = None
        # If switching to Copilot and the cached model list is stale (or
        # missing), refresh it in the background so the panel shows the
        # *current* set of models GitHub offers — not stale hardcoded ones.
        if name == "copilot":
            try:
                from ai.github_copilot_provider import cache_is_stale
                if cache_is_stale():
                    self._submit(self._refresh_copilot_models())
            except Exception:
                pass
        elif name in ("claude", "openai", "gemini"):
            try:
                from ai.model_registry import cache_is_stale as _stale
                if _stale(name):
                    self._submit(self._refresh_one_model_list(name))
            except Exception:
                pass
        elif name == "ollama":
            # Surface installed models in the tray immediately
            self.refresh_ollama_models()

    async def _refresh_one_model_list(self, provider: str):
        try:
            from ai.model_registry import refresh
            ms = await refresh(provider)
            self.sig_models_refreshed.emit(provider, len(ms))
        except Exception as e:
            self.sig_error.emit(f"{provider} model refresh failed: {e}")

    def refresh_copilot_models(self):
        """Public — bound to the tray 'Refresh Copilot models' action."""
        self._submit(self._refresh_copilot_models())

    async def _refresh_copilot_models(self):
        try:
            from ai.github_copilot_provider import refresh_models_to_cache
            models = await refresh_models_to_cache()
            self.sig_copilot_models_done.emit(len(models))
        except Exception as e:
            self.sig_error.emit(f"Copilot model refresh failed: {e}")
            self.sig_copilot_models_failed.emit(str(e))

    # ── Ollama model management ──────────────────────────────────────────────

    def refresh_ollama_models(self):
        """Public — kick off async poll of /api/tags. Result via sig_ollama_models."""
        self._submit(self._refresh_ollama_models())

    async def _refresh_ollama_models(self):
        try:
            from ai.ollama_provider import OllamaProvider
            classified = await OllamaProvider().list_models_classified()
            self.sig_ollama_models.emit(classified)
        except Exception as e:
            self.sig_error.emit(f"Ollama model list failed: {e}")

    def set_ollama_model(self, kind: str, name: str):
        """Tray callback — update the active vision/text model. No restart needed."""
        cfg.set_ollama_model(kind, name)
        # Force the provider instance to re-read cfg on next call
        if cfg.llm_provider() == "ollama":
            self._retire_llm()
            if kind == "vision":
                # The panel's selection is sent with every question and overrides
                # the vision slot, so a tray pick has to update it as well or it
                # would silently do nothing.
                self._current_model = name
                self.sig_ollama_selected.emit(name)

    def set_custom_instructions(self, text: str):
        """Save the user's instructions in the writable per-user store."""
        try:
            cfg._write_env("CUSTOM_INSTRUCTIONS", text.strip())
            cfg.custom_instructions = text.strip()
        except Exception as e:
            self.sig_error.emit(f"Could not save instructions: {e}")

    def set_stt_language(self, code: str):
        """Pin the language Whisper transcribes in. "" = auto-detect.

        Auto-detect re-decides on every single utterance, which is unreliable
        for code-mixed speech: Hinglish flips between Hindi and English turn to
        turn, and the transcript quality swings with it. Pinning one language
        makes transcription consistent.
        """
        code = (code or "").strip()
        try:
            cfg._write_env("WHISPER_LANGUAGE", code)
            cfg.whisper_language = code
        except Exception as exc:
            self.sig_error.emit(f"Could not save recognition language: {exc}")
            return
        # Drop the cached model so the next transcription picks the new setting
        self._stt = None

    def set_response_language(self, code: str):
        """Tray callback — pin Clicky's reply language ('' = auto-detect)."""
        try:
            cfg._write_env("RESPONSE_LANGUAGE", code)
            cfg.response_language = code
        except Exception as e:
            self.sig_error.emit(f"Could not save language setting: {e}")

    def set_mic_device(self, device_index: int):
        """Tray callback — switch input device without restarting the app."""
        try:
            from audio.devices import input_devices, identity
            selected = next((item for item in input_devices() if item['index'] == device_index), None)
            if device_index >= 0 and not selected:
                raise ValueError('That microphone is unavailable; select Windows default or refresh the list.')
            set_setting('mic_identity', identity(selected) if selected else {'default': True})
        except Exception as exc:
            self.sig_error.emit(f"Could not save microphone: {exc}")
            return
        self.stop()
        cfg.mic_device_index = device_index if device_index >= 0 else None
        try:
            self._listener.stop()
        except Exception:
            pass
        from audio.ambient_listener import AmbientListener
        self._listener = AmbientListener(
            on_level=self._handle_level,
            on_wake=self._handle_wake,
            device=cfg.mic_device_index,
            ambient=cfg.ambient_mic(),
            identity=setting('mic_identity', {'default': True}),
        )
        try:
            self._listener.start()
            self.sig_microphone_changed.emit()
        except Exception as e:
            self.sig_error.emit(f"Could not start mic: {e}")

    def pull_ollama_model(self, name: str):
        """Trigger `ollama pull <name>` in the background. Status via sig_ollama_pull_status."""
        self._submit(self._pull_ollama_model(name))

    async def _pull_ollama_model(self, name: str):
        from ai.ollama_models_registry import pull_model
        self.sig_ollama_pull_status.emit(name, f"Pulling {name}…")

        def _progress(msg: str):
            if msg:
                self.sig_ollama_pull_status.emit(name, msg)

        ok = await pull_model(name, cfg.ollama_host, on_progress=_progress)
        if ok:
            self.sig_ollama_pull_status.emit(name, f"✓ {name} ready")
            # Refresh the installed list so the tray menu picks it up
            await self._refresh_ollama_models()
        else:
            self.sig_ollama_pull_status.emit(name, f"✗ Pull failed for {name}")

    def set_web_search(self, enabled: bool):
        set_setting("web_search", enabled)
        self._web_search_enabled = enabled

    def set_wake_word(self, enabled: bool):
        """Tray toggle — switches between always-listening and hotkey-only.

        ON keeps the mic open and runs a Whisper pass over everything it hears
        to catch "Clicky". OFF (the default) leaves the mic closed until you
        press the hotkey, which is both quieter on CPU and less invasive.
        """
        try:
            self._listener.set_ambient(enabled)
            cfg.set_mic_mode("ambient" if enabled else "hotkey")
            self._listener.set_wake_word_enabled(enabled)
        except Exception as exc:
            self.sig_error.emit(f'Could not change microphone mode: {exc}')

    def set_slow_mode(self, enabled: bool):
        set_setting("slow_mode", enabled)
        self._slow_mode = enabled

    def set_quiz_mode(self, enabled: bool):
        set_setting("quiz_mode", enabled)
        was = self._quiz_mode
        self._quiz_mode = enabled
        if enabled and not was:
            # Kick off the first question immediately so the user doesn't
            # have to ask "begin quiz". Uses the active screen as context.
            self._submit(self._kickoff_quiz())

    async def _kickoff_quiz(self):
        """Called when quiz mode flips ON — generates the first question
        without waiting for a user utterance."""
        if self._state != AppState.IDLE:
            return
        try:
            self._emit_state(AppState.THINKING)
            title = active_window_title()
            if self._privacy_guard and is_sensitive_window(title):
                await self._reply_local("Quiz paused: this window may contain private information.")
                return
            self._current_task = asyncio.current_task()
            self._cancel_flag = False
            screenshots = await asyncio.to_thread(capture_all_screens, privacy_guard=self._privacy_guard)
            images_b64 = [s.base64_jpeg for s in screenshots]
            system = _build_system_prompt(
                window_title=title, quiz_mode=True,
            )
            ak = app_key(title)
            history = self._app_memory.setdefault(ak, [])

            full = ""
            async for chunk in self._get_llm().stream_response(
                user_text="(quiz mode just enabled — start the quiz now)",
                screenshots_b64=images_b64,
                history=history,
                system_prompt=system,
                model=self._current_model,
            ):
                if self._cancel_flag:
                    break
                full += chunk
                self.sig_response_chunk.emit(chunk)
            self.sig_response_done.emit(full)
            self._emit_state(AppState.SPEAKING)
            try:
                await self._get_tts().speak(full)
            except Exception:
                pass
        except Exception as e:
            self.sig_error.emit(f"Quiz start failed: {e}")
        finally:
            if getattr(self, '_current_task', None) in (None, asyncio.current_task()):
                self._current_task = None
                self._emit_state(AppState.IDLE)

    def set_privacy_guard(self, enabled: bool):
        set_setting("privacy_guard", enabled)
        self._privacy_guard = enabled

    @property
    def slow_mode(self) -> bool:  return self._slow_mode
    @property
    def quiz_mode(self) -> bool:  return self._quiz_mode
    @property
    def privacy_guard(self) -> bool:  return self._privacy_guard

    def clear_history(self):
        self.stop()
        import session_store
        session_store.clear()
        self._history = []
        self._app_memory.clear()
        self._guided = False
        self._lesson_steps = []
        self._lesson_step_idx = 0

    # ── Attached documents (drag-drop on panel) ──────────────────────────────

    def attach_document(self, path: str) -> bool:
        if Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            from PIL import Image
            import io, base64
            if Path(path).stat().st_size > 25_000_000:
                self.sig_error.emit("Image attachments must be smaller than 25 MB")
                return False
            try:
                with Image.open(path) as image:
                    image.thumbnail((1600, 1600))
                    out = io.BytesIO()
                    image.convert("RGB").save(out, "JPEG", quality=80)
                self._attached_images = (getattr(self, "_attached_images", []) + [base64.b64encode(out.getvalue()).decode()])[-3:]
                return True
            except (OSError, ValueError) as exc:
                self.sig_error.emit(f"Could not attach image: {exc}")
                return False
        try:
            text = pdf_context.extract_text(path)
        except (OSError, ValueError) as exc:
            self.sig_error.emit(str(exc))
            return False
        if not text.strip():
            return False
        self._attached_docs.append((Path(path).name, text))
        # Cap context — most recent 3 docs
        self._attached_docs = self._attached_docs[-3:]
        return True

    def clear_attachments(self):
        self._attached_docs = []
        self._attached_images = []

    # ── Lesson recording ─────────────────────────────────────────────────────

    def start_recording(self) -> Optional[str]:
        if self._recorder is None:
            self._recorder = lesson_recorder.LessonRecorder()
        out = self._recorder.start()
        if out:
            self.sig_recording_state.emit(True, str(out))
            return str(out)
        return None

    def stop_recording(self) -> Optional[str]:
        if not self._recorder or not self._recorder.is_recording:
            return None
        out = self._recorder.stop()
        self.sig_recording_state.emit(False, str(out) if out else "")
        return str(out) if out else None

    @property
    def is_recording(self) -> bool:
        return bool(self._recorder and self._recorder.is_recording)

    # ── Live collaboration ───────────────────────────────────────────────────

    def collab_start_host(self):
        self._submit(self._connect_collab())

    def collab_join(self, code: str):
        self._submit(self._connect_collab(code))

    async def _connect_collab(self, code=None):
        if self._collab:
            await self._collab.stop()
        self._collab = collab.CollabSession()
        self._collab.on_message(self.sig_collab_message.emit)
        if code:
            await self._collab.join(code)
            self.sig_external_result.emit('Connected to the shared session. Only answers and Sketch scenes are shared.')
        else:
            link = await self._collab.start_host(host='0.0.0.0')
            self.sig_external_result.emit('Hosting on your local network. Replace YOUR-LAN-IP with this PC’s LAN address and share the link only with someone you trust:\n'+link)

    def collab_stop(self):
        if self._collab:
            self._submit(self._collab.stop())

    # ── Voice picker (ElevenLabs / Edge) ─────────────────────────────────────

    def set_tts_voice(self, voice: str):
        tts = self._get_tts()
        if not hasattr(tts, "set_voice"):
            raise ValueError("The selected voice provider does not support voice changes")
        tts.set_voice(voice)
        set_setting("voice" if cfg.tts_provider() == "sapi" else "voice_" + cfg.tts_provider(), voice)

    # ── Toggle setters for the rest of the new features ──────────────────────

    def set_code_mode_auto(self, enabled: bool):
        set_setting("code_mode", enabled)
        self._code_mode_auto = enabled

    def set_multilang(self, enabled: bool):
        set_setting("multilang", enabled)
        self._multilang = enabled

    def set_journal(self, enabled: bool):
        set_setting("journal", enabled)
        self._journal_enabled = enabled

    def set_ocr_enabled(self, enabled: bool):
        set_setting("ocr", enabled)
        self._ocr_enabled = enabled

    # ── Stop / cancel ─────────────────────────────────────────────────────────

    def stop(self):
        """Cancel the current LLM stream + any in-flight TTS. Bound to Esc."""
        self._cancel_flag = True
        self._listener.on_recorded_pcm = None
        if self._live_audio:
            import queue
            try:self._live_audio.put_nowait(None)
            except queue.Full:pass
            self._live_audio = None
        if self._live_stt_future:
            self._live_stt_future.cancel()
            self._live_stt_future = None
        future = self._request_future
        if future and not future.done():
            future.cancel()
        self._request_future = None
        self._guided = False
        if self._guided_listener:
            self._guided_listener.stop()
            self._guided_listener = None
        task = self._current_task
        if task and not task.done() and self._loop:
            def cancel_turn():
                if task is not asyncio.current_task():
                    task.cancel()
            self._loop.call_soon_threadsafe(cancel_turn)
        if self._state == AppState.LISTENING:
            self._end_claimed = True
            self._listener.stop_recording()
        # Kill audio playback immediately — flips the global stop event so
        # the chunked PortAudio loop bails out within ~50 ms.
        try:
            from audio.playback import stop_audio
            stop_audio()
        except Exception:
            pass
        # Some TTS providers also have their own cancel hook
        tts = self._tts
        if tts and hasattr(tts, "stop"):
            try:
                tts.stop()
            except Exception:
                pass
        # Clear any stored lesson so "stop" really means "back to zero"
        self._lesson_steps = []
        self._lesson_step_idx = 0
        self._emit_state(AppState.IDLE)
