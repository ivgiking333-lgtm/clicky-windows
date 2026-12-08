# Blender tutor fork

This fork of Clicky is a voice tutor that only speaks, points and draws. It never clicks, types or changes anything on your computer.

## Switching it on and off

The tutor starts **off**. Press **Ctrl+Alt+Shift+T** (or use **Tutor on** in the tray menu) to switch it on. While it is on, a small "TUTOR ON" badge sits in the top-right corner and the tray icon is coloured. While it is off there is no microphone, no screen capture and no Claude session. Change the key with the `tutor_toggle_hotkey` setting.

To ask a question, switch the tutor on, then hold the talk key (Ctrl+Win by default) and speak.

## Claude through your own Claude Code login

When Claude Code is installed, the tutor uses it automatically. It runs the unmodified `claude` program with your own sign-in, so questions count against your Claude plan, not a paid API key. Sign in once by running `claude` in a terminal. The tutor gives Claude no tools, so Claude can only answer in text.

Settings (in Clicky's settings file): `claude_code_model` (default `sonnet`), `claude_code_effort` (default `low`), `claude_code_path` (only if `claude` is not on PATH).

## Your learner profile

Put `learner-profile.md` (and, if you like, an export of your Claude chat memory as `claude-memory.md`) in `%USERPROFILE%\.clicky-tutor\`. Both are added to Claude's instructions every time. See `learner-profile.example.md` for the shape. Keep your real profile out of this repository, since the fork is public.

## Hands-free voice

With **Hands-free (open microphone)** ticked in the tray (the default), you just talk while the tutor is on; no key needed. Voice detection waits for about 0.8 s of silence before it treats your words as a question. If you start talking while the tutor is speaking, it stops at once and listens. Wear headphones: with speakers the microphone would hear the tutor itself. Untick it to go back to holding the talk key.

Speech recognition runs on your NVIDIA GPU with Whisper large-v3-turbo when CUDA works (setting `whisper_device`: `auto`, `cuda` or `cpu`), and falls back to the CPU otherwise.

## Coach levels

Tray → **Coach**: **Silent** answers only when asked; **Corrections only** (default) speaks up when it sees a clear mistake right after you did something; **Full coach** also confirms finished steps, gives the next step and hints when you seem stuck. Checks are capped (`coach_min_gap_s`, default 20 s; `coach_max_per_hour`, default 40) and use a lighter model (`coach_model`, default `haiku`).

## Blender add-on (exact pointing and state)

Install `blender_addon/clicky_tutor_sensor.py` in Blender (Edit → Preferences → Add-ons → Install from disk) and enable it. It only reads Blender's state and writes `%LOCALAPPDATA%\ClickyTutor\blender-state.json` twice a second: where each editor sits on screen, your mode, selection, active tool, sculpt brush and your last few actions. The tutor uses this to point inside the right editor and to notice mistakes. It never changes your scene.

## Session notes

When you switch the tutor off after a session, it writes a short note to `%USERPROFILE%\.clicky-tutor\tutor-notes.md` (it reads recent notes next time) and to `last-session-summary.md`, which you can paste into the Claude app so normal Claude knows too. Turn off with the `session_notes` setting.

## Pointing

Claude estimates where to point from the screenshot. When the label it gives is readable text near that spot, the pointer snaps onto the text (setting `ocr_snap`). Icons without text keep Claude's estimate.
