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
