"""Read the Blender add-on's state file and turn it into prompt context.

The add-on (blender_addon/clicky_tutor_sensor.py) writes
%LOCALAPPDATA%/ClickyTutor/blender-state.json twice a second. Its editor
rectangles are fractions of Blender's window; here they are mapped onto the
screenshot's normalized 0-1000 coordinates, so Claude can point at the right
editor exactly instead of guessing from pixels.
"""
import ctypes
import json
import os
import tempfile
import time
from ctypes import wintypes

MAX_AGE_S = 4.0

_NAMES = {
    "VIEW_3D": "3D Viewport", "PROPERTIES": "Properties editor", "OUTLINER": "Outliner",
    "DOPESHEET_EDITOR": "Timeline/Dope Sheet", "TIMELINE": "Timeline", "IMAGE_EDITOR": "Image Editor",
    "NODE_EDITOR": "Node Editor", "TEXT_EDITOR": "Text Editor", "SEQUENCE_EDITOR": "Video Sequencer",
    "GRAPH_EDITOR": "Graph Editor", "NLA_EDITOR": "NLA Editor", "CONSOLE": "Python Console",
    "INFO": "Info", "FILE_BROWSER": "File Browser", "PREFERENCES": "Preferences", "STATUSBAR": "Status bar",
    "TOPBAR": "Top bar",
}
_REGIONS = {"header": "header", "tool_header": "tool settings bar", "tools": "toolbar (left, T)",
            "ui": "sidebar (right, N)", "window": "main area"}


def state_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return os.path.join(base, "ClickyTutor", "blender-state.json")


def read_state():
    path = state_path()
    try:
        if time.time() - os.path.getmtime(path) > MAX_AGE_S:
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _blender_client_rects():
    """Screen rectangles (physical px) of Blender's main windows' client areas."""
    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    rects = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        buf = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, buf, 64)
        if buf.value == "GHOST_WindowClass" and user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            rc = wintypes.RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rc))
            pt = wintypes.POINT(0, 0)
            user32.ClientToScreen(hwnd, ctypes.byref(pt))
            if rc.right > 50 and rc.bottom > 50:
                rects.append((pt.x, pt.y, rc.right, rc.bottom))
        return True

    user32.EnumWindows(visit, 0)
    return rects


def _match_window(win, rects):
    """The on-screen Blender window whose size matches the add-on's window."""
    best = None
    for rect in rects:
        err = abs(rect[2] - win["width"]) + abs(rect[3] - win["height"])
        if best is None or err < best[0]:
            best = (err, rect)
    if best and best[0] <= 40:
        return best[1]
    return None


def _to_screen(frac, rect, shots):
    """Window fractions -> (screenN, x1, y1, x2, y2) in normalized 0-1000."""
    fx, fy, fw, fh = frac
    left, top, width, height = rect
    x1, y1 = left + fx * width, top + fy * height
    x2, y2 = x1 + fw * width, y1 + fh * height
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    for n, shot in enumerate(shots, 1):
        if (shot.physical_left <= cx < shot.physical_left + shot.physical_width
                and shot.physical_top <= cy < shot.physical_top + shot.physical_height):
            def nx(v):
                return max(0, min(1000, round((v - shot.physical_left) / shot.physical_width * 1000)))

            def ny(v):
                return max(0, min(1000, round((v - shot.physical_top) / shot.physical_height * 1000)))
            return n, nx(x1), ny(y1), nx(x2), ny(y2)
    return None


def prompt_context(shots) -> str:
    state = read_state()
    if not state:
        return ""
    lines = ["", "BLENDER STATE (exact, read live from Blender by the tutor's add-on; trust it over guesses):"]
    lines.append(f"- Blender {state.get('blender_version')}, file {state.get('file')}, mode {state.get('mode')}")
    obj = state.get("active_object")
    if obj:
        lines.append(f"- active object: {obj['name']} ({obj['type']}); selected: {', '.join(state.get('selected_objects') or []) or 'nothing'}")
    else:
        lines.append("- no active object")
    if state.get("mesh_select_mode"):
        lines.append(f"- edit-mode selection type: {', '.join(state['mesh_select_mode'])}")
    if state.get("active_tool"):
        lines.append(f"- active tool: {state['active_tool']}")
    if state.get("sculpt"):
        s = state["sculpt"]
        lines.append(f"- sculpt brush {s.get('brush')}, strength {s.get('strength')}, radius {s.get('radius_px')} px, symmetry {','.join(s.get('symmetry') or []) or 'off'}")
    if state.get("recent_operators"):
        lines.append(f"- user's most recent actions (oldest first): {', '.join(state['recent_operators'])}")
    rects = _blender_client_rects()
    placed = []
    for win in state.get("windows", []):
        rect = _match_window(win, rects)
        if not rect:
            continue
        for area in win.get("areas", []):
            where = _to_screen(area["rect"], rect, shots)
            if not where:
                continue
            name = _NAMES.get(area.get("ui_type") or area["type"], area["type"].replace("_", " ").title())
            n, x1, y1, x2, y2 = where
            parts = [f"{name}: screen{n} {x1},{y1} to {x2},{y2}"]
            for key, region in area.get("regions", {}).items():
                if key == "window":
                    continue
                r = _to_screen(region, rect, shots)
                if r:
                    parts.append(f"{_REGIONS.get(key, key)} {r[1]},{r[2]} to {r[3]},{r[4]}")
            placed.append("  - " + "; ".join(parts))
    if placed:
        lines.append("- editor areas on screen (normalized 0-1000 boxes, x1,y1 to x2,y2). Point inside the right box:")
        lines.extend(placed[:24])
    return "\n".join(lines) + "\n"
