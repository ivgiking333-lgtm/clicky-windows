bl_info = {
    "name": "Clicky Tutor Sensor",
    "author": "Clicky tutor fork",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "Runs in the background",
    "description": "Read-only: tells the Clicky tutor where Blender's editors are, "
                   "which mode you are in, what is selected and what you just did. "
                   "It never changes your scene.",
    "category": "System",
}

# This add-on only READS Blender's state. It writes one small JSON file that
# the tutor reads; it never runs an operator, edits data or sends input.

import json
import os
import tempfile
import time

import bpy

INTERVAL_S = 0.5
_last_payload = None


def _state_path():
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    folder = os.path.join(base, "ClickyTutor")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "blender-state.json")


def _rect(win, x, y, w, h):
    """Blender measures from the window's bottom-left; the tutor wants
    top-left fractions of the window (0..1)."""
    W, H = max(win.width, 1), max(win.height, 1)
    top = H - (y + h)
    return [round(x / W, 4), round(top / H, 4), round(w / W, 4), round(h / H, 4)]


def _areas(win):
    out = []
    screen = win.screen
    if not screen:
        return out
    for area in screen.areas:
        regions = {}
        for region in area.regions:
            if region.type in {"HEADER", "TOOLS", "UI", "WINDOW", "TOOL_HEADER"} and region.width > 1 and region.height > 1:
                regions[region.type.lower()] = _rect(win, region.x, region.y, region.width, region.height)
        out.append({
            "type": area.type,
            "ui_type": getattr(area, "ui_type", area.type),
            "rect": _rect(win, area.x, area.y, area.width, area.height),
            "regions": regions,
        })
    return out


def _active_tool(context):
    try:
        tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
        return tool.idname if tool else None
    except Exception:
        return None


def _collect():
    context = bpy.context
    wm = context.window_manager
    windows = []
    for win in wm.windows:
        windows.append({
            "width": win.width,
            "height": win.height,
            "x": getattr(win, "x", None),
            "y": getattr(win, "y", None),
            "workspace": win.workspace.name if win.workspace else None,
            "areas": _areas(win),
        })
    obj = context.view_layer.objects.active if context.view_layer else None
    selected = [o.name for o in context.view_layer.objects if o.select_get()][:20] if context.view_layer else []
    mesh_select = None
    if obj and obj.type == "MESH" and context.mode == "EDIT_MESH":
        mode = context.tool_settings.mesh_select_mode
        mesh_select = [name for name, on in zip(("vertex", "edge", "face"), mode) if on]
    sculpt = None
    if context.mode == "SCULPT" and context.tool_settings.sculpt:
        brush = context.tool_settings.sculpt.brush
        if brush:
            sculpt = {
                "brush": brush.name,
                "strength": round(brush.strength, 3),
                "radius_px": brush.size,
                "symmetry": [ax for ax in "xyz" if getattr(obj.data, "use_mirror_" + ax, False)] if obj and obj.type == "MESH" else [],
            }
    return {
        "time": time.time(),
        "blender_version": bpy.app.version_string,
        "file": os.path.basename(bpy.data.filepath) or "(unsaved)",
        "mode": context.mode,
        "active_object": {"name": obj.name, "type": obj.type} if obj else None,
        "selected_objects": selected,
        "mesh_select_mode": mesh_select,
        "active_tool": _active_tool(context),
        "sculpt": sculpt,
        "recent_operators": [op.bl_idname for op in list(wm.operators)[-5:]],
        "unit_scale": context.scene.unit_settings.scale_length if context.scene else None,
        "windows": windows,
    }


def _tick():
    global _last_payload
    try:
        data = _collect()
        payload = json.dumps({k: v for k, v in data.items() if k != "time"}, sort_keys=True)
        path = _state_path()
        # Rewrite when something changed, and at least every 2 s so the
        # tutor can tell the add-on is alive.
        if payload != _last_payload or not os.path.exists(path) or time.time() - os.path.getmtime(path) > 2:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, path)
            _last_payload = payload
    except Exception:
        pass
    return INTERVAL_S


def register():
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
