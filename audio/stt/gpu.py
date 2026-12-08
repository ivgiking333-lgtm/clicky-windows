"""Choose GPU or CPU for faster-whisper, and make the NVIDIA DLLs findable.

pip's nvidia-cublas-cu12 / nvidia-cudnn-cu12 wheels put their DLLs in
site-packages/nvidia/*/bin, which Windows does not search by default. Without
os.add_dll_directory() the model loads but the first transcription fails with
"cublas64_12.dll is not found".
"""
import glob
import logging
import os
import sys

_log = logging.getLogger("clicky.gpu")
_dll_handles = []
_choice = None


def add_nvidia_dll_dirs():
    if os.name != "nt" or _dll_handles:
        return
    for base in sys.path:
        for folder in glob.glob(os.path.join(base, "nvidia", "*", "bin")):
            try:
                _dll_handles.append(os.add_dll_directory(folder))
                os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")
            except OSError:
                pass


def whisper_device():
    """(device, compute_type). Setting `whisper_device`: auto | cuda | cpu."""
    global _choice
    if _choice:
        return _choice
    try:
        from storage import setting
        wanted = (setting("whisper_device", "auto") or "auto").lower()
    except Exception:
        wanted = "auto"
    if wanted != "cpu":
        add_nvidia_dll_dirs()
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                _choice = ("cuda", "float16")
                return _choice
        except Exception as exc:
            _log.info("CUDA not available for speech: %s", exc)
    _choice = ("cpu", "int8")
    return _choice


def fall_back_to_cpu():
    global _choice
    _choice = ("cpu", "int8")
    return _choice
