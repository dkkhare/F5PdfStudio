"""Central video frame-rate configuration for F5PdfStudio.

Set F5PDF_VIDEO_FPS in the process environment to override the default.
The worker API used by the current LTX workflow expects 25 FPS by default.
"""
from __future__ import annotations

import os


def _read_video_fps() -> int:
    raw = os.getenv("F5PDF_VIDEO_FPS", "25").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise RuntimeError(
            f"Invalid F5PDF_VIDEO_FPS={raw!r}; set it to a positive integer."
        )
    if value <= 0 or value > 120:
        raise RuntimeError("F5PDF_VIDEO_FPS must be between 1 and 120.")
    return value


DEFAULT_VIDEO_FPS = _read_video_fps()
