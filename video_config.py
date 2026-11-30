"""Central video frame-rate configuration for F5PdfStudio.

Override the default with F5PDF_VIDEO_FPS=25 or F5PDF_VIDEO_FPS=50.
The connected LTX worker accepts only these two frame rates.
"""
from __future__ import annotations

import os

SUPPORTED_VIDEO_FPS = (25, 50)


def normalize_video_fps(value: object = None) -> int:
    """Return a supported FPS, falling back to the configured default."""
    raw = value if value not in (None, "") else os.getenv("F5PDF_VIDEO_FPS", "25")
    try:
        fps = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid video FPS {raw!r}. Supported values: {', '.join(map(str, SUPPORTED_VIDEO_FPS))}."
        )
    if fps not in SUPPORTED_VIDEO_FPS:
        raise ValueError(
            f"Unsupported video FPS {fps}. The connected LTX worker accepts only "
            f"{', '.join(map(str, SUPPORTED_VIDEO_FPS))} FPS."
        )
    return fps


DEFAULT_VIDEO_FPS = normalize_video_fps()
