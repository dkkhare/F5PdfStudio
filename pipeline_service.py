"""Shared end-to-end pipeline helpers for F5PdfStudio.

One place for the rules that every tab must follow:

* file names      -> ``<book>_<part>_<section>`` for every audio and video file
* folders         -> all section audio of a project in ``<project>/sections`` and all
                     section videos in ``<project>/video/sections`` regardless of the tool
* sections        -> one canonical section list per project (``sections.json``) used by the
                     audio tools, the video tools and the burned text
* stage status    -> ``pipeline_status.json`` updated after every section / stage
* pause / stop    -> take effect only between units of work (a finished section) and the next
                     run resumes from the checkpoint
* video finishing -> the text of a section is burned on the whole section video in a
                     background thread while the next remote API call starts immediately,
                     then the section videos are combined into clips of at most N minutes
                     without ever cutting a section
"""
from __future__ import annotations

import concurrent.futures
import os
import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from video_config import DEFAULT_VIDEO_FPS

DEFAULT_MAX_CLIP_SECONDS = 600          # 10 minutes
SECTION_DIGITS = 3
SHORT_AUDIO_MAX_SECONDS = 5.0
SHORT_AUDIO_LEAD_SECONDS = 2.0
SHORT_AUDIO_TAIL_SECONDS = 2.0

# 4K target canvas & 1080p reference metrics matching burn.py
TARGET_4K_WIDTH = 3840
TARGET_4K_HEIGHT = 2160
REF_BASE_WIDTH = 1920.0
REF_BASE_HEIGHT = 1080.0
LOGO_SIZE_PX = 100          # 100px at 1080p -> 200px at 4K (top-center)
LOGO_TOP_MARGIN = 20        # 20px top margin at 1080p -> 40px at 4K
TOP_LABEL_MARGIN = 20       # 20px side/bottom margin at 1080p -> 40px at 4K
SUB_BOTTOM_MARGIN = 216     # Fixed 216px bottom margin (scaled at 4K) on last line, growing upward

STAGES = [
    ("extract", "1. Extract text"),
    ("correct", "2. Correct text"),
    ("sections", "3. Divide into sections"),
    ("audio", "4. Audio"),
    ("video", "5. Video (section clips)"),
    ("combine", "6. Burn and Combine"),
]
STAGE_STATES = ("not started", "running", "paused", "stopped", "completed", "failed")

_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_stem(value: Any, fallback: str = "untitled", max_length: int = 60) -> str:
    """File-system safe name that keeps Hindi/Unicode letters."""
    text = _ILLEGAL.sub("_", str(value or "").strip())
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._ ")
    text = text[:max_length].rstrip("._ ")
    return text or fallback


def clean_part(part: Any) -> str:
    text = str(part or "").strip()
    text = re.sub(r"^(?:part|भाग)[\s_-]*", "", text, flags=re.I)
    return text or "1"


def project_prefix(book: Any, part: Any) -> str:
    """``<book>_<part>`` used in front of every section number."""
    return f"{safe_stem(book, 'book')}_{safe_stem(clean_part(part), '1', 20)}"


def section_stem(book: Any, part: Any, index: int) -> str:
    return f"{project_prefix(book, part)}_{int(index):0{SECTION_DIGITS}d}"


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _atomic_json(path: Path, value: dict) -> None:
    """Write JSON atomically without sharing a temporary filename between workers.

    On Windows, antivirus/indexing and concurrent readers can briefly deny the
    final replace. Use a per-write temp file and retry that transient lock.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    )
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    try:
        temporary.write_text(payload, encoding="utf-8")
        delay = 0.05
        for attempt in range(10):
            try:
                os.replace(str(temporary), str(path))
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(delay)
                delay = min(delay * 1.7, 0.5)
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def project_meta(project_dir: Any) -> tuple[str, str, str]:
    """Return ``(book_name, part_number, author_name)`` of a project folder."""
    directory = Path(str(project_dir)).expanduser()
    meta = _read_json(directory / "project.json")
    state = _read_json(directory / "project_state.json")
    book = str(meta.get("book_name") or state.get("book_name") or "").strip()
    part = str(meta.get("part_number") or state.get("part_number") or "").strip()
    author = str(meta.get("author_name") or state.get("author_name") or "").strip()
    if not part:
        match = re.match(r"Part_(.+)$", directory.name)
        part = match.group(1) if match else "1"
    if not book:
        book = directory.parent.name if directory.name.startswith("Part_") else directory.name
    return book, part, author


def project_identity(project_dir: Any) -> tuple[str, str]:
    """Return ``(book_name, part_number)`` of a project folder."""
    book, part, _author = project_meta(project_dir)
    return book, part


def prefix_for(project_dir: Any) -> str:
    book, part = project_identity(project_dir)
    return project_prefix(book, part)


def audio_directory(project_dir: Any) -> Path:
    directory = Path(str(project_dir)).expanduser() / "sections"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def audio_section_path(project_dir: Any, index: int) -> Path:
    book, part = project_identity(project_dir)
    return audio_directory(project_dir) / f"{section_stem(book, part, index)}.wav"


_LEGACY_AUDIO = re.compile(r"^section_(\d+)(\..+)$", re.I)


def migrate_legacy_audio(project_dir: Any) -> int:
    directory = Path(str(project_dir)).expanduser() / "sections"
    if not directory.is_dir():
        return 0
    book, part = project_identity(project_dir)
    renamed = 0
    for file in sorted(directory.iterdir()):
        match = _LEGACY_AUDIO.match(file.name)
        if not match or not file.is_file():
            continue
        target = directory / f"{section_stem(book, part, int(match.group(1)))}{match.group(2)}"
        if target.exists():
            continue
        try:
            file.rename(target)
            renamed += 1
        except OSError:
            pass
    return renamed


def find_audio_section(project_dir: Any, index: int) -> Optional[Path]:
    root = Path(str(project_dir)).expanduser()
    migrate_legacy_audio(root)
    wanted = audio_section_path(root, index)
    if wanted.is_file():
        return wanted
    for sibling in sorted(root.glob("Part_*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if sibling.is_dir():
            migrate_legacy_audio(sibling)
            candidate = audio_section_path(sibling, index)
            if candidate.is_file():
                return candidate
    return None


def video_directory(project_dir: Any) -> Path:
    directory = Path(str(project_dir)).expanduser() / "video"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def video_section_directory(project_dir: Any) -> Path:
    directory = video_directory(project_dir) / "sections"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def video_section_path(project_dir: Any, index: int) -> Path:
    book, part = project_identity(project_dir)
    return video_section_directory(project_dir) / f"{section_stem(book, part, index)}.mp4"


def _fingerprint(text: str, book_type: str, max_characters: int) -> str:
    splitter_version = "text-editor-shared-chapter-split-v5-poetry-four-lines"
    payload = f"{splitter_version}|{book_type}|{int(max_characters)}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_canonical_sections(
    project_dir: Any,
    text: str,
    book_type: str,
    max_characters: int,
    splitter: Callable[..., list[str]],
) -> list[str]:
    directory = Path(str(project_dir)).expanduser()
    fingerprint = _fingerprint(text, str(book_type), int(max_characters))
    stored = _read_json(directory / "sections.json")
    if stored.get("fingerprint") == fingerprint and isinstance(stored.get("sections"), list) and stored["sections"]:
        return [str(item) for item in stored["sections"]]
    sections = [str(item) for item in splitter(text, int(max_characters), book_type=book_type) if str(item).strip()]
    _atomic_json(directory / "sections.json", {
        "fingerprint": fingerprint,
        "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "book_type": str(book_type),
        "max_characters": int(max_characters),
        "total": len(sections),
        "sections": sections,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return sections


def load_matching_sections(project_dir: Any, text: str) -> Optional[list[str]]:
    stored = _read_json(Path(str(project_dir)).expanduser() / "sections.json")
    if (stored.get("text_hash") == hashlib.sha256(text.encode("utf-8")).hexdigest()
            and isinstance(stored.get("sections"), list) and stored["sections"]):
        return [str(item) for item in stored["sections"]]
    return None


_status_lock = threading.RLock()


def pipeline_file(project_dir: Any) -> Path:
    return Path(str(project_dir)).expanduser() / "pipeline_status.json"


def read_pipeline(project_dir: Any) -> dict:
    return _read_json(pipeline_file(project_dir))


def update_stage(
    project_dir: Any,
    stage: str,
    status: str,
    *,
    done: Optional[int] = None,
    total: Optional[int] = None,
    engine: Optional[str] = None,
    message: str = "",
    **extra: Any,
) -> dict:
    if not str(project_dir or "").strip():
        return {}
    directory = Path(str(project_dir)).expanduser()
    if not directory.exists():
        return {}
    with _status_lock:
        data = read_pipeline(directory)
        stages = data.setdefault("stages", {})
        entry = stages.setdefault(stage, {})
        entry.update({
            "status": status,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        if done is not None:
            entry["done"] = int(done)
        if total is not None:
            entry["total"] = int(total)
        if engine:
            entry["engine"] = str(engine)
        if message:
            entry["message"] = str(message)[:400]
        entry.update({key: value for key, value in extra.items() if value is not None})
        data["updated"] = entry["updated"]
        data["last_stage"] = stage
        _atomic_json(pipeline_file(directory), data)
    try:
        from project_service import save_project_state
        save_project_state(directory, {"pipeline_summary": format_pipeline_status(directory, short=True)})
    except Exception:
        pass
    return entry


def format_pipeline_status(project_dir: Any, short: bool = False) -> str:
    data = read_pipeline(project_dir) if str(project_dir or "").strip() else {}
    stages = data.get("stages", {})
    lines = []
    for key, label in STAGES:
        entry = stages.get(key) or {}
        status = entry.get("status", "not started")
        progress = ""
        if entry.get("total"):
            progress = f" {entry.get('done', 0)}/{entry['total']}"
        engine = f" [{entry['engine']}]" if entry.get("engine") else ""
        lines.append(f"{label}: {status}{progress}{engine}")
    if short:
        return " | ".join(lines)
    text = "\n".join(lines)
    if data.get("updated"):
        text += f"\n\nLast update: {data['updated']}"
    message = (stages.get(data.get("last_stage", "")) or {}).get("message")
    if message:
        text += f"\n{message}"
    return text


class StageStopped(RuntimeError):
    """Raised when Stop was requested; raised only between units of work."""


class StageControl:
    def __init__(self, name: str):
        self.name = name
        self._pause = threading.Event()
        self._stop = threading.Event()

    def pause(self) -> str:
        self._pause.set()
        return f"{self.name}: pause requested. It takes effect after the current unit finishes."

    def resume(self) -> str:
        self._pause.clear()
        return f"{self.name}: resumed."

    def stop(self) -> str:
        self._stop.set()
        self._pause.clear()
        return f"{self.name}: stop requested. Finished work is saved; run it again to resume."

    def clear(self) -> None:
        self._pause.clear()
        self._stop.clear()

    def is_paused(self) -> bool:
        return self._pause.is_set()

    def is_stop_requested(self) -> bool:
        return self._stop.is_set()

    def checkpoint(self, notify: Optional[Callable[[str], None]] = None) -> None:
        if self._stop.is_set():
            raise StageStopped(f"{self.name} stopped by user.")
        announced = False
        while self._pause.is_set():
            if self._stop.is_set():
                raise StageStopped(f"{self.name} stopped by user.")
            if not announced and notify:
                try:
                    notify(f"{self.name} paused. Press Resume to continue.")
                except Exception:
                    pass
                announced = True
            time.sleep(0.25)


_CONTROLS: dict[str, StageControl] = {}


def get_control(name: str) -> StageControl:
    if name not in _CONTROLS:
        _CONTROLS[name] = StageControl(name)
    return _CONTROLS[name]


def _ffmpeg() -> str:
    try:
        from video_service import locate_ffmpeg
        found = locate_ffmpeg()
        if found:
            return found
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if not found:
        raise RuntimeError("FFmpeg was not found on PATH.")
    return found


def _ffprobe() -> str:
    try:
        from video_service import locate_ffprobe
        found = locate_ffprobe()
        if found:
            return found
    except Exception:
        pass
    found = shutil.which("ffprobe")
    if not found:
        raise RuntimeError("ffprobe was not found on PATH.")
    return found


def probe_media(path: Any) -> dict:
    completed = subprocess.run(
        [_ffprobe(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", timeout=120,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe could not read {path}:\n{completed.stderr}")
    data = json.loads(completed.stdout or "{}")
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps = 0.0
    if video and video.get("r_frame_rate") and "/" in str(video["r_frame_rate"]):
        num, den = str(video["r_frame_rate"]).split("/", 1)
        try:
            fps = float(num) / float(den) if float(den) else 0.0
        except ValueError:
            fps = 0.0
    duration = 0.0
    try:
        duration = float((data.get("format") or {}).get("duration") or 0)
    except ValueError:
        duration = 0.0
    if not duration and audio and audio.get("duration"):
        duration = float(audio["duration"])
    return {
        "duration": duration,
        "has_video": video is not None,
        "has_audio": audio is not None,
        "width": int((video or {}).get("width") or 0),
        "height": int((video or {}).get("height") or 0),
        "fps": fps,
    }


_subtitles_ok: Optional[bool] = None


def ffmpeg_has_subtitles() -> bool:
    global _subtitles_ok
    if _subtitles_ok is None:
        try:
            completed = subprocess.run([_ffmpeg(), "-hide_banner", "-filters"], capture_output=True, encoding="utf-8", errors="replace", timeout=30)
            _subtitles_ok = bool(re.search(r"\bass\b", completed.stdout + completed.stderr))
        except Exception:
            _subtitles_ok = False
    return bool(_subtitles_ok)


def _wrap_words(text: str, max_chars: int) -> list[str]:
    """Wrap at word boundaries while balancing line lengths and avoiding orphan words.

    The dynamic-programming layout keeps every line within max_chars, preserves
    word order, and strongly discourages a one-word line when a balanced
    alternative exists. A single overlong word is kept intact rather than split.
    """
    words = str(text or "").split()
    if not words:
        return []
    limit = max(1, int(max_chars))
    count = len(words)
    # best[i] = (cost, chosen next word index) for the optimal suffix.
    best: list[tuple[float, int]] = [(float("inf"), count)] * (count + 1)
    best[count] = (0.0, count)
    for start in range(count - 1, -1, -1):
        line = ""
        for end in range(start, count):
            candidate = f"{line} {words[end]}".strip()
            if line and len(candidate) > limit:
                break
            line = candidate
            overflow = max(0, len(line) - limit)
            # Prefer reasonably full lines, but avoid leaving a single word alone.
            raggedness = (limit - min(len(line), limit)) ** 2
            orphan_penalty = 180.0 if end == start and count > 1 else 0.0
            overflow_penalty = 10000.0 * overflow * overflow
            is_last = end == count - 1
            line_cost = (raggedness * (0.20 if is_last else 1.0)) + orphan_penalty + overflow_penalty
            total_cost = line_cost + best[end + 1][0]
            if total_cost < best[start][0]:
                best[start] = (total_cost, end + 1)
    result: list[str] = []
    index = 0
    while index < count:
        next_index = best[index][1]
        if next_index <= index:
            next_index = index + 1
        result.append(" ".join(words[index:next_index]))
        index = next_index
    return result


def _wrap_poetry_phrase(
    phrase: str,
    max_chars: int,
    *,
    font_name: str = "Nirmala UI",
    font_size: int = 70,
    width: int = TARGET_4K_WIDTH,
    height: int = TARGET_4K_HEIGHT,
) -> list[str]:
    """Wrap poetry using the same font metrics and right-half subtitle width as ASS."""
    try:
        from PIL import Image, ImageDraw
        scale = min(max(64, int(width)) / REF_BASE_WIDTH, max(64, int(height)) / REF_BASE_HEIGHT)
        # Use a stable 70pt reference for line wrapping; the actual ASS font size is not changed.
        rendered_font_size = max(18, int(round(max(70.0, float(font_size)) * scale)))
        font = _load_pil_font(font_name, rendered_font_size)
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        margin_l = max(24, int(round(58.0 * (width / REF_BASE_WIDTH))))
        margin_r = max(48, int(round((width * 0.50) + (58.0 * (width / REF_BASE_WIDTH)))))
        # Leave a little visual breathing room so the subtitle line does not touch the right-half safe edge.
        available_width = max(100, int((int(width) - margin_l - margin_r) * 0.88))
        words = str(phrase or "").split()
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            measured = draw.textbbox((0, 0), candidate, font=font)[2]
            if current and measured > available_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines
    except Exception:
        # Fallback only when Pillow/font metrics are unavailable.
        return _wrap_words(phrase, 26)


def layout_for(width: int, height: int, font_size: int) -> tuple[int, int]:
    pixel_size = max(8.0, float(font_size) * float(height) / 288.0)
    chars = int(max(14, min(70, (float(width) * 0.92) / (pixel_size * 0.66))))
    lines = int(max(2, min(8, (float(height) * 0.45) / (pixel_size * 1.25))))
    return chars, lines


def _split_poetry_source_line(line: str) -> list[str]:
    """Split one real poetry source line into two word-safe subtitle lines."""
    value = re.sub(r"[ \t]+", " ", str(line or "")).strip()
    if not value:
        return []
    midpoint = len(value) / 2.0

    # Treat a punctuation run (for example ... or ॥) as one split point.
    punctuation_runs = [
        match for match in re.finditer(r"[,;:.!?।॥…]+", value)
        if match.start() > 0 and match.end() < len(value)
        and value[:match.end()].strip() and value[match.end():].strip()
    ]
    if punctuation_runs:
        split_match = min(
            punctuation_runs,
            key=lambda match: abs(match.end() - midpoint),
        )
        left = value[:split_match.end()].strip()
        right = value[split_match.end():].strip()
        if left and right:
            return [left, right]

    # No usable internal punctuation: choose the word boundary closest to half.
    boundaries = [
        match.start() for match in re.finditer(r"\s+", value)
        if value[:match.start()].strip() and value[match.end():].strip()
    ]
    if boundaries:
        split_at = min(
            boundaries,
            key=lambda position: (
                abs(len(value[:position].strip()) - len(value[position:].strip())),
                abs(position - midpoint),
            ),
        )
        left = value[:split_at].strip()
        right = value[split_at:].strip()
        if left and right:
            return [left, right]

    # An indivisible one-word line cannot be split without breaking the word.
    # Keep it intact rather than corrupting the poem.
    return [value]


def _poetry_source_lines(
    text: str,
    max_chars: int = 36,
    *,
    font_name: str = "Nirmala UI",
    font_size: int = 70,
    width: int = TARGET_4K_WIDTH,
    height: int = TARGET_4K_HEIGHT,
) -> list[str]:
    """Split every actual poetry source line into two subtitle lines.

    A source line whose first non-whitespace character is '*' is a blank
    placeholder. It is deliberately omitted; lines are never borrowed from
    the following source line or TTS section to fill its position. There is
    no title-line exception: every non-placeholder poetry line is split on
    its own, without merging it with adjacent lines.
    """
    display_lines: list[str] = []
    for source_line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        cleaned = re.sub(r"[ \t]+", " ", source_line).strip()
        if not cleaned or cleaned.startswith("*"):
            continue
        display_lines.extend(_split_poetry_source_line(cleaned))
    return display_lines



def paginate_text(
    text: str,
    max_chars: int = 36,
    max_lines: int = 4,
    preserve_lines: bool = False,
    *,
    font_name: str = "Nirmala UI",
    font_size: int = 70,
    width: int = TARGET_4K_WIDTH,
    height: int = TARGET_4K_HEIGHT,
) -> list[str]:
    raw = str(text or "").replace("\r", "")
    if preserve_lines:
        source_lines = _poetry_source_lines(
            raw, max_chars, font_name=font_name, font_size=font_size, width=width, height=height
        )
        pages = [
            "\n".join(source_lines[index:index + 4])
            for index in range(0, len(source_lines), 4)
        ]
        return [page for page in pages if page.strip()]
    flat = re.sub(r"\s+", " ", raw).strip()
    lines = _wrap_words(flat, max_chars)
    pages = ["\n".join(lines[i:i + max_lines]) for i in range(0, len(lines), max_lines)]
    return [page for page in pages if page.strip()]


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def page_timings(
    pages: list[str],
    duration: float,
    audio_path: Any = None,
) -> list[tuple[float, float]]:
    if not pages:
        return []
    duration = max(0.01, float(duration))
    weights = [max(1, len(re.sub(r"\s+", "", page))) for page in pages]
    total = float(sum(weights)) or 1.0
    expected: list[float] = []
    cumulative = 0.0
    for weight in weights[:-1]:
        cumulative += weight
        expected.append(duration * cumulative / total)

    # Use actual pauses in the section audio when available. This moves cue changes
    # onto natural spoken pauses (e.g. the 10.250s break in the user's example).
    pauses: list[float] = []
    if audio_path and Path(str(audio_path)).is_file() and len(pages) > 1:
        try:
            pauses = silence_midpoints(audio_path, noise_db=-35, min_silence=0.18)
        except Exception:
            pauses = []

    boundaries = [0.0]
    used_pauses: list[float] = []
    min_gap = max(0.30, duration * 0.01)
    for index, target in enumerate(expected):
        remaining = len(pages) - index - 1
        low = boundaries[-1] + min_gap
        high = duration - (remaining * min_gap)
        candidates = [
            pause for pause in pauses
            if low <= pause <= high and all(abs(pause - used) > 0.05 for used in used_pauses)
        ]
        boundary = target
        if candidates:
            nearest = min(candidates, key=lambda pause: abs(pause - target))
            if abs(nearest - target) <= max(2.5, duration * 0.12):
                boundary = nearest
                used_pauses.append(nearest)
        boundary = min(high, max(low, boundary))
        boundaries.append(boundary)
    boundaries.append(duration)
    return [(boundaries[i], boundaries[i + 1]) for i in range(len(pages))]


def write_srt(
    pages: list[str],
    duration: float,
    path: Path,
    offset: float = 0.0,
    first_number: int = 1,
    audio_path: Any = None,
) -> int:
    # Pagination has already applied the document-specific wrapping rules.
    # Re-wrapping here would turn each poetry source line's two planned halves
    # into a variable number of lines and break the four-line cue grouping.
    preserved_pages = [
        _strip_trailing_period_per_line(
            "\n".join(
                line.rstrip()
                for line in str(page or "").replace("\r", "").split("\n")
                if line.strip()
            )
        )
        for page in pages
    ]
    blocks = []
    for number, (page, (start, end)) in enumerate(
        zip(preserved_pages, page_timings(preserved_pages, duration, audio_path=audio_path)),
        start=first_number,
    ):
        blocks.append(f"{number}\n{_srt_time(start + offset)} --> {_srt_time(end + offset)}\n{page}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n\n".join(blocks) + "\n", encoding="utf-8-sig")
    return first_number + len(blocks)



def _strip_trailing_period_per_line(text: str) -> str:
    lines = []
    for line in str(text or "").replace("\r", "").split("\n"):
        cleaned = re.sub(r"[ \t]+", " ", line).strip()
        if cleaned:
            cleaned = re.sub(r"\.+$", "", cleaned).strip()
            lines.append(cleaned)
    return "\n".join(lines)


def _compute_bottom_anchored_margin_v(
    num_lines: int,
    fontsize: float,
    outline: float,
    shadow: float,
    bottom_margin: float,
) -> int:
    """Return ASS MarginV equal to ``bottom_margin`` so the bottom edge of the last line
    sits at ``bottom_margin`` above the bottom edge while earlier lines grow upward."""
    return max(0, int(round(float(bottom_margin))))


def _srt_to_ass(
    srt_path: Path,
    ass_path: Path,
    width: int,
    height: int,
    *,
    font_name: str = "Nirmala UI",
    font_size: int = 100,
    poetry: bool = False,
    poetry_mode: bool = False,
    title_mode: bool = False,
    **kwargs: Any,
) -> Path:
    """Convert SRT cues into an ASS script anchored at SUB_BOTTOM_MARGIN (scaled) from bottom, growing upward."""
    raw_srt = Path(srt_path).read_text(encoding="utf-8-sig")
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", raw_srt) if b.strip()]

    w = int(width)
    h = int(height)
    # Use one fixed ASS style for every output, referenced to the user's
    # approved 3840x2160 template. The UI font-size setting must not silently
    # change the subtitle appearance between sections or title cards.
    style_scale = min(w / TARGET_4K_WIDTH, h / TARGET_4K_HEIGHT)
    fs = max(1, int(round(200.0 * style_scale)))
    margin_l = max(0, int(round(116.0 * (w / TARGET_4K_WIDTH))))
    margin_r = max(0, int(round(2036.0 * (w / TARGET_4K_WIDTH))))
    bottom_margin = max(0, int(round(432.0 * (h / TARGET_4K_HEIGHT))))
    outline_px = 8.0 * style_scale
    shadow_px = 4.0 * style_scale

    events: list[str] = []
    max_lines = 4
    for block in blocks:
        lines_b = [ln.strip() for ln in block.splitlines() if ln.strip()]
        time_line = next((ln for ln in lines_b if "-->" in ln), None)
        if not time_line:
            continue
        t_idx = lines_b.index(time_line)
        text_lines = lines_b[t_idx + 1:]
        if not text_lines:
            continue
        if len(text_lines) > max_lines:
            max_lines = len(text_lines)
        start_str, end_str = [part.strip() for part in time_line.split("-->", 1)]

        def to_ass_ts(ts: str) -> str:
            ts = ts.replace(",", ".")
            hh, mm, rest = ts.split(":")
            sec, ms = rest.split(".")
            cs = min(99, int(round(int(ms) / 10.0)))
            return f"{int(hh)}:{int(mm):02d}:{int(sec):02d}.{cs:02d}"

        cue_mv = _compute_bottom_anchored_margin_v(len(text_lines), fs, outline_px, shadow_px, bottom_margin)
        title_override = rf"{{\an5\pos({w // 2},{h // 2})}}" if title_mode else ""
        ass_text = title_override + r"\N".join(text_lines)
        events.append(f"Dialogue: 0,{to_ass_ts(start_str)},{to_ass_ts(end_str)},Default,,0,0,{cue_mv},,{ass_text}")

    default_mv = _compute_bottom_anchored_margin_v(max_lines, fs, outline_px, shadow_px, bottom_margin)
    ass_content = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "WrapStyle: 2\n"
        + ("; F5_TITLE_CUE: true\n" if title_mode else "")
        + "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{fs},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        f"0,0,0,0,100,100,0,0,1,{int(round(outline_px))},{int(round(shadow_px))},1,{margin_l},{margin_r},{default_mv},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events) + "\n"
    )
    ass_path = Path(ass_path)
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(ass_content, encoding="utf-8-sig")
    return ass_path


def _merge_srt_with_ass_template(
    srt_path: Path,
    ass_template_path: Path,
    merged_ass_path: Path,
    target_width: int,
    target_height: int,
) -> Path:
    """Combine [Script Info] and [V4+ Styles] from an ASS template scaled to target resolution,
    anchored at SUB_BOTTOM_MARGIN (scaled) from bottom and expanding upward for any line count."""
    ass_raw = Path(ass_template_path).read_text(encoding="utf-8-sig")
    src_w, src_h = REF_BASE_WIDTH, REF_BASE_HEIGHT
    for line in ass_raw.splitlines():
        s = line.strip()
        if s.startswith("PlayResX:"):
            try:
                src_w = max(1.0, float(s.split(":", 1)[1].strip()))
            except ValueError:
                pass
        elif s.startswith("PlayResY:"):
            try:
                src_h = max(1.0, float(s.split(":", 1)[1].strip()))
            except ValueError:
                pass

    sx = target_width / src_w
    sy = target_height / src_h
    s_min = min(sx, sy)
    bottom_margin_scaled = SUB_BOTTOM_MARGIN * (target_height / REF_BASE_HEIGHT)

    is_title_cue = "; F5_TITLE_CUE: true" in ass_raw
    srt_raw = Path(srt_path).read_text(encoding="utf-8-sig")
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", srt_raw) if b.strip()]

    def srt_ts_to_ass(ts: str) -> str:
        ts = ts.strip().replace(",", ".")
        hh, mm, rest = ts.split(":")
        sec, ms = rest.split(".")
        cs = min(99, int(round(int(ms) / 10.0)))
        return f"{int(hh)}:{int(mm):02d}:{int(sec):02d}.{cs:02d}"

    parsed_cues: list[tuple[str, str, list[str]]] = []
    max_cue_lines = 4
    for block in blocks:
        lines_b = [ln.strip() for ln in block.splitlines() if ln.strip()]
        time_line = next((ln for ln in lines_b if "-->" in ln), None)
        if not time_line:
            continue
        idx = lines_b.index(time_line)
        cue_lines = lines_b[idx + 1:]
        if not cue_lines:
            continue
        start_s, end_s = time_line.split("-->", 1)
        parsed_cues.append((srt_ts_to_ass(start_s), srt_ts_to_ass(end_s), cue_lines))
        if len(cue_lines) > max_cue_lines:
            max_cue_lines = len(cue_lines)

    header_section = ass_raw.split("[Events]", 1)[0] if "[Events]" in ass_raw else ass_raw
    updated_header_lines: list[str] = []
    style_fields: list[str] = []
    saw_play_x = False
    saw_play_y = False
    base_fs_scaled = 200.0
    base_outline_scaled = 4.0
    base_shadow_scaled = 2.0

    for line in header_section.splitlines():
        stripped = line.strip()
        if stripped.startswith("PlayResX:"):
            updated_header_lines.append(f"PlayResX: {target_width}")
            saw_play_x = True
        elif stripped.startswith("PlayResY:"):
            updated_header_lines.append(f"PlayResY: {target_height}")
            saw_play_y = True
        elif stripped.startswith("Format:") and not style_fields:
            style_fields = [f.strip().lower() for f in stripped.split(":", 1)[1].split(",")]
            updated_header_lines.append(line)
        elif stripped.startswith("Style:") and style_fields:
            prefix, vals_str = line.split(":", 1)
            vals = [v.strip() for v in vals_str.split(",")]
            row = dict(zip(style_fields, vals))

            def scale_field(name: str, factor: float, min_val: float = 0.0) -> float:
                if name in row:
                    try:
                        val = max(min_val, round(float(row[name]) * factor))
                        row[name] = str(int(val))
                        return float(val)
                    except ValueError:
                        pass
                return min_val

            if is_title_cue:
                base_fs_scaled = float(row.get("fontsize", 200))
                base_outline_scaled = float(row.get("outline", 8))
                base_shadow_scaled = float(row.get("shadow", 4))
            else:
                base_fs_scaled = scale_field("fontsize", s_min, 10.0)
                base_outline_scaled = scale_field("outline", s_min, 0.0)
                base_shadow_scaled = scale_field("shadow", s_min, 0.0)
                scale_field("marginl", sx, 0.0)
                if "marginr" in row:
                    try:
                        row["marginr"] = str(max(48, int(round(max(float(row["marginr"]) * sx, target_width * 0.50)))))
                    except ValueError:
                        pass
                if "alignment" in row:
                    row["alignment"] = "1"
                if "marginv" in row:
                    row["marginv"] = str(_compute_bottom_anchored_margin_v(
                        max_cue_lines, base_fs_scaled, base_outline_scaled,
                        base_shadow_scaled, bottom_margin_scaled
                    ))

            rebuilt = ",".join(row.get(f, "") for f in style_fields)
            updated_header_lines.append(f"{prefix}:{rebuilt}")
        else:
            updated_header_lines.append(line)

    if not saw_play_x or not saw_play_y:
        info_idx = next((i for i, l in enumerate(updated_header_lines) if l.strip() == "[Script Info]"), -1)
        insert_at = info_idx + 1 if info_idx >= 0 else 0
        extras = []
        if not saw_play_x:
            extras.append(f"PlayResX: {target_width}")
        if not saw_play_y:
            extras.append(f"PlayResY: {target_height}")
        updated_header_lines[insert_at:insert_at] = extras

    header = "\n".join(updated_header_lines).rstrip() + "\n\n[Events]\n"
    dialogue_lines = [
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]
    for start_ass, end_ass, cue_lines in parsed_cues:
        cue_mv = (
            int(round(432.0 * (target_height / REF_BASE_HEIGHT)))
            if is_title_cue
            else _compute_bottom_anchored_margin_v(
                len(cue_lines),
                base_fs_scaled,
                base_outline_scaled,
                base_shadow_scaled,
                bottom_margin_scaled,
            )
        )
        title_override = rf"{{\an5\pos({target_width // 2},{target_height // 2})}}" if is_title_cue else ""
        joined_cue = title_override + r"\N".join(cue_lines)
        dialogue_lines.append(
            f"Dialogue: 0,{start_ass},{end_ass},Default,,0,0,{cue_mv},,{joined_cue}"
        )

    out_ass = Path(merged_ass_path)
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text(header + "\n".join(dialogue_lines) + "\n", encoding="utf-8-sig")
    return out_ass


def _parse_ts_seconds(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    hh, mm = int(parts[0]), int(parts[1])
    ss = float(parts[2])
    return hh * 3600.0 + mm * 60.0 + ss


def _parse_ass_style_and_events(ass_path: Path, width: int, height: int) -> tuple[dict, list[tuple[float, float, list[str], int]]]:
    raw = Path(ass_path).read_text(encoding="utf-8-sig")
    play_res_x, play_res_y = width, height
    style_scale = min(width / TARGET_4K_WIDTH, height / TARGET_4K_HEIGHT)
    style = {
        "fontname": "Nirmala UI",
        "fontsize": float(max(1, int(round(200.0 * style_scale)))),
        "alignment": 1,
        "marginl": float(max(0, int(round(116.0 * (width / TARGET_4K_WIDTH))))),
        "marginr": float(max(0, int(round(2036.0 * (width / TARGET_4K_WIDTH))))),
        "marginv": float(max(0, int(round(432.0 * (height / TARGET_4K_HEIGHT))))),
        "outline": float(max(0, int(round(8.0 * style_scale)))),
        "shadow": float(max(0, int(round(4.0 * style_scale)))),
    }
    style_fields: list[str] = []
    event_fields: list[str] = []
    cues: list[tuple[float, float, list[str], int]] = []

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("PlayResX:"):
            try:
                play_res_x = int(s.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif s.startswith("PlayResY:"):
            try:
                play_res_y = int(s.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif s.startswith("Format:") and not style_fields:
            style_fields = [x.strip().lower() for x in s.split(":", 1)[1].split(",")]
        elif s.startswith("Style:") and style_fields:
            vals = [x.strip() for x in s.split(":", 1)[1].split(",")]
            row = dict(zip(style_fields, vals))
            if "fontname" in row and row["fontname"]:
                style["fontname"] = row["fontname"]
            for k in ("fontsize", "marginl", "marginr", "marginv", "outline", "shadow"):
                if k in row:
                    try:
                        style[k] = float(row[k])
                    except ValueError:
                        pass
            if "alignment" in row:
                try:
                    style["alignment"] = int(float(row["alignment"]))
                except ValueError:
                    pass
        elif s.startswith("Format:") and style_fields and not event_fields:
            event_fields = [x.strip().lower() for x in s.split(":", 1)[1].split(",")]
        elif s.startswith("Dialogue:"):
            payload = s.split(":", 1)[1].lstrip()
            p_list = payload.split(",", max(0, len(event_fields) - 1)) if event_fields else payload.split(",", 9)
            fields = event_fields or ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]
            row = dict(zip(fields, p_list))
            start_sec = _parse_ts_seconds(row.get("start", "0:00:00.00"))
            end_sec = _parse_ts_seconds(row.get("end", "0:00:00.00"))
            try:
                cue_mv = int(float(row.get("marginv", style["marginv"])))
            except ValueError:
                cue_mv = int(style["marginv"])
            txt = row.get("text", "")
            if r"\an5" in txt:
                style["alignment"] = 5
            txt = re.sub(r"\{[^}]*\}", "", txt)
            lines_c = [ln.strip() for ln in re.split(r"\\N|\\n|\n", txt) if ln.strip()]
            if end_sec > start_sec and lines_c:
                cues.append((start_sec, end_sec, lines_c, cue_mv))

    style["play_res_x"] = play_res_x
    style["play_res_y"] = play_res_y
    return style, cues


def _find_font_file(font_name: str) -> Optional[str]:
    fonts_dir = Path(r"C:\Windows\Fonts")
    if not fonts_dir.is_dir():
        return None
    normalized = re.sub(r"[^a-z0-9]", "", str(font_name or "").lower())
    candidates = list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.ttc")) + list(fonts_dir.glob("*.otf"))
    for f in candidates:
        if normalized and normalized in re.sub(r"[^a-z0-9]", "", f.stem.lower()):
            return str(f)
    for fallback in ("Nirmala.ttc", "nirmala.ttc", "mangal.ttf", "arial.ttf"):
        p = fonts_dir / fallback
        if p.is_file():
            return str(p)
    return None


def _escape_filter_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", r"\:").replace("'", r"\'")


def _load_pil_font(font_name: str, size: int):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    fonts_dir = Path(r"C:\Windows\Fonts")
    candidates: list[Path] = []
    if font_name:
        clean_fn = Path(str(font_name)).stem
        candidates.extend([
            fonts_dir / f"{clean_fn}.ttf",
            fonts_dir / f"{clean_fn}.ttc",
            fonts_dir / f"{clean_fn}.otf",
        ])
    candidates.extend([
        fonts_dir / "Nirmala.ttc",
        fonts_dir / "nirmala.ttc",
        fonts_dir / "mangal.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                return ImageFont.truetype(str(cand), size=max(10, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


def _render_cue_overlay_png(
    out_png: Path,
    width: int,
    height: int,
    lines_c: list[str],
    style: dict,
) -> Optional[Path]:
    """Render all cue lines (3, 4, 5, 6+) with uniform line spacing, anchored at
    SUB_BOTTOM_MARGIN from bottom and expanding upward toward the top."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    scale_x = width / max(1, int(style.get("play_res_x", width)))
    scale_y = height / max(1, int(style.get("play_res_y", height)))
    scale_min = min(scale_x, scale_y)

    fs = max(14, int(round(float(style.get("fontsize", 100.0)) * scale_min)))
    ml = max(12, int(round(float(style.get("marginl", 58.0)) * scale_x)))
    mr = max(24, int(round(max(float(style.get("marginr", 58.0)) * scale_x, width * 0.50))))
    align = int(style.get("alignment", 1))
    outline_px = max(2, int(round(float(style.get("outline", 8.0)) * scale_min)))
    shadow_px = max(1, int(round(float(style.get("shadow", 4.0)) * scale_min)))
    bottom_margin = max(0, int(round(432.0 * (height / TARGET_4K_HEIGHT))))

    font_name = str(style.get("fontname", "Nirmala UI"))
    font = _load_pil_font(font_name, fs)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # ASS style font size is authoritative. Do not silently shrink text in the
    # fallback renderer; centred title cues use the full canvas width.
    avail_w = max(80, width - 2 * ml) if align == 5 else max(80, width - ml - mr)
    fitted = []
    for line_str in lines_c:
        bbox = draw.textbbox((0, 0), line_str, font=font)
        tw = bbox[2] - bbox[0]
        fitted.append((line_str, font, tw))

    ascent, descent = font.getmetrics()
    nominal_h = max(fs, ascent + descent)
    line_gap = max(10, int(round(nominal_h * 0.28)))
    line_step = nominal_h + line_gap
    total_h = len(fitted) * line_step - line_gap

    if align == 5:
        y_top = max(12, int(round((height - total_h) / 2)))
    else:
        y_bottom_target = max(total_h + 12, height - bottom_margin)
        last_asc, last_desc = fitted[-1][1].getmetrics()
        last_h = max(1, last_asc + last_desc)
        last_y = y_bottom_target - last_h - outline_px
        y_top = max(12, int(round(last_y - (len(fitted) - 1) * line_step)))

    for idx, (line_str, cur_font, tw) in enumerate(fitted):
        row_top = y_top + idx * line_step
        c_asc, c_desc = cur_font.getmetrics()
        c_h = max(1, c_asc + c_desc)
        y = row_top + max(0, (nominal_h - c_h) // 2)

        if align == 5:
            x = max(0, (width - tw) // 2)
        elif align in (1, 4, 7):
            x = ml
        elif align in (3, 6, 9):
            x = max(12, width - mr - tw)
        else:
            x = ml + max(0, (avail_w - tw) // 2)

        if shadow_px > 0:
            draw.text((x + shadow_px, y + shadow_px), line_str, font=cur_font, fill=(0, 0, 0, 200))
        for dx in range(-outline_px, outline_px + 1):
            for dy in range(-outline_px, outline_px + 1):
                if dx != 0 or dy != 0:
                    draw.text((x + dx, y + dy), line_str, font=cur_font, fill=(0, 0, 0, 245))
        draw.text((x, y), line_str, font=cur_font, fill=(255, 255, 255, 255))

    out_file = Path(out_png)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_file, format="PNG")
    return out_file


def _prepare_transparent_logo(logo_path: Path, out_png: Path, target_px: int) -> Path:
    """Make everything outside the circular orange logo transparent while keeping interior intact."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return logo_path

    try:
        img = Image.open(logo_path).convert("RGBA")
        w, h = img.size
        px = img.load()

        def is_outside_bg(r: int, g: int, b: int, a: int) -> bool:
            if a < 16:
                return True
            return r >= 235 and g >= 235 and b >= 235

        visited = bytearray(w * h)
        q: deque[tuple[int, int]] = deque()

        def try_push(x: int, y: int) -> None:
            idx = y * w + x
            if visited[idx]:
                return
            r, g, b, a = px[x, y]
            if is_outside_bg(r, g, b, a):
                visited[idx] = 1
                q.append((x, y))

        for x in range(w):
            try_push(x, 0)
            try_push(x, h - 1)
        for y in range(h):
            try_push(0, y)
            try_push(w - 1, y)

        while q:
            cx, cy = q.popleft()
            r, g, b, _ = px[cx, cy]
            px[cx, cy] = (r, g, b, 0)
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    p_idx = ny * w + nx
                    if not visited[p_idx]:
                        nr, ng, nb, na = px[nx, ny]
                        if is_outside_bg(nr, ng, nb, na):
                            visited[p_idx] = 1
                            q.append((nx, ny))

        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

        cw, ch = img.size
        if cw > 0 and ch > 0:
            circle_mask = Image.new("L", (cw, ch), 0)
            cdraw = ImageDraw.Draw(circle_mask)
            cdraw.ellipse([0, 0, cw - 1, ch - 1], fill=255)
            img_px = img.load()
            m_px = circle_mask.load()
            for y in range(ch):
                for x in range(cw):
                    r, g, b, a = img_px[x, y]
                    if m_px[x, y] == 0:
                        img_px[x, y] = (r, g, b, 0)

        sz = max(16, int(round(target_px)))
        img.thumbnail((sz, sz), Image.Resampling.LANCZOS)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_png, format="PNG")
        return out_png
    except Exception:
        return logo_path


def _render_bottom_labels_png(
    png_path: Path,
    width: int,
    height: int,
    book_name: str,
    author_name: str,
    font_name: str = "Nirmala UI",
) -> Optional[Path]:
    """Render book_name at bottom-left and author_name at bottom-right proportionately."""
    book = str(book_name or "").strip()
    author = str(author_name or "").strip()
    if not book and not author:
        return None
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    w = max(64, int(width))
    h = max(64, int(height))
    sx = w / REF_BASE_WIDTH
    sy = h / REF_BASE_HEIGHT
    margin_x = max(12, int(round(TOP_LABEL_MARGIN * sx)))
    margin_y = max(0, int(round(TOP_LABEL_MARGIN * sy)))
    base_fs = max(18, int(round(h * 0.034)))
    pad_x = max(8, int(round(14 * sy)))
    pad_y = max(4, int(round(8 * sy)))
    radius = max(6, int(round(10 * sy)))
    max_label_w = max(120, int(round(w * 0.40)))

    font = _load_pil_font(font_name, base_fs)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    def draw_bottom_corner(label: str, align: str) -> None:
        if not label:
            return
        cur_font = font
        cur_fs = base_fs
        text_str = label
        bbox = draw.textbbox((0, 0), text_str, font=cur_font)
        tw = bbox[2] - bbox[0]
        while tw > max_label_w and cur_fs > 14:
            cur_fs -= 2
            cur_font = _load_pil_font(font_name, cur_fs)
            bbox = draw.textbbox((0, 0), text_str, font=cur_font)
            tw = bbox[2] - bbox[0]
        while tw > max_label_w and len(text_str) > 2:
            text_str = text_str[:-2].rstrip() + "…"
            bbox = draw.textbbox((0, 0), text_str, font=cur_font)
            tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        box_w = tw + 2 * pad_x
        box_h = th + 2 * pad_y

        x0 = margin_x if align == "left" else max(margin_x, w - margin_x - box_w)
        y0 = max(0, h - margin_y - box_h)

        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=radius,
            fill=(0, 0, 0, 175),
        )
        draw.text(
            (x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]),
            text_str,
            font=cur_font,
            fill=(255, 255, 255, 255),
        )

    draw_bottom_corner(book, "left")
    draw_bottom_corner(author, "right")

    out_file = Path(png_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_file, format="PNG")
    return out_file


def _resolve_project_asset(filename: str, project_dir: Any = None, fallback_path: Any = None) -> Optional[Path]:
    target_name = str(filename or "").strip()
    if not target_name:
        return None
    candidates: list[Path] = []
    env_assets = os.environ.get("F5PDFSTUDIO_ASSETS_DIR")
    if env_assets:
        candidates.append(Path(env_assets).expanduser() / target_name)
    if project_dir:
        p = Path(str(project_dir)).expanduser()
        candidates.extend([
            p / "assets" / target_name,
            p.parent / "assets" / target_name,
            p.parent.parent / "assets" / target_name,
        ])
    repo_root = Path(__file__).resolve().parent
    candidates.append(repo_root / "assets" / target_name)
    if fallback_path:
        fb = Path(str(fallback_path)).expanduser()
        if fb.is_dir():
            candidates.append(fb / target_name)
        elif fb.is_file():
            candidates.append(fb)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def _resolve_first_existing_asset(
    filenames: Iterable[str],
    project_dir: Any = None,
    fallback_path: Any = None,
) -> Optional[Path]:
    for name in filenames:
        found = _resolve_project_asset(name, project_dir=project_dir, fallback_path=fallback_path)
        if found and found.is_file():
            return found
    return None


def _append_video_overlays(
    *,
    command: list[str],
    fc_parts: list[str],
    current_v_label: str,
    width: int,
    height: int,
    work_dir: Path,
    stem: str,
    book_name: str = "",
    author_name: str = "",
    font_name: str = "Nirmala UI",
    project_dir: Any = None,
) -> tuple[str, bool]:
    """Burn top-center circular transparent logo and bottom-left/bottom-right book & author labels."""
    w = max(64, int(width))
    h = max(64, int(height))
    sx = w / REF_BASE_WIDTH
    sy = h / REF_BASE_HEIGHT
    s_min = min(sx, sy)
    used_complex = False

    def _next_input_index() -> int:
        return sum(1 for i in range(len(command) - 1) if command[i] == "-i")

    assets_fallback = work_dir.parent.parent / "assets"

    logo_file = _resolve_first_existing_asset(
        ("logo.png", "saraswati_logo2.jpg", "saraswati_logo2.png"),
        project_dir=project_dir,
        fallback_path=assets_fallback,
    )
    clean_logo_path = work_dir / f"logo_clean_{stem}.png"
    clean_logo = clean_logo_path if clean_logo_path.is_file() else None
    if clean_logo is None and logo_file and logo_file.is_file():
        logo_px = max(24, int(round(LOGO_SIZE_PX * s_min)))
        clean_logo = _prepare_transparent_logo(
            logo_file,
            clean_logo_path,
            target_px=logo_px,
        )
    if clean_logo and clean_logo.is_file():
        logo_px = max(24, int(round(LOGO_SIZE_PX * s_min)))
        top_y = max(12, int(round(LOGO_TOP_MARGIN * sy)))
        idx = _next_input_index()
        command.extend(["-loop", "1", "-i", str(clean_logo)])
        fc_parts.append(
            f"[{idx}:v]scale={logo_px}:{logo_px}:force_original_aspect_ratio=decrease,format=rgba[vlogo]"
        )
        out_lbl = f"[vov_logo_{idx}]"
        fc_parts.append(f"{current_v_label}[vlogo]overlay=(W-w)/2:{top_y}:shortest=1{out_lbl}")
        current_v_label = out_lbl
        used_complex = True

    bottom_path = work_dir / f"bottom_labels_{stem}.png"
    bottom_labels_png = bottom_path if bottom_path.is_file() else _render_bottom_labels_png(
        bottom_path,
        w,
        h,
        book_name,
        author_name,
        font_name=font_name,
    )
    if bottom_labels_png and bottom_labels_png.is_file():
        idx = _next_input_index()
        command.extend(["-loop", "1", "-i", str(bottom_labels_png)])
        fc_parts.append(f"[{idx}:v]scale={w}:{h},format=rgba[vbot_lbl]")
        out_lbl = f"[vov_labels_{idx}]"
        fc_parts.append(f"{current_v_label}[vbot_lbl]overlay=0:0:shortest=1{out_lbl}")
        current_v_label = out_lbl
        used_complex = True

    return current_v_label, used_complex


def prepare_section_assets(
    project_dir: Any,
    section_index: int,
    text: str,
    duration: float,
    *,
    width: int = TARGET_4K_WIDTH,
    height: int = TARGET_4K_HEIGHT,
    font_name: str = "Nirmala UI",
    font_size: int = 70,
    poetry: bool = False,
    book_name: str = "",
    author_name: str = "",
    audio_path: Any = None,
) -> dict:
    """Create reviewable SRT/ASS and overlay PNG assets without modifying the source MP4."""
    project_dir = Path(str(project_dir)).expanduser()
    assets_dir = video_directory(project_dir) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    stem = section_stem(*project_identity(project_dir), int(section_index))
    chars, lines_l = layout_for(width, height, font_size)
    audio_is_title = bool(
        audio_path
        and Path(str(audio_path)).is_file()
        and 0.0 < float(probe_media(audio_path)["duration"] or 0.0) < SHORT_AUDIO_MAX_SECONDS
    )
    if audio_is_title:
        title_line = re.sub(r"\s+", " ", str(text or "")).strip()
        pages = [title_line] if title_line else []
    else:
        pages = paginate_text(
            text,
            chars,
            4 if poetry else lines_l,
            preserve_lines=bool(poetry),
            font_name=font_name,
            font_size=font_size,
            width=width,
            height=height,
        )
    srt_path = assets_dir / f"{stem}.srt"
    write_srt(pages, max(0.01, float(duration)), srt_path, audio_path=audio_path)
    ass_path = srt_path.with_suffix(".ass")
    _srt_to_ass(
        srt_path,
        ass_path,
        width=int(width),
        height=int(height),
        font_name=str(font_name or "Nirmala UI"),
        font_size=int(font_size or 70),
        poetry=bool(poetry),
        poetry_mode=bool(poetry),
        title_mode=audio_is_title,
    )

    sx = max(64, int(width)) / REF_BASE_WIDTH
    sy = max(64, int(height)) / REF_BASE_HEIGHT
    logo_file = _resolve_first_existing_asset(
        ("logo.png", "saraswati_logo2.jpg", "saraswati_logo2.png"),
        project_dir=project_dir,
        fallback_path=project_dir / "assets",
    )
    logo_png = None
    if logo_file and logo_file.is_file():
        logo_png = _prepare_transparent_logo(
            logo_file,
            assets_dir / f"logo_clean_{stem}.png",
            target_px=max(24, int(round(LOGO_SIZE_PX * min(sx, sy)))),
        )
    bottom_png = _render_bottom_labels_png(
        assets_dir / f"bottom_labels_{stem}.png",
        int(width),
        int(height),
        book_name,
        author_name,
        font_name=font_name,
    )
    return {
        "srt": str(srt_path),
        "ass": str(ass_path),
        "logo": str(logo_png) if logo_png else None,
        "bottom_labels": str(bottom_png) if bottom_png else None,
        "pages": len(pages),
    }


def _append_subtitle_burn(
    *,
    command: list[str],
    fc_parts: list[str],
    current_v_label: str,
    srt_path: Path,
    ass_path: Path,
    width: int,
    height: int,
    work_dir: Path,
    stem: str,
) -> tuple[str, bool]:
    """Burn SRT cues using ASS styling/position (SUB_BOTTOM_MARGIN scaled from bottom, growing upward)."""
    if ffmpeg_has_subtitles():
        ass_escaped = _escape_filter_path(ass_path)
        out_lbl = "[vsub_ass]"
        fc_parts.append(f"{current_v_label}ass=filename='{ass_escaped}'{out_lbl}")
        return out_lbl, True

    _style, cues = _parse_ass_style_and_events(ass_path, width, height)
    if not cues:
        return current_v_label, False

    cur = current_v_label
    for idx, (start_s, end_s, cue_lines, _cue_mv) in enumerate(cues, start=1):
        cue_png = _render_cue_overlay_png(
            work_dir / f"cue_{stem}_{idx:03d}.png",
            width=width,
            height=height,
            lines_c=cue_lines,
            style=_style,
        )
        if not cue_png or not cue_png.is_file():
            continue
        inp_idx = sum(1 for i in range(len(command) - 1) if command[i] == "-i")
        command.extend(["-loop", "1", "-i", str(cue_png)])
        out_lbl = f"[vcue_{idx}]"
        fc_parts.append(
            f"{cur}[{inp_idx}:v]overlay=0:0:enable='between(t,{start_s:.3f},{end_s:.3f})':shortest=1{out_lbl}"
        )
        cur = out_lbl
    return cur, (cur != current_v_label)


def _create_short_audio_orange_video(
    audio_path: Path,
    text: str,
    destination: Path,
    *,
    audio_duration: float,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_VIDEO_FPS,
    font_name: str = "Nirmala UI",
    font_size: int = 28,
    book_name: str = "",
    author_name: str = "",
    work_dir: Path,
    preset: str = "medium",
    upscale_4k: bool = True,
) -> dict:
    """Create only the clean orange background video; overlays are prepared separately."""
    w = TARGET_4K_WIDTH if upscale_4k else max(64, int(width))
    h = TARGET_4K_HEIGHT if upscale_4k else max(64, int(height))
    fr = max(1, int(fps))
    total_duration = float(audio_duration) + SHORT_AUDIO_LEAD_SECONDS + SHORT_AUDIO_TAIL_SECONDS
    lead_ms = int(round(SHORT_AUDIO_LEAD_SECONDS * 1000))
    audio_filter = (
        f"adelay={lead_ms}:all=1,apad,"
        f"atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp.mp4")
    command = [
        _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=0xF28C28:s={w}x{h}:r={fr}:d={total_duration:.3f}",
        "-i", str(audio_path),
        "-filter_complex", f"[1:a]{audio_filter}[aout]",
        "-map", "0:v:0", "-map", "[aout]",
        "-t", f"{total_duration:.3f}",
        "-c:v", "libx264", "-preset", preset, "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", str(temporary),
    ]
    completed = subprocess.run(
        command, capture_output=True, encoding="utf-8", errors="replace", cwd=str(work_dir)
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Could not create short-audio orange video:\n{completed.stderr[-1500:]}")
    temporary.replace(destination)
    final = probe_media(destination)
    return {
        "path": str(destination),
        "duration": final["duration"],
        "burned": False,
        "pages": 0,
        "srt": None,
        "warnings": [],
    }


def finalize_section_video(
    source: Any,
    destination: Any,
    text: str,
    *,
    audio_path: Any = None,
    mux_audio: bool = False,
    burn: bool = True,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_VIDEO_FPS,
    font_name: str = "Nirmala UI",
    font_size: int = 100,
    poetry: bool = False,
    poetry_mode: bool = False,
    book_name: str = "",
    author_name: str = "",
    work_dir: Any = None,
    preset: str = "medium",
    upscale_4k: bool = True,
    freeze_after_audio: bool = True,
    prepared_srt_path: Any = None,
    prepared_ass_path: Any = None,
) -> dict:
    is_poetry = bool(poetry or poetry_mode)
    source, destination = Path(str(source)), Path(str(destination))
    info = probe_media(source)
    if not info["has_video"] or info["duration"] <= 0:
        raise RuntimeError(f"The engine output has no usable video: {source}")
    has_audio_file = bool(audio_path) and Path(str(audio_path)).is_file()
    audio_duration = probe_media(audio_path)["duration"] if has_audio_file else 0.0
    # The locally generated orange title card already contains its delayed,
    # padded audio and is deliberately longer than the source audio by the
    # configured lead/tail. Preserve that full clip instead of truncating it
    # to the original sub-5-second WAV during Burn and Combine.
    is_short_audio_title = bool(
        has_audio_file
        and 0.0 < audio_duration < SHORT_AUDIO_MAX_SECONDS
        and float(info["duration"]) >= (
            audio_duration + SHORT_AUDIO_LEAD_SECONDS + SHORT_AUDIO_TAIL_SECONDS - 0.25
        )
    )
    use_external = bool(
        has_audio_file
        and not is_short_audio_title
        and (mux_audio or not info["has_audio"])
    )
    duration = (
        float(info["duration"])
        if is_short_audio_title
        else (audio_duration if audio_duration > 0 else info["duration"])
    )
    loop = use_external and info["duration"] + 0.05 < duration

    out_w = TARGET_4K_WIDTH if upscale_4k else max(64, int(width))
    out_h = TARGET_4K_HEIGHT if upscale_4k else max(64, int(height))

    work = Path(str(work_dir)) if work_dir else destination.parent
    work.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    srt_file: Optional[Path] = None
    pages: list[str] = []

    meta_book, _meta_part, meta_author = project_meta(destination.parent.parent.parent)
    resolved_book = str(book_name or meta_book or "").strip()
    resolved_author = str(author_name or meta_author or "").strip()

    base_filter_expr = (
        f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
        f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=black,"
        "setsar=1"
    )

    ass_file: Optional[Path] = None
    if burn and str(text or "").strip():
        supplied_srt = Path(str(prepared_srt_path)) if prepared_srt_path else None
        supplied_ass = Path(str(prepared_ass_path)) if prepared_ass_path else None
        if supplied_srt and supplied_srt.is_file():
            # The reviewed SRT is authoritative. Never regenerate or overwrite it at burn time.
            srt_file = supplied_srt
            raw_srt = srt_file.read_text(encoding="utf-8-sig")
            for block in re.split(r"\r?\n\s*\r?\n", raw_srt):
                cue_lines = [line.rstrip() for line in block.splitlines() if line.strip()]
                time_index = next((i for i, line in enumerate(cue_lines) if "-->" in line), None)
                if time_index is not None and cue_lines[time_index + 1:]:
                    pages.append("\n".join(cue_lines[time_index + 1:]))
            if not pages:
                raise RuntimeError(f"The reviewed subtitle file contains no usable cues: {srt_file}")
            ass_file = supplied_ass if supplied_ass and supplied_ass.is_file() else srt_file.with_suffix(".ass")
            if is_short_audio_title:
                # Rebuild the title cue at burn time, independent of stale
                # review ASS files: one unbroken line, full orange-card timing,
                # and an event-level centre position while retaining the
                # approved shared ASS style (Alignment remains 1 in the style).
                title_line = re.sub(r"\s+", " ", str(text or "")).strip()
                if title_line:
                    title_srt = work / f"{destination.stem}_title_burn.srt"
                    title_srt.write_text(
                        f"1\n{_srt_time(0.0)} --> {_srt_time(duration)}\n{title_line}\n",
                        encoding="utf-8-sig",
                    )
                    srt_file = title_srt
                    pages = [title_line]
                    ass_file = work / f"{destination.stem}_title_burn.ass"
                    _srt_to_ass(
                        srt_file,
                        ass_file,
                        width=out_w,
                        height=out_h,
                        font_name="Nirmala UI",
                        font_size=200,
                        poetry=False,
                        poetry_mode=False,
                        title_mode=True,
                    )
            elif not ass_file.is_file():
                _srt_to_ass(
                    srt_file,
                    ass_file,
                    width=out_w,
                    height=out_h,
                    font_name="Nirmala UI",
                    font_size=200,
                    poetry=is_poetry,
                    poetry_mode=is_poetry,
                )
        else:
            chars, lines_l = layout_for(out_w, out_h, font_size)
            pages = paginate_text(
                text, chars, lines_l, preserve_lines=is_poetry,
                font_name=font_name, font_size=font_size, width=out_w, height=out_h,
            )
            srt_file = work / f"{destination.stem}.srt"
            write_srt(pages, duration, srt_file, audio_path=audio_path)
            ass_file = srt_file.with_suffix(".ass")
            _srt_to_ass(
                srt_file,
                ass_file,
                width=out_w,
                height=out_h,
                font_name=str(font_name or "Nirmala UI"),
                font_size=int(font_size or 100),
                poetry=is_poetry,
                poetry_mode=is_poetry,
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp.mp4")
    command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error"]
    if loop:
        command += ["-stream_loop", "-1"]
    command += ["-i", str(source)]
    if use_external:
        command += ["-i", str(audio_path)]

    spoken_end = (
        min(audio_duration, duration)
        if (freeze_after_audio and audio_duration > 0 and not is_short_audio_title)
        else 0.0
    )
    freeze_tail = bool(
        freeze_after_audio
        and not is_short_audio_title
        and spoken_end > 0
        and duration > spoken_end + 0.02
    )
    if freeze_tail:
        tail_dur = max(0.01, duration - spoken_end)
        fc_parts = [
            f"[0:v]trim=0:{spoken_end:.3f},setpts=PTS-STARTPTS,{base_filter_expr}[vspoken]",
            f"[0:v]trim=start_frame=0:end_frame=1,setpts=PTS-STARTPTS,{base_filter_expr},loop=loop=-1:size=1:start_pts=0,trim=0:{tail_dur:.3f},setpts=PTS-STARTPTS[vhold]",
            "[vspoken][vhold]concat=n=2:v=1:a=0[vbase]",
        ]
    else:
        fc_parts = [f"[0:v]{base_filter_expr}[vbase]"]

    cur_v_lbl = "[vbase]"
    used_complex = bool(freeze_tail)

    if ass_file and ass_file.is_file() and srt_file and srt_file.is_file():
        merged_ass = _merge_srt_with_ass_template(
            srt_file,
            ass_file,
            work / f"merged_{destination.stem}.ass",
            target_width=out_w,
            target_height=out_h,
        )
        cur_v_lbl, sub_used = _append_subtitle_burn(
            command=command,
            fc_parts=fc_parts,
            current_v_label=cur_v_lbl,
            srt_path=srt_file,
            ass_path=merged_ass,
            width=out_w,
            height=out_h,
            work_dir=work,
            stem=destination.stem,
        )
        used_complex = used_complex or sub_used

    final_v_lbl, ov_used = _append_video_overlays(
        command=command,
        fc_parts=fc_parts,
        current_v_label=cur_v_lbl,
        width=out_w,
        height=out_h,
        work_dir=work,
        stem=destination.stem,
        book_name=resolved_book,
        author_name=resolved_author,
        font_name=str(font_name or "Nirmala UI"),
        project_dir=destination.parent.parent.parent,
    )
    used_complex = used_complex or ov_used

    if used_complex:
        fc_parts.append(f"{final_v_lbl}copy[vout]")
        command += ["-filter_complex", ";".join(fc_parts), "-map", "[vout]"]
    else:
        command += ["-map", "0:v:0", "-vf", base_filter_expr]

    if use_external:
        command += ["-map", "1:a:0"]
    elif info["has_audio"]:
        command += ["-map", "0:a:0"]
    command += [
        "-r", str(int(fps)),
        "-c:v", "libx264", "-preset", preset, "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
    ]
    if loop or use_external or freeze_tail:
        command += ["-t", f"{duration:.3f}"]
    command += ["-movflags", "+faststart", str(temporary)]
    completed = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", cwd=str(work))
    if completed.returncode != 0:
        raise RuntimeError(f"FFmpeg could not finish the section video:\n{completed.stderr[-1500:]}")
    temporary.replace(destination)
    final = probe_media(destination)
    return {
        "path": str(destination),
        "duration": final["duration"],
        "burned": bool(pages),
        "pages": len(pages),
        "srt": str(srt_file) if srt_file else None,
        "warnings": warnings,
    }


def group_by_duration(durations: list[float], max_seconds: float) -> list[list[int]]:
    groups: list[list[int]] = []
    current: list[int] = []
    total = 0.0
    for position, duration in enumerate(durations):
        if current and total + duration > max_seconds + 0.01:
            groups.append(current)
            current, total = [], 0.0
        current.append(position)
        total += duration
    if current:
        groups.append(current)
    return groups


def _concat_line(path: Path) -> str:
    value = Path(path).resolve().as_posix().replace("'", "'\\''")
    return f"file '{value}'"



def _run_ffmpeg_with_progress(
    command: list[str],
    expected_seconds: float,
    progress_callback: Optional[Callable[[float], Any]] = None,
) -> subprocess.CompletedProcess:
    """Run FFmpeg with machine-readable progress while keeping stderr diagnostics."""
    cmd = list(command)
    if cmd and "-progress" not in cmd:
        # Insert before the output path so FFmpeg reports progress on stdout.
        cmd[-1:-1] = ["-progress", "pipe:1", "-nostats"]
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    last_percent = -1
    try:
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if line.startswith("out_time_ms="):
                try:
                    seconds = int(line.split("=", 1)[1]) / 1_000_000.0
                    percent = min(99.5, max(0.0, seconds / max(0.1, expected_seconds) * 100.0))
                    if progress_callback and int(percent) != last_percent:
                        last_percent = int(percent)
                        progress_callback(percent)
                except (ValueError, ZeroDivisionError):
                    pass
        stderr = process.stderr.read() if process.stderr else ""
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code == 0 and progress_callback:
        progress_callback(100.0)
    return subprocess.CompletedProcess(cmd, return_code, "", stderr)


def _normalized_video_serial(path: Path) -> Optional[int]:
    """Read the final 3/4 digit serial immediately before .mp4; 3 digits gain a leading zero."""
    match = re.search(r"_(\d{3,})\.mp4$", path.name, re.IGNORECASE)
    if not match:
        return None
    digits = match.group(1)
    normalized = digits[-4:] if len(digits) >= 4 else digits.zfill(4)
    return int(normalized)


def _validate_video_serial_sequence(files: list[Path], prefix: str) -> list[tuple[int, Path]]:
    indexed: dict[int, Path] = {}
    duplicates: list[str] = []
    for file in files:
        serial = _normalized_video_serial(file)
        if serial is None:
            continue
        if serial in indexed:
            duplicates.extend([indexed[serial].name, file.name])
        else:
            indexed[serial] = file
    if duplicates:
        raise RuntimeError("Duplicate normalized video serials were found:\n" + "\n".join(sorted(set(duplicates))))
    if not indexed:
        raise RuntimeError("No section MP4 filenames with a 3- or 4-digit serial immediately before .mp4 were found.")
    first, last = min(indexed), max(indexed)
    missing = [f"{prefix}_{number:04d}.mp4" for number in range(first, last + 1) if number not in indexed]
    if missing:
        raise RuntimeError(
            f"Cannot combine: the section sequence is incomplete ({len(missing)} missing serial(s) "
            f"between {first:04d} and {last:04d}). Missing filenames:\n"
            + "\n".join(missing)
        )
    return sorted(indexed.items())


def _combine_titlewise_then_final(
    section_files: list[Path],
    serials: list[int],
    durations: list[float],
    title_serials: set[int],
    out_dir: Path,
    prefix: str,
    max_seconds: float,
    transition_type: str,
    transition_seconds: float,
    progress_callback: Optional[Callable[[float, str], Any]] = None,
) -> tuple[list[dict], list[dict]]:
    """Create indivisible title-wise clips, then pack whole title clips into final clips."""
    if not section_files:
        raise RuntimeError("No processed section videos are available to combine.")
    if not title_serials:
        raise RuntimeError(
            "No orange title-card sections were identified in video_checkpoint.json. "
            "Each title-wise group must begin with its saved short_audio_orange_local title video."
        )
    starts = [i for i, serial in enumerate(serials) if serial in title_serials]
    if not starts or starts[0] != 0:
        raise RuntimeError(
            "The first available section video is not an orange title card. "
            "Restore the missing title video before combining."
        )
    bounds = starts + [len(section_files)]
    title_clips: list[Path] = []
    title_clip_durations: list[float] = []
    title_metadata: list[dict] = []
    total_duration = max(0.1, sum(durations))
    completed_duration = 0.0

    # Persist each completed title-wise clip. If combining is interrupted, the
    # next run reuses only clips whose exact source files and combine settings
    # still match; completed title groups are not encoded again.
    resume_path = out_dir / f"{prefix}_combine_checkpoint.json"
    resume_state = _read_json(resume_path)
    resume_titles = resume_state.setdefault("title_groups", {})

    def input_signature(files: list[Path], group_durations: list[float]) -> str:
        payload = {
            "inputs": [
                {
                    "name": file.name,
                    "size": file.stat().st_size,
                    "mtime_ns": file.stat().st_mtime_ns,
                }
                for file in files
            ],
            "durations": [round(float(value), 6) for value in group_durations],
            "transition_type": str(transition_type),
            "transition_seconds": float(transition_seconds),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    for group_number, (begin, end) in enumerate(zip(bounds, bounds[1:]), start=1):
        group_files = section_files[begin:end]
        group_serials = serials[begin:end]
        group_durations = durations[begin:end]
        group_seconds = sum(group_durations)
        group_prefix = f"{prefix}_title_{group_number:04d}"
        expected_path = out_dir / f"{group_prefix}_final_01.mp4"
        signature = input_signature(group_files, group_durations)
        saved = resume_titles.get(str(group_number)) or {}
        clip_duration = 0.0
        reused = False
        if (
            saved.get("signature") == signature
            and saved.get("path") == str(expected_path)
            and expected_path.is_file()
            and expected_path.stat().st_size >= 1000
        ):
            try:
                clip_duration = float(probe_media(expected_path).get("duration") or 0.0)
                reused = clip_duration > 0
            except Exception:
                reused = False
        if reused:
            clip = expected_path
            if progress_callback:
                progress_callback(
                    min(50.0, (completed_duration + group_seconds) / total_duration * 50.0),
                    f"Title-wise clip {group_number}: reused completed clip",
                )
        else:
            def title_progress(pct: float, base=completed_duration, weight=group_seconds):
                if progress_callback:
                    progress_callback((base + weight * max(0.0, min(100.0, pct) / 100.0)) / total_duration * 50.0,
                                      f"Title-wise clip {group_number}: {pct:.0f}%")
            made = combine_clips(
                group_files, out_dir, group_prefix,
                max_seconds=max(0.1, group_seconds + 1.0),
                durations=group_durations,
                transition_type=transition_type,
                transition_seconds=transition_seconds,
                progress_callback=title_progress,
            )
            if len(made) != 1:
                raise RuntimeError(f"Title group {group_number} was unexpectedly split; refusing to continue.")
            clip = Path(made[0]["path"])
            clip_duration = float(made[0]["seconds"])
            resume_titles[str(group_number)] = {
                "signature": signature,
                "path": str(clip),
                "duration": clip_duration,
                "completed": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            resume_state["version"] = 1
            resume_state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _atomic_json(resume_path, resume_state)
        title_clips.append(clip)
        title_clip_durations.append(clip_duration)
        title_metadata.append({
            "path": str(clip),
            "title_serial": group_serials[0],
            "first_serial": group_serials[0],
            "last_serial": group_serials[-1],
            "serials": group_serials,
            "seconds": clip_duration,
        })
        completed_duration += group_seconds

    def final_progress(pct: float):
        if progress_callback:
            progress_callback(50.0 + max(0.0, min(100.0, pct)) * 0.5,
                              f"Final clip assembly: {pct:.0f}%")
    final_clips = combine_clips(
        title_clips, out_dir, prefix,
        max_seconds=float(max_seconds),
        durations=title_clip_durations,
        transition_type=transition_type,
        transition_seconds=transition_seconds,
        progress_callback=final_progress,
    )
    for clip in final_clips:
        title_indexes = clip["sections"]
        serial_list = [serial for idx in title_indexes for serial in title_metadata[idx - 1]["serials"]]
        clip["sections"] = serial_list
        clip["first_serial"] = serial_list[0]
        clip["last_serial"] = serial_list[-1]
        clip["title_clips"] = [title_metadata[idx - 1]["path"] for idx in title_indexes]
    if progress_callback:
        progress_callback(100.0, "Combining completed: 100%")
    return final_clips, title_metadata

def combine_clips(
    section_videos: list[Any],
    out_dir: Any,
    prefix: str,
    max_seconds: float = DEFAULT_MAX_CLIP_SECONDS,
    durations: Optional[list[float]] = None,
    transition_type: str = "Crossfade",
    transition_seconds: float = 1.0,
    progress_callback: Optional[Callable[[float], Any]] = None,
) -> list[dict]:
    files = [Path(str(item)) for item in section_videos]
    if not files:
        raise RuntimeError("No section videos are available to combine.")
    out_dir = Path(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    if durations is None or len(durations) != len(files):
        durations = [probe_media(file)["duration"] for file in files]
    transition = str(transition_type or "Crossfade").strip().casefold()
    if transition not in {"none", "crossfade", "fade through black"}:
        raise ValueError(f"Unsupported section transition: {transition_type}")
    transition_seconds = max(0.1, min(1.0, float(transition_seconds or 1.0)))
    use_transition = transition != "none" and len(files) > 1
    groups = group_by_duration(durations, float(max_seconds))
    results = []
    resume_path = out_dir / f"{prefix}_parts_checkpoint.json"
    resume_state = _read_json(resume_path)
    resume_parts = resume_state.setdefault("parts", {})
    total_weight = max(0.1, sum(float(durations[i]) for i in range(len(files))))
    completed_weight = 0.0
    for number, group in enumerate(groups, start=1):
        group_weight = max(0.1, sum(float(durations[i]) for i in group))
        def report_group(pct: float, base=completed_weight, weight=group_weight):
            if progress_callback:
                progress_callback((base + weight * max(0.0, min(100.0, pct) / 100.0)) / total_weight * 100.0)
        destination = out_dir / f"{prefix}_final_{number:02d}.mp4"
        temporary = destination.with_name(destination.stem + ".tmp.mp4")
        group_files = [files[i] for i in group]
        group_durations = [float(durations[i]) for i in group]
        part_payload = {
            "inputs": [
                {"name": file.name, "size": file.stat().st_size, "mtime_ns": file.stat().st_mtime_ns}
                for file in group_files
            ],
            "durations": [round(value, 6) for value in group_durations],
            "max_seconds": float(max_seconds),
            "transition_type": transition,
            "transition_seconds": transition_seconds,
        }
        part_signature = hashlib.sha256(
            json.dumps(part_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        saved_part = resume_parts.get(str(number)) or {}
        if (
            saved_part.get("signature") == part_signature
            and saved_part.get("path") == str(destination)
            and destination.is_file()
            and destination.stat().st_size >= 1000
        ):
            try:
                saved_duration = float(probe_media(destination).get("duration") or 0.0)
            except Exception:
                saved_duration = 0.0
            if saved_duration > 0:
                results.append({
                    "path": str(destination),
                    "sections": [i + 1 for i in group],
                    "seconds": saved_duration,
                })
                completed_weight += group_weight
                if progress_callback:
                    progress_callback(min(100.0, completed_weight / total_weight * 100.0))
                continue
        if not use_transition or len(group_files) == 1:
            listing = out_dir / f"concat_{number:02d}.txt"
            listing.write_text("\n".join(_concat_line(file) for file in group_files) + "\n", encoding="utf-8")
            command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                       "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(temporary)]
            completed = _run_ffmpeg_with_progress(command, group_weight, report_group)
            if completed.returncode != 0:
                command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                           "-i", str(listing), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(temporary)]
                completed = _run_ffmpeg_with_progress(command, group_weight, report_group)
                if completed.returncode != 0:
                    raise RuntimeError(f"FFmpeg could not combine the clips:\n{completed.stderr[-1500:]}")
            try:
                listing.unlink()
            except OSError:
                pass
        else:
            infos = [probe_media(file) for file in group_files]
            for file, info in zip(group_files, infos):
                if not info["has_video"] or info["duration"] <= transition_seconds:
                    raise RuntimeError(
                        f"{file.name} must contain video longer than {transition_seconds:.1f} seconds "
                        "to apply the selected transition."
                    )
            command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error"]
            for file in group_files:
                command += ["-i", str(file)]
            audio_input_indices: list[int] = []
            next_input = len(group_files)
            for info, duration in zip(infos, group_durations):
                if info["has_audio"]:
                    audio_input_indices.append(len(audio_input_indices))
                else:
                    command += ["-f", "lavfi", "-t", f"{duration:.3f}", "-i",
                                "anullsrc=channel_layout=stereo:sample_rate=48000"]
                    audio_input_indices.append(next_input)
                    next_input += 1
            filters: list[str] = []
            for i in range(len(group_files)):
                filters.append(f"[{i}:v]settb=AVTB,setpts=PTS-STARTPTS,fps=25,format=yuv420p[v{i}]")
            video_label = "[v0]"
            cumulative = group_durations[0]
            xfade_type = "fade" if transition == "crossfade" else "fadeblack"
            for i in range(1, len(group_files)):
                offset = max(0.0, cumulative - transition_seconds)
                output_label = f"[vx{i}]"
                filters.append(
                    f"{video_label}[v{i}]xfade=transition={xfade_type}:duration={transition_seconds:.3f}:"
                    f"offset={offset:.3f}{output_label}"
                )
                video_label = output_label
                cumulative += group_durations[i] - transition_seconds
            for i, input_index in enumerate(audio_input_indices):
                filters.append(f"[{input_index}:a]aresample=48000,asetpts=PTS-STARTPTS[a{i}]")
            audio_label = "[a0]"
            for i in range(1, len(group_files)):
                output_label = f"[ax{i}]"
                filters.append(
                    f"{audio_label}[a{i}]acrossfade=d={transition_seconds:.3f}:c1=tri:c2=tri{output_label}"
                )
                audio_label = output_label
            command += [
                "-filter_complex", ";".join(filters),
                "-map", video_label, "-map", audio_label,
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", str(temporary),
            ]
            completed = _run_ffmpeg_with_progress(command, max(0.1, sum(group_durations)), report_group)
            if completed.returncode != 0:
                raise RuntimeError(f"FFmpeg could not apply {transition_type} transition:\n{completed.stderr[-1800:]}")
        temporary.replace(destination)
        effective_seconds = sum(group_durations)
        if use_transition and len(group_files) > 1:
            effective_seconds -= transition_seconds * (len(group_files) - 1)
        results.append({
            "path": str(destination),
            "sections": [i + 1 for i in group],
            "seconds": effective_seconds,
        })
        resume_parts[str(number)] = {
            "signature": part_signature,
            "path": str(destination),
            "duration": effective_seconds,
            "completed": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        resume_state["version"] = 1
        resume_state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json(resume_path, resume_state)
        completed_weight += group_weight
        if progress_callback:
            progress_callback(min(100.0, completed_weight / total_weight * 100.0))
    return results

def glob_escape(value: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", value)


def silence_midpoints(audio: Any, noise_db: int = -35, min_silence: float = 0.35) -> list[float]:
    completed = subprocess.run(
        [
            _ffmpeg(), "-hide_banner", "-nostats",
            "-i", str(audio),
            "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
            "-f", "null", "-"
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr = completed.stderr or ""
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", stderr)]
    return [(start + end) / 2 for start, end in zip(starts, ends) if end > start]


def plan_audio_pieces(total: float, max_seconds: float, pauses: list[float]) -> list[tuple[float, float]]:
    pieces: list[tuple[float, float]] = []
    start = 0.0
    while total - start > max_seconds + 0.05:
        limit = start + max_seconds
        candidates = [p for p in pauses if start + max_seconds * 0.4 <= p <= limit]
        cut = max(candidates) if candidates else limit
        pieces.append((start, cut))
        start = cut
    pieces.append((start, total))
    return pieces


def split_audio(audio: Any, max_seconds: float, out_dir: Any, stem: str) -> list[Path]:
    total = probe_media(audio)["duration"]
    if total <= max_seconds + 0.05:
        return [Path(str(audio))]
    out_dir = Path(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_audio_pieces(total, float(max_seconds), silence_midpoints(audio))
    files = []
    for number, (start, end) in enumerate(plan, start=1):
        target = out_dir / f"{stem}_p{number:02d}.wav"
        completed = subprocess.run(
            [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
             "-i", str(audio), "-c:a", "pcm_s16le", str(target)],
            capture_output=True, encoding="utf-8", errors="replace",
        )
        if completed.returncode != 0:
            raise RuntimeError(f"FFmpeg could not split the audio:\n{completed.stderr[-800:]}")
        files.append(target)
    return files


def concat_files(files: list[Any], destination: Any) -> Path:
    destination = Path(str(destination))
    listing = destination.with_suffix(".concat.txt")
    listing.write_text("\n".join(_concat_line(Path(str(f))) for f in files) + "\n", encoding="utf-8")
    base = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
    completed = subprocess.run(base + ["-c", "copy", str(destination)], capture_output=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        completed = subprocess.run(
            base + ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", str(destination)],
            capture_output=True, encoding="utf-8", errors="replace",
        )
        if completed.returncode != 0:
            raise RuntimeError(f"FFmpeg could not join the pieces:\n{completed.stderr[-800:]}")
    try:
        listing.unlink()
    except OSError:
        pass
    return destination


def generate_in_pieces(
    piece_generator: Callable[[int, int, Path, Optional[Path], float], Any],
    raw_destination: Any,
    audio: Optional[Path],
    max_seconds: Optional[float],
    work_dir: Any,
    stem: str,
) -> None:
    raw_destination = Path(str(raw_destination))
    if raw_destination.is_file() and raw_destination.stat().st_size >= 1000:
        return
    if audio is None or not max_seconds:
        piece_generator(1, 1, raw_destination, audio, float(max_seconds or 0))
        return
    pieces = split_audio(audio, float(max_seconds), work_dir, stem)
    if len(pieces) == 1:
        piece_generator(1, 1, raw_destination, pieces[0], probe_media(pieces[0])["duration"])
        return
    outputs = []
    for number, piece in enumerate(pieces, start=1):
        target = Path(str(work_dir)) / f"{stem}_p{number:02d}.mp4"
        if not (target.is_file() and target.stat().st_size >= 1000):
            piece_generator(number, len(pieces), target, piece, probe_media(piece)["duration"])
        outputs.append(target)
    concat_files(outputs, raw_destination)
    for item in outputs + [p for p in pieces if p != audio]:
        try:
            Path(item).unlink()
        except OSError:
            pass


def _file_fingerprint(path: Any, *, fast: bool = False) -> str:
    if not path:
        return ""
    file = Path(str(path))
    if not file.is_file():
        return str(path)
    stat = file.stat()
    # Audio projects can contain hundreds of large WAV files. Reading every
    # byte just to build the video checkpoint signature delayed the first LTX
    # request by minutes. Size + nanosecond mtime is a cheap per-file identity
    # for audio inputs; retain content hashing for the small number of visual
    # reference assets where exact content identity is more important.
    if fast:
        return f"{stat.st_size}:{stat.st_mtime_ns}"
    if stat.st_size <= 50 * 1024 * 1024:
        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def video_signature(engine: str, sections: list[str], settings: dict, audio_files: list[Optional[Path]]) -> str:
    payload = {
        "engine": engine,
        "sections": [str(item) for item in sections],
        "settings": {k: v for k, v in settings.items() if not str(k).startswith("_")},
        "audio": [_file_fingerprint(path, fast=True) if path else "" for path in audio_files],
    }
    for key in ("image", "reference_video"):
        if settings.get(key):
            payload[f"{key}_fingerprint"] = _file_fingerprint(settings[key])
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def run_video_stage(
    *,
    engine: str,
    project_dir: Any,
    sections: list[str],
    generator: Callable[[int, str, Path, Optional[Path]], Any],
    settings: dict,
    require_audio: bool = True,
    skip_missing_audio: bool = False,
    mux_audio: bool = False,
    burn: bool = True,
    width: int = 1920,
    height: int = 1080,
    fps: int = DEFAULT_VIDEO_FPS,
    font_name: str = "Nirmala UI",
    font_size: int = 100,
    poetry: bool = False,
    poetry_mode: bool = False,
    book_name: str = "",
    max_clip_seconds: float = DEFAULT_MAX_CLIP_SECONDS,
    control_check: Optional[Callable[[], None]] = None,
    is_paused: Optional[Callable[[], bool]] = None,
    stop_exceptions: tuple = (),
    notify: Optional[Callable[..., None]] = None,
    upscale_4k: bool = True,
    freeze_after_audio: bool = True,
    selected_sections: Optional[list[int]] = None,
    regenerate_sections: Optional[list[int]] = None,
    **kwargs: Any,
) -> dict:
    is_poetry = bool(poetry or poetry_mode)
    directory = Path(str(project_dir)).expanduser()
    meta_book, _meta_part, meta_author = project_meta(directory)
    resolved_book_name = str(book_name or meta_book or "").strip()
    resolved_author_name = str(kwargs.get("author_name") or meta_author or "").strip()
    total = len(sections)
    prefix = prefix_for(directory)
    # Migrate legacy names once, then resolve the normal case with direct
    # existence checks. Calling find_audio_section for every section repeated
    # the same full-directory migration scan hundreds of times on large books.
    migrate_legacy_audio(directory)
    audio_files: list[Optional[Path]] = []
    for index in range(1, total + 1):
        canonical_audio = audio_section_path(directory, index)
        audio_files.append(
            canonical_audio if canonical_audio.is_file()
            else find_audio_section(directory, index)
        )
    if require_audio and not skip_missing_audio:
        missing = [index + 1 for index, file in enumerate(audio_files) if file is None]
        if missing:
            example = audio_section_path(directory, missing[0]).name
            raise RuntimeError(
                f"Generate the audio first. {len(missing)} section audio file(s) are missing, "
                f"for example {example} (sections {missing[:10]})."
            )

    burn = bool(burn or is_poetry)

    out_w = TARGET_4K_WIDTH if upscale_4k else max(64, int(width))
    out_h = TARGET_4K_HEIGHT if upscale_4k else max(64, int(height))

    subtitle_file: Optional[str] = None
    subtitle_files: list[str] = []

    video_dir = video_directory(directory)
    work_dir = video_dir / "work" / safe_stem(engine, "engine")
    previous_dir = video_dir / "previous"
    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = video_dir / f"video_checkpoint_{safe_stem(engine, 'engine')}.json"
    compat_file = video_dir / "video_checkpoint.json"
    settings = dict(settings)
    settings.update({
        "burn": bool(burn), "width": out_w, "height": out_h,
        "font": font_name, "font_size": int(font_size), "mux_audio": bool(mux_audio),
        "poetry_mode": is_poetry, "upscale_4k": bool(upscale_4k),
        "freeze_after_audio": bool(freeze_after_audio),
        "raw_originals_version": 1,
    })
    signature = video_signature(engine, sections, settings, audio_files)
    previous = _read_json(checkpoint_file)
    if not previous and compat_file.is_file():
        previous = _read_json(compat_file)

    completed: dict[int, dict] = {}
    selected_set = {int(value) for value in (selected_sections or []) if 1 <= int(value) <= total}
    selected_set = selected_set or None
    regenerate_set = {int(value) for value in (regenerate_sections or []) if 1 <= int(value) <= total}
    if previous.get("signature") == signature:
        for key, entry in (previous.get("sections") or {}).items():
            if (
                str(key).isdigit()
                and not bool(entry.get("burned", True))
                and Path(str(entry.get("path", ""))).is_file()
            ):
                completed[int(key)] = entry

    # Explicit regeneration archives old outputs instead of deleting or overwriting them.
    if regenerate_set:
        previous_dir.mkdir(parents=True, exist_ok=True)
        archive_stamp = time.strftime("%Y%m%d_%H%M%S")
        for section_id in sorted(regenerate_set):
            completed.pop(section_id, None)
            canonical = video_section_path(directory, section_id)
            processed = video_dir / "processed" / canonical.name
            raw_download = work_dir / f"{canonical.stem}_raw.mp4"
            queued_download = work_dir / f"{canonical.stem}_raw_queued.mp4"
            for old_path in (canonical, processed, raw_download, queued_download):
                if old_path.is_file():
                    archived = previous_dir / f"{old_path.stem}_regenerated_{archive_stamp}{old_path.suffix}"
                    counter = 1
                    while archived.exists():
                        archived = previous_dir / f"{old_path.stem}_regenerated_{archive_stamp}_{counter}{old_path.suffix}"
                        counter += 1
                    old_path.replace(archived)

    state_lock = threading.RLock()
    warnings: list[str] = []
    failures: list[dict[str, Any]] = []

    def save(status: str, extra: Optional[dict] = None) -> dict:
        with state_lock:
            state = {
                "version": 2, "engine": engine, "signature": signature, "status": status,
                "image": settings.get("image"),
                "completed_sections": sorted(completed), "total_sections": total,
                "last_completed_section": max(completed) if completed else 0,
                "sections": {str(k): v for k, v in sorted(completed.items())},
                "settings": settings, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            if extra:
                state.update(extra)
            _atomic_json(checkpoint_file, state)
            _atomic_json(compat_file, state)
            return state

    def say(message: str, done: Optional[int] = None) -> None:
        if notify:
            with state_lock:
                current_done = len(completed) if done is None else done
            try:
                notify(message, current_done, total)
            except TypeError:
                notify(message)

    def check(after_section: bool) -> None:
        if control_check is None:
            return
        if is_paused and is_paused():
            with state_lock:
                done_count = len(completed)
                last_sec = max(completed) if completed else 0
            update_stage(directory, "video", "paused", done=done_count, total=total, engine=engine,
                         message=f"Paused after section {last_sec}/{total}. Press Resume.")
            say("Video generation paused. Press Resume to continue.")
        control_check()
        with state_lock:
            done_count = len(completed)
        update_stage(directory, "video", "running", done=done_count, total=total, engine=engine)

    processed_dir = video_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    def _burn_section_now(
        idx: int,
        sec_text: str,
        original_path: Path,
        audio_path: Optional[Path],
        assets: dict,
    ) -> dict:
        """Immediately create the branded/subtitled copy while preserving the original."""
        processed_path = processed_dir / original_path.name
        result = finalize_section_video(
            original_path,
            processed_path,
            sec_text,
            audio_path=audio_path,
            mux_audio=bool(mux_audio),
            burn=bool(burn),
            width=out_w,
            height=out_h,
            fps=int(fps),
            font_name=font_name,
            font_size=font_size,
            poetry=is_poetry,
            poetry_mode=is_poetry,
            book_name=resolved_book_name,
            author_name=resolved_author_name,
            work_dir=video_dir / "assets",
            upscale_4k=bool(upscale_4k),
            freeze_after_audio=bool(freeze_after_audio),
            prepared_srt_path=assets.get("srt"),
            prepared_ass_path=assets.get("ass"),
        )
        if not processed_path.is_file() or processed_path.stat().st_size < 1000:
            raise RuntimeError(f"Burn did not produce a valid processed video for section {idx}: {processed_path}")
        return result

    def _burn_worker(
        idx: int,
        sec_text: str,
        raw_path: Path,
        dest_path: Path,
        audio_path: Optional[Path],
    ) -> None:
        # Promote the download unchanged into sections/ before making the separate
        # processed/ copy. Never burn over, rename, or delete the original.
        if not dest_path.is_file():
            raw_path.replace(dest_path)
        elif raw_path.is_file() and raw_path.resolve() != dest_path.resolve():
            raw_path.unlink()
        video_info = probe_media(dest_path)
        duration = float(video_info.get("duration") or 0.0)
        if duration <= 0:
            raise RuntimeError(f"Original section video has no valid duration: {dest_path}")
        asset_duration = duration
        if audio_path and Path(str(audio_path)).is_file():
            try:
                audio_duration = float(probe_media(audio_path).get("duration") or 0.0)
                if audio_duration > 0:
                    asset_duration = audio_duration
            except Exception:
                pass
        assets = prepare_section_assets(
            directory,
            idx,
            sec_text,
            asset_duration,
            width=out_w,
            height=out_h,
            font_name=font_name,
            font_size=font_size,
            poetry=is_poetry,
            book_name=resolved_book_name,
            author_name=resolved_author_name,
            audio_path=audio_path,
        )
        with state_lock:
            completed[idx] = {
                "path": str(dest_path),
                "duration": duration,
                "burned": False,
                "processed_path": None,
                "pages": int(assets.get("pages") or 0),
                "assets": assets,
                "engine": engine,
            }
            done_count = len(completed)
        # Checkpoint the untouched original and all sidecar assets before FFmpeg.
        # If burning fails or the app closes, the source remains safe for retry.
        save("running")
        update_stage(directory, "video", "running", done=done_count, total=total, engine=engine,
                     message=f"Section {idx}/{total}: original and subtitle/PNG assets saved; burning processed copy now.")
        # The LTX download has finished and its clean original/assets are safely
        # checkpointed. Reuse that now-free remote worker while local FFmpeg burns.
        section_processed = getattr(generator, "section_processed", None)
        if callable(section_processed):
            try:
                section_processed(idx)
            except Exception as exc:
                say(f"Could not queue the next LTX section yet; current burn will continue: {exc}")
        say(f"Section {idx}/{total}: burning logo, subtitles and bottom labels into processed copy…", done_count)
        result = _burn_section_now(idx, sec_text, dest_path, audio_path, assets)
        with state_lock:
            completed[idx]["processed_path"] = str(result["path"])
            completed[idx]["processed_duration"] = float(result.get("duration") or duration)
            completed[idx]["burned"] = False
        save("running")
        update_stage(directory, "video", "running", done=done_count, total=total, engine=engine,
                     message=f"Section {idx}/{total}: original saved in sections/ and branded copy saved in processed/.")
        say(f"Section {idx}/{total} burned successfully; both original and processed copies are ready.", done_count)

    # FAST START: submit the first eligible LTX jobs before the expensive full-project
    # reconciliation below. Existing canonical/processed outputs and checkpointed
    # sections are skipped, so this never pays to regenerate an existing clip.
    prepare_generator = getattr(generator, "prepare_generator", None)
    if callable(prepare_generator):
        early_jobs = []
        for early_index, early_text in enumerate(sections, start=1):
            if selected_set is not None and early_index not in selected_set:
                continue
            if early_index in completed:
                continue
            early_destination = video_section_path(directory, early_index)
            early_processed = processed_dir / early_destination.name
            if early_destination.exists() or early_processed.exists():
                continue
            early_audio = audio_files[early_index - 1]
            if not early_audio or not Path(str(early_audio)).is_file():
                continue
            try:
                early_audio_seconds = float(probe_media(early_audio).get("duration") or 0.0)
            except Exception:
                continue
            if 0.0 < early_audio_seconds < SHORT_AUDIO_MAX_SECONDS:
                continue
            early_raw = work_dir / f"{early_destination.stem}_raw.mp4"
            early_jobs.append((early_index, str(early_text), early_raw, early_audio))
            if len(early_jobs) >= 8:
                break
        if early_jobs:
            update_stage(
                directory, "video", "running", done=len(completed), total=total, engine=engine,
                message=f"Fast-start dispatch: submitting the first {len(early_jobs)} eligible LTX section(s) before background reconciliation.",
            )
            save("running", {"current_action": "dispatching first LTX API requests"})
            say(f"Fast-start: dispatching the first {len(early_jobs)} eligible LTX request(s) now; full reconciliation will continue afterward.")
            prepare_generator(early_jobs)

    # Recover complete LTX downloads left in the work folder when a previous run
    # stopped before the generator callback could promote them. Treat each file as
    # an original section video: validate it, prepare its assets, and checkpoint it
    # before the normal generation loop can dispatch another API request.
    queued_pattern = re.compile(
        rf"^{re.escape(prefix)}_(\d+)_raw_queued\.mp4$", re.IGNORECASE
    )
    queued_recovered = 0
    queued_preserved = 0
    for queued_path in sorted(
        work_dir.glob(f"{prefix}_*_raw_queued.mp4"),
        key=lambda path: int(queued_pattern.match(path.name).group(1))
        if queued_pattern.match(path.name) else 10**12,
    ):
        match = queued_pattern.match(queued_path.name)
        if not match:
            continue
        queued_index = int(match.group(1))
        if queued_index < 1 or queued_index > total:
            continue
        destination = video_section_path(directory, queued_index)
        if queued_index in completed or destination.is_file():
            # Never overwrite a section video already present on disk.
            queued_preserved += 1
            continue
        if queued_path.stat().st_size < 1000:
            say(f"Keeping incomplete queued download for section {queued_index}; it was not promoted.")
            continue
        try:
            queued_info = probe_media(queued_path)
            if float(queued_info.get("duration") or 0.0) <= 0:
                raise RuntimeError("download has no valid video duration")
            _burn_worker(
                queued_index,
                str(sections[queued_index - 1]),
                queued_path,
                destination,
                audio_files[queued_index - 1],
            )
            queued_recovered += 1
            say(
                f"Recovered queued download for section {queued_index}/{total}; "
                "saved the normal section video and updated the checkpoint."
            )
        except Exception as exc:
            # If asset preparation failed after the rename, put the original back
            # under its recovery filename so the next run can retry it safely.
            if destination.is_file() and not queued_path.exists() and queued_index not in completed:
                try:
                    destination.replace(queued_path)
                except OSError:
                    pass
            say(f"Could not recover queued download {queued_path.name}: {exc}")
    if queued_recovered or queued_preserved:
        say(
            f"Existing queued-download recovery: {queued_recovered} videos recovered; "
            f"{queued_preserved} retained because their section video already exists."
        )

    # Reconcile every existing canonical section video, not just a contiguous
    # prefix. This repairs checkpoint gaps after an interrupted asset-preparation
    # step and prevents already-generated videos from being sent to LTX again.
    orphan_recovered = 0
    for existing_index in range(1, total + 1):
        if existing_index in completed:
            continue
        existing_video = video_section_path(directory, existing_index)
        processed_video = processed_dir / existing_video.name
        processed_only = False
        if not existing_video.is_file():
            # A previous run may have completed the branded copy but stopped
            # before restoring/checkpointing the clean original. Never pay LTX
            # to regenerate a section whose processed output already exists.
            if processed_video.is_file() and processed_video.stat().st_size >= 1000:
                existing_video = processed_video
                processed_only = True
            else:
                continue
        if existing_video.stat().st_size < 1000:
            continue
        try:
            existing_info = probe_media(existing_video)
            existing_duration = float(existing_info.get("duration") or 0.0)
            if existing_duration <= 0:
                continue
            existing_audio = audio_files[existing_index - 1]
            asset_duration = existing_duration
            if existing_audio and Path(str(existing_audio)).is_file():
                try:
                    audio_duration = float(probe_media(existing_audio).get("duration") or 0.0)
                    if audio_duration > 0:
                        asset_duration = audio_duration
                except Exception:
                    pass
            assets = prepare_section_assets(
                directory,
                existing_index,
                str(sections[existing_index - 1]),
                asset_duration,
                width=out_w,
                height=out_h,
                font_name=font_name,
                font_size=font_size,
                poetry=is_poetry,
                book_name=resolved_book_name,
                author_name=resolved_author_name,
                audio_path=existing_audio,
            )
            with state_lock:
                completed[existing_index] = {
                    "path": str(existing_video),
                    "duration": existing_duration,
                    "burned": bool(processed_only),
                    "processed_path": str(existing_video) if processed_only else None,
                    "pages": int(assets.get("pages") or 0),
                    "assets": assets,
                    "engine": engine,
                }
            save("running")
            orphan_recovered += 1
            say(
                f"Reconciled existing {'processed' if processed_only else 'original'} video "
                f"for section {existing_index}/{total}; no LTX API request is needed."
            )
        except Exception as exc:
            say(f"Could not reconcile existing section video {existing_index}: {exc}")

    if orphan_recovered:
        say(f"Checkpoint reconciliation completed: {orphan_recovered} existing section video(s) restored.")

    # Only dispatch after all existing downloads and section videos have been
    # reconciled. LTX workers write directly to the normal *_raw.mp4 filenames.
    if callable(prepare_generator):
        pending_jobs = []
        for pending_index, pending_text in enumerate(sections, start=1):
            if selected_set is not None and pending_index not in selected_set:
                continue
            pending_destination = video_section_path(directory, pending_index)
            if pending_index in completed:
                continue
            # Existing originals or branded outputs are never eligible for a
            # paid generation request, even when a checkpoint is incomplete.
            pending_processed = processed_dir / pending_destination.name
            if pending_destination.exists() or pending_processed.exists():
                continue
            pending_audio = find_audio_section(directory, pending_index) if skip_missing_audio else audio_files[pending_index - 1]
            if skip_missing_audio and (not pending_audio or not Path(str(pending_audio)).is_file()):
                continue
            if pending_audio and Path(str(pending_audio)).is_file():
                try:
                    pending_audio_seconds = float(probe_media(pending_audio).get("duration") or 0.0)
                except Exception:
                    pending_audio_seconds = 0.0
                if 0.0 < pending_audio_seconds < SHORT_AUDIO_MAX_SECONDS:
                    continue
            pending_raw = work_dir / f"{pending_destination.stem}_raw.mp4"
            pending_jobs.append((pending_index, str(pending_text), pending_raw, pending_audio))
        if pending_jobs:
            prepare_generator(pending_jobs)

    update_stage(directory, "video", "running", done=len(completed), total=total, engine=engine,
                 message=f"{engine}: {len(completed)}/{total} section videos already done.")
    save("running")
    stopped = False
    burn_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="f5_burn")
    burn_futures: dict[int, concurrent.futures.Future] = {}

    try:
        for index, text in enumerate(sections, start=1):
            if selected_set is not None and index not in selected_set:
                continue
            check(after_section=False)
            # Re-check any completed background burn tasks and propagate errors immediately
            for b_idx, fut in list(burn_futures.items()):
                if fut.done():
                    try:
                        fut.result()
                    except Exception as exc:
                        failure = {"section": b_idx, "stage": "asset_preparation", "error": str(exc)}
                        failures.append(failure)
                        save("partial", {"failed_sections": failures})
                        say(f"Section {b_idx}/{total} asset preparation failed: {exc}")
                    del burn_futures[b_idx]

            destination = video_section_path(directory, index)
            if index in completed or index in burn_futures:
                continue
            # Fail closed on any pre-existing canonical output. It must be
            # reconciled/reviewed, never moved aside and regenerated automatically.
            if destination.exists() or (processed_dir / destination.name).exists():
                failure = {
                    "section": index,
                    "stage": "existing_output_review",
                    "error": "A section/original or processed MP4 already exists but is not safely reconciled; preserved it and skipped paid generation.",
                }
                failures.append(failure)
                save("partial", {"failed_sections": failures})
                say(f"Section {index}/{total}: existing MP4 preserved; no API request sent.")
                continue

            audio = find_audio_section(directory, index) if skip_missing_audio else audio_files[index - 1]
            if skip_missing_audio and (not audio or not Path(str(audio)).is_file()):
                say(f"Section {index}/{total}: audio is not available yet; skipping it for this parallel run. It can be generated on Video Resume after its audio is ready.")
                continue
            audio_files[index - 1] = audio
            audio_sec = float(probe_media(audio)["duration"] or 0.0) if (audio and Path(str(audio)).is_file()) else 0.0
            is_short_audio = bool(audio and Path(str(audio)).is_file() and audio_sec > 0.0 and audio_sec < SHORT_AUDIO_MAX_SECONDS)

            save("running", {
                "current_section": index,
                "current_action": "generating",
            })
            update_stage(
                directory, "video", "running",
                done=len(completed), total=total, engine=engine,
                message=f"Generating section video {index}/{total}: {destination.name}",
                current_section=index,
            )
            try:
                # Never move an existing section video into previous/ during
                # ordinary production. Existing outputs are preserved; the
                # reconciliation/guard above decides whether they can be reused.

                if is_short_audio:
                    say(f"Short audio ({audio_sec:.2f}s < 5s): creating local orange video for {destination.name}…")
                    result = _create_short_audio_orange_video(
                        Path(str(audio)),
                        str(text),
                        destination,
                        audio_duration=audio_sec,
                        width=width,
                        height=height,
                        fps=fps,
                        font_name=font_name,
                        font_size=font_size,
                        book_name=resolved_book_name,
                        author_name=resolved_author_name,
                        work_dir=work_dir,
                        upscale_4k=upscale_4k,
                    )
                    assets = prepare_section_assets(
                        directory, index, str(text), float(result["duration"]),
                        width=out_w, height=out_h, font_name=font_name, font_size=font_size,
                        poetry=is_poetry, book_name=resolved_book_name, author_name=resolved_author_name,
                        audio_path=audio,
                    )
                    original_path = Path(str(result["path"]))
                    with state_lock:
                        warnings.extend(result.get("warnings", []))
                        completed[index] = {
                            "path": str(original_path),
                            "duration": result["duration"],
                            "burned": False,
                            "processed_path": None,
                            "pages": int(assets.get("pages") or 0),
                            "assets": assets,
                            "engine": "short_audio_orange_local",
                        }
                        done_count = len(completed)
                    save("running")
                    say(f"Section {index}/{total}: burning title-card logo and labels into processed copy…", done_count)
                    burned_result = _burn_section_now(index, str(text), original_path, audio, assets)
                    with state_lock:
                        completed[index]["processed_path"] = str(burned_result["path"])
                        completed[index]["processed_duration"] = float(burned_result.get("duration") or result["duration"])
                    save("running")
                    update_stage(directory, "video", "running", done=done_count, total=total, engine=engine,
                                 message=f"Section {index}/{total} finished: {destination.name}")
                    say(f"Completed video section {index}/{total}", done_count)
                else:
                    raw = work_dir / f"{destination.stem}_raw.mp4"
                    # Prefetched remote generators may already be downloading to
                    # this exact normal raw path. Do not delete a live download.
                    if raw.exists() and not callable(prepare_generator):
                        raw.unlink()
                    say(f"{engine}: generating section {index}/{total} ({destination.name})")
                    generated_path = generator(index, str(text), raw, audio)
                    original_source = Path(str(generated_path)) if generated_path and Path(str(generated_path)).is_file() else raw
                    if not original_source.is_file() or original_source.stat().st_size < 1000:
                        raise RuntimeError(f"{engine} finished section {index} but no usable MP4 was created.")
                    # Save the original and prepare reviewable assets synchronously,
                    # preserving strict numerical section order.
                    say(f"Received raw video for {destination.name}; saving the original and preparing SRT/ASS/PNG assets in sequence…")
                    # Generation/download remains parallel in the LTX
                    # prefetch pool, but promotion and asset preparation are
                    # deliberately serialized in section-number order.
                    # Wait here before advancing to the next section.
                    _burn_worker(
                        index,
                        str(text),
                        original_source,
                        destination,
                        audio,
                    )
                    # The next LTX request was dispatched as soon as this
                    # original and its sidecar assets were safely checkpointed,
                    # allowing GPU generation to overlap with the local FFmpeg burn.
                    say(
                        f"Sequential processing complete for section {index}/{total}; "
                        "moving to the next section.",
                        len(completed),
                    )
            except stop_exceptions:
                raise
            except Exception as exc:
                failure = {"section": index, "stage": "generation_or_download", "error": str(exc)}
                failures.append(failure)
                save("partial", {
                    "failed_section": index,
                    "error": str(exc),
                    "failed_sections": failures,
                    "current_section": index,
                    "current_action": "failed; continuing other queued sections",
                })
                update_stage(
                    directory, "video", "partial", done=len(completed), total=total, engine=engine,
                    message=f"Section {index}/{total} failed; continuing other queued sections: {str(exc)[:180]}",
                )
                say(f"Section {index}/{total} failed; other queued sections will continue: {exc}")
                continue

            check(after_section=True)

        # Wait for any remaining background burn/overlay tasks to finish before combining
        if burn_futures:
            say("Waiting for remaining original-video saves and subtitle/overlay asset preparation…")
            for b_idx, fut in sorted(burn_futures.items()):
                try:
                    fut.result()
                except Exception as exc:
                    failure = {"section": b_idx, "stage": "asset_preparation", "error": str(exc)}
                    failures.append(failure)
                    save("partial", {"failed_sections": failures})
                    update_stage(directory, "video", "partial", done=len(completed), total=total, engine=engine,
                                 message=f"Asset preparation failed for section {b_idx}/{total}: {str(exc)[:180]}")
                    say(f"Section {b_idx}/{total} asset preparation failed: {exc}")
    except stop_exceptions:
        stopped = True
        # Allow any already-downloaded raw clips currently burning in background to finish saving cleanly
        for b_idx, fut in sorted(burn_futures.items()):
            try:
                fut.result()
            except Exception:
                pass
    finally:
        burn_executor.shutdown(wait=True)

    if stopped and len(completed) == total and total:
        stopped = False
    # Ensure every saved original has a matching reviewable asset set, including
    # sections resumed from a checkpoint after an interrupted generation.
    assets_dir = video_dir / "assets"
    for idx in sorted(completed):
        entry = completed[idx]
        source_path = Path(str(entry.get("path") or ""))
        if not source_path.is_file() or idx < 1 or idx > len(sections):
            continue
        asset_duration = float(entry.get("duration") or 0.0)
        audio_path = audio_files[idx - 1] if idx - 1 < len(audio_files) else None
        if audio_path and Path(str(audio_path)).is_file():
            try:
                measured_audio = float(probe_media(audio_path).get("duration") or 0.0)
                if measured_audio > 0:
                    asset_duration = measured_audio
            except Exception:
                pass
        stem = source_path.stem
        srt_path = assets_dir / f"{stem}.srt"
        ass_path = srt_path.with_suffix(".ass")
        if not srt_path.is_file():
            assets = prepare_section_assets(
                directory, idx, str(sections[idx - 1]), asset_duration,
                width=out_w, height=out_h, font_name=font_name, font_size=font_size,
                poetry=is_poetry, book_name=resolved_book_name, author_name=resolved_author_name,
                audio_path=audio_path,
            )
        else:
            # Preserve a reviewed SRT across Generate/Resume; only rebuild missing assets.
            if not ass_path.is_file():
                _srt_to_ass(
                    srt_path, ass_path, width=out_w, height=out_h,
                    font_name=font_name, font_size=font_size,
                    poetry=is_poetry, poetry_mode=is_poetry,
                )
            cue_count = sum(
                1 for block in re.split(r"\r?\n\s*\r?\n", srt_path.read_text(encoding="utf-8-sig"))
                if "-->" in block
            )
            logo_path = assets_dir / f"logo_clean_{stem}.png"
            bottom_path = assets_dir / f"bottom_labels_{stem}.png"
            assets = {
                "srt": str(srt_path),
                "ass": str(ass_path),
                "logo": str(logo_path) if logo_path.is_file() else None,
                "bottom_labels": str(bottom_path) if bottom_path.is_file() else None,
                "pages": cue_count,
            }
        entry["assets"] = assets
        # If only the processed copy survived, preserve it as the completed
        # output. Do not burn it again or accidentally treat it as a clean source.
        processed_only_source = source_path.resolve() == (processed_dir / source_path.name).resolve()
        entry["burned"] = bool(processed_only_source)
        # Resume any section whose clean original/assets were checkpointed but
        # whose processed copy was not completed before a stop or application exit.
        processed_path = Path(str(entry.get("processed_path") or (processed_dir / source_path.name)))
        if not processed_only_source and (not entry.get("processed_path") or not processed_path.is_file() or processed_path.stat().st_size < 1000):
            try:
                say(f"Recovering immediate burn for section {idx}/{total}…")
                burned_result = _burn_section_now(
                    idx, str(sections[idx - 1]), source_path, audio_path, assets
                )
                entry["processed_path"] = str(burned_result["path"])
                entry["processed_duration"] = float(burned_result.get("duration") or asset_duration)
                failures[:] = [
                    item for item in failures
                    if not (
                        int(item.get("section") or 0) == idx
                        and str(item.get("stage") or "") in {"generation_or_download", "immediate_burn"}
                    )
                ]
                save("running")
                say(f"Recovered processed copy for section {idx}/{total}.")
            except Exception as exc:
                failures.append({"section": idx, "stage": "immediate_burn", "error": str(exc)})
                save("partial", {"failed_sections": failures})
                say(f"Immediate burn failed for section {idx}/{total}; original and assets are preserved for retry: {exc}")
        if srt_path.is_file():
            subtitle_files.append(str(srt_path))
    subtitle_files = list(dict.fromkeys(subtitle_files))
    subtitle_file = subtitle_files[0] if subtitle_files else None
    asset_files: list[str] = []
    for entry in completed.values():
        for asset_key in ("ass", "logo", "bottom_labels"):
            asset_path = (entry.get("assets") or {}).get(asset_key)
            if asset_path and Path(str(asset_path)).is_file():
                asset_files.append(str(asset_path))
    asset_files = list(dict.fromkeys(asset_files))

    ordered = [completed[i] for i in sorted(completed)]
    final_clips: list[dict] = []
    if not stopped and len(completed) == total and total and not failures:
        update_stage(directory, "video", "completed", done=total, total=total, engine=engine,
                     message=f"All {total} original section videos and their burned processed copies are saved.")
        update_stage(directory, "combine", "not started", done=0, total=total, engine=engine,
                     message="Per-section originals and burned processed copies are ready. Click Burn and Combine only when you want to assemble the final clips.")
        say("Original videos and burned processed copies are ready. Click Burn and Combine when you want to assemble the final clips.", total)
    elif failures and not stopped:
        failed_numbers = sorted({int(item.get("section", 0)) for item in failures if item.get("section")})
        update_stage(
            directory, "video", "partial", done=len(completed), total=total, engine=engine,
            message=f"Saved {len(completed)}/{total} sections. Failed sections: {failed_numbers[:30]}. Run again to retry missing sections.",
        )
        say(f"Video generation partially completed: {len(completed)}/{total} sections saved; {len(failures)} error(s). Successful downloads and assets have been preserved.")
    elif stopped:
        update_stage(directory, "video", "stopped", done=len(completed), total=total, engine=engine,
                     message=f"Stopped after section {max(completed) if completed else 0}/{total}. Run again to resume.")
    final_status = "stopped" if stopped else ("partial" if failures else "completed")
    save(final_status, {
        "final_clips": final_clips, "final_video": None,
        "subtitle_file": subtitle_file, "subtitle_files": subtitle_files,
        "asset_files": asset_files, "failed_sections": failures,
    })
    return {
        "status": final_status,
        "completed_sections": len(completed),
        "total_sections": total,
        "section_videos": [e["path"] for e in ordered],
        "processed_section_videos": [
            str(e.get("processed_path"))
            for e in ordered
            if e.get("processed_path") and Path(str(e.get("processed_path"))).is_file()
        ],
        "final_clips": final_clips,
        "final_video": final_clips[0]["path"] if final_clips else None,
        "subtitle_file": subtitle_file,
        "subtitle_files": subtitle_files,
        "asset_files": asset_files,
        "failed_sections": failures,
        "checkpoint_file": str(checkpoint_file),
        "output_directory": str(video_dir),
        "warnings": warnings,
    }


def write_section_srts(
    project_dir: Any,
    sections: list[str],
    ordered: list[dict],
    prefix: str,
    font_size: int,
    width: int,
    height: int,
    audio_paths: Optional[list[Any]] = None,
    poetry: bool = True,
) -> list[str]:
    """Write one independently timed SRT per section."""
    chars, lines_per_page = layout_for(width, height, font_size)
    destination_dir = video_directory(project_dir) / "assets"
    destination_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for index, (section_text, entry) in enumerate(zip(sections, ordered), start=1):
        pages = paginate_text(
            section_text,
            chars,
            4 if poetry else lines_per_page,
            preserve_lines=bool(poetry),
        )
        audio_path = audio_paths[index - 1] if audio_paths and index <= len(audio_paths) else None
        timings = page_timings(pages, float(entry["duration"]), audio_path=audio_path)
        blocks = [
            f"{number}\n{_srt_time(start)} --> {_srt_time(end)}\n{_strip_trailing_period_per_line(page)}"
            for number, (page, (start, end)) in enumerate(zip(pages, timings), start=1)
        ]
        book_name, part_number = project_identity(project_dir)
        destination = destination_dir / f"{section_stem(book_name, part_number, index)}.srt"
        destination.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8-sig")
        outputs.append(str(destination))
    return outputs



def write_project_srt(
    project_dir: Any,
    sections: list[str],
    ordered: list[dict],
    prefix: str,
    font_size: int,
    width: int,
    height: int,
    poetry: bool,
    audio_paths: Optional[list[Any]] = None,
) -> str:
    """Write the project-wide SRT using the same per-section cue layout."""
    chars, lines_per_page = layout_for(width, height, font_size)
    offset = 0.0
    number = 1
    blocks: list[str] = []
    for index, (text, entry) in enumerate(zip(sections, ordered), start=1):
        pages = paginate_text(
            text,
            chars,
            4 if poetry else lines_per_page,
            preserve_lines=bool(poetry),
        )
        audio_path = audio_paths[index - 1] if audio_paths and index <= len(audio_paths) else None
        for page, (start, end) in zip(
            pages,
            page_timings(pages, float(entry["duration"]), audio_path=audio_path),
        ):
            blocks.append(f"{number}\n{_srt_time(start + offset)} --> {_srt_time(end + offset)}\n{page}")
            number += 1
        offset += float(entry["duration"])
    destination = video_directory(project_dir) / f"{prefix}_subtitles.srt"
    destination.write_text("\n\n".join(blocks) + "\n", encoding="utf-8-sig")
    return str(destination)



def regenerate_project_srt_files(
    project_dir: Any,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    font_name: Optional[str] = None,
    font_size: Optional[int] = None,
    missing_only: bool = False,
) -> dict:
    """Regenerate all SRTs, or only missing SRTs, without touching videos."""
    directory = Path(str(project_dir)).expanduser()
    if not directory.is_dir():
        raise RuntimeError(f"Project folder does not exist: {directory}")

    stored = _read_json(directory / "sections.json")
    sections = stored.get("sections")
    if not isinstance(sections, list) or not sections:
        raise RuntimeError("No saved TTS sections were found. Detect and save TTS sections first.")

    state = _read_json(directory / "project_state.json")
    checkpoint = _read_json(video_directory(directory) / "video_checkpoint.json")
    settings = checkpoint.get("settings") or {}
    resolution = str(state.get("output_resolution") or settings.get("output_resolution") or "3840x2160")
    match = re.match(r"\s*(\d+)\s*[xX*]\s*(\d+)", resolution)
    resolved_width = int(width or (match.group(1) if match else 3840))
    resolved_height = int(height or (match.group(2) if match else 2160))
    resolved_font = str(font_name or state.get("subtitle_font") or settings.get("font") or "Nirmala UI")
    resolved_size = int(font_size or state.get("subtitle_font_size") or settings.get("font_size") or 70)
    book_name, part_number, author_name = project_meta(directory)
    prefix = project_prefix(book_name, part_number)
    book_type = str(state.get("book_type") or stored.get("book_type") or "Others").strip()
    poetry = book_type.casefold() == "poetry"

    ordered: list[dict] = []
    audio_paths: list[Optional[Path]] = []
    section_asset_srts: list[str] = []
    assets_directory = video_directory(directory) / "assets"
    assets_directory.mkdir(parents=True, exist_ok=True)
    skipped_existing = 0
    for index, section_text in enumerate(sections, start=1):
        expected_srt = assets_directory / f"{section_stem(book_name, part_number, index)}.srt"
        if missing_only and expected_srt.is_file() and expected_srt.stat().st_size > 0:
            skipped_existing += 1
            continue
        audio_path = find_audio_section(directory, index)
        video_path = video_section_path(directory, index)
        timing_source = audio_path if audio_path and audio_path.is_file() else (
            video_path if video_path.is_file() else None
        )
        if timing_source is None:
            raise RuntimeError(
                f"Cannot regenerate section {index}: neither its section audio nor original video exists."
            )
        measured = probe_media(timing_source)
        duration = float(measured.get("duration") or 0.0)
        if duration <= 0:
            raise RuntimeError(f"Could not determine the duration of section {index}: {timing_source}")
        assets = prepare_section_assets(
            directory,
            index,
            str(section_text),
            duration,
            width=resolved_width,
            height=resolved_height,
            font_name=resolved_font,
            font_size=resolved_size,
            poetry=poetry,
            book_name=book_name,
            author_name=author_name,
            audio_path=audio_path,
        )
        ordered.append({"duration": duration})
        audio_paths.append(audio_path)
        section_asset_srts.append(str(assets["srt"]))

    # These per-section SRTs in video/assets are the sole burn-ready source.
    # Clean up obsolete duplicate SRTs created by the former subtitles-folder flow.
    legacy_subtitles_dir = video_directory(directory) / "subtitles"
    if legacy_subtitles_dir.is_dir():
        for legacy_srt in legacy_subtitles_dir.glob("*.srt"):
            try:
                legacy_srt.unlink()
            except OSError:
                pass
        try:
            legacy_subtitles_dir.rmdir()
        except OSError:
            pass
    legacy_project_srt = video_directory(directory) / f"{prefix}_subtitles.srt"
    if legacy_project_srt.is_file():
        try:
            legacy_project_srt.unlink()
        except OSError:
            pass

    return {
        "srt_files": list(dict.fromkeys(section_asset_srts)),
        "section_count": len(sections),
        "poetry_rules_applied": poetry,
        "skipped_existing": skipped_existing,
        "missing_only": bool(missing_only),
    }



def burn_and_combine_existing_videos(
    project_dir: Any,
    max_clip_seconds: float = DEFAULT_MAX_CLIP_SECONDS,
    transition_type: str = "Crossfade",
    overwrite_existing: bool = True,
    progress_callback: Optional[Callable[..., Any]] = None,
) -> dict:
    """Burn clean originals, optionally resume valid processed sections, then combine."""
    directory = Path(str(project_dir)).expanduser()
    video_dir = video_directory(directory)
    section_dir = video_section_directory(directory)
    processed_dir = video_dir / "processed"
    assets_dir = video_dir / "assets"
    processed_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    def notify(message: str, done: int, percent: Optional[float] = None) -> None:
        if progress_callback:
            try:
                progress_callback(str(message), int(done), len(raw_files), percent)
            except TypeError:
                try:
                    progress_callback(str(message), int(done), len(raw_files))
                except TypeError:
                    try:
                        progress_callback(str(message))
                    except Exception:
                        pass
                except Exception:
                    pass
            except Exception:
                pass

    def file_stamp(path: Path) -> dict:
        if not path.is_file():
            return {"name": path.name, "missing": True}
        stat = path.stat()
        return {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    state = _read_json(directory / "project_state.json")
    checkpoint = _read_json(video_dir / "video_checkpoint.json")
    settings = checkpoint.get("settings") or {}
    if int(settings.get("raw_originals_version") or 0) != 1:
        raise RuntimeError(
            "These section videos were created by the older automatic-burn workflow. "
            "Their clean originals were not retained. Run Generate / Resume Video once "
            "with the updated workflow to save clean originals, then click Burn and Combine."
        )

    stored_sections = _read_json(directory / "sections.json")
    sections = stored_sections.get("sections")
    if not isinstance(sections, list) or not sections:
        raise RuntimeError("The reviewed TTS sections could not be found. Reopen the Text Editor and detect sections first.")

    book_name, part_number, author_name = project_meta(directory)
    prefix = project_prefix(book_name, part_number)
    candidate_files = [
        file for file in section_dir.glob(f"{glob_escape(prefix)}_*.mp4")
        if _normalized_video_serial(file) is not None
    ]
    indexed_files = _validate_video_serial_sequence(candidate_files, prefix)
    serial_to_file = dict(indexed_files)
    raw_files = [file for _serial, file in indexed_files]
    normalized_serials = [serial for serial, _file in indexed_files]
    if not raw_files:
        raise RuntimeError(f"No original section videos were found in {section_dir}.")
    checkpoint_sections = checkpoint.get("sections") or {}
    title_serials: set[int] = set()
    for serial, title_file in indexed_files:
        title_entry = checkpoint_sections.get(str(serial)) or {}
        title_engine = str(title_entry.get("engine") or "").casefold()
        is_orange_title = title_engine in {"short_audio_orange_local", "orange_title_card"}
        if not is_orange_title:
            title_audio = find_audio_section(directory, serial)
            if title_audio and Path(str(title_audio)).is_file():
                try:
                    title_audio_duration = float(probe_media(title_audio).get("duration") or 0.0)
                    is_orange_title = 0.0 < title_audio_duration < SHORT_AUDIO_MAX_SECONDS
                except Exception:
                    is_orange_title = False
        if is_orange_title:
            title_serials.add(serial)

    checkpoint_paths_rebased = False
    for source in raw_files:
        section_index = _normalized_video_serial(source)
        if section_index is None:
            raise RuntimeError(f"Cannot determine the normalized section serial for {source.name}.")
        saved_entry = checkpoint_sections.get(str(section_index)) or {}
        if not saved_entry and source.parent.resolve() == section_dir.resolve():
            # Canonical video/sections is the clean-original store. Recover an
            # omitted per-section checkpoint record without touching the MP4.
            saved_entry = {
                "path": str(source),
                "burned": False,
                "engine": "recovered_canonical_original",
            }
            checkpoint_sections[str(section_index)] = saved_entry
            checkpoint_paths_rebased = True
        saved_path_value = str(saved_entry.get("path") or "").strip()
        saved_path = Path(saved_path_value).expanduser() if saved_path_value else None
        if saved_path is not None and not saved_path.is_absolute():
            saved_path = directory / saved_path

        if (
            saved_entry
            and not bool(saved_entry.get("burned", True))
            and source.is_file()
            and saved_path is not None
            and not saved_path.is_file()
            and saved_path.name.casefold() == source.name.casefold()
        ):
            saved_entry["path"] = str(source)
            checkpoint_paths_rebased = True
            saved_path = source

        if not saved_entry:
            reason = "there is no saved checkpoint entry for this section"
        elif bool(saved_entry.get("burned", True)):
            reason = "the checkpoint marks this section as already burned or not a clean original"
        elif saved_path is None or not saved_path.is_file():
            reason = f"the checkpoint's original file is missing ({saved_path_value or 'no path recorded'})"
        elif saved_path.resolve() != source.resolve():
            reason = f"the checkpoint points to a different file ({saved_path})"
        else:
            continue
        raise RuntimeError(
            f"{source.name} cannot be verified as a clean original: {reason}. "
            "If this project was moved, the checkpoint path can only be rebased when its "
            "recorded filename matches this section. Otherwise run Generate / Resume Video "
            "to recreate the missing or unverified original."
        )

    if checkpoint_paths_rebased:
        _atomic_json(video_dir / "video_checkpoint.json", checkpoint)

    resolution = str(state.get("output_resolution") or settings.get("output_resolution") or "3840x2160")
    match = re.match(r"\s*(\d+)\s*[xX*]\s*(\d+)", resolution)
    width, height = (int(match.group(1)), int(match.group(2))) if match else (3840, 2160)
    upscale_4k = bool(settings.get("upscale_4k", True))
    font_name = str(state.get("subtitle_font") or settings.get("font") or "Nirmala UI")
    font_size = int(state.get("subtitle_font_size") or settings.get("font_size") or 70)
    book_type = str(
        state.get("book_type")
        or settings.get("book_type")
        or ("Poetry" if settings.get("poetry_mode") else "")
    ).strip()
    poetry = book_type.casefold() == "poetry"
    burn_subtitles = bool(state.get("burn_subtitles", settings.get("burn", True)) or poetry)
    mux_audio = bool(settings.get("mux_audio", False))
    fps = int(settings.get("fps") or DEFAULT_VIDEO_FPS)
    manifest_path = video_dir / "burn_checkpoint.json"
    manifest = _read_json(manifest_path)
    manifest_sections = manifest.setdefault("sections", {})
    burn_settings = {
        "width": width, "height": height, "upscale_4k": upscale_4k,
        "font_name": font_name, "font_size": font_size, "fps": fps,
        "poetry": poetry, "burn_subtitles": burn_subtitles, "mux_audio": mux_audio,
        "book_name": book_name, "author_name": author_name,
        "freeze_after_audio": True,
    }

    update_stage(
        directory, "combine", "running", done=0, total=len(raw_files),
        message=("Checking existing burned videos before processing." if not overwrite_existing
                 else "Preparing to overwrite and burn every original section video."),
    )
    notify(
        f"Starting Burn and Combine: {len(raw_files)} section videos. "
        + ("Existing valid burns will be kept; only missing or outdated videos will be burned."
           if not overwrite_existing else "All processed section videos will be overwritten."),
        0,
    )
    processed_files: list[Path] = []
    durations: list[float] = []
    burned_count = 0
    skipped_count = 0

    for position, source in enumerate(raw_files, start=1):
        match_index = re.search(r"_(\d+)\.mp4$", source.name)
        section_index = int(match_index.group(1))
        if section_index < 1 or section_index > len(sections):
            raise RuntimeError(
                f"Section video {source.name} has no matching reviewed TTS section in sections.json."
            )
        destination = processed_dir / source.name
        reviewed_srt = assets_dir / f"{source.stem}.srt"
        reviewed_ass = assets_dir / f"{source.stem}.ass"
        if not reviewed_srt.is_file() or not reviewed_ass.is_file():
            raise RuntimeError(
                f"Review assets are missing for {source.name}. Run Generate / Resume Video "
                "to prepare its SRT and ASS before clicking Burn and Combine."
            )
        logo_asset = assets_dir / f"logo_clean_{source.stem}.png"
        labels_asset = assets_dir / f"bottom_labels_{source.stem}.png"
        audio_path = find_audio_section(directory, section_index)
        audio_stamp = file_stamp(Path(str(audio_path))) if audio_path else None
        signature_payload = {
            "source": file_stamp(source),
            "audio": audio_stamp,
            "srt": file_stamp(reviewed_srt),
            "ass": file_stamp(reviewed_ass),
            "logo": file_stamp(logo_asset),
            "bottom_labels": file_stamp(labels_asset),
            "settings": burn_settings,
        }
        signature = hashlib.sha256(
            json.dumps(signature_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        saved_burn = manifest_sections.get(source.name) or {}
        existing_processed_file = (
            destination.is_file() and destination.stat().st_size >= 1000
        )
        # Before this checkpoint was introduced, processed outputs had no
        # manifest entry. Treat those existing files as already burned when
        # the user explicitly chooses not to overwrite them.
        legacy_processed_file = existing_processed_file and not saved_burn
        existing_output_matches = (
            existing_processed_file
            and saved_burn.get("signature") == signature
            and saved_burn.get("output") == file_stamp(destination)
        )

        # "No overwrite" means preserve every existing, readable processed
        # section video. Do not require a burn manifest/signature: older runs
        # may not have one, and regenerated asset timestamps must not trigger
        # an unnecessary re-burn. "Yes" deliberately forces a fresh burn.
        if not overwrite_existing and existing_processed_file:
            try:
                duration = float(probe_media(destination).get("duration") or 0.0)
            except Exception:
                duration = 0.0
            if duration > 0:
                processed_files.append(destination)
                durations.append(duration)
                skipped_count += 1
                message = (
                    f"Kept existing burned video {position}/{len(raw_files)}: {destination.name} "
                    f"({skipped_count} kept, {burned_count} newly burned)."
                )
                update_stage(
                    directory, "combine", "running", done=position, total=len(raw_files),
                    message=message,
                )
                notify(message, position)
                continue

        message = f"Burning section video {position}/{len(raw_files)}: {source.name}"
        update_stage(
            directory, "combine", "running", done=position - 1, total=len(raw_files),
            message=message,
        )
        notify(message, position - 1)
        try:
            result = finalize_section_video(
                source,
                destination,
                str(sections[section_index - 1]),
                audio_path=audio_path,
                mux_audio=mux_audio,
                burn=burn_subtitles,
                width=width,
                height=height,
                fps=fps,
                font_name=font_name,
                font_size=font_size,
                poetry=poetry,
                poetry_mode=poetry,
                book_name=book_name,
                author_name=author_name,
                work_dir=assets_dir,
                upscale_4k=upscale_4k,
                freeze_after_audio=True,
                prepared_srt_path=reviewed_srt,
                prepared_ass_path=reviewed_ass,
            )
        except Exception as exc:
            failed_message = f"Burn failed at section {position}/{len(raw_files)} ({source.name}): {exc}"
            update_stage(
                directory, "combine", "failed", done=position - 1, total=len(raw_files),
                message=failed_message,
            )
            notify(failed_message, position - 1)
            raise
        processed_files.append(destination)
        durations.append(float(result["duration"]))
        manifest_sections[source.name] = {
            "signature": signature,
            "source": str(source),
            "output": file_stamp(destination),
            "duration": float(result["duration"]),
            "completed": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        manifest["version"] = 1
        manifest["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json(manifest_path, manifest)
        burned_count += 1
        message = (
            f"Burned section {position}/{len(raw_files)}: {destination.name} "
            f"({burned_count} newly burned, {skipped_count} kept)."
        )
        update_stage(
            directory, "combine", "running", done=position, total=len(raw_files),
            message=message,
        )
        notify(message, position)

    message = (
        f"Combining {len(processed_files)} processed section videos "
        f"({burned_count} newly burned, {skipped_count} reused) using {transition_type}."
    )
    update_stage(
        directory, "combine", "running", done=len(raw_files), total=len(raw_files),
        message=message,
    )
    notify(message, len(raw_files))
    processed_serials = [_normalized_video_serial(path) for path in processed_files]
    if any(serial is None for serial in processed_serials):
        raise RuntimeError("A processed section video has an invalid 3/4-digit serial.")
    clips, titlewise_clips = _combine_titlewise_then_final(
        processed_files,
        [int(serial) for serial in processed_serials],
        durations,
        title_serials,
        processed_dir,
        prefix,
        float(max_clip_seconds),
        transition_type,
        1.0,
        progress_callback=(
            (lambda pct, phase: progress_callback(
                f"FFmpeg {phase}", len(raw_files), len(raw_files), float(pct)
            )) if progress_callback else None
        ),
    )
    final_message = (
        f"Burn and Combine completed: {burned_count} section video(s) burned, "
        f"{skipped_count} existing video(s) reused, and {len(clips)} combined clip(s) created in {processed_dir}."
    )
    update_stage(
        directory, "combine", "completed", done=len(raw_files), total=len(raw_files),
        message=final_message,
    )
    notify(final_message, len(raw_files))
    return {
        "final_clips": clips,
        "final_video": clips[0]["path"] if clips else None,
        "section_videos": [str(file) for file in raw_files],
        "processed_section_videos": [str(file) for file in processed_files],
        "titlewise_clips": titlewise_clips,
        "output_directory": str(processed_dir),
        "burned_section_count": burned_count,
        "skipped_section_count": skipped_count,
    }

def combine_existing_videos(project_dir: Any, max_clip_seconds: float = DEFAULT_MAX_CLIP_SECONDS, transition_type: str = "Crossfade") -> dict:
    """Backward-compatible entry point; now burns all originals before combining."""
    return burn_and_combine_existing_videos(project_dir, max_clip_seconds, transition_type)


__all__ = [
    "DEFAULT_MAX_CLIP_SECONDS", "STAGES", "StageControl", "StageStopped", "get_control",
    "safe_stem", "project_prefix", "section_stem", "project_identity", "prefix_for",
    "audio_directory", "audio_section_path", "find_audio_section", "migrate_legacy_audio",
    "video_directory", "video_section_directory", "video_section_path",
    "get_canonical_sections", "load_matching_sections", "update_stage", "read_pipeline", "format_pipeline_status",
    "probe_media", "paginate_text", "layout_for", "regenerate_project_srt_files", "finalize_section_video", "group_by_duration",
    "combine_clips", "split_audio", "generate_in_pieces", "run_video_stage", "combine_existing_videos", "burn_and_combine_existing_videos", "write_project_srt",
]
