"""Native Windows File Explorer video & folder pickers for local-first import.

Using `<input type="file" webkitdirectory>` in Chromium forces a browser prompt
("Upload N files to this site? Only do this if you trust the site.") and copies
gigabytes of local video through browser multipart memory. Running the OS file
and folder dialogs from the local backend opens the native Windows 11 Explorer
picker directly in front of the studio and returns local paths immediately.
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

ALLOWED_VIDEO_EXTENSIONS = frozenset({'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'})

_PICKER_LOCK = threading.Lock()
_NATURAL_SPLIT_RE = re.compile(r'(\d+)')


def is_supported_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def natural_sort_key(relative_path: str) -> list[int | str]:
    parts = _NATURAL_SPLIT_RE.split(relative_path.replace('\\', '/').lower())
    return [int(part) if part.isdigit() else part for part in parts]


def file_entry(path: Path, root: Path | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    if root is not None:
        try:
            rel = f'{root.name}/{resolved.relative_to(root.resolve()).as_posix()}'
        except ValueError:
            rel = resolved.name
    else:
        rel = resolved.name
    return {
        'path': str(resolved),
        'name': resolved.name,
        'relative_path': rel,
        'size': resolved.stat().st_size,
    }


def scan_video_folder(folder_path: str | Path) -> list[dict[str, Any]]:
    """Recursively list supported video files in `folder_path` in natural part order."""
    root = Path(folder_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Folder not found: {root}')
    entries: list[dict[str, Any]] = []
    for candidate in root.rglob('*'):
        try:
            if candidate.is_file() and is_supported_video_path(candidate):
                entries.append(file_entry(candidate, root=root))
        except OSError:
            continue
    entries.sort(key=lambda item: natural_sort_key(item['relative_path']))
    return entries


def _prepare_foreground_tk():
    """Create a hidden topmost Tk root so the native Windows dialog opens in front."""
    if os.name == 'nt':
        try:
            import ctypes

            ctypes.windll.user32.AllowSetForegroundWindow(-1)
        except Exception:
            pass
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes('-topmost', True)
        root.lift()
        root.focus_force()
    except Exception:
        pass
    return root


def pick_video_files(multiple: bool = True) -> dict[str, Any]:
    """Open the native OS file picker for video files."""
    with _PICKER_LOCK:
        from tkinter import filedialog

        root = _prepare_foreground_tk()
        try:
            filetypes = [
                ('Video files', '*.mp4 *.mov *.mkv *.webm *.avi *.m4v'),
                ('All files', '*.*'),
            ]
            if multiple:
                chosen = filedialog.askopenfilenames(
                    parent=root,
                    title='Select Video(s) — DubVibe Studio',
                    filetypes=filetypes,
                )
                raw_paths = list(chosen or [])
            else:
                single = filedialog.askopenfilename(
                    parent=root,
                    title='Select Video — DubVibe Studio',
                    filetypes=filetypes,
                )
                raw_paths = [single] if single else []
        finally:
            try:
                root.destroy()
            except Exception:
                pass

    if not raw_paths:
        return {'cancelled': True, 'files': []}

    entries: list[dict[str, Any]] = []
    for raw in raw_paths:
        candidate = Path(raw)
        if candidate.is_file() and is_supported_video_path(candidate):
            entries.append(file_entry(candidate))
    entries.sort(key=lambda item: natural_sort_key(item['relative_path']))
    return {'cancelled': False, 'files': entries}


def pick_video_folder() -> dict[str, Any]:
    """Open the native OS folder picker and return all videos inside in natural order."""
    with _PICKER_LOCK:
        from tkinter import filedialog

        root = _prepare_foreground_tk()
        try:
            chosen = filedialog.askdirectory(
                parent=root,
                title='Select Video Folder — DubVibe Studio',
                mustexist=True,
            )
        finally:
            try:
                root.destroy()
            except Exception:
                pass

    if not chosen:
        return {'cancelled': True, 'folder_name': None, 'folder_path': None, 'files': []}

    folder = Path(chosen).resolve()
    files = scan_video_folder(folder)
    return {
        'cancelled': False,
        'folder_name': folder.name,
        'folder_path': str(folder),
        'files': files,
    }
