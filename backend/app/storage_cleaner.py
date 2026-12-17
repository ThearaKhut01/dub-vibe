"""Safe temp and cache cleaner for DubVibe Studio.

Only strictly whitelisted cache, log, and temporary paths are inspected or
removed. User projects, settings, API keys, Chrome sign-in cookies/sessions,
and downloaded AI models are never touched.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import translation_cache, translation_memory
from .providers import get_storage_dir, models_root

logger = logging.getLogger(__name__)

# Subdirectories inside a Chrome user-data session that hold disposable
# browser caches only — never Cookies, Local Storage, Preferences, or Login Data.
_CHROME_CACHE_DIR_NAMES = frozenset({
    'Cache',
    'Code Cache',
    'GPUCache',
    'GrShaderCache',
    'ShaderCache',
    'GraphiteDawnCache',
})

# Exact data files that must never be deleted by any cleanup path.
_PROTECTED_FILENAMES = frozenset({
    'projects.sqlite3',
    'app-settings.json',
    'chrome_profile_config.json',
    'gemini_account_pool.json',
    'edge_egress_state.json',
    'translation-models.json',
    '.dubvibe-session.json',
})


@dataclass(frozen=True)
class CleanupCategorySpec:
    id: str
    label: str
    description: str
    default_selected: bool = True


CATEGORY_SPECS: tuple[CleanupCategorySpec, ...] = (
    CleanupCategorySpec(
        id='tts_cache',
        label='TTS Audio Cache',
        description='Cached voice clips (Edge / online TTS). Regenerated automatically if needed.',
        default_selected=True,
    ),
    CleanupCategorySpec(
        id='translation_cache',
        label='Translation Cache',
        description='Remembered translated lines in translation-cache.sqlite3.',
        default_selected=True,
    ),
    CleanupCategorySpec(
        id='temp_files',
        label='Temp & Work Files',
        description='Temporary WAVs, overlap undo backups (idle projects), partial downloads, and %TEMP%\\dubvibe-* files.',
        default_selected=True,
    ),
    CleanupCategorySpec(
        id='logs',
        label='Backend Logs',
        description='Diagnostic backend.log files (truncated safely while running).',
        default_selected=True,
    ),
    CleanupCategorySpec(
        id='chrome_cache',
        label='Chrome Web Cache',
        description='Disposable browser disk/shader caches only — keeps your Gemini Web sign-in and cookies intact.',
        default_selected=True,
    ),
    CleanupCategorySpec(
        id='hf_cache',
        label='HuggingFace Hub Cache',
        description='Optional download staging cache under models/huggingface. Installed models are kept.',
        default_selected=False,
    ),
)

VALID_CATEGORY_IDS = frozenset(spec.id for spec in CATEGORY_SPECS)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _dir_stats(path: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for a file or directory."""
    if not path.exists():
        return 0, 0
    if path.is_file():
        return _file_size(path), 1
    total_bytes = 0
    file_count = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            try:
                total_bytes += fp.stat().st_size
                file_count += 1
            except OSError:
                continue
    return total_bytes, file_count


def _safe_remove_file(path: Path, allowed_root: Path) -> tuple[int, int, int]:
    """Remove one file inside allowed_root. Returns (freed_bytes, removed, skipped)."""
    if path.name in _PROTECTED_FILENAMES or not _is_within(path, allowed_root):
        return 0, 0, 1
    if not path.is_file():
        return 0, 0, 0
    size = _file_size(path)
    try:
        path.unlink()
        return size, 1, 0
    except OSError:
        return 0, 0, 1


def _safe_truncate_or_remove_log(path: Path, allowed_root: Path) -> tuple[int, int, int]:
    """Truncate an active log file in-place or unlink if idle. Returns (freed, removed, skipped)."""
    if not _is_within(path, allowed_root) or not path.is_file():
        return 0, 0, 0
    size = _file_size(path)
    if size == 0:
        return 0, 0, 0
    try:
        path.unlink()
        return size, 1, 0
    except OSError:
        # Windows holds an open write handle on backend.log while running;
        # truncating in-place frees the disk space without breaking logging.
        try:
            with open(path, 'r+b') as fh:
                fh.truncate(0)
            return size, 1, 0
        except OSError:
            return 0, 0, 1


def _safe_clear_dir_contents(directory: Path, allowed_root: Path, *, remove_root: bool = False) -> tuple[int, int, int]:
    """Safely remove contents of `directory` (and optionally the dir itself).

    Skips locked files and never touches protected filenames.
    Returns (freed_bytes, removed_files, skipped_files).
    """
    if not directory.is_dir() or not _is_within(directory, allowed_root):
        return 0, 0, 0
    freed = 0
    removed = 0
    skipped = 0
    # Walk bottom-up so subdirectories become empty before rmdir.
    for root, dirs, files in os.walk(directory, topdown=False):
        root_path = Path(root)
        for name in files:
            f_freed, f_rem, f_skip = _safe_remove_file(root_path / name, allowed_root)
            freed += f_freed
            removed += f_rem
            skipped += f_skip
        for name in dirs:
            sub = root_path / name
            if _is_within(sub, allowed_root):
                try:
                    sub.rmdir()
                except OSError:
                    pass
    if remove_root and directory != allowed_root:
        try:
            directory.rmdir()
        except OSError:
            pass
    return freed, removed, skipped


def _tts_cache_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for candidate in (
        models_root().parent / 'cache' / 'tts',
        get_storage_dir('cache') / 'tts',
    ):
        key = str(candidate.resolve(strict=False)).lower()
        if key not in seen:
            seen.add(key)
            roots.append(candidate)
    return roots


def _log_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for candidate in (
        models_root().parent / 'logs',
        get_storage_dir('logs'),
    ):
        key = str(candidate.resolve(strict=False)).lower()
        if key not in seen:
            seen.add(key)
            roots.append(candidate)
    return roots


def _temp_targets(active_project_ids: set[str]) -> list[tuple[Path, Path, bool]]:
    """Return list of (target_path, allowed_root, remove_root_if_dir)."""
    targets: list[tuple[Path, Path, bool]] = []
    data_root = get_storage_dir('data')
    if data_root.is_dir():
        for pattern in ('diarize-temp.wav', 'gender-batch-*.wav', 'gender-line-*.wav'):
            for fp in data_root.glob(pattern):
                if fp.is_file():
                    targets.append((fp, data_root, False))
        # Overlap undo backups for non-active projects
        for child in data_root.iterdir():
            if not child.is_dir() or child.name in active_project_ids:
                continue
            backup = child / 'overlap-backup'
            if backup.is_dir():
                targets.append((backup, data_root, True))

    # Partial CUDA torch wheel downloads
    m_root = models_root()
    dl_dir = m_root / 'cuda-torch' / '_downloads'
    if dl_dir.is_dir():
        targets.append((dl_dir, m_root, True))

    # System temp dubvibe-* artifacts
    sys_tmp = Path(tempfile.gettempdir())
    if sys_tmp.is_dir():
        try:
            for entry in sys_tmp.iterdir():
                if entry.name.lower().startswith('dubvibe-'):
                    targets.append((entry, sys_tmp, True))
        except OSError:
            pass

    return targets


def _chrome_cache_dirs() -> list[tuple[Path, Path]]:
    """Return (cache_dir, sessions_root) pairs inside chrome-profile-sessions."""
    sessions_root = get_storage_dir('data') / 'chrome-profile-sessions'
    if not sessions_root.is_dir():
        return []
    found: list[tuple[Path, Path]] = []
    for root, dirs, _files in os.walk(sessions_root):
        root_path = Path(root)
        # Prune matched cache directories so we don't descend into them twice.
        keep_dirs: list[str] = []
        for d in dirs:
            if d in _CHROME_CACHE_DIR_NAMES:
                found.append((root_path / d, sessions_root))
            elif d == 'CacheStorage' and root_path.name == 'Service Worker':
                found.append((root_path / d, sessions_root))
            else:
                keep_dirs.append(d)
        dirs[:] = keep_dirs
    return found


def _measure_category(category_id: str, active_project_ids: set[str]) -> tuple[int, int]:
    """Return (size_bytes, file_count) for a single category."""
    if category_id == 'tts_cache':
        total_b = 0
        total_f = 0
        for root in _tts_cache_roots():
            b, f = _dir_stats(root)
            total_b += b
            total_f += f
        return total_b, total_f

    if category_id == 'translation_cache':
        stats = translation_memory.stats()
        entries = int(stats.get('entries') or 0)
        if entries == 0:
            return 0, 0
        db_path = translation_cache._database_path()
        return _file_size(db_path), entries

    if category_id == 'temp_files':
        total_b = 0
        total_f = 0
        for target, _root, _rm in _temp_targets(active_project_ids):
            b, f = _dir_stats(target)
            total_b += b
            total_f += f
        return total_b, total_f

    if category_id == 'logs':
        total_b = 0
        total_f = 0
        for root in _log_roots():
            if not root.is_dir():
                continue
            for fp in root.glob('*.log*'):
                if fp.is_file():
                    sz = _file_size(fp)
                    if sz > 0:
                        total_b += sz
                        total_f += 1
        return total_b, total_f

    if category_id == 'chrome_cache':
        total_b = 0
        total_f = 0
        for cache_dir, _root in _chrome_cache_dirs():
            b, f = _dir_stats(cache_dir)
            total_b += b
            total_f += f
        return total_b, total_f

    if category_id == 'hf_cache':
        hf_dir = models_root() / 'huggingface'
        return _dir_stats(hf_dir)

    return 0, 0


def get_cleanup_summary(active_project_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Inspect all cleanable categories without deleting anything."""
    active = {str(pid) for pid in (active_project_ids or ()) if pid}
    categories: list[dict[str, Any]] = []
    total_bytes = 0
    total_files = 0
    for spec in CATEGORY_SPECS:
        size_bytes, file_count = _measure_category(spec.id, active)
        total_bytes += size_bytes
        total_files += file_count
        categories.append({
            'id': spec.id,
            'label': spec.label,
            'description': spec.description,
            'size_bytes': size_bytes,
            'size_mb': round(size_bytes / (1024 * 1024), 2),
            'file_count': file_count,
            'default_selected': spec.default_selected,
        })
    return {
        'categories': categories,
        'total_bytes': total_bytes,
        'total_mb': round(total_bytes / (1024 * 1024), 2),
        'total_files': total_files,
    }


def clean_categories(
    categories: Iterable[str] | None = None,
    *,
    active_project_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Safely clean the requested categories.

    When `categories` is None, cleans all `default_selected` safe categories.
    """
    active = {str(pid) for pid in (active_project_ids or ()) if pid}
    if categories is None:
        selected = [spec.id for spec in CATEGORY_SPECS if spec.default_selected]
    else:
        selected = [cid for cid in categories if cid in VALID_CATEGORY_IDS]

    freed_bytes = 0
    removed_files = 0
    skipped_files = 0
    per_category: dict[str, dict[str, Any]] = {}

    for cid in selected:
        c_freed = 0
        c_removed = 0
        c_skipped = 0

        if cid == 'tts_cache':
            for root in _tts_cache_roots():
                f, r, s = _safe_clear_dir_contents(root, root, remove_root=False)
                c_freed += f
                c_removed += r
                c_skipped += s

        elif cid == 'translation_cache':
            db_path = translation_cache._database_path()
            before = _file_size(db_path)
            removed_rows = translation_memory.clear()
            # Reclaim SQLite space cleanly if the DB still exists.
            try:
                import sqlite3
                if db_path.is_file():
                    with sqlite3.connect(db_path) as conn:
                        conn.execute('VACUUM')
            except Exception:
                pass
            after = _file_size(db_path)
            c_freed += max(0, before - after)
            c_removed += int(removed_rows or 0)

        elif cid == 'temp_files':
            for target, allowed_root, remove_root in _temp_targets(active):
                if target.is_file():
                    f, r, s = _safe_remove_file(target, allowed_root)
                elif target.is_dir():
                    f, r, s = _safe_clear_dir_contents(target, allowed_root, remove_root=remove_root)
                else:
                    f, r, s = 0, 0, 0
                c_freed += f
                c_removed += r
                c_skipped += s

        elif cid == 'logs':
            for root in _log_roots():
                if not root.is_dir():
                    continue
                for fp in root.glob('*.log*'):
                    f, r, s = _safe_truncate_or_remove_log(fp, root)
                    c_freed += f
                    c_removed += r
                    c_skipped += s

        elif cid == 'chrome_cache':
            for cache_dir, sessions_root in _chrome_cache_dirs():
                f, r, s = _safe_clear_dir_contents(cache_dir, sessions_root, remove_root=False)
                c_freed += f
                c_removed += r
                c_skipped += s

        elif cid == 'hf_cache':
            m_root = models_root()
            hf_dir = m_root / 'huggingface'
            if hf_dir.is_dir():
                f, r, s = _safe_clear_dir_contents(hf_dir, m_root, remove_root=False)
                c_freed += f
                c_removed += r
                c_skipped += s

        freed_bytes += c_freed
        removed_files += c_removed
        skipped_files += c_skipped
        per_category[cid] = {
            'freed_bytes': c_freed,
            'freed_mb': round(c_freed / (1024 * 1024), 2),
            'removed_files': c_removed,
            'skipped_files': c_skipped,
        }

    logger.info(
        'storage_cleaner: cleaned=%s freed=%.2fMB removed=%d skipped=%d',
        selected,
        freed_bytes / (1024 * 1024),
        removed_files,
        skipped_files,
    )
    return {
        'status': 'ok',
        'cleaned_categories': selected,
        'freed_bytes': freed_bytes,
        'freed_mb': round(freed_bytes / (1024 * 1024), 2),
        'removed_files': removed_files,
        'skipped_files': skipped_files,
        'details': per_category,
        'summary': get_cleanup_summary(active_project_ids=active),
    }
