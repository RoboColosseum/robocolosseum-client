"""Delete old local evaluations, so raw camera frames do not fill a station's disk.

Frames are removed when a run is exported. Evaluations that were interrupted, discarded or never
submitted are not exported, so theirs stay until something deletes them.
"""
import json
import re
import shutil
import time
from pathlib import Path

KEEP_DAYS = 7
TRASH = '.deleting-'  # renamed first, so an interrupted deletion never leaves half an evaluation


def newest_change(folder):
    """When the evaluation was last written. Lock files do not count: reading can touch them."""
    return max((p.lstat().st_mtime for p in folder.rglob('*') if p.is_file() and p.suffix != '.lock'),
               default=folder.stat().st_mtime)


def in_use(folder):
    """True while another process exports or uploads one of the runs (see dataset_guard)."""
    try:
        import fcntl
    except ImportError:
        return False
    for path in folder.rglob('*.lock'):
        with path.open('rb') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
    return False


def unfinished_business(folder, manifest, skip_upload=False):
    """Why an old evaluation must stay, or '' when it can go."""
    if manifest.get('submitted'):
        uploaded = manifest.get('datasets_uploaded') or {}
        runs = [p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith('run_')]
        return '' if skip_upload or all(uploaded.get(run) for run in runs) else 'dataset not uploaded'
    if manifest.get('discarded') or manifest.get('kept_offline') or manifest.get('review') == 'superseded':
        return ''
    if 'result' in manifest or manifest.get('review') == 'pending':
        return 'waiting for review or submission'
    return ''


def size_of(folder):
    return sum(p.lstat().st_size for p in folder.rglob('*') if p.is_file())


def clean_old_evals(root, keep_days=KEEP_DAYS, *, cache=None, skip_upload=False, now=None, log=print):
    """Delete evaluations in root not written to for keep_days. 0 keeps everything. Returns the deleted IDs."""
    root = Path(root)
    if not keep_days or not root.is_dir():
        return []
    cutoff = (time.time() if now is None else now) - keep_days * 86400
    for leftover in root.glob(TRASH + 'ev_*'):
        shutil.rmtree(leftover, ignore_errors=True)
    deleted, freed, kept = [], 0, []
    for folder in sorted(root.iterdir()):
        if not re.fullmatch(r'ev_[A-Za-z0-9_-]+', folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        try:
            path = folder / 'manifest.json'
            if path.stat().st_mtime >= cutoff:
                continue
            manifest = json.loads(path.read_text(encoding='utf-8'))
            if manifest['assignment']['id'] != folder.name or newest_change(folder) >= cutoff:
                continue
            reason = 'in use' if in_use(folder) else unfinished_business(folder, manifest, skip_upload)
            if reason:
                kept.append(f'{folder.name} ({reason})')
                continue
            size = size_of(folder)
            trash = folder.with_name(TRASH + folder.name)
            folder.rename(trash)
            (trash / 'manifest.json').unlink()
            shutil.rmtree(trash)
            if cache:
                shutil.rmtree(Path(cache) / folder.name, ignore_errors=True)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log(f'Old evaluation {folder.name} not deleted: {type(e).__name__}: {e}')
            continue
        deleted.append(folder.name)
        freed += size
    if deleted:
        log(f'Deleted {len(deleted)} evaluations older than {keep_days} days, {freed / 1e9:.1f} GB: '
            + ', '.join(deleted))
    if kept:
        log(f'Kept {len(kept)} evaluations older than {keep_days} days: ' + ', '.join(kept))
    return deleted
