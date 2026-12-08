"""Do video work on local disk, not on a Google Drive path (TKT-211).

With Drive for desktop in stream mode, `~/Library/CloudStorage/.../My Drive`
files are online-only until read. ffmpeg and the analysis code read a video
many times and seek around in it, and ffmpeg also seeks back to patch the
header of the file it writes. That is slow, can stall on the first read of a
2 to 17 GB original, and a half-written output would be visible to Drive.
So the jobs copy the input down to a local temp folder, work there, and copy
each result back with `place`. Mirror mode (everything already local) goes
through the same code and still works.

The temp folder is removed on success and on failure. `--min-free-gb`
(default 30, the same guard the magic-carpet-sessions copy job uses) keeps a
staged copy from filling the disk.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import tempfile
from pathlib import Path

GB = 1000 ** 3
DEFAULT_MIN_FREE_GB = 30


class StagingError(RuntimeError):
    pass


def staging_root() -> Path:
    """Where temp copies go: MVE_STAGING_DIR, else the system temp dir (local disk)."""
    return Path(os.environ.get("MVE_STAGING_DIR") or tempfile.gettempdir())


@contextlib.contextmanager
def staging_dir(prefix: str = "mve-staging-", root: Path | None = None):
    """A temp folder that is always removed, even when the work inside fails."""
    root = root or staging_root()
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _free(path: Path) -> int:
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def stage_in(src: Path, tmp: Path, *, min_free_gb: float = DEFAULT_MIN_FREE_GB,
             disk_free=_free) -> Path:
    """Copy `src` into `tmp` (keeping its name) and return the local path.

    Refuses, before copying, if that would leave less than `min_free_gb`
    free. A failed copy removes its partial file.
    """
    size = src.stat().st_size
    free = disk_free(tmp)
    if free - size < min_free_gb * GB:
        raise StagingError(f"not copying {src.name} ({size / GB:.1f} GB) to local disk: only "
                           f"{free / GB:.1f} GB free and {min_free_gb:g} GB must stay free "
                           "(--min-free-gb)")
    dest = tmp / src.name
    try:
        shutil.copyfile(src, dest)
        if dest.stat().st_size != size:
            raise StagingError(f"copied {dest.stat().st_size} bytes of {src.name}, expected {size}")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return dest


def place(local: Path, dst: Path) -> None:
    """Put the finished local file `local` at `dst`, never leaving a partial `dst`.

    Same volume: an atomic rename. Another volume (a streamed Drive folder):
    copy to a hidden `.<name>.part` beside `dst`, check the size, rename.
    `local` is removed on success; a failed copy removes its own partial.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(local, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    part = dst.with_name(f".{dst.name}.part")
    try:
        shutil.copyfile(local, part)
        if part.stat().st_size != local.stat().st_size:
            raise StagingError(f"copied {part.stat().st_size} bytes to {dst.parent}, "
                               f"expected {local.stat().st_size}")
        os.replace(part, dst)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    local.unlink(missing_ok=True)
