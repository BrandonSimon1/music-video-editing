"""Local staging and stream-mode Drive lookups (TKT-211).

Run: uv run python -m unittest discover -s tests
Offline: ffmpeg is faked, and Drive for Desktop's database is a fake in a temp dir.
"""

import errno
import importlib.util
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "obsidian-clip-approval"))
sys.path.insert(0, str(ROOT / "caption-overlay"))

import local_staging  # noqa: E402
from drive_links import DriveLinkError, DriveResolver, default_my_drive_root, localize  # noqa: E402

GB = local_staging.GB


def exdev_replace(real):
    """os.replace that fails across folders, like a rename between two volumes."""
    def replace(src, dst):
        if Path(src).parent != Path(dst).parent:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(src, dst)
    return replace


class StagingTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)

    def test_staging_dir_is_removed_on_success_and_on_failure(self):
        with local_staging.staging_dir(root=self.tmp) as d:
            (d / "x").write_text("x")
        self.assertFalse(d.exists())
        with self.assertRaises(RuntimeError):
            with local_staging.staging_dir(root=self.tmp) as d2:
                raise RuntimeError("boom")
        self.assertFalse(d2.exists())

    def test_stage_in_copies_and_respects_the_free_space_guard(self):
        src = self.tmp / "a.mp4"
        src.write_bytes(b"v" * 100)
        out = self.tmp / "stage"
        out.mkdir()
        got = local_staging.stage_in(src, out, disk_free=lambda p: 100 * GB)
        self.assertEqual(got.read_bytes(), src.read_bytes())
        with self.assertRaises(local_staging.StagingError):
            local_staging.stage_in(src, out / "b", disk_free=lambda p: 30 * GB)  # 30 GB must stay free
        self.assertFalse((out / "b").exists())

    def test_place_across_volumes_leaves_no_partial_and_no_local_file(self):
        local = self.tmp / "local" / "c.mp4"
        local.parent.mkdir()
        local.write_bytes(b"v" * 50)
        dst = self.tmp / "drive" / "captioned-clips" / "c.mp4"
        with mock.patch.object(os, "replace", exdev_replace(os.replace)):
            local_staging.place(local, dst)
        self.assertEqual(dst.stat().st_size, 50)
        self.assertFalse(local.exists())
        self.assertEqual([p.name for p in dst.parent.iterdir()], ["c.mp4"])

    def test_failed_place_removes_its_partial(self):
        local = self.tmp / "local" / "c.mp4"
        local.parent.mkdir()
        local.write_bytes(b"v" * 50)
        dst = self.tmp / "drive" / "c.mp4"

        def broken(src, d, **kw):
            Path(d).write_bytes(b"half")
            raise OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(os, "replace", exdev_replace(os.replace)), \
                mock.patch.object(local_staging.shutil, "copyfile", broken):
            with self.assertRaises(OSError):
                local_staging.place(local, dst)
        self.assertEqual(list(dst.parent.iterdir()), [])


def load_process_video():
    spec = importlib.util.spec_from_file_location("process_video", ROOT / "clip-splitting" / "process_video.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RenderTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        self.pv = load_process_video()

    def fake_ffmpeg(self, cmd, **kw):
        Path(cmd[-1]).write_bytes(b"clip")
        return mock.Mock(returncode=0)

    def test_clips_render_locally_and_are_moved_into_the_drive_folder(self):
        clips = [{"start_time": 1.0, "end_time": 31.0, "duration": 30.0}]
        out, work = self.tmp / "drive" / "clips", self.tmp / "work"
        work.mkdir()
        with mock.patch.object(self.pv.subprocess, "run", self.fake_ffmpeg):
            paths = self.pv.render_clips_mp4(clips, self.tmp / "v.mp4", out, work_dir=work)
        self.assertTrue(paths[0].is_file() and paths[0].parent == out)
        self.assertEqual(list(work.iterdir()), [])

    def test_a_failed_render_leaves_nothing_in_work_or_drive(self):
        clips = [{"start_time": 1.0, "end_time": 31.0, "duration": 30.0}]
        out, work = self.tmp / "drive" / "clips", self.tmp / "work"
        work.mkdir()

        def failing(cmd, **kw):
            Path(cmd[-1]).write_bytes(b"half")
            raise self.pv.subprocess.CalledProcessError(1, cmd)
        with mock.patch.object(self.pv.subprocess, "run", failing):
            with self.assertRaises(self.pv.subprocess.CalledProcessError):
                self.pv.render_clips_mp4(clips, self.tmp / "v.mp4", out, work_dir=work)
        self.assertEqual(list(work.iterdir()), [])
        self.assertEqual(list(out.iterdir()), [])


def fake_stream_drivefs(base: Path, size=5, trashed=0):
    root = base / "My Drive"
    clip = root / "Content" / "mcs" / "captioned-clips" / "a.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"v" * size)
    account = base / "DriveFS" / "1"
    account.mkdir(parents=True)
    db = sqlite3.connect(account / "metadata_sqlite_db")
    db.execute("CREATE TABLE items (stable_id INTEGER PRIMARY KEY, id TEXT, trashed BOOLEAN, "
               "is_folder BOOLEAN, file_size INTEGER, is_tombstone BOOLEAN, local_title TEXT)")
    db.execute("CREATE TABLE stable_parents (item_stable_id INTEGER, parent_stable_id INTEGER, "
               "local_title_hash INTEGER)")
    db.executemany("INSERT INTO items VALUES (?,?,?,?,?,?,?)", [
        (1, "root", 0, 1, None, 0, "My Drive"), (2, "c", 0, 1, None, 0, "Content"),
        (3, "m", 0, 1, None, 0, "mcs"), (4, "cc", 0, 1, None, 0, "captioned-clips"),
        (5, "STREAM-ID", trashed, 0, size, 0, "a.mp4")])
    db.executemany("INSERT INTO stable_parents VALUES (?,?,0)", [(2, 1), (3, 2), (4, 3), (5, 4)])
    db.commit()
    db.close()
    return DriveResolver(my_drive_root=root, drivefs_dir=base / "DriveFS"), clip


class StreamModeDriveLinkTests(unittest.TestCase):
    def test_resolves_without_a_mirror_database(self):
        with tempfile.TemporaryDirectory() as td:
            resolver, clip = fake_stream_drivefs(Path(td))
            self.assertEqual(resolver.file_id(clip), "STREAM-ID")

    def test_refuses_trashed_or_resized_files(self):
        with tempfile.TemporaryDirectory() as td:
            resolver, clip = fake_stream_drivefs(Path(td), trashed=1)
            with self.assertRaises(DriveLinkError):
                resolver.file_id(clip)
        with tempfile.TemporaryDirectory() as td:
            resolver, clip = fake_stream_drivefs(Path(td))
            clip.write_bytes(b"changed on disk")
            with self.assertRaises(DriveLinkError):
                resolver.file_id(clip)

    def test_default_root_prefers_cloudstorage_and_localize_remaps(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(Path, "home", classmethod(lambda c: Path(td))):
            home = Path(td)
            self.assertEqual(default_my_drive_root(), home / "Google Drive")
            stream = home / "Library" / "CloudStorage" / "GoogleDrive-a@b.c" / "My Drive"
            (stream / "Content").mkdir(parents=True)
            (stream / "Content" / "x.mp4").write_bytes(b"x")
            self.assertEqual(default_my_drive_root(), stream)
            self.assertEqual(localize(home / "Google Drive" / "Content" / "x.mp4"), stream / "Content" / "x.mp4")


if __name__ == "__main__":
    unittest.main()
