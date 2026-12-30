"""The general editing step (TKT-297).

Run: uv run python -m unittest discover -s tests
The equivalence test renders a real (tiny) clip with ffmpeg and Pillow; it is
skipped where ffmpeg or the macOS caption fonts are missing.
"""

import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "obsidian-clip-approval"))
sys.path.insert(0, str(ROOT / "caption-overlay"))

import caption_overlay  # noqa: E402
import caption_pending_clips  # noqa: E402
import edit_modules  # noqa: E402
import vault_notes  # noqa: E402

CAN_RENDER = bool(shutil.which("ffmpeg")) and Path(caption_overlay.FONT_BOLD).exists()


def frame_hashes(video: Path) -> str:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "framemd5", "-"],
        check=True, capture_output=True, text=True).stdout
    return "\n".join(l.split(",")[-1].strip() for l in out.splitlines() if not l.startswith("#"))


def make_clip(path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=270x480:rate=10:duration=1",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest", "-pix_fmt", "yuv420p", str(path)],
        check=True)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)

    def test_no_edits_list_means_caption_only(self):
        self.assertEqual(edit_modules.edits_for({}), ["caption"])
        self.assertEqual(edit_modules.edits_for({"edits": None}), ["caption"])
        self.assertEqual(edit_modules.edits_for({"edits": ["caption"]}), ["caption"])

    def test_unknown_edit_is_rejected_before_anything_runs(self):
        with self.assertRaises(edit_modules.EditError):
            edit_modules.run_edits(self.tmp / "in.mp4", {}, {"work_dir": self.tmp}, ["carpet", "caption"])

    def test_edits_run_in_order_each_on_the_previous_output(self):
        calls = []

        def make(name):
            def apply(inp, note, options):
                calls.append((name, inp.name))
                out = Path(options["work_dir"]) / f"{inp.stem}.{name}.mp4"
                out.write_bytes(b"x")
                note.setdefault("edit_results", {})[name] = {"ok": True}
                return out
            return apply

        with mock.patch.dict(edit_modules.EDITS, {"a": make("a"), "b": make("b")}):
            note = {"edits": ["a", "b"]}
            final = edit_modules.run_edits(self.tmp / "in.mp4", note, {"work_dir": self.tmp})
        self.assertEqual(calls, [("a", "in.mp4"), ("b", "in.a.mp4")])
        self.assertEqual(final.name, "in.a.b.mp4")
        self.assertEqual(set(note["edit_results"]), {"a", "b"})

    def test_caption_requires_text(self):
        with self.assertRaises(edit_modules.EditError):
            edit_modules.caption(self.tmp / "in.mp4", {"caption_text": ""}, {"work_dir": self.tmp})


class TagTests(unittest.TestCase):
    def test_with_tag_adds_once_and_keeps_order(self):
        self.assertEqual(vault_notes.with_tag({"tags": ["music-clip"]}, "needs-approval"),
                         ["music-clip", "needs-approval"])
        self.assertEqual(vault_notes.with_tag({"tags": ["a", "needs-approval"]}, "needs-approval"),
                         ["a", "needs-approval"])
        self.assertEqual(vault_notes.with_tag({}, "needs-approval"), ["needs-approval"])


@unittest.skipUnless(CAN_RENDER, "needs ffmpeg and the macOS caption fonts")
class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        self.clip = self.tmp / "clip.mp4"
        make_clip(self.clip)

    def test_caption_module_output_matches_the_old_direct_call(self):
        direct = self.tmp / "direct.mp4"
        caption_overlay.add_caption_to_video(self.clip, "Keep on Riding", None, direct)
        note = {"caption_text": "Keep on Riding", "caption_emoji": None}
        (self.tmp / "work").mkdir()
        via_module = edit_modules.run_edits(self.clip, note, {"work_dir": self.tmp / "work"}, ["caption"])
        self.assertEqual(frame_hashes(via_module), frame_hashes(direct))
        self.assertEqual(note["edit_results"]["caption"]["text"], "Keep on Riding")

    def test_runner_writes_final_and_captioned_path_and_status(self):
        vault = self.tmp / "vault"
        video_dir = self.tmp / "mcs" / "video-1" / "clips"
        video_dir.mkdir(parents=True)
        clip = video_dir / "clip-a.mp4"
        make_clip(clip)
        notes_dir = vault / vault_notes.NOTES_SUBDIR / "video-1"
        notes_dir.mkdir(parents=True)
        note = notes_dir / "clip-a.md"
        vault_notes.write_note(note, {
            "tags": [vault_notes.TAG], "status": "pending-caption", "clip_path": str(clip),
            "caption_text": "Hi", "caption_emoji": None, "captioned_path": None,
        }, "# clip-a\n")  # an older note: no `edits` field
        resolver = mock.Mock()
        with mock.patch.object(vault_notes, "resolve_vault_path", return_value=vault), \
                mock.patch.object(caption_pending_clips, "DriveResolver", return_value=resolver), \
                mock.patch.object(caption_pending_clips, "try_view_url", return_value=(None, None)), \
                mock.patch.object(caption_pending_clips, "fill_drive_links"):
            n = caption_pending_clips.caption_pending_clips(drive_wait=0)
        self.assertEqual(n, 1)
        fm, body = vault_notes.read_note(note)
        out = self.tmp / "mcs" / "captioned-clips" / "video-1_clip-a.mp4"
        self.assertTrue(out.is_file())
        self.assertEqual(fm["status"], "captioned")
        self.assertEqual(fm["captioned_path"], str(out.resolve()))
        self.assertEqual(fm["final_path"], fm["captioned_path"])
        self.assertEqual(fm["edits"], ["caption"])
        self.assertIn("## Captioned Preview", body)
        # second approval (TKT-331): the processed output waits for review
        self.assertEqual(fm["tags"], [vault_notes.TAG, vault_notes.NEEDS_APPROVAL_TAG])
        self.assertEqual(vault_notes.find_pending_caption_notes(vault), [])
        # the vault_notes helper the upload job's queue uses still sees it as captioned
        self.assertEqual(fm["edit_results"]["caption"]["text"], "Hi")


if __name__ == "__main__":
    unittest.main()
