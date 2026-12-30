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

    def test_processing_field_picks_the_edits(self):
        self.assertEqual(edit_modules.edits_for({"processing": "caption"}), ["caption"])
        self.assertEqual(edit_modules.edits_for({"processing": "Carpet"}), ["carpet"])
        # processing wins over a stale edits list; blank falls back to edits/default
        self.assertEqual(edit_modules.edits_for({"processing": "carpet", "edits": ["caption"]}), ["carpet"])
        self.assertEqual(edit_modules.edits_for({"processing": "", "edits": ["caption"]}), ["caption"])
        self.assertEqual(edit_modules.processing_for({}), "caption")
        with self.assertRaises(edit_modules.EditError):
            edit_modules.edits_for({"processing": "sparkles"})

    def test_each_method_reads_only_its_own_settings(self):
        caption_note = {"processing": "caption", "caption_text": "Hi", "landscape_seed": ""}
        carpet_note = {"processing": "carpet", "caption_text": "", "landscape_seed": "desert dunes"}
        self.assertIsNone(edit_modules.missing_setting(caption_note, ["caption"]))
        self.assertIsNone(edit_modules.missing_setting(carpet_note, ["carpet"]))
        self.assertEqual(edit_modules.missing_setting({"caption_text": ""}, ["caption"]), "caption_text")
        self.assertEqual(edit_modules.missing_setting({"landscape_seed": " "}, ["carpet"]), "landscape_seed")

    def test_new_clip_notes_default_to_caption_processing(self):
        vault = self.tmp / "vault"
        clip = self.tmp / "v" / "clips" / "clip-a.mp4"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"x")
        path = vault_notes.create_clip_note(
            vault, "v", {"start_time": 1.0, "end_time": 2.0, "duration": 1.0}, clip,
            source_video="v.MOV", analysis_path=None, algorithm="a", algorithm_version="1", params={})
        fm, _ = vault_notes.read_note(path)
        self.assertEqual(fm["processing"], "caption")
        self.assertIn("landscape_seed", fm)
        self.assertEqual(edit_modules.edits_for(fm), fm["edits"])

    def test_runner_leaves_carpet_clips_pending(self):
        vault = self.tmp / "vault"
        notes_dir = vault / vault_notes.NOTES_SUBDIR / "video-1"
        notes_dir.mkdir(parents=True)
        note = notes_dir / "clip-c.md"
        vault_notes.write_note(note, {
            "tags": [vault_notes.TAG], "status": "pending-caption", "clip_path": str(self.tmp / "none.mp4"),
            "processing": "carpet", "landscape_seed": "desert dunes", "caption_text": None,
        }, "# clip-c\n")
        with mock.patch.object(vault_notes, "resolve_vault_path", return_value=vault), \
                mock.patch.object(caption_pending_clips, "DriveResolver", return_value=mock.Mock()), \
                mock.patch.object(caption_pending_clips, "localize", side_effect=lambda p: Path(p)), \
                mock.patch.object(caption_pending_clips, "fill_drive_links"):
            caption_pending_clips.caption_pending_clips(drive_wait=0)
        fm, _ = vault_notes.read_note(note)
        self.assertEqual(fm["status"], "pending-caption")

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
