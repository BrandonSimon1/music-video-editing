"""Carpet trial prototype (TKT-298). No network and no spend: the API is mocked."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "carpet-transform"))

import carpet_trial as ct  # noqa: E402

HAS_FFMPEG = bool(shutil.which("ffmpeg"))


class Pure(unittest.TestCase):
    def test_segments_and_cost(self):
        self.assertEqual(ct.segment_plan(20), [20])
        self.assertEqual(ct.segment_plan(40), [20, 20])
        self.assertEqual(ct.estimate_credits([20, 20]), 1120)
        self.assertEqual(ct.credits_to_usd(1120), 11.2)
        self.assertEqual(ct.estimate_credits([1.5]), 56)  # minimum charge
        with self.assertRaises(ct.TrialError):
            ct.segment_plan(1)

    def test_prompt(self):
        self.assertIn("rolling desert dunes", ct.build_prompt("rolling desert dunes"))
        with self.assertRaises(ct.TrialError):
            ct.build_prompt("  ")
        with self.assertRaises(ct.TrialError):
            ct.build_prompt("x" * 1000)

    def test_caps(self):
        ct.check_caps(10, 12, 50, 0)
        with self.assertRaises(ct.TrialError):
            ct.check_caps(13, 12, 50, 0)
        with self.assertRaises(ct.TrialError):
            ct.check_caps(10, 12, 50, 45)

    def test_month_spend(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log.jsonl"
            now = datetime(2026, 12, 20)
            ct.log_row(log, {"time": "2026-12-01T10:00:00", "cost_usd": 5.0, "estimated_usd": 6.0})
            ct.log_row(log, {"time": "2026-12-02T10:00:00", "estimated_usd": 2.0})
            ct.log_row(log, {"time": "2026-11-30T10:00:00", "cost_usd": 99})
            self.assertEqual(ct.month_spend(log, now), 7.0)


@unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg")
class Flow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.clip = self.dir / "clip.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=270x480:rate=10:duration=3",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest", "-pix_fmt", "yuv420p",
                        str(self.clip)], check=True)

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, *extra):
        ns = ct.argparse.Namespace(clip=str(self.clip), landscape="green hills", out_dir=str(self.dir / "out"), seed=1,
                                   height=480, cap_usd=12.0, monthly_cap_usd=50.0, cost_log=str(self.dir / "log.jsonl"),
                                   dry_run=False, yes=True)
        for e in extra:
            setattr(ns, e[0], e[1])
        return ns

    def test_dry_run_never_calls_api(self):
        with mock.patch.object(ct, "api", side_effect=AssertionError("network")):
            r = ct.process(self.args(("dry_run", True)), None)
        self.assertTrue(r["dry_run"])
        self.assertFalse((self.dir / "log.jsonl").exists())

    def test_cap_refuses_before_spending(self):
        with mock.patch.object(ct, "api", side_effect=AssertionError("network")):
            with self.assertRaises(ct.TrialError):
                ct.process(self.args(("cap_usd", 0.10)), "key")

    def test_declined_confirmation_spends_nothing(self):
        with mock.patch.object(ct, "api", side_effect=AssertionError("network")), mock.patch("builtins.input", return_value="n"):
            with self.assertRaises(ct.TrialError):
                ct.process(self.args(("yes", False)), "key")

    def test_full_run_mocked_keeps_original_audio_and_logs(self):
        def fake_generate(key, uri, prompt, seed):
            self.assertTrue(uri.startswith("data:video/mp4;base64,"))
            self.assertIn("green hills", prompt)
            return {"id": "t1", "estimated_credits": 84, "credits": 84, "output_url": "file://x"}

        def fake_download(url, dest):  # the "model output": a picture-only clip
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:size=270x480:rate=10:duration=3",
                            "-an", "-pix_fmt", "yuv420p", str(dest)], check=True)

        with mock.patch.object(ct, "generate_segment", fake_generate), mock.patch.object(ct, "download", fake_download):
            r = ct.process(self.args(), "key")
        out = Path(r["output"])
        info = ct.probe(out)
        self.assertTrue(info["has_audio"])
        self.assertAlmostEqual(info["duration"], 3.0, delta=0.3)
        sha = lambda p: subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a", "-f", "md5", "-"],
                                       capture_output=True, text=True).stdout
        self.assertEqual(sha(out), sha(self.clip))  # audio stream identical
        rows = [json.loads(l) for l in (self.dir / "log.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["cost_usd"], 0.84)


if __name__ == "__main__":
    unittest.main()
