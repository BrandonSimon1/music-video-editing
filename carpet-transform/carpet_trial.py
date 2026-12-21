#!/usr/bin/env python3
"""Magic carpet transform, paid-trial prototype (TKT-298).

Sends one clip to Runway Aleph 2.0 (`aleph2`, video-to-video) with a carpet
prompt plus a landscape phrase, then puts the ORIGINAL audio back with ffmpeg
(the model output is treated as picture only). Standard library only.

Safety:
  --dry-run   prints the prompt and the estimated cost; no network, no key needed.
  --cap-usd   hard cap for this run (default 12). A run whose estimate exceeds it
              is refused, and no segment is submitted once the running cost
              would pass it.
  --monthly-cap-usd  refuses if this month's logged spend plus the estimate
              would pass it (default 50, Brandon's production ceiling).
  y/N confirmation before any spend, unless --yes.
  Every submitted segment is appended to the cost log (JSON lines).

Pricing (docs.dev.runwayml.com/guides/pricing, read 2026-12-20): 28 credits per
second, 56-credit minimum per generation, $0.01 per credit. Input must be 2-30 s
and 30 fps or lower, so a 40 s clip is cut into equal segments of at most 30 s.

Known limit: the API takes a video as an https URL (32 MB), a data URI (5 MB of
base64) or a runway:// upload. This prototype uses data URIs, so each segment is
re-encoded to a small proxy (default 540x960) and the output keeps that
resolution. Fine for judging faces, hands, instruments and timing; not final
quality. Verify the pricing page and the API's actual `cost.credits` (logged) first.
"""

import argparse
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

API_BASE = "https://api.dev.runwayml.com"
API_VERSION = "2024-11-06"
MODEL = "aleph2"
USD_PER_CREDIT = 0.01
CREDITS_PER_SECOND = 28
MIN_CREDITS = 56
MAX_SEGMENT_SECONDS = 30
MIN_SEGMENT_SECONDS = 2
MAX_FPS = 30
MAX_PROMPT_CHARS = 1000
DATA_URI_LIMIT = 5_000_000  # characters of the base64 string
POLL_SECONDS = 6
DEFAULT_LOG = Path.home() / ".local/state/magic-carpet/cost-log.jsonl"

CARPET_TEMPLATE = (
    "Keep the band exactly as they are: the same people, faces, hands, instruments, "
    "clothing and movements, in the same timing. Change only the setting: the band "
    "now rides together on a large flying magic carpet, gliding smoothly over {landscape}. "
    "The carpet is a richly patterned woven rug carrying them as they play. "
    "Natural daylight, steady camera, photorealistic."
)


class TrialError(Exception):
    pass


def build_prompt(landscape: str) -> str:
    landscape = landscape.strip()
    if not landscape:
        raise TrialError("landscape phrase is blank")
    prompt = CARPET_TEMPLATE.format(landscape=landscape)
    if len(prompt) > MAX_PROMPT_CHARS:
        raise TrialError(f"prompt is {len(prompt)} chars, over the {MAX_PROMPT_CHARS} limit; shorten the landscape")
    return prompt


def segment_plan(duration: float) -> list[float]:
    """Equal segment lengths, each at most 30 s and at least 2 s."""
    if duration < MIN_SEGMENT_SECONDS:
        raise TrialError(f"clip is {duration:.1f}s; the model needs at least {MIN_SEGMENT_SECONDS}s")
    n = math.ceil(duration / MAX_SEGMENT_SECONDS)
    return [duration / n] * n


def estimate_credits(segments: list[float]) -> int:
    return sum(max(MIN_CREDITS, math.ceil(s * CREDITS_PER_SECOND)) for s in segments)


def credits_to_usd(credits: float) -> float:
    return round(credits * USD_PER_CREDIT, 4)


def month_spend(log_path: Path, now: datetime | None = None) -> float:
    """Sum of this calendar month's logged spend (actual cost if known, else estimate)."""
    now = now or datetime.now()
    prefix = now.strftime("%Y-%m")
    total = 0.0
    if not log_path.exists():
        return 0.0
    for line in log_path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(row.get("time", "")).startswith(prefix):
            total += float(row.get("cost_usd") if row.get("cost_usd") is not None else row.get("estimated_usd", 0))
    return round(total, 4)


def check_caps(estimate_usd: float, cap_usd: float, monthly_cap_usd: float, already_month_usd: float) -> None:
    if estimate_usd > cap_usd:
        raise TrialError(f"estimate ${estimate_usd:.2f} is over the per-run cap ${cap_usd:.2f}")
    if already_month_usd + estimate_usd > monthly_cap_usd:
        raise TrialError(
            f"month so far ${already_month_usd:.2f} + estimate ${estimate_usd:.2f} is over the monthly cap ${monthly_cap_usd:.2f}")


def log_row(log_path: Path, row: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise TrialError(f"{cmd[0]} failed: {r.stderr.strip()[-400:]}")
    return r.stdout


def probe(path: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    info = json.loads(out)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise TrialError(f"{path} has no video stream")
    num, _, den = video.get("r_frame_rate", "30/1").partition("/")
    fps = float(num) / float(den or 1)
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return {"duration": float(info["format"]["duration"]), "fps": fps, "has_audio": has_audio}


def make_segment(src: Path, start: float, length: float, out: Path, height: int, fps: float) -> None:
    """A small silent proxy of one segment (picture only), under the data-URI limit."""
    out_fps = min(fps, MAX_FPS)
    # a ~3.2 MB binary budget (base64 inflates by 4/3 against the 5 MB limit)
    video_bitrate = int(3_000_000 * 8 / length * 0.9)
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(src), "-an",
         "-vf", f"scale=-2:{height},fps={out_fps}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-b:v", str(video_bitrate), "-maxrate", str(video_bitrate), "-bufsize", str(video_bitrate * 2), str(out)])


def to_data_uri(path: Path) -> str:
    uri = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
    if len(uri) > DATA_URI_LIMIT:
        raise TrialError(f"segment {path.name} is {len(uri)} chars as a data URI, over the {DATA_URI_LIMIT} limit")
    return uri


def api(method: str, path: str, key: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(
        API_BASE + path, method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "X-Runway-Version": API_VERSION, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise TrialError(f"Runway {method} {path} -> HTTP {e.code}: {e.read().decode()[:300]}") from None


def generate_segment(key: str, data_uri: str, prompt: str, seed: int | None) -> dict:
    body = {"model": MODEL, "videoUri": data_uri, "promptText": prompt}
    if seed is not None:
        body["seed"] = seed
    task = api("POST", "/v1/video_to_video", key, body)
    task_id = task["id"]
    est = (task.get("estimatedCost") or {}).get("credits")
    while True:
        time.sleep(POLL_SECONDS)
        t = api("GET", f"/v1/tasks/{task_id}", key)
        if t["status"] == "SUCCEEDED":
            return {"id": task_id, "estimated_credits": est, "credits": (t.get("cost") or {}).get("credits"),
                    "output_url": t["output"][0]}
        if t["status"] in ("FAILED", "CANCELLED"):
            raise TrialError(f"task {task_id} {t['status']}: {t.get('failure')} ({t.get('failureCode')})")


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=300) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)


def mux_original_audio(picture: Path, original: Path, out: Path, fps: float) -> None:
    """Model picture + the original clip's audio, untouched (`-c:a copy`)."""
    run(["ffmpeg", "-y", "-v", "error", "-i", str(picture), "-i", str(original), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", f"fps={fps}", "-c:a", "copy", "-shortest", str(out)])


def process(args, key: str | None) -> dict:
    src = Path(args.clip)
    info = probe(src)
    segs = segment_plan(info["duration"])
    prompt = build_prompt(args.landscape)
    est_credits = estimate_credits(segs)
    est_usd = credits_to_usd(est_credits)
    log_path = Path(args.cost_log)
    month_usd = month_spend(log_path)

    print(f"clip: {src} ({info['duration']:.1f}s, {info['fps']:.2f} fps, audio: {info['has_audio']})")
    print(f"model: {MODEL}; segments: {len(segs)} x {segs[0]:.1f}s; estimate: {est_credits} credits = ${est_usd:.2f}")
    print(f"caps: run ${args.cap_usd:.2f}, month ${args.monthly_cap_usd:.2f} (month so far ${month_usd:.2f})")
    print(f"prompt ({len(prompt)} chars):\n{prompt}")
    if not info["has_audio"]:
        raise TrialError("clip has no audio stream to mux back")
    check_caps(est_usd, args.cap_usd, args.monthly_cap_usd, month_usd)
    if args.dry_run:
        print("DRY RUN: nothing sent, nothing spent.")
        return {"dry_run": True, "estimated_usd": est_usd}
    if not key:
        raise TrialError("RUNWAYML_API_SECRET is not set")
    if not args.yes and input(f"Spend up to ${est_usd:.2f} on {src.name}? [y/N] ").strip().lower() != "y":
        raise TrialError("not confirmed; nothing spent")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{src.stem}.carpet.mp4"
    spent = 0.0
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        parts, start = [], 0.0
        for i, length in enumerate(segs):
            seg_est = credits_to_usd(max(MIN_CREDITS, math.ceil(length * CREDITS_PER_SECOND)))
            if spent + seg_est > args.cap_usd:
                raise TrialError(f"stopping before segment {i + 1}: ${spent:.2f} spent + ${seg_est:.2f} would pass the cap")
            proxy = tmp / f"seg{i}.mp4"
            make_segment(src, start, length, proxy, args.height, info["fps"])
            result = generate_segment(key, to_data_uri(proxy), prompt, args.seed)
            credits = result["credits"] if result["credits"] is not None else result["estimated_credits"]
            cost = credits_to_usd(credits) if credits is not None else seg_est
            spent += cost
            log_row(log_path, {"time": datetime.now().isoformat(timespec="seconds"), "clip": src.name, "segment": i + 1,
                               "of": len(segs), "task_id": result["id"], "model": MODEL, "landscape": args.landscape,
                               "seed": args.seed, "estimated_usd": seg_est, "cost_usd": cost})
            print(f"segment {i + 1}/{len(segs)}: ${cost:.2f} (task {result['id']})")
            part = tmp / f"out{i}.mp4"
            download(result["output_url"], part)
            parts.append(part)
            start += length
        if len(parts) == 1:
            picture = parts[0]
        else:
            listing = tmp / "list.txt"
            listing.write_text("".join(f"file '{p}'\n" for p in parts))
            picture = tmp / "joined.mp4"
            run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(picture)])
        mux_original_audio(picture, src, final, info["fps"])
    out_info = probe(final)
    drift = abs(out_info["duration"] - info["duration"])
    print(f"output: {final} ({out_info['duration']:.1f}s; duration drift vs original {drift:.2f}s)")
    if drift > 0.5:
        print("WARNING: duration drifted more than 0.5s, so the audio may be out of step with the picture.")
    print(f"total cost: ${spent:.2f}")
    return {"output": str(final), "cost_usd": spent, "drift_s": drift}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Paid-trial prototype of the magic carpet transform.")
    p.add_argument("clip")
    p.add_argument("--landscape", required=True, help='landscape phrase, e.g. "snow-capped mountains at sunrise"')
    p.add_argument("--out-dir", default="carpet-output")
    p.add_argument("--seed", type=int, default=None, help="Runway seed (0-4294967295), for reproducible tries")
    p.add_argument("--height", type=int, default=960, help="proxy height sent to the API (default 960 -> 540x960)")
    p.add_argument("--cap-usd", type=float, default=12.0)
    p.add_argument("--monthly-cap-usd", type=float, default=50.0)
    p.add_argument("--cost-log", default=str(DEFAULT_LOG))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true", help="skip the y/N confirmation")
    args = p.parse_args(argv)
    try:
        process(args, os.environ.get("RUNWAYML_API_SECRET"))
    except TrialError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
