"""Run the editing step on every approved, pending clip found in the Obsidian vault.

Since TKT-297 this is the general editing runner, not only the captioner (the
filename stays so the launchd job keeps working). Each clip note's `edits:`
list (default `[caption]`) names the edit modules to run, in order, each on
the previous output; see edit_modules.py. The last output is `final_path`, and
`captioned_path` is written with the same value so the upload job is unchanged.

Scans for #music-clip notes without the `needs-approval` tag and with
`status: pending-caption`
(set by the human during review — see
wiki/investigations/obsidian-clip-approval/index.md), runs caption_overlay.py
on each, and writes the result into a shared `captioned-clips/` folder that
sits alongside all the per-video session folders (not nested under any one
video), so uploaders only need to watch one place. Updates the note with the
captioned file's path and `status: captioned`, re-adds the `needs-approval` tag
as the second approval (TKT-331: the upload job skips the note until a human
has reviewed the output and removed the tag), and appends a second video
embed to the note body ("Captioned Preview") so the captioned output can be
checked for caption placement/sizing/timing right from the vault, alongside
the original clip embed, before it gets uploaded anywhere. Upload
(status: uploaded) is a separate, out-of-scope process that picks up from
there.

It also records Google Drive links (TKT-139): `captioned_drive_url` for each
new captioned file, with a link line above its preview embed. A file that
was just written hasn't synced to Drive yet, so after the batch the script
waits up to --drive-wait seconds for the new files to sync, then runs
backfill_drive_links' pass over every clip note, filling in any link
(original or captioned) that has become resolvable since. Links that still
don't resolve are listed and left blank for the next run.

Usage:
    uv run python caption-overlay/caption_pending_clips.py [--drive-wait SECONDS]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "obsidian-clip-approval"))

import vault_notes
import local_staging
from backfill_drive_links import fill_notes
import edit_modules
from drive_links import DriveResolver, localize, try_view_url


def caption_pending_clips(drive_wait: float = 120,
                          min_free_gb: float = local_staging.DEFAULT_MIN_FREE_GB) -> int:
    vault = vault_notes.resolve_vault_path()
    pending = vault_notes.find_pending_caption_notes(vault)
    resolver = DriveResolver()
    captioned_files: list[Path] = []
    skipped: list[str] = []
    failed: list[str] = []

    if not pending:
        print("No clips pending captioning.")
        fill_drive_links(vault, resolver)
        return 0

    for note_path, frontmatter in pending:
        clip_path = localize(frontmatter["clip_path"])  # stream mode (TKT-211)
        try:
            edits = edit_modules.edits_for(frontmatter)
            if set(edits) & edit_modules.NOT_BUILT:
                print(f"Skipping {note_path.name}: processing '{edit_modules.processing_for(frontmatter)}' "
                      "is not built yet; left pending")
                continue
            edit_modules.validate(edits)
        except edit_modules.EditError as exc:
            print(f"Skipping {note_path.name}: {exc}", file=sys.stderr)
            failed.append(note_path.name)
            continue
        missing = edit_modules.missing_setting(frontmatter, edits)
        if missing:
            print(f"Skipping {note_path.name}: approved (needs-approval tag removed) but {missing} is blank")
            continue
        text = frontmatter.get("caption_text")

        # clip_path is <mcs-root>/<video-folder>/clips/clip-....mp4. The
        # video-folder name prefixes the output filename so clips from
        # different videos can't collide in the shared captioned-clips/ dir.
        video_folder = clip_path.parent.parent
        mcs_root = video_folder.parent
        captioned_dir = mcs_root / "captioned-clips"
        captioned_dir.mkdir(exist_ok=True)
        captioned_path = captioned_dir / f"{video_folder.name}_{clip_path.name}"

        detail = f" \"{text}\" {frontmatter.get('caption_emoji') or ''}" if "caption" in edits else ""
        print(f"Editing {clip_path.name} ({' -> '.join(edits)}):{detail}")
        # Stage on local disk (TKT-211): with Drive for desktop in stream mode
        # the clip may be online-only, and ffmpeg both reads it more than once
        # and seeks back in its output. Read a local copy, render locally, then
        # copy the finished file into Drive. The temp folder is removed even if
        # a step fails.
        try:
            with local_staging.staging_dir() as stage:
                local_clip = local_staging.stage_in(clip_path, stage, min_free_gb=min_free_gb)
                work = stage / "out"
                work.mkdir()
                local_out = edit_modules.run_edits(local_clip, frontmatter, {"work_dir": work}, edits)
                local_staging.place(local_out, captioned_path)
        except edit_modules.EditError as exc:
            print(f"  failed {clip_path.name}: {exc}", file=sys.stderr)
            failed.append(clip_path.name)
            continue
        except local_staging.StagingError as exc:
            print(f"  skipped {clip_path.name}: {exc}")
            skipped.append(clip_path.name)
            continue

        captioned_drive_url, _ = try_view_url(captioned_path, resolver)
        vault_notes.update_frontmatter(note_path, {
            "edits": edits,
            "edit_results": frontmatter.get("edit_results"),
            "final_path": str(captioned_path.resolve()),
            # Kept so the upload job (which reads captioned_path) is unchanged.
            "captioned_path": str(captioned_path.resolve()),
            vault_notes.CAPTIONED_DRIVE_FIELD: captioned_drive_url,
            "status": "captioned",
            # Second approval (TKT-331): the processed output waits for a human
            # to review it. Removing the tag releases it to the upload job.
            "tags": vault_notes.with_tag(frontmatter, vault_notes.NEEDS_APPROVAL_TAG),
        })
        vault_notes.append_video_embed(
            note_path, "Captioned Preview", captioned_path,
            drive_url=captioned_drive_url,
            link_text=vault_notes.DRIVE_LINK_FIELDS["captioned_path"][1],
        )
        captioned_files.append(captioned_path)
        print(f"  -> {captioned_path} (note updated: status=captioned, needs-approval re-added for output review, preview embedded)")

    wait_for_drive_sync(captioned_files, resolver, drive_wait)
    fill_drive_links(vault, resolver)
    if failed:
        print(f"\n{len(failed)} clip(s) failed to edit: {', '.join(failed)}", file=sys.stderr)
        raise SystemExit(1)
    if skipped:
        # Left pending for the next run; a non-zero exit makes run_job.sh file a bug ticket.
        print(f"\n{len(skipped)} clip(s) skipped for lack of local disk space: {', '.join(skipped)}",
              file=sys.stderr)
        raise SystemExit(1)
    return len(pending)


def wait_for_drive_sync(paths: list[Path], resolver: DriveResolver, timeout: float,
                        interval: float = 10) -> None:
    """Give Drive for Desktop up to `timeout` seconds to upload the new files,
    so their links can go into the notes in this same run."""
    waiting = [p for p in paths if try_view_url(p, resolver)[0] is None]
    if not waiting or timeout <= 0:
        return
    print(f"\nWaiting up to {timeout:.0f}s for {len(waiting)} captioned file(s) to sync to Google Drive...")
    deadline = time.monotonic() + timeout
    while waiting and time.monotonic() < deadline:
        time.sleep(interval)
        waiting = [p for p in waiting if try_view_url(p, resolver)[0] is None]
    if waiting:
        print(f"  {len(waiting)} still not synced; their Drive links will be filled in on a later run")


def fill_drive_links(vault: Path, resolver: DriveResolver) -> None:
    """Fill in any missing or stale Drive links across all clip notes."""
    results = fill_notes(sorted(vault_notes.find_notes(vault)), resolver)
    changed = [r for r in results if r.changed]
    unresolved = [(r, f, v) for r in results for f, v in r.unresolved.items()]
    print(f"\nGoogle Drive links: {len(changed)} note(s) updated, {len(unresolved)} file(s) unresolved")
    for r in changed:
        print(f"  updated: {r.path.relative_to(vault)}")
    for r, path_field, (_, reason) in unresolved:
        print(f"  unresolved: {r.path.relative_to(vault)} {path_field}: {reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Caption approved, pending clips from the vault.")
    parser.add_argument("--drive-wait", type=float, default=120,
                        help="seconds to wait for new captioned files to sync to Google Drive "
                             "before recording their links (default 120; 0 to skip waiting)")
    parser.add_argument("--min-free-gb", type=float, default=local_staging.DEFAULT_MIN_FREE_GB,
                        help="don't copy a clip to local temp if that would leave less than this "
                             "much disk free (default: %(default)s)")
    args = parser.parse_args()
    n = caption_pending_clips(drive_wait=args.drive_wait, min_free_gb=args.min_free_gb)
    print(f"\nDone! Captioned {n} clip(s).")
