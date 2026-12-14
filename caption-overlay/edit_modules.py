"""Edit modules: the general editing step that replaced the captioning stage (TKT-297).

A clip note carries an `edits:` list (for example `[caption]`, later
`[carpet, caption]`). Each name maps to a module here with one contract:

    apply(input_path, clip_note, options) -> output_path

- `input_path`: the clip (or the previous edit's output) to read. A local file.
- `clip_note`: the note's frontmatter dict. A module reads what it needs
  (the caption module reads `caption_text` / `caption_emoji`) and records its
  result under `clip_note["edit_results"][<name>]`; the runner writes the
  dict back to the note.
- `options`: `{"work_dir": Path}` (a local folder to write into) plus any
  per-edit settings. Nothing in `options` is required beyond `work_dir`.
- Returns the path of the file it wrote. The name is idempotent: derived
  from the input's name and the edit name, so a re-run overwrites the same
  file instead of piling up copies.

Order matters: put picture edits first and `caption` last, so the caption
sits on top of the new picture.

Design: wiki Projects/music-video-editing/investigations/magic-carpet-transform,
section "1. A general editing step".
"""

import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent))

from caption_overlay import add_caption_to_video

DEFAULT_EDITS = ["caption"]


class EditError(Exception):
    """An edit can't run on this clip (bad config, missing field)."""


def output_name(input_path: Path, edit: str) -> str:
    return f"{Path(input_path).stem}.{edit}.mp4"


def caption(input_path: Path, clip_note: dict, options: dict) -> Path:
    text = clip_note.get("caption_text")
    if not text:
        raise EditError("caption_text is blank")
    emoji = clip_note.get("caption_emoji")
    output_path = Path(options["work_dir"]) / output_name(input_path, "caption")
    add_caption_to_video(video_path=Path(input_path), text=text, emoji=emoji, output_path=output_path)
    clip_note.setdefault("edit_results", {})["caption"] = {"text": text, "emoji": emoji}
    return output_path


EDITS: dict[str, Callable[[Path, dict, dict], Path]] = {
    "caption": caption,
}


def edits_for(clip_note: dict) -> list[str]:
    """The note's edit list; a note without one (made before TKT-297) is just captioned."""
    edits = clip_note.get("edits")
    return list(edits) if edits else list(DEFAULT_EDITS)


def validate(edits: list[str]) -> None:
    unknown = [e for e in edits if e not in EDITS]
    if unknown:
        raise EditError(f"unknown edit(s): {', '.join(unknown)} (known: {', '.join(sorted(EDITS))})")


def run_edits(input_path: Path, clip_note: dict, options: dict, edits: list[str] | None = None) -> Path:
    """Run the clip's edits in order, each on the previous output. Returns the last output."""
    edits = edits_for(clip_note) if edits is None else edits
    validate(edits)
    current = Path(input_path)
    for name in edits:
        current = Path(EDITS[name](current, clip_note, options))
    return current
