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

# The processing method chosen at initial approval (TKT-330) and the edits it
# runs. Settings belong to one method: `caption_text` / `caption_emoji` to
# caption, `landscape_seed` to carpet. A carpet clip is not captioned.
PROCESSING_EDITS: dict[str, list[str]] = {
    "caption": ["caption"],
    "carpet": ["carpet"],
}
DEFAULT_PROCESSING = "caption"
# Methods that can be chosen but have no module yet (carpet is its own ticket).
# The runner leaves their clips pending instead of failing them.
NOT_BUILT = {"carpet"}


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


def processing_for(clip_note: dict) -> str:
    """The note's processing method; a note without one (made before TKT-330) is caption."""
    processing = clip_note.get("processing")
    if processing is None or str(processing).strip() == "":
        return DEFAULT_PROCESSING
    return str(processing).strip().lower()


def edits_for(clip_note: dict) -> list[str]:
    """The edits to run: from `processing` when the note has one, else its `edits`
    list (notes from TKT-297), else just the caption. `processing` wins because
    it is what the reviewer sets at approval."""
    processing = clip_note.get("processing")
    if processing is not None and str(processing).strip() != "":
        name = processing_for(clip_note)
        if name not in PROCESSING_EDITS:
            raise EditError(f"unknown processing method: {name} (known: {', '.join(sorted(PROCESSING_EDITS))})")
        return list(PROCESSING_EDITS[name])
    edits = clip_note.get("edits")
    return list(edits) if edits else list(DEFAULT_EDITS)


def missing_setting(clip_note: dict, edits: list[str]) -> str | None:
    """Name of a setting the clip's own method needs but the note leaves blank, else None.
    Only the chosen method's settings are read: a carpet clip's caption is ignored."""
    if "caption" in edits and not clip_note.get("caption_text"):
        return "caption_text"
    if "carpet" in edits and not str(clip_note.get("landscape_seed") or "").strip():
        return "landscape_seed"
    return None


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
