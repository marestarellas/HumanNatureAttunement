#!/usr/bin/env python3
"""Summary table of a folder of sound and video files.

    python scripts/corpus/describe_folder.py <folder or manifest.csv> --out table.csv

Each file gives one row (``HNA.signals.describe_folder``). A video row holds
the fingerprint of the picture and, when the file has a sound track, the
fingerprint of the sound under ``audio.`` keys. A manifest is a CSV with a
``path`` column, and its other columns are carried into the table.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="folder, or CSV manifest with a path column")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pattern", default="**/*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--target-long", type=int, default=160, help="long side of the analysed video frame (pixels)")
    ap.add_argument("--modality", default=None, help="apply one fingerprint to every file (audio or video)")
    ap.add_argument("--grid", type=int, nargs=2, metavar=("ROWS", "COLS"), default=None,
                    help="one row per tile of this grid, for each video")
    ap.add_argument("--patch-frac", type=float, default=None,
                    help="one row per square tile of this side, as a fraction of the frame height")
    ap.add_argument("--no-audio-track", action="store_true", help="skip the sound track of videos")
    args = ap.parse_args()

    from HNA.signals import describe_folder
    by_region = None
    if args.grid or args.patch_frac:
        by_region = {"target_long": args.target_long}
        by_region.update({"grid": tuple(args.grid)} if args.grid else {"patch_frac": args.patch_frac})
    df = describe_folder(args.source, out=args.out, pattern=args.pattern, workers=args.workers, progress=True, modality=args.modality, by_region=by_region,
                         params={"video": {"target_long": args.target_long,
                                           "audio_track": not args.no_audio_track}})
    failed = int(df["error"].notna().sum()) if "error" in df.columns else 0
    print(f"{len(df)} rows, {failed} failed, {df.shape[1]} columns -> {args.out}")


if __name__ == "__main__":
    main()
