#!/usr/bin/env python3
"""Compare two pilot output folders file by file.

Data files (.csv, .json, .npy) are compared by value: numeric cells within
--rtol/--atol count as equal, text cells must match exactly. Other files
(figures, audio) are compared by sha1 and reported, without failing the run,
because PNG and PDF bytes carry timestamps.

Typical uses
  # refactor check, run B against baseline run A (every file in A must match)
  python scripts/compare_pilot_outputs.py A B
  # tracked results against a fresh run (only the files present in results/)
  python scripts/compare_pilot_outputs.py results <run>/results --only-in-a
  # one subfolder
  python scripts/compare_pilot_outputs.py A/data/processed B/data/processed

When a folder holds a manifest.json written by reproduce_pilot.py, files
listed there but deleted from it (large intermediate tables, --slim-mb) are
checked through their recorded sha1, also when both folders were slimmed.

Exit code 0 when every data file matches, 1 otherwise. --report writes the
table as CSV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_EXT = {".csv", ".json", ".npy"}
SKIP_DIRS = {"logs"}
SKIP_FILES = {"status.json", "manifest.json"}


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def files_under(root: Path) -> dict[str, Path]:
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and not (SKIP_DIRS & set(p.relative_to(root).parts[:-1])) and p.name not in SKIP_FILES:
            out[p.relative_to(root).as_posix()] = p
    return out


def compare_arrays(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> tuple[int, float]:
    """Return (number of mismatching cells, max abs difference) for numeric arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    diff = np.abs(a - b)
    diff = diff[np.isfinite(diff)]
    return int((~close).sum()), float(diff.max()) if diff.size else 0.0


def compare_csv(pa: Path, pb: Path, rtol: float, atol: float) -> tuple[bool, str]:
    a, b = pd.read_csv(pa, low_memory=False), pd.read_csv(pb, low_memory=False)
    if list(a.columns) != list(b.columns):
        only_a = [c for c in a.columns if c not in b.columns]
        only_b = [c for c in b.columns if c not in a.columns]
        return False, f"columns differ (only A: {only_a[:5]}, only B: {only_b[:5]})"
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    bad, maxdiff, bad_cols = 0, 0.0, []
    for col in a.columns:
        ca, cb = a[col], b[col]
        if pd.api.types.is_numeric_dtype(ca) and pd.api.types.is_numeric_dtype(cb):
            n, d = compare_arrays(ca.to_numpy(), cb.to_numpy(), rtol, atol)
            maxdiff = max(maxdiff, d)
        else:
            n = int((ca.astype(str) != cb.astype(str)).sum())
        if n:
            bad += n
            bad_cols.append(col)
    if bad:
        return False, f"{bad} cells differ in {bad_cols[:6]}, max |diff| {maxdiff:.3g}"
    return True, f"equal (max |diff| {maxdiff:.3g})"


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def compare_json(pa: Path, pb: Path, rtol: float, atol: float) -> tuple[bool, str]:
    fa = dict(flatten(json.loads(pa.read_text(encoding="utf-8"))))
    fb = dict(flatten(json.loads(pb.read_text(encoding="utf-8"))))
    if fa.keys() != fb.keys():
        return False, f"keys differ ({len(fa.keys() ^ fb.keys())} keys)"
    bad, maxdiff = [], 0.0
    for k, va in fa.items():
        vb = fb[k]
        num = (int, float)
        if isinstance(va, num) and isinstance(vb, num) and not isinstance(va, bool):
            n, d = compare_arrays(np.array([va]), np.array([vb]), rtol, atol)
            maxdiff = max(maxdiff, d)
            if n:
                bad.append(k)
        elif va != vb:
            bad.append(k)
    if bad:
        return False, f"{len(bad)} values differ, e.g. {bad[:4]}, max |diff| {maxdiff:.3g}"
    return True, f"equal (max |diff| {maxdiff:.3g})"


def compare_npy(pa: Path, pb: Path, rtol: float, atol: float) -> tuple[bool, str]:
    a, b = np.load(pa, allow_pickle=False), np.load(pb, allow_pickle=False)
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    n, d = compare_arrays(a, b, rtol, atol)
    return (n == 0), (f"equal (max |diff| {d:.3g})" if n == 0 else f"{n} values differ, max |diff| {d:.3g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-12)
    ap.add_argument("--only-in-a", action="store_true", help="Check only the files present in A")
    ap.add_argument("--report", type=Path, help="Write the comparison table here (CSV)")
    args = ap.parse_args()

    fa, fb = files_under(args.a), files_under(args.b)
    # A run folder slimmed down after the run keeps the sha1 of its deleted
    # large files in manifest.json; those files are checked by hash.
    def manifest(root: Path) -> dict:
        p = root / "manifest.json"
        return json.loads(p.read_text())["files"] if p.exists() else {}
    man, man_b = manifest(args.a), manifest(args.b)
    in_a = set(fa) | set(man)
    names = sorted(in_a) if args.only_in_a else sorted(in_a | set(fb) | set(man_b))
    rows = []
    for name in names:
        pa, pb = fa.get(name), fb.get(name)
        ext = Path(name).suffix.lower()
        kind = "data" if ext in DATA_EXT else "other"
        if (pa is None and name in man) or (pb is None and name in man_b):
            ha = sha1(pa) if pa is not None else man.get(name, {}).get("sha1")
            hb = sha1(pb) if pb is not None else man_b.get(name, {}).get("sha1")
            if ha and hb:
                same = ha == hb
                rows.append((name, kind, same, "identical bytes (manifest hash)" if same
                             else "differs (manifest hash, file not kept)"))
                continue
        if pa is None or pb is None:
            rows.append((name, kind, False, "missing in " + ("A" if pa is None else "B")))
            continue
        if sha1(pa) == sha1(pb):
            rows.append((name, kind, True, "identical bytes"))
            continue
        if kind == "other":
            rows.append((name, kind, False, "bytes differ"))
            continue
        try:
            fn = {".csv": compare_csv, ".json": compare_json, ".npy": compare_npy}[ext]
            ok, msg = fn(pa, pb, args.rtol, args.atol)
        except Exception as e:  # unreadable file counts as a mismatch
            ok, msg = False, f"error: {e}"
        rows.append((name, kind, ok, msg))

    table = pd.DataFrame(rows, columns=["file", "kind", "match", "detail"])
    data = table[table.kind == "data"]
    other = table[table.kind == "other"]
    n_bad = int((~data.match).sum())
    print(f"data files: {len(data)} compared, {len(data) - n_bad} match, {n_bad} differ")
    print(f"other files: {len(other)} compared, {int(other.match.sum())} identical bytes")
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_colwidth", 140):
        bad = data[~data.match]
        if len(bad):
            print("\nData mismatches:")
            print(bad[["file", "detail"]].to_string(index=False))
        missing_other = other[other.detail.str.startswith("missing")]
        if len(missing_other):
            print("\nOther files missing on one side:")
            print(missing_other[["file", "detail"]].to_string(index=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.report, index=False)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
