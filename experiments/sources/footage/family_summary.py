"""Category medians of the method-family results (reads corpus4/family_partial.jsonl).

python -I family_summary.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

S = (Path(__file__).resolve().parents[2] / "sources/media")
C = S / "corpus4"
ORDER = ["sea filmed", "sea rendered", "fire filmed", "fire rendered", "foliage filmed", "trees rendered",
         "flowing water filmed", "rain and snow filmed"]


def load():
    rows = [json.loads(l) for l in (C / "family_partial.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def main():
    df = load()
    num = df.select_dtypes("number").columns
    med = df.groupby("category")[list(num)].median().reindex([c for c in ORDER if c in set(df["category"])])
    n = df.groupby("category").size()
    show = {}
    for s in ("frame_diff", "flow_mag_mean", "flow_curl_abs_mean", "flow_dir_entropy", "modal_1", "patch_entropy",
              "spatial_psd_slope", "luminance"):
        for b in ("breathing", "cardiac", "delta", "theta", "alpha", "beta"):
            k = f"{s}.{b}"
            if k in med:
                show[k] = med[k]
    out = pd.DataFrame(show)
    out.insert(0, "n", n.reindex(out.index))
    extra = [c for c in ("modal.f1", "modal.f2", "modal.e1", "timestack.peak_hz", "pixel.median_peak_hz",
                         "pixel.coherence_index", "pixel.sync_index", "frame_diff.cx_perm_entropy",
                         "frame_diff.cx_higuchi_fd", "flow_mag_mean.cx_perm_entropy", "flow_mag_mean.cx_higuchi_fd",
                         "flow_mag_mean.cx_dfa_alpha", "patch_entropy.cx_dfa_alpha") if c in med]
    with pd.option_context("display.width", 260, "display.max_columns", 80, "display.precision", 3):
        print(out.T.to_string())
        print(med[extra].T.to_string())
    med.to_csv(C / "family_category_medians.csv")


if __name__ == "__main__":
    main()
