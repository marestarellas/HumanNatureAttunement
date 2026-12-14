# Audio sync refinement (Nov 2026)

Re-estimation of `audio_sync` from the spoken "one, two, three" sync, and its
effect on the BIAL preliminary report. See REPORT.md, section
"Audio sync refinement", for the method summary.

| File | Content |
|---|---|
| `audio_sync_refinement.csv` | Output of `scripts/preprocessing/_refine_audio_sync.py`: hand offset, candidate offsets, refined offset, correction (ms), per-word SD, word onsets in the WAV, and `audio_sync_refined_s` (the value stored in `config/subjects.json`). |
| `audio_sync_refinement.png` | Spectrogram + voicing periodicity around the sync for each subject; cyan = trigger presses at the hand offset, green = at the refined offset. |
| `sync_clip_sub-XX.wav` | Listening check. Left channel = raw audio; right = same audio + a 2 kHz click at each refined press time (sub-03: hand offset). |
| `claims_comparison.csv` | Every quantitative claim of the BIAL report, hand-sync rerun vs refined-sync run, with a verdict (holds / weaker / stronger / direction flips). |
| `eeg_stats_comparison.csv` | EEG-audio LMM table (band x metric) for both runs. |
| `per_subject_resp.csv` | Per-subject whole-condition respiration-audio coupling for both runs (sub-03 identical by construction). |

Reproduce:
```bash
python scripts/preprocessing/_refine_audio_sync.py            # audio_sync_refinement.csv (needs data/processed merged_annotated.csv + raw WAVs)
python scripts/run_sync_refined_pipeline.py --sync refined    # results/sync_refined (~45 min, ~5 GB in data/sync_refined)
python scripts/run_sync_refined_pipeline.py --sync hand       # results/sync_hand    (~30 min, ~2.6 GB in data/sync_hand)
python scripts/compare_sync_claims.py                         # claims_comparison.csv, eeg_stats_comparison.csv, per_subject_resp.csv
```
`_refine_audio_sync.py` writes `audio_sync_refinement.csv`; the figure and the
listening clips were made with the same method during the analysis session.
