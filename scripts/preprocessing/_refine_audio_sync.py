#!/usr/bin/env python3
"""Refine config audio_sync from the spoken 'one, two, three' sync.

During the sync the experimenter says "one, two, three" and presses the trigger
button (condition_triggers channel, ExG[2]) at the onset of each word. This
script refines the audio <-> table offset LOCALLY around the hand-entered
audio_sync (no free search over the whole recording):

  offset := WAV time - merged_annotated.csv time (s)
  off0   := audio_sync_hand - falling edge of the last AUDIO_SYNC-labelled pulse
            (what 01_align_and_annotate.py implements)

1. Pulses are re-detected on condition_triggers WITHOUT the 1-s merge (rising =
   press, falling = release).
2. Voicing onsets are detected in the WAV (100-1000 Hz band, autocorrelation
   periodicity in 80-400 Hz, onset = 0.45 crossing before a >=60 ms segment > 0.55).
3. Candidate offsets within off0 +- 2 s are kept when every press has a voicing
   onset within 150 ms of press + offset and the per-word offset SD < 60 ms.
4. Tie-break: the candidate whose projected 'three' falling edge is closest to
   the hand-entered audio_sync (the annotator marked the spoken 'three').

Output: results/audio_sync_refinement/audio_sync_refinement.csv with the
drop-in audio_sync (seconds) for the current pipeline, i.e.
fall_last_labelled_pulse + refined offset.

Note: requires data/processed/sub-XX/tables/merged_annotated.csv from step 01
run with the *hand* audio_sync (only the trigger channel and labels are used,
which do not depend on audio_sync). sub-03 has no consistent voiced triplet and
keeps its hand value. SYNC_PULSES indices were chosen by inspecting the pulse
list (sub-02: the 'one' press precedes the table start; sub-05: last of several
attempts).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
FS = 256; HOP = 0.0025
SYNC_PULSES = {'02': [0, 1], '03': [0, 1, 2], '04': [0, 1, 2], '05': [15, 16, 17], '06': [1, 2, 3]}
WORDS = {2: ['two', 'three'], 3: ['one', 'two', 'three']}


def parse(v):
    if isinstance(v, (int, float)): return float(v)
    p = str(v).split(':'); return int(p[0]) * 60 + float(p[1])


def pulses(merged_csv, thr):
    df = pd.read_csv(merged_csv, usecols=['condition_triggers', 'condition_names'],
                     dtype={'condition_names': 'string'})
    hi = np.nan_to_num(df['condition_triggers'].to_numpy(float), nan=0) > thr
    d = np.diff(hi.astype(int)); rise = np.flatnonzero(d == 1) + 1; fall = np.flatnonzero(d == -1)
    if hi[0]: rise = np.r_[0, rise]
    if hi[-1]: fall = np.r_[fall, len(hi) - 1]
    lab = df['condition_names']
    return pd.DataFrame([(r, f, '' if lab.iloc[f] == '0' else lab.iloc[f]) for r, f in zip(rise, fall)],
                        columns=['rise_idx', 'fall_idx', 'label'])


def periodicity(x, sr, frame=0.03, fmin=80, fmax=400):
    n = int(frame * sr); h = int(round(HOP * sr)); lo, hi = int(sr / fmax), int(sr / fmin)
    st = np.arange(0, len(x) - n, h); out = np.zeros(len(st))
    for i, s0 in enumerate(st):
        f = x[s0:s0 + n] - x[s0:s0 + n].mean(); F = np.fft.rfft(f, 2 * n); ac = np.fft.irfft(np.abs(F) ** 2)[:n]
        if ac[0] > 0: out[i] = ac[lo:hi].max() / ac[0]
    return (st + n / 2) / sr, out


def voiced_onsets(tp, pr, on_thr=0.55, base_thr=0.45, min_dur=0.06):
    v = pr > on_thr; d = np.diff(v.astype(int)); st = np.flatnonzero(d == 1) + 1; en = np.flatnonzero(d == -1) + 1
    if v[0]: st = np.r_[0, st]
    if v[-1]: en = np.r_[en, len(v)]
    ons = []
    for a, b in zip(st, en):
        if (b - a) * HOP < min_dur: continue
        j = a
        while j > 0 and pr[j - 1] > base_thr: j -= 1
        ons.append(tp[j - 1] + (base_thr - pr[j - 1]) / (pr[j] - pr[j - 1] + 1e-12) * (tp[j] - tp[j - 1]) if j > 0 else tp[j])
    out = []
    for o in sorted(ons):
        if not out or o - out[-1] > 0.06: out.append(o)
    return np.array(out)


def refine(s, cfg, data_dir, processed_dir):
    c = cfg[f'sub-{s}']
    hand = parse(c.get('audio_sync_hand', c['audio_sync']))
    P = pulses(processed_dir / f'sub-{s}' / 'tables' / 'merged_annotated.csv', c.get('trigger_threshold', 2000))
    last = P.index[P['label'] == 'AUDIO_SYNC'][-1]
    fall_last = P.loc[last, 'fall_idx'] / FS
    off0 = hand - fall_last
    sp = P.loc[SYNC_PULSES[s]]
    press = sp['rise_idx'].to_numpy() / FS; three_fall = sp['fall_idx'].to_numpy()[-1] / FS
    words = WORDS[len(press)]
    wav = next(p for p in sorted((data_dir / f'sub-{s}' / 'audio').glob('*.wav')) if not p.stem.endswith('_cut'))
    sr = sf.info(wav).samplerate
    t0 = press.min() + off0 - 2.5; t1 = press.max() + off0 + 2.5
    x = sf.read(wav, start=int(t0 * sr), stop=int(t1 * sr), dtype='float64')[0]
    x = x.mean(1) if x.ndim == 2 else x
    lowb = sosfiltfilt(butter(4, [100, 1000], btype='band', fs=sr, output='sos'), x)
    tp, pr = periodicity(lowb, sr); ons = voiced_onsets(tp + t0, pr)
    good = {}
    for o in ons:
        for p in press:
            d = o - p
            if abs(d - off0) > 2.0: continue
            mm = np.array([ons[np.argmin(np.abs(ons - (q + d)))] for q in press]); pw = mm - press
            if np.all(np.abs(pw - pw.mean()) < 0.15) and pw.std(ddof=1) * 1000 < 60:
                good[round(pw.mean(), 4)] = (pw, mm)
    row = dict(sub=f'sub-{s}', audio_sync_hand=c.get('audio_sync_hand', c['audio_sync']), offset_hand_s=round(off0, 4),
               candidates='; '.join(f'{k:.3f}' for k in sorted(good)))
    if not good:
        row.update(status='unresolved', audio_sync_refined_s=round(hand, 3)); return row
    k = min(good, key=lambda kk: abs(three_fall + kk - hand)); pw, mm = good[k]
    row.update(status='refined', offset_refined_s=round(pw.mean(), 4), correction_ms=round((pw.mean() - off0) * 1000),
               word_sd_ms=round(pw.std(ddof=1) * 1000, 1),
               word_onsets_wav_s='; '.join(f'{w}={m:.3f}' for w, m in zip(words, mm)),
               audio_sync_refined_s=round(fall_last + pw.mean(), 3))
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', nargs='+', default=list(SYNC_PULSES))
    ap.add_argument('--config', type=Path, default=ROOT / 'config' / 'subjects.json')
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    ap.add_argument('--processed-dir', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'audio_sync_refinement' / 'audio_sync_refinement.csv')
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding='utf-8'))['subjects']
    proc = a.processed_dir or a.data_dir / 'processed'
    rows = [refine(f'{int(s):02d}', cfg, a.data_dir, proc) for s in a.subjects]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(pd.DataFrame(rows).to_string())
