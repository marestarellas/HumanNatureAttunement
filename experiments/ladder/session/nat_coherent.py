"""Test coherent averaging: 4 trials per tag frequency, averaged in time, then SNR and inter-trial phase coherence."""
import sys
src = open(sys.argv[4], encoding="utf-8").read()
eeg = src[:src.index("# specificity matrix")]
eeg = eeg.replace('    trials.append(dict(f=float(d["freqs_hz"][0]),', '    trials.append(dict(seg=occ[i0:i0 + n].copy(), f=float(d["freqs_hz"][0]),')
exec(eeg)
print("coherent average of the 4 trials per tag frequency")
band = (fq > 3) & (fq < 30)
for f in FREQS:
    segs = np.array([x["seg"] for x in trials if x["f"] == f])
    A, S = snr_spec(segs.mean(0))
    Z = np.fft.rfft(segs - segs.mean(1, keepdims=True), axis=1)
    itc = np.abs(np.mean(Z / np.abs(Z), 0))
    oth = [g for g in FREQS if g != f]
    print(f"{f:5g} Hz  SNR@f {S[idx(f)]:.2f}  @2f {S[idx(2*f)]:.2f}  others {np.mean([S[idx(g)] for g in oth]):.2f}"
          f"  ITC@f {itc[idx(f)]:.2f}  others {np.mean([itc[idx(g)] for g in oth]):.2f}"
          f"  rank {int(np.sum(S[band] > S[idx(f)])) + 1}/{int(band.sum())}")
print([(k, x["pair"], x["f"], round(x["p2p"])) for k, x in enumerate(trials)])
for mode in ("unit variance", "drop >300 uV + unit variance"):
    print(mode)
    for f in FREQS:
        tt = [x for x in trials if x["f"] == f and (mode.startswith("unit") or x["p2p"] < 300)]
        segs = np.array([x["seg"] / x["seg"].std() for x in tt])
        A, S = snr_spec(segs.mean(0))
        oth = [g for g in FREQS if g != f]
        print(f"  {f:5g} Hz n={len(tt)} SNR@f {S[idx(f)]:.2f}  @2f {S[idx(2*f)]:.2f}  others {np.mean([S[idx(g)] for g in oth]):.2f}"
              f"  rank {int(np.sum(S[band] > S[idx(f)])) + 1}/{int(band.sum())}")
