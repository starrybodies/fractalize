"""listen.py - what is the song doing?

analyze(x) -> dict with
  t        frame times (s)
  Ef       energy, 0..1, fast          S       energy, 0..1, slow (the shape of a section)
  bright   spectral brightness, 0..1   onsets  (times, strengths) of accents
  gaps     pauses [(t0, t1)]           starts  phrase entries after a pause
  ends     phrase ends                 lifts   big rises in energy [(t_start, t_peak)]

    python -m fractalize.listen song.mp3      prints what the filter hears in a song
"""
import sys

import numpy as np
import scipy.fft as sfft
from scipy import ndimage, signal

from . import halo as f1

SR, N_FFT, HOP, F = f1.SR, f1.N_FFT, f1.HOP, f1.F
FPS = SR / HOP


def smooth(x, sec):
    return ndimage.uniform_filter1d(np.asarray(x, np.float64), max(1, int(sec * FPS)), mode="nearest")


def norm01(x, lo=10, hi=95):
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    return np.clip((x - a) / (b - a + 1e-12), 0, 1)


def onset_times(mono):
    n, hop = 1024, 512
    win = np.hanning(n).astype(np.float32)
    T = 1 + (len(mono) - n) // hop
    flux = np.zeros(T, np.float32)
    prev = None
    base = np.arange(n)[None, :]
    ref = float(np.abs(mono).max()) * n / 4
    for a in range(0, T, 4096):
        b = min(T, a + 4096)
        idx = (np.arange(a, b) * hop)[:, None] + base
        lm = np.log1p(1000 * np.abs(sfft.rfft(mono[idx] * win, axis=1, workers=2)) / ref)
        d = np.diff(lm, axis=0, prepend=lm[:1] if prev is None else prev)
        flux[a:b] = np.maximum(d, 0).sum(axis=1)
        prev = lm[-1:]
    flux = np.maximum(flux - ndimage.uniform_filter1d(flux, 43), 0)
    pk, _ = signal.find_peaks(flux, height=flux.mean() + 1.2 * flux.std(), distance=int(0.08 * SR / hop))
    t = (pk * hop + n / 2) / SR
    s = flux[pk] / (np.percentile(flux[pk], 95) + 1e-9) if len(pk) else flux[pk]
    return t, np.clip(s, 0, 1.5)


def find_runs(mask, min_len):
    lab, n = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        a, b = sl[0].start, sl[0].stop
        if b - a >= min_len:
            out.append((a, b))
    return out


def analyze(x, log=print):
    """x: (2, N) float32 at SR. Returns curves per frame and the moments the filter responds to."""
    N = x.shape[1]
    xp = np.zeros(N_FFT + N + N_FFT, np.float32)
    xp[N_FFT:N_FFT + N] = x.mean(axis=0)
    mm = np.abs(f1.stft(xp)).astype(np.float32)
    T = mm.shape[0]
    t = (np.arange(T) * HOP - N_FFT / 2) / SR
    log(f"listen: {T} frames")

    # energy, brightness
    e_db = 10 * np.log10((mm ** 2).sum(axis=1) + 1e-9)
    Ef = smooth(norm01(e_db, 10, 95), 0.25)
    S = smooth(Ef, 6.0)
    lf = np.log2(np.maximum(f1.FREQS, 100.0)).astype(np.float32)
    cen = (mm * lf[None, :]).sum(axis=1) / (mm.sum(axis=1) + 1e-9)
    bright = smooth(norm01(cen, 5, 95), 1.0)

    # accents
    on_t, on_s = onset_times(xp[N_FFT:N_FFT + N])

    # gaps, phrase starts/ends
    gaps = [(t[a], t[min(b, T - 1)]) for a, b in find_runs(Ef < 0.22, int(0.5 * FPS))]
    starts = [g1 for g0, g1 in gaps if g1 - g0 >= 0.8 and g1 < t[-1] - 3]
    ends = [g0 for g0, g1 in gaps if g0 > 3 and Ef[int((g0 - 2) * FPS) if g0 > 2 else 0:max(1, int(g0 * FPS))].mean() > 0.35]

    # lifts: peaks of the slow energy, with where the climb began
    pks, props = signal.find_peaks(S, prominence=0.15, distance=int(8 * FPS))
    lifts = []
    for q, lb in zip(pks, props["left_bases"]):
        lifts.append((max(t[lb], t[q] - 10.0), t[q]))
    log(f"listen: {len(gaps)} gaps, {len(starts)} phrase starts, {len(ends)} phrase ends, {len(lifts)} lifts")
    return dict(t=t, Ef=Ef, S=S, bright=bright, onsets=(on_t, on_s), gaps=gaps, starts=starts, ends=ends,
                lifts=lifts)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        sys.exit("usage: python -m fractalize.listen song.mp3")
    x = f1.decode(argv[0])
    R = analyze(x, lambda *_: None)

    def mmss(s):
        s = max(0.0, float(s))
        return f"{int(s // 60)}:{s % 60:04.1f}"
    print(f"{argv[0]}: {x.shape[1] / SR:.1f} s, {len(R['onsets'][0])} accents")
    print("pauses:      " + ", ".join(f"{mmss(a)}-{mmss(b)}" for a, b in R["gaps"]))
    print("phrase ends: " + ", ".join(mmss(e) for e in R["ends"]))
    print("lifts:       " + ", ".join(f"{mmss(a)}->{mmss(b)}" for a, b in R["lifts"]))


if __name__ == "__main__":
    main()
