"""listen.py - what is the song doing?

analyze(x) -> dict with
  t        frame times (s)
  Ef       energy, 0..1, fast          S       energy, 0..1, slow (the shape of a section)
  bright   spectral brightness, 0..1   onsets  (times, strengths) of accents
  gaps     pauses [(t0, t1)]           starts  phrase entries after a pause
  ends     phrase ends                 lifts   big rises in energy [(t_start, t_peak)]
groove(x, P, t) adds kicks, kick_steady and keeps_time; find_fold(R, P, end) picks the song's biggest return.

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


def _band_hits(mono, lo, hi, rise_db, min_gap, jump_db):
    """Onsets in one band: (times, peak levels in dB). A hit must rise fast and stand jump_db above the quietest
    point of the 60 ms before it, as drum hits do and notes riding on a held sound don't."""
    y = signal.sosfilt(signal.butter(4, [lo, hi], "band", fs=SR, output="sos"), mono)
    h = 128                                                  # 2.7 ms
    n = len(y) // h
    e = 10 * np.log10((y[:n * h].reshape(n, h) ** 2).mean(axis=1) + 1e-12)
    e = ndimage.uniform_filter1d(e, 3, mode="nearest")
    lag = int(0.012 * SR / h)
    d = e - np.concatenate([np.full(lag, e[0]), e[:-lag]])   # rise over the last 12 ms
    floor = ndimage.percentile_filter(e, 50, size=int(4 * SR / h), mode="nearest")
    pk, _ = signal.find_peaks(d, height=rise_db, distance=int(min_gap * SR / h))
    keep, lv = [], []
    for i in pk:
        j = min(n - 1, i + int(0.03 * SR / h))
        top = int(i + np.argmax(e[i:j + 1]))                 # the hit's peak, just after the rise
        if e[top] < floor[top] + 3:                          # not standing out from the band's usual level
            continue
        if e[top] - e[max(0, i - int(0.06 * SR / h)):i + 1].min() < jump_db:
            continue
        keep.append(i * h / SR)
        lv.append(e[top])
    return np.array(keep), np.array(lv)


def groove(x, P, t, log=print):
    """Is a steady pulse running, and where do its kicks land?

    Returns kicks (times, weights 0..1) that belong to a steady four-on-the-floor or half-time pulse, and curves on
    listen's frame grid t:
      kick_steady  0..1   a kick on (nearly) every beat around here
      keeps_time   0..1   kick or hats keep strict time around here, so the groove should not be bent
    """
    mono = x.mean(axis=0)
    kt, kl = _band_hits(mono, 35, 150, 4.0, 0.18, jump_db=15.0)
    ht, _ = _band_hits(mono, 6500, 14000, 3.0, 0.06, jump_db=10.0)

    def on_grid(times, steps, tol):                          # a neighbour exactly a step away, either side
        ok = np.zeros(len(times), bool)
        for s in steps:
            for sign in (1, -1):
                j = np.searchsorted(times, times + sign * s)
                for jj in (j - 1, j):
                    jj = np.clip(jj, 0, len(times) - 1)
                    ok |= np.abs(np.abs(times[jj] - times) - s) < tol * s
        return ok

    steady = on_grid(kt, (P, 2 * P), 0.05) if len(kt) else np.zeros(0, bool)
    if steady.any():                                         # keep the kicks that share the pulse's phase
        ph = np.angle(np.exp(2j * np.pi * kt / P))
        local = np.array([np.angle(np.sum(np.exp(1j * ph[(np.abs(kt - tk) < 8 * P) & steady])))
                          for tk in kt])
        steady &= np.abs(np.angle(np.exp(1j * (ph - local)))) < 2 * np.pi * 0.09
    hats = on_grid(ht, (P / 2, P / 4, P), 0.08) if len(ht) else np.zeros(0, bool)

    def density(times, half_width, per):                    # hits per expected hit, around each frame
        c = np.searchsorted(times, t + half_width) - np.searchsorted(times, t - half_width)
        return np.clip(c / per, 0, 1)

    ks = density(kt[steady], 4 * P, 8.0)
    hs = density(ht[hats], 2 * P, 8.0)
    kick_steady = smooth(ks, 0.5)
    keeps_time = smooth(np.maximum(ks, hs), 0.5)
    held = smooth(density(kt[steady], 16 * P, 32.0), 1.0)     # the pulse has held for a phrase or more

    def ss(u):
        u = np.clip(u, 0, 1)
        return u * u * (3 - 2 * u)
    w = np.zeros(0)
    phase = None
    if steady.any():                                         # a groove that has settled in; a few kicks in a ballad don't count
        k = kt[steady]
        w = ss((np.interp(k, t, kick_steady) - 0.45) / 0.3) * ss((np.interp(k, t, held) - 0.35) / 0.3)
        lv = kl[steady]                                       # a kick well under the usual level ducks less
        w = w * np.clip(1 - (np.median(lv) - lv) / 12, 0.6, 1.0)
        phase = float(np.angle(np.sum(np.exp(2j * np.pi * kt[steady] / P))) / (2 * np.pi) % 1.0 * P)
    log(f"groove: {int(steady.sum())} steady kicks, {int(hats.sum())} hats in time")
    return dict(kicks=(kt[steady], w), kick_steady=kick_steady, keeps_time=keeps_time, kick_phase=phase)


def find_fold(R, P, end):
    """The song's one biggest return - the kick back after a breakdown, a phrase landing after a pause, the
    arrival of a big rise - scored by how quiet the stretch before it was and how full the arrival is.
    Returns dict(t, approach, why) or None."""
    t, S, Ef = R["t"], np.asarray(R["S"]), np.asarray(R["Ef"])
    mean = lambda a, b: float(S[(t >= a) & (t < b)].mean()) if ((t >= a) & (t < b)).any() else 0.0
    cands = [(g1, g1 - g0, "the phrase after a pause") for g0, g1 in R["gaps"] if g1 - g0 >= 0.8]
    ks = R.get("kick_steady")
    if ks is not None:
        for a, b in find_runs(np.asarray(ks) < 0.25, int(6 * FPS)):
            back = np.nonzero((t >= t[min(b, len(t) - 1)]) & (np.asarray(ks) > 0.5))[0]
            if len(back) and t[back[0]] - t[min(b, len(t) - 1)] < 4.0:
                kicks = R["kicks"][0]
                first = kicks[kicks >= t[min(b, len(t) - 1)] - 4 * P]
                tc = float(first[0]) if len(first) else float(t[back[0]])
                cands.append((tc, tc - float(t[a]), "the kick coming back"))
    for a, b in R["lifts"]:
        sa, sb = mean(a - 1, a + 1), mean(b - 1, b + 1)
        j = np.nonzero((t >= a) & (t <= b) & (Ef >= (sa + sb) / 2))[0]
        if len(j):
            cands.append((float(t[j[0]]), 0.5 * (b - a), "the arrival of a rise"))
    best, top = None, 0.0
    for tc, span, why in cands:
        before, after = mean(tc - 8, tc - 0.5), mean(tc + 0.5, tc + 8)
        rise = after - before
        pos = tc / end
        if rise < 0.12 or after < 0.45 or not 8 < tc < end - 12:
            continue
        score = rise * (0.6 + 0.4 * min(1.0, span / 10)) * (0.3 + 0.7 * after) * \
            float(np.clip((pos - 0.15) / 0.2, 0, 1)) * float(np.clip((0.95 - pos) / 0.1, 0, 1))
        if score > top:
            best, top = (tc, why), score
    if best is None:
        return None
    tc, why = best
    approach = float(np.clip(8 * P if ks is not None and np.interp(tc + 1, t, ks) > 0.5 else 4.0, 3.0, 6.0))
    return dict(t=float(tc), approach=approach, why=why)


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
    P, _ = f1.estimate_beat(x.mean(axis=0))
    R.update(groove(x, P, R["t"], lambda *_: None))
    ks, kt = np.asarray(R["kick_steady"]), np.asarray(R["keeps_time"])
    print(f"groove:      {60 / P:.1f} bpm; a steady kick under {100 * (ks > 0.5).mean():.0f}% of it, "
          f"time kept under {100 * (kt > 0.5).mean():.0f}%")
    fold = find_fold(R, P, x.shape[1] / SR)
    print("fold:        " + (f"{mmss(fold['t'])}, {fold['why']}" if fold else "none (no return stands out)"))


if __name__ == "__main__":
    main()
