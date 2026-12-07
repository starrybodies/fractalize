"""grow.py - the spectral core of the 9D filter.

One rule: nothing here invents a pitch. Every layer is grown from the partials that are in the recording:
held (sustain), copied to their own harmonics (x2, x3, x4, x8), or slid between those rungs (glissando).
"""
import numpy as np
from scipy import ndimage

from . import halo as f1

SR, N_FFT, HOP, F, CHUNK, FREQS = f1.SR, f1.N_FFT, f1.HOP, f1.F, f1.CHUNK, f1.FREQS
FPS = SR / HOP
KK = np.arange(F, dtype=np.float64)


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def frame_times(T):
    return (np.arange(T) * HOP - N_FFT / 2) / SR


def tonal_split(x, L):
    """Song -> tonal magnitudes A (2,T,F), the tonal song as audio (2,L), and how full the song is per frame."""
    N = x.shape[1]
    xp = np.zeros((2, N_FFT + L + N_FFT), np.float32)
    xp[:, N_FFT:N_FFT + N] = x
    X = np.stack([f1.stft(xp[0]), f1.stft(xp[1])])
    T = X.shape[1]
    mm = (np.abs(X[0]) + np.abs(X[1])) * 0.5
    md = mm[::2]
    Hm = ndimage.median_filter(md, size=(9, 1), mode="nearest")      # steady in time  = a note
    Pm = ndimage.median_filter(md, size=(1, 31), mode="nearest")     # broad in pitch  = a hit
    mask = np.repeat(Hm ** 2 / (Hm ** 2 + (1.5 * Pm) ** 2 + 1e-20), 2, axis=0)[:T]
    Hup = np.repeat(Hm, 2, axis=0)[:T]
    mask = (mask * np.minimum(1.0, 1.5 * Hup / (mm + 1e-12))).astype(np.float32)
    del md, Hm, Pm, Hup, mm
    harm = np.stack([f1.istft(X[c] * mask, N_FFT + L)[N_FFT:] for c in range(2)])
    A = np.abs(X)
    del X
    A *= mask[None]
    A *= f1.butter_mag(FREQS, 110.0, 2, "hp")[None, None, :]
    e = (A ** 2).sum(axis=2).mean(axis=0)
    k = max(1, int(0.3 * FPS))
    e = np.convolve(e, np.ones(k) / k, mode="same")
    act = (e / (e + np.percentile(e[e > 1e-5 * e.max()], 70))).astype(np.float32)
    return A, harm, act


def band_layout():
    """Semitone-wide bands centred on the notes (edges at the quarter-tones), 104 Hz .. 13 kHz."""
    fe = 110.0 * 2 ** ((np.arange(0, 85) - 0.5) / 12)
    edges = np.unique(np.clip(np.round(fe / (SR / N_FFT)).astype(int), 1, F - 1))
    band = np.clip(np.searchsorted(edges, np.arange(F), side="right") - 1, 0, len(edges) - 1)
    return edges, band


def held_ages(A, edges):
    """For every band and frame: how many seconds that pitch has been sounding in the song itself."""
    T, K = A.shape[1], len(edges)
    b = np.empty((T, K), np.float32)
    for s0 in range(0, T, CHUNK):
        b[s0:s0 + CHUNK] = np.add.reduceat(A[0, s0:s0 + CHUNK] ** 2 + A[1, s0:s0 + CHUNK] ** 2, edges, axis=1)
    floor = 1e-4 * np.percentile(b.max(axis=1), 95)
    dec = np.float32(10 ** (-6 * HOP / (SR * 1.5)))
    age = np.zeros((T, K), np.float32)
    pk, a, dt = np.zeros(K, np.float32), np.zeros(K, np.float32), np.float32(HOP / SR)
    for t in range(T):
        pk = np.maximum(b[t], pk * dec)
        a = np.where((b[t] > 0.25 * pk) & (b[t] > floor), a + dt, a * np.float32(0.7))
        age[t] = a
    return age


def ring(g, t60):
    """Envelope that follows g upward at once and lets go slowly."""
    rel = np.float32(10 ** (-3 * HOP / (SR * t60)))
    out, cur = np.empty_like(g), np.zeros(g.shape[1:], np.float32)
    for t in range(g.shape[0]):
        cur = np.maximum(g[t], cur * rel)
        out[t] = cur
    return out


def sustain(A, act, slow=10.0, busy=3.5, attack=0.25):
    """v1's sustain pedal on the whole mix, in place: long in the quiet, shorter while the song is full."""
    tfac = np.interp(np.log2(np.maximum(FREQS, 20)), np.log2([100, 250, 3000, 10000]), [0.6, 1, 1, 0.55])
    ln_slow = (np.log(10) * -3 * HOP / (SR * slow * tfac)).astype(np.float32)
    ln_fast = (np.log(10) * -3 * HOP / (SR * busy * tfac)).astype(np.float32)
    alpha = np.float32(1 - np.exp(-HOP / (SR * attack)))
    hold, cur = np.zeros((2, F), np.float32), np.zeros((2, F), np.float32)
    for t in range(A.shape[1]):
        g = np.exp((1 - act[t]) * ln_slow + act[t] * ln_fast)
        np.maximum(A[:, t], hold * g, out=hold)
        cur = np.where(hold > cur, cur + alpha * (hold - cur), hold)
        A[:, t] = cur


def ladder(H, Hs, parts, band):
    """Copies of the held spectrum on its own harmonics. parts: (ratio, weight, per-band gain (T,K) or None)."""
    T = H.shape[1]
    W2 = np.zeros((2, T, F), np.float32)
    for r, w, G in parts:
        src = KK / r
        i0 = np.floor(src).astype(np.int64)
        fr = (src - i0).astype(np.float32)
        i1 = np.minimum(i0 + 1, F - 1)
        gain = np.float32(w / np.sqrt(r))
        S = H if r == 1.0 else Hs
        for c in range(2):
            for s0 in range(0, T, CHUNK):
                blk = S[c, s0:s0 + CHUNK]
                if G is not None:
                    blk = blk * G[s0:s0 + CHUNK][:, band]
                W2[c, s0:s0 + CHUNK] += (gain * (blk[:, i0] * (1 - fr) + blk[:, i1] * fr)) ** 2
    return W2


def add_climb(W2, Hs, P, phi, gate, level=0.6, glide=1.0):
    """v1's two glissando voices climbing x1 -> x2 -> x3 -> x4 on the beat grid, let through by `gate`."""
    beat = (frame_times(Hs.shape[1]) - phi) / P
    for off, cycle, gl in ((0.0, 16.0, glide), (10.0, 24.0, 2 * glide)):
        r, amp = f1.gliss_curve(np.mod(beat - off, cycle), gl, cycle)
        amp = level * amp / np.sqrt(r) * gate * ss((r - 1.0) / 0.6)      # silent on the bottom rung (the halo's place); emerges as it rises
        for t in np.nonzero(amp > 1e-3)[0]:
            for c in range(2):
                W2[c, t] += (amp[t] * np.interp(KK / r[t], KK, Hs[c, t])) ** 2


def add_rises(W2, Hs, events):
    """events (t_land, D, amp): whatever is ringing glides up exactly one octave and lands on t_land."""
    tt = frame_times(Hs.shape[1])
    for t_land, D, amp in events:
        j = np.nonzero((tt >= t_land - D) & (tt <= t_land + 1.5))[0]
        u = (tt[j] - (t_land - D)) / D
        r = 2.0 ** ss(u)
        env = amp * np.sin(np.clip(u / 0.6, 0, 1) * np.pi / 2) ** 2 * (1 - ss((tt[j] - t_land) / 1.5)) / np.sqrt(r)
        for q, t in enumerate(j):
            for c in range(2):
                W2[c, t] += (env[q] * np.interp(KK / r[q], KK, Hs[c, t])) ** 2


def render(W2, L, rng, shape=None, tilt=1.5, air=11000.0, blend=0.15):
    """Power spectrogram -> sound, phases scattered (keeps every pitch, loses every edge). W2 becomes magnitudes."""
    out_w = f1.butter_mag(FREQS, 140.0, 2, "hp") * f1.butter_mag(FREQS, air, 3, "lp")
    out_w = out_w * (10 ** (-tilt * np.log2(np.maximum(FREQS, 1000.0) / 1000.0) / 20)).astype(np.float32)
    np.sqrt(W2, out=W2)
    W2 *= out_w[None, None, :]
    if shape is not None:
        for s0 in range(0, W2.shape[1], CHUNK):
            W2[:, s0:s0 + CHUNK] *= shape(s0, min(W2.shape[1], s0 + CHUNK))[None]
    y = np.stack([f1.scatter_synth(W2[c], N_FFT + L, rng)[N_FFT:] for c in range(2)])
    return y + blend * y[::-1]


def pick_partials(Wm, times, rng, lo=1200.0, hi=6500.0):
    """For each time, choose one strong partial that is really there. Returns (t, Hz)."""
    a, b = int(lo / (SR / N_FFT)), int(hi / (SR / N_FFT))
    ref = np.percentile((Wm[0, ::20, a:b] + Wm[1, ::20, a:b]).max(axis=1), 90)
    out = []
    for t in times:
        j = int(round((t * SR + N_FFT / 2) / HOP))
        if not 0 <= j < Wm.shape[1]:
            continue
        m = Wm[0, j, a:b] + Wm[1, j, a:b]
        pk = np.nonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))[0] + 1
        if not len(pk):
            continue
        pk = pk[np.argsort(m[pk])[-6:]]
        if m[pk].max() < 0.05 * ref:
            continue
        k = rng.choice(pk, p=m[pk] / m[pk].sum())
        out.append((float(t), float((a + k) * SR / N_FFT)))
    return out


VOWEL = {"u": [(325, .9), (700, .5), (2700, .25)], "o": [(450, .9), (800, .7), (2830, .3)],
         "a": [(800, .9), (1150, .7), (2900, .45)]}


def vowel_matrix(bw=0.3, floor=0.3):
    """Soft formant shapes (oo, oh, ah) for moving the halo from organ toward voices."""
    f = np.maximum(FREQS, 20.0)
    M = np.zeros((3, F), np.float32)
    for j, v in enumerate("uoa"):
        e = np.full(F, floor)
        for fc, g in VOWEL[v]:
            e = e + g * np.exp(-0.5 * (np.log2(f / fc) / bw) ** 2)
        M[j] = e / e.max()
    return M
