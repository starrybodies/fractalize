#!/usr/bin/env python3
"""
halo.py - fractalize v1, the original halo. The later stages build on its spectral helpers.

Folds a song onto itself. The original plays untouched; underneath it the
filter grows a second, self-similar layer made only from the song's own notes:

  1. SUSTAIN   every tonal partial is caught and held (a sustain pedal on the
               whole mix), then re-voiced with scattered phases so it becomes
               a choir-like halo instead of a copy.
  2. FRACTAL   the halo is copied onto itself up the harmonic series
               (x2, x3, x4, x8), each copy quieter (1/f) and arriving later,
               with the gaps between arrivals halving each time.
  3. GLISSANDO two voices climb that same ladder 1 -> 2 -> 3 -> 4, sliding
               between rungs in time with the song's beat.
  4. ECHO      the tonal part of the song (no drums, no consonants) goes
               through a tempo-synced ping-pong delay into a long soft hall.

Usage:
  fractalize-v1 in.mp3 out.mp3
  fractalize-v1 in.wav out.wav --depth 1.3 --sustain 12 --stem halo.wav

Needs: numpy, scipy, ffmpeg on PATH.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy.fft as sfft
from scipy import ndimage, signal
from scipy.io import wavfile

SR = 48000
N_FFT = 8192
HOP = 1024
F = N_FFT // 2 + 1
WIN = signal.get_window("hann", N_FFT, fftbins=True).astype(np.float32)
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR).astype(np.float32)
CHUNK = 1024  # frames per block; must be a multiple of N_FFT // HOP


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------- io
def decode(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


def lufs(path):
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128", "-f", "null", "-"],
        stderr=subprocess.PIPE, text=True).stderr
    m = re.findall(r"I:\s+(-?\d+\.\d+) LUFS", out)
    return float(m[-1]) if m else None


# --------------------------------------------------------------- stft
def stft(x):
    T = 1 + (len(x) - N_FFT) // HOP
    out = np.empty((T, F), np.complex64)
    base = np.arange(N_FFT)[None, :]
    for a in range(0, T, CHUNK):
        b = min(T, a + CHUNK)
        idx = (np.arange(a, b) * HOP)[:, None] + base
        out[a:b] = sfft.rfft(x[idx] * WIN, axis=1, workers=2)
    return out


def _ola(frames, a, y):
    R = N_FFT // HOP
    for j in range(R):
        sel = frames[j::R]
        if sel.size:
            s = (a + j) * HOP
            y[s:s + sel.size] += sel.reshape(-1)


def istft(X, length):
    """Coherent resynthesis (original phases)."""
    y = np.zeros(X.shape[0] * HOP + N_FFT, np.float32)
    for a in range(0, X.shape[0], CHUNK):
        fr = sfft.irfft(X[a:a + CHUNK], n=N_FFT, axis=1, workers=2).astype(np.float32) * WIN
        _ola(fr, a, y)
    y /= (WIN ** 2).sum() / HOP
    return y[:length]


def scatter_synth(W, length, rng):
    """Resynthesis with scattered phases: keeps every pitch, loses every edge."""
    y = np.zeros(W.shape[0] * HOP + N_FFT, np.float32)
    for a in range(0, W.shape[0], CHUNK):
        m = W[a:a + CHUNK]
        ph = rng.random(m.shape, dtype=np.float32) * np.float32(2 * np.pi)
        spec = (m * np.cos(ph)).astype(np.complex64)
        spec.imag = m * np.sin(ph)
        spec[:, 0] = 0
        spec[:, -1] = 0
        fr = sfft.irfft(spec, n=N_FFT, axis=1, workers=2).astype(np.float32) * WIN
        _ola(fr, a, y)
    y *= np.sqrt(N_FFT * HOP) / (WIN ** 2).sum()
    return y[:length]


# -------------------------------------------------------------- tempo
def estimate_beat(mono, period=None):
    """Returns (beat period in s, phase in s). Rough global grid; fine for loose music.
    `period` (s) is a tempo hint, e.g. from --bpm: it is only fine-tuned (within 2%) before the phase is found."""
    n, hop = 1024, 256
    win = np.hanning(n).astype(np.float32)
    T = 1 + (len(mono) - n) // hop
    flux = np.zeros(T, np.float32)
    prev = None
    peak = None
    base = np.arange(n)[None, :]
    for a in range(0, T, 8192):
        b = min(T, a + 8192)
        idx = (np.arange(a, b) * hop)[:, None] + base
        mag = np.abs(sfft.rfft(mono[idx] * win, axis=1, workers=2))
        if peak is None:
            peak = max(float(np.abs(mono).max()) * n / 4, 1e-9)
        lm = np.log1p(1000 * mag / peak)
        d = np.diff(lm, axis=0, prepend=lm[:1] if prev is None else prev)
        flux[a:b] = np.maximum(d, 0).sum(axis=1)
        prev = lm[-1:]
    fr = SR / hop
    k = int(fr * 0.5)
    flux = np.maximum(flux - np.convolve(flux, np.ones(k) / k, mode="same"), 0)
    nf = sfft.next_fast_len(2 * T)
    S = sfft.rfft(flux, nf)
    ac = sfft.irfft(np.abs(S) ** 2, nf)[:T]
    ac /= ac[0] + 1e-12
    lags = np.arange(T) / fr
    if period is None:
        lo, hi = int(0.3 * fr), int(1.0 * fr)
        prior = np.exp(-0.5 * (np.log2(lags[lo:hi] / 0.5) / 0.6) ** 2)
        p0 = lags[lo + int(np.argmax(ac[lo:hi] * prior))]
        cand = p0 * np.linspace(0.97, 1.03, 601)
    else:
        cand = float(period) * np.linspace(0.98, 1.02, 401)
    mult = np.arange(1, 17)
    score = [np.interp(mult * p * fr, np.arange(T), ac).sum() for p in cand]
    P = float(cand[int(np.argmax(score))])
    best, phi = -1, 0.0
    for off in np.arange(0, P, 1 / fr):
        pos = np.round((off + np.arange(0, lags[-1] - P, P)) * fr).astype(int)
        s = flux[pos[pos < T]].sum()
        if s > best:
            best, phi = s, float(off)
    return P, phi


# ------------------------------------------------------------ helpers
def butter_mag(f, fc, order, kind):
    f = np.maximum(f, 1e-3)
    ratio = (fc / f) if kind == "hp" else (f / fc)
    return (1 / np.sqrt(1 + ratio ** (2 * order))).astype(np.float32)


def make_ir(t60, rng):
    n = int(SR * t60 * 1.15)
    t = np.arange(n) / SR
    noise = rng.standard_normal((2, n)).astype(np.float32)
    lo = signal.sosfilt(signal.butter(2, 400, "low", fs=SR, output="sos"), noise)
    hi = signal.sosfilt(signal.butter(2, 3500, "high", fs=SR, output="sos"), noise)
    mid = noise - lo - hi
    ir = (lo * np.exp(-6.91 * t / (0.8 * t60)) + mid * np.exp(-6.91 * t / t60)
          + hi * np.exp(-6.91 * t / (0.45 * t60)))
    pre, rise = int(0.025 * SR), int(0.09 * SR)
    env = np.zeros(n, np.float32)
    env[pre:pre + rise] = np.sin(np.linspace(0, np.pi / 2, rise)) ** 2
    env[pre + rise:] = 1
    ir = (ir * env).astype(np.float32)
    return ir / np.sqrt((ir ** 2).sum(axis=1, keepdims=True))


def rms_db(x):
    return 10 * np.log10(float((x.astype(np.float64) ** 2).mean()) + 1e-20)


def gliss_curve(u, glide_beats, cycle):
    """u = position (beats) in one climb of length `cycle`. Returns (ratio, amplitude).
    The climb has four rungs (x1, x2, x3, x4); each rung is held, then slides to the next."""
    seg_len = cycle / 4
    seg = np.minimum(np.floor(u / seg_len).astype(int), 3)
    x = u - seg_len * seg
    r0 = np.array([1.0, 2.0, 3.0, 4.0])[seg]
    r1 = np.array([2.0, 3.0, 4.0, 4.0])[seg]
    s = np.clip((x - (seg_len - glide_beats)) / glide_beats, 0, 1)
    s = s * s * (3 - 2 * s)
    r = r0 * (r1 / r0) ** s
    amp = np.clip(u / 1.5, 0, 1) * np.clip((cycle - u) / 1.5, 0, 1)
    amp = np.sin(amp * np.pi / 2) ** 2
    return r, amp * r ** -0.75


def sharpen(A):
    """Keep the tops of the partials, drop their skirts, so copies stay pitched when stretched."""
    S = np.empty_like(A)
    for c in range(A.shape[0]):
        for s0 in range(0, A.shape[1], CHUNK):
            blk = A[c, s0:s0 + CHUNK]
            mx = ndimage.maximum_filter1d(blk, size=5, axis=1)
            S[c, s0:s0 + CHUNK] = 1.15 * blk * (blk / (mx + 1e-12))
    return S


# ---------------------------------------------------------------- main
def fractalize(x, a):
    rng = np.random.default_rng(a.seed)
    N = x.shape[1]
    tail = int(a.tail * SR)
    L = N + tail
    xp = np.zeros((2, N_FFT + L + N_FFT), np.float32)
    xp[:, N_FFT:N_FFT + N] = x

    # tempo grid
    if a.bpm:
        P, phi = 60.0 / a.bpm, 0.0
    else:
        P, phi = estimate_beat(x.mean(axis=0))
    log(f"beat {P:.4f}s  ({60 / P:.2f} bpm)  phase {phi:.3f}s")

    # analysis
    X = np.stack([stft(xp[0]), stft(xp[1])])           # (2, T, F)
    T = X.shape[1]
    log(f"frames {T}")
    mm = (np.abs(X[0]) + np.abs(X[1])) * 0.5            # (T, F)

    # what is a note and what is a hit: steady in time vs. broad in frequency
    md = mm[::2]
    Hm = ndimage.median_filter(md, size=(9, 1), mode="nearest")
    Pm = ndimage.median_filter(md, size=(1, 31), mode="nearest")
    mask = Hm ** 2 / (Hm ** 2 + (1.5 * Pm) ** 2 + 1e-20)
    mask = np.repeat(mask, 2, axis=0)[:T]
    Hup = np.repeat(Hm, 2, axis=0)[:T]
    del md, Pm, Hm
    clip = np.minimum(1.0, 1.5 * Hup / (mm + 1e-12)).astype(np.float32)
    mask = (mask * clip).astype(np.float32)
    del Hup, clip, mm
    log("tonal mask done")

    # the tonal song, kept coherent, for the echo + hall
    harm = np.stack([istft(X[c] * mask, N_FFT + L)[N_FFT:] for c in range(2)])   # (2, L)

    A = np.abs(X)
    del X
    A *= mask[None]
    A *= butter_mag(FREQS, 110.0, 2, "hp")[None, None, :]
    del mask

    # how busy the song is right now (0 quiet .. 1 full)
    e = (A ** 2).sum(axis=2).mean(axis=0)
    k = max(1, int(0.3 * SR / HOP))
    e = np.convolve(e, np.ones(k) / k, mode="same")
    eref = np.percentile(e[e > 1e-5 * e.max()], 70)
    act = (e / (e + eref)).astype(np.float32)

    # 1. SUSTAIN: peak-hold with slow release, soft attack
    tfac = np.interp(np.log2(np.maximum(FREQS, 20)), np.log2([100, 250, 3000, 10000]), [0.6, 1, 1, 0.55])
    ln_slow = (np.log(10) * -3 * HOP / (SR * a.sustain * tfac)).astype(np.float32)
    ln_fast = (np.log(10) * -3 * HOP / (SR * a.sustain_busy * tfac)).astype(np.float32)
    alpha = np.float32(1 - np.exp(-HOP / (SR * a.attack)))
    hold = np.zeros((2, F), np.float32)
    cur = np.zeros((2, F), np.float32)
    for t in range(T):
        g = np.exp((1 - act[t]) * ln_slow + act[t] * ln_fast)
        np.maximum(A[:, t], hold * g, out=hold)
        cur = np.where(hold > cur, cur + alpha * (hold - cur), hold)
        A[:, t] = cur
    log("sustain done")

    # 2. FRACTAL: copies up the harmonic series, 1/f weighted, Zeno-timed
    fpb = P * SR / HOP                                   # frames per beat
    layers = [  # (ratio, weight, delay in beats)
        (1.0, 1.00, 0.0),
        (2.0, 0.40 * a.shimmer, 1.0),
        (3.0, 0.20 * a.shimmer, 1.5),
        (4.0, 0.20 * a.shimmer, 1.75),
        (8.0, 0.08 * a.shimmer, 1.9375),
    ]
    kk = np.arange(F, dtype=np.float64)
    As = sharpen(A)
    W2 = np.zeros((2, T, F), np.float32)
    for r, w, db_ in layers:
        if w <= 0:
            continue
        d = int(round(db_ * fpb))
        src = kk / r
        i0 = np.floor(src).astype(np.int64)
        fr = (src - i0).astype(np.float32)
        i1 = np.minimum(i0 + 1, F - 1)
        gain = np.float32(w / np.sqrt(r))
        S = A if r == 1.0 else As
        for c in range(2):
            for s0 in range(0, T - d, CHUNK):
                s1 = min(T - d, s0 + CHUNK)
                blk = S[c, s0:s1]
                lay = blk[:, i0] * (1 - fr) + blk[:, i1] * fr
                W2[c, s0 + d:s1 + d] += (gain * lay) ** 2
    log("harmonic copies done")

    # 3. GLISSANDO: two voices climbing 1 -> 2 -> 3 -> 4 on the beat grid.
    #    Different cycle lengths (16 and 24 beats) so the pattern only repeats every 48 beats.
    if a.gliss > 0:
        tt = (np.arange(T) * HOP - N_FFT / 2) / SR
        beat = (tt - phi) / P
        for off, cycle, glide in ((0.0, 16.0, a.glide), (10.0, 24.0, 2 * a.glide)):
            r, amp = gliss_curve(np.mod(beat - off, cycle), glide, cycle)
            amp = (0.6 * a.gliss * amp / np.sqrt(r)).astype(np.float32)
            for t in np.nonzero(amp > 1e-3)[0]:
                src = kk / r[t]
                for c in range(2):
                    W2[c, t] += (amp[t] * np.interp(src, kk, As[c, t])) ** 2
        log("glissando done")
    del As
    del A

    out_w = butter_mag(FREQS, 140.0, 2, "hp") * butter_mag(FREQS, a.air, 3, "lp")
    # soften the top: sustained tones in the 2-6 kHz range tire the ear quickly
    out_w = out_w * (10 ** (-a.tilt * np.log2(np.maximum(FREQS, 1000.0) / 1000.0) / 20)).astype(np.float32)
    np.sqrt(W2, out=W2)
    W2 *= out_w[None, None, :]
    halo = np.stack([scatter_synth(W2[c], N_FFT + L, rng)[N_FFT:] for c in range(2)])
    del W2
    halo = halo + a.width_blend * halo[::-1]
    log("halo synthesized")

    # 4. ECHO + hall, fed by the tonal song only
    sos = signal.butter(2, [250, 5000], "band", fs=SR, output="sos")
    hbp = signal.sosfilt(sos, harm, axis=1).astype(np.float32)
    D = int(round(a.echo_beats * P * SR))
    mono = hbp.mean(axis=0)
    echo = np.zeros_like(hbp)
    lp = signal.butter(1, 3500, "low", fs=SR, output="sos")
    g, curm = 1.0, mono
    for i in range(1, 7):
        curm = signal.sosfilt(lp, curm).astype(np.float32)
        if i > 1:
            g *= a.feedback
        if i * D >= L:
            break
        ch = i % 2
        echo[ch, i * D:] += g * curm[:L - i * D]
        echo[1 - ch, i * D:] += 0.3 * g * curm[:L - i * D]
    ir = make_ir(a.hall, rng)
    bus = 0.6 * hbp + echo
    space = np.stack([signal.oaconvolve(bus[c], ir[c])[:L] for c in range(2)]).astype(np.float32)
    space += 0.5 * echo
    del hbp, echo, bus, harm
    log("echo + hall done")

    # calibrate the layers against the song itself, so depth means the same on any track
    dry = xp[:, N_FFT:N_FFT + L]
    ref = rms_db(dry[:, :N])
    halo *= 10 ** ((ref + a.halo_db - rms_db(halo[:, :N])) / 20)
    space *= 10 ** ((ref + a.space_db * 1.0 - rms_db(space[:, :N])) / 20)
    wet = halo + a.echo * space
    del halo, space

    # step back a little while the song is speaking, bloom in the gaps
    ta = (np.arange(T) * HOP - N_FFT / 2) / SR
    duck = 1 - a.duck * np.interp(np.arange(L) / SR, ta, act)
    wet *= duck.astype(np.float32)[None, :]
    wet *= a.depth

    fade = int(3 * SR)
    wet[:, -fade:] *= np.linspace(1, 0, fade, dtype=np.float32) ** 2
    mix = dry + wet
    # trim the silence left once the halo has rung out
    env = np.abs(mix).max(axis=0)
    loud = np.nonzero(env > env.max() * 10 ** (-66 / 20))[0]
    end = min(L, int(loud[-1]) + int(1.5 * SR)) if len(loud) else L
    end = max(end, N)
    f2 = int(1.0 * SR)
    mix, wet = mix[:, :end].copy(), wet[:, :end].copy()
    ramp = np.linspace(1, 0, f2, dtype=np.float32)
    if end > N + f2:
        mix[:, -f2:] *= ramp
        wet[:, -f2:] *= ramp
    return mix, wet


def main():
    p = argparse.ArgumentParser(description="9th-dimension fractal filter")
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--stem", help="also write the added layer on its own")
    p.add_argument("--depth", type=float, default=1.0, help="overall amount of the added layer")
    p.add_argument("--sustain", type=float, default=10.0, help="seconds notes ring on in the quiet")
    p.add_argument("--sustain-busy", type=float, default=3.5, help="seconds notes ring on while the song is full")
    p.add_argument("--attack", type=float, default=0.25, help="seconds for the halo to swell in")
    p.add_argument("--shimmer", type=float, default=1.0, help="level of the harmonic-series copies")
    p.add_argument("--gliss", type=float, default=1.0, help="level of the glissando voices (0 = off)")
    p.add_argument("--glide", type=float, default=1.0, help="length of each slide, in beats")
    p.add_argument("--echo", type=float, default=1.0, help="level of the echo + hall")
    p.add_argument("--echo-beats", type=float, default=0.75)
    p.add_argument("--feedback", type=float, default=0.5)
    p.add_argument("--hall", type=float, default=4.0, help="hall decay, seconds")
    p.add_argument("--air", type=float, default=11000.0, help="top of the halo, Hz")
    p.add_argument("--duck", type=float, default=0.1, help="how far the layer steps back when the song is full")
    p.add_argument("--halo-db", type=float, default=-9.5, help="halo level relative to the song, dB")
    p.add_argument("--tilt", type=float, default=1.5, help="dB per octave taken off the halo above 1 kHz")
    p.add_argument("--width-blend", type=float, default=0.15, help="0 = fully wide halo, 1 = mono")
    p.add_argument("--space-db", type=float, default=-15.0, help="echo + hall level relative to the song, dB")
    p.add_argument("--tail", type=float, default=12.0, help="seconds of ring-out after the song ends")
    p.add_argument("--bpm", type=float, default=0.0, help="override tempo detection")
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--title", default="")
    a = p.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("fractalize needs ffmpeg on your PATH: https://ffmpeg.org/download.html")

    x = decode(a.inp)
    log(f"loaded {x.shape[1] / SR:.1f}s")
    mix, wet = fractalize(x, a)

    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "mix.wav")
        wavfile.write(tmp, SR, mix.T.astype(np.float32))
        li, lo = lufs(a.inp), lufs(tmp)
        gain = (li - lo) if (li is not None and lo is not None) else 0.0
        log(f"loudness in {li} LUFS, mix {lo} LUFS, gain {gain:+.2f} dB")
        is_mp3 = a.out.lower().endswith(".mp3")
        ceiling = 0.84 if is_mp3 else 0.89   # mp3 encoding overshoots a little
        af = f"volume={gain:.2f}dB,alimiter=limit={ceiling}:attack=5:release=80:level=0"
        codec = ["-c:a", "libmp3lame", "-b:a", "320k"] if is_mp3 else ["-c:a", "pcm_s24le"]
        meta = ["-metadata", f"title={a.title}"] if a.title else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-af", af, *codec, *meta, a.out], check=True)
        if a.stem:
            tmp2 = os.path.join(td, "wet.wav")
            wavfile.write(tmp2, SR, wet.T.astype(np.float32))
            codec = ["-c:a", "libmp3lame", "-b:a", "320k"] if a.stem.lower().endswith(".mp3") else ["-c:a", "pcm_s24le"]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp2, "-af", f"volume={gain:.2f}dB", *codec, a.stem], check=True)
    log("wrote", a.out)


if __name__ == "__main__":
    main()
