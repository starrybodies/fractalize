"""air.py - the time-domain side of the 9D filter: glints, echo, hall, breaths. All of it processes the song's
own sound; none of it generates a tone."""
import numpy as np
from scipy import signal

from . import halo as f1

SR = f1.SR


def glints(src, events, rng, ref, target_db, n=1024, hop=256):
    """Brief highlights of single partials that are already in `src`: one harmonic catches the light and fades.
    events: (time, Hz). Each glint peaks `target_db` below the level of `ref` around it. Returns only the highlights."""
    L = src.shape[1]
    _, _, Z = signal.stft(src, fs=SR, nperseg=n, noverlap=n - hop, axis=1)        # (2, bins, frames)
    M = np.zeros(Z.shape, np.float32)
    fps, bw = SR / hop, SR / n
    for t0, fc in events:
        tau = rng.uniform(0.25, 0.55)
        j0 = int(t0 * fps)
        nd = min(int(4 * tau * fps), Z.shape[2] - j0)
        if j0 < 0 or nd < 4:
            continue
        env = np.exp(-np.arange(nd) / (tau * fps))
        env[0] *= 0.4
        k0 = fc / bw
        hw = max(1.6, 0.03 * k0)
        ks = np.arange(int(k0 - hw), int(k0 + hw) + 2)
        ks = ks[(ks > 0) & (ks < Z.shape[1])]
        shp = np.clip(0.5 + 0.5 * np.cos(np.pi * (ks - k0) / hw), 0, 1)
        ang = (rng.uniform(-0.8, 0.8) + 1) * np.pi / 4
        cols = j0 + np.arange(nd)
        amp = 2 * float(np.abs(Z[:, ks][:, :, cols]).max())
        a0, a1 = max(0, int((t0 - 0.3) * SR)), min(L, int((t0 + 0.5) * SR))
        local = float(np.sqrt((ref[:, a0:a1] ** 2).mean()))
        gain = float(np.clip(local * 10 ** (target_db / 20) / (amp + 1e-9), 0.3, 10.0))
        for c, g in ((0, np.cos(ang)), (1, np.sin(ang))):
            cur = M[c][np.ix_(ks, cols)]
            M[c][np.ix_(ks, cols)] = np.maximum(cur, (gain * g * shp[:, None] * env[None, :]).astype(np.float32))
    _, y = signal.istft(Z * M, fs=SR, nperseg=n, noverlap=n - hop)
    out = np.zeros((2, L), np.float32)
    m = min(L, y.shape[1])
    out[:, :m] = y[:, :m]
    return out


def hall(x, t60, seed=3):
    ir = f1.make_ir(t60, np.random.default_rng(seed))
    L = x.shape[1]
    return np.stack([signal.oaconvolve(x[c], ir[c])[:L] for c in range(2)]).astype(np.float32)


def pingpong(x, delay_s, feedback, taps=6, lp_hz=3500):
    """Tempo-synced stereo echo; each repeat a little darker and quieter."""
    L = x.shape[1]
    D = int(round(delay_s * SR))
    lp = signal.butter(1, lp_hz, "low", fs=SR, output="sos")
    cur = x.mean(axis=0)
    out = np.zeros_like(x)
    g = 1.0
    for i in range(1, taps + 1):
        cur = signal.sosfilt(lp, cur).astype(np.float32)
        if i > 1:
            g *= feedback
        if i * D >= L:
            break
        ch = i % 2
        out[ch, i * D:] += g * cur[:L - i * D]
        out[1 - ch, i * D:] += 0.3 * g * cur[:L - i * D]
    return out


def breath(out, src, t_on, rel=0.3, t60=2.2, length=1.4, seed=5):
    """An inhale before a phrase: the first moments of the phrase, reverberated and reversed, arriving at t_on.
    Its crest is `rel` times the level of the phrase it announces."""
    s_on, n = int(t_on * SR), int(length * SR)
    if s_on < int(0.5 * SR) or s_on + n > src.shape[1]:
        return
    seg = src[:, s_on:s_on + n].copy()
    pk = float(np.abs(seg).max())
    if pk < 1e-4:
        return
    seg *= np.sqrt(np.clip(np.cos(np.linspace(0, np.pi / 2, n, dtype=np.float32)), 0, 1))
    ir = f1.make_ir(t60, np.random.default_rng(seed))
    wet = np.stack([signal.oaconvolve(seg[c], ir[c]) for c in range(2)]).astype(np.float32)[:, ::-1]
    m = min(wet.shape[1], s_on)
    wet = wet[:, -m:]
    wet *= np.minimum(1.0, np.arange(m, dtype=np.float32) / (0.4 * SR))[None, :]
    fade = int(0.04 * SR)
    wet[:, -fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    out[:, s_on - m:s_on] += rel * pk * wet / (np.abs(wet).max() + 1e-9)


def to_samples(curve, tt, L):
    return np.interp(np.arange(L) / SR, tt, curve).astype(np.float32)


def rms_db(x):
    return 10 * np.log10(float((x.astype(np.float64) ** 2).mean()) + 1e-20)
