"""air.py - the time-domain side of the 9D filter: glints, echo, hall, breaths. All of it processes the song's
own sound; none of it generates a tone."""
import warnings

import numpy as np
from scipy import ndimage, signal

from . import halo as f1

SR = f1.SR


def _span(x, a, b):
    """x[:, a:b], with silence where the range runs past either end."""
    out = np.zeros((x.shape[0], b - a), np.float32)
    lo, hi = max(a, 0), min(b, x.shape[1])
    if hi > lo:
        out[:, lo - a:hi - a] = x[:, lo:hi]
    return out


def glints(src, events, rng, ref, target_db, n=1024, hop=256):
    """Brief highlights of single partials that are already in `src`: one harmonic catches the light and fades.
    events: (time, Hz). Each glint peaks `target_db` below the level of `ref` around it. Returns only the highlights.

    Glints are short and sparse, so each group of overlapping ones is analysed over its own few seconds rather than
    the whole song: the result matches a whole-song analysis, and memory no longer grows with the song's length."""
    L = src.shape[1]
    fps, bw = SR / hop, SR / n
    F = n // 2 + 1
    Lb = L + 2 * (n // 2)                                   # the frames a whole-song analysis would have
    T = (Lb + (-(Lb - n)) % hop - n) // hop + 1
    plan = []
    for t0, fc in events:
        tau = rng.uniform(0.25, 0.55)
        j0 = int(t0 * fps)
        nd = min(int(4 * tau * fps), T - j0)
        if j0 < 0 or nd < 4:
            continue
        env = np.exp(-np.arange(nd) / (tau * fps))
        env[0] *= 0.4
        k0 = fc / bw
        hw = max(1.6, 0.03 * k0)
        ks = np.arange(int(k0 - hw), int(k0 + hw) + 2)
        ks = ks[(ks > 0) & (ks < F)]
        shp = np.clip(0.5 + 0.5 * np.cos(np.pi * (ks - k0) / hw), 0, 1)
        ang = (rng.uniform(-0.8, 0.8) + 1) * np.pi / 4
        plan.append((j0, nd, t0, ks, shp, env, ang))
    groups = []                                             # glints that share frames are shaped together
    for e in sorted(plan, key=lambda e: e[0]):
        if groups and e[0] < groups[-1][1]:
            groups[-1][0].append(e)
            groups[-1][1] = max(groups[-1][1], e[0] + e[1])
        else:
            groups.append([[e], e[0] + e[1]])
    out = np.zeros((2, L), np.float32)
    pad = n // hop                                          # enough neighbouring frames that the overlap-add is whole
    for grp, jb in groups:
        fa, fb = max(0, grp[0][0] - pad), min(T, jb + pad)
        s0 = fa * hop - n // 2                              # where frame fa starts, in song samples
        seg = _span(src, s0, (fb - 1) * hop - n // 2 + n)
        _, _, Z = signal.stft(seg, fs=SR, nperseg=n, noverlap=n - hop, boundary=None, padded=False, axis=1)
        M = np.zeros(Z.shape, np.float32)
        for j0, nd, t0, ks, shp, env, ang in grp:
            cols = j0 - fa + np.arange(nd)
            amp = 2 * float(np.abs(Z[:, ks][:, :, cols]).max())
            a0, a1 = max(0, int((t0 - 0.3) * SR)), min(L, int((t0 + 0.5) * SR))
            local = float(np.sqrt((ref[:, a0:a1] ** 2).mean()))
            gain = float(np.clip(local * 10 ** (target_db / 20) / (amp + 1e-9), 0.3, 10.0))
            for c, g in ((0, np.cos(ang)), (1, np.sin(ang))):
                cur = M[c][np.ix_(ks, cols)]
                M[c][np.ix_(ks, cols)] = np.maximum(cur, (gain * g * shp[:, None] * env[None, :]).astype(np.float32))
        with warnings.catch_warnings():                     # the window edges it warns about lie outside what is kept
            warnings.simplefilter("ignore", UserWarning)
            _, y = signal.istft(Z * M, fs=SR, nperseg=n, noverlap=n - hop, boundary=False)
        lo, hi = max(0, s0), min(L, s0 + y.shape[1])
        out[:, lo:hi] += y[:, lo - s0:hi - s0]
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


def sidechain(kicks, L, P, depth_db, makeup_db=1.5):
    """Gain (L,) that dips the layer under each kick and lets it swell back before the next, the way house
    producers sidechain their pads. kicks: (times, weights 0..1); a weight of 1 dips by depth_db. Up to
    makeup_db of what the dips take is given back between the kicks, so the layer moves without receding."""
    g = np.ones(L, np.float32)
    times, w = kicks
    if depth_db <= 0 or not len(times):
        return g
    na = int(0.004 * SR)                                 # in fast, hold through the kick's body, out slowly
    nh = int(float(np.clip(0.1 * P, 0.03, 0.07)) * SR)
    nr = int(float(np.clip(0.5 * P, 0.15, 0.35)) * SR)
    shape = np.concatenate([np.sin(np.linspace(0, np.pi / 2, na)) ** 2, np.ones(nh),
                            0.5 + 0.5 * np.cos(np.linspace(0, np.pi, nr))]).astype(np.float32)
    for t0, wk in zip(times, w):
        i = int((t0 - 0.008) * SR)                       # the onset is found a few ms in; dip from the hit itself
        if i < 0 or i >= L or wk < 0.02:
            continue
        seg = 1 - (1 - 10 ** (-depth_db * wk / 20)) * shape
        j = min(L, i + len(seg))
        np.minimum(g[i:j], seg[:j - i], out=g[i:j])
    if makeup_db > 0:
        avg = ndimage.uniform_filter1d(g, int(2 * P * SR), mode="nearest")
        g *= np.clip(1 / avg, 1, 10 ** (makeup_db / 20)).astype(np.float32)
    return g


def loudness_db(x):
    """Level as loudness meters hear it (roughly K-weighted): sub-bass counts for little, presence for a bit more."""
    y = signal.sosfilt(signal.butter(2, 100, "high", fs=SR, output="sos"), x, axis=1)
    y = y + 0.58 * signal.sosfilt(signal.butter(1, 1500, "high", fs=SR, output="sos"), y, axis=1)
    return 10 * np.log10(float((y.astype(np.float64) ** 2).mean()) + 1e-20)


def ceiling_gain(dry, layer, free, ceil_db, n_song, win=3.0, hop=0.25):
    """Per-sample gain that keeps `layer` at least -ceil_db dB under the song's level over the last few seconds,
    wherever the music is playing. `free` lists (t0, t1) spans where the layer may ring above the song (pauses that
    end a phrase, the ending). Returns (gain or None if no reduction is needed anywhere, largest reduction in dB,
    share of the song reduced)."""
    hp = signal.butter(2, 100, "high", fs=SR, output="sos")
    sh = signal.butter(1, 1500, "high", fs=SR, output="sos")
    h = int(hop * SR)

    def level(x):                                   # roughly K-weighted, as loudness meters hear it
        y = signal.sosfilt(hp, x, axis=1)
        y = y + 0.58 * signal.sosfilt(sh, y, axis=1)
        p = (y.astype(np.float64) ** 2).mean(axis=0)
        n = len(p) // h
        b = p[:n * h].reshape(n, h).mean(axis=1)
        return 10 * np.log10(ndimage.uniform_filter1d(b, int(win / hop), mode="nearest") + 1e-12)

    sd, sl = level(dry[:, :n_song]), level(layer[:, :n_song])
    tb = (np.arange(len(sd)) + 0.5) * hop
    red = ndimage.maximum_filter1d(np.maximum(sl - sd - ceil_db, 0.0), int(win / hop), mode="nearest")
    for t0, t1 in free:
        red[(tb >= t0) & (tb <= t1)] = 0.0
    red[sd < sd.max() - 45] = 0.0                   # near-silence: nothing to sit under
    red = ndimage.uniform_filter1d(red, int(1.0 / hop), mode="nearest")
    red[red < 1e-6] = 0.0
    if not red.any():
        return None, 0.0, 0.0
    gain = np.ones(layer.shape[1], np.float32)
    gain[:n_song] = np.interp(np.arange(n_song) / SR, tb, 10 ** (-red / 20))
    return gain, float(red.max()), float((red > 0.1).mean())


def to_samples(curve, tt, L):
    return np.interp(np.arange(L) / SR, tt, curve).astype(np.float32)


def rms_db(x):
    return 10 * np.log10(float((x.astype(np.float64) ** 2).mean()) + 1e-20)
