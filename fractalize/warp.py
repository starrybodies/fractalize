"""warp.py - time dilation. Around the song's pauses the whole piece slows down and sinks a little in pitch,
is held, then picks back up. Song and layer are warped as one, so they stay in tune with each other, and the
pitch is back to true by the time the next phrase lands. Everywhere else the audio is left untouched.

Tempo and pitch move together but by different amounts (a real tape slowing 25% would drop a major third):
  tonal part       phase vocoder, phases locked around each partial, one rotation shared by both channels
  percussive part  plain overlap-add with short frames, so hits stay hits
  pitch            true varispeed (resampling), as on tape
"""
import numpy as np
import scipy.fft as sfft
from scipy import ndimage, signal

SR = 48000
N, HS = 4096, 512          # tonal frame / hop
NP, HP = 256, 128          # percussive frame / hop (HS = 4 * HP)
RELOCK = 0.06              # radians per frame: how gently phases are walked back to the original afterwards


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def plan(R, n_song, n_total, dilate, bend):
    """Where time bends. Returns grid times, speed (1 = normal), pitch offset in cents, and the events."""
    t = np.arange(0, n_total + HP, HP) / SR
    end = n_song / SR
    ends = set(R["ends"])                  # a pause counts only when it ends a phrase, not inside a quiet passage
    ev = []
    for g0, g1 in R["gaps"]:
        if g1 >= end - 0.5:
            ev.append(("ending", g0, g1, 0.8))
        elif g1 - g0 >= 1.0 and g0 > 2.0 and g0 in ends:
            after = (R["t"] >= g1) & (R["t"] < g1 + 1.0)            # how hard the music comes back in
            hit = float(np.asarray(R["Ef"])[after].mean()) if after.any() else 0.0
            ev.append(("drop" if hit >= 0.8 else "pause", g0, g1, float(np.clip(0.3 + 0.7 * (g1 - g0 - 1.0) / 2.5, 0.3, 1.0))))
    if not any(k == "ending" for k, *_ in ev):
        ev.append(("ending", end - 0.5, end, 0.8))
    # where there are no pauses for a long time, the deepest breath points get a shallow dip
    Ef = ndimage.uniform_filter1d(np.asarray(R["Ef"], np.float64), int(0.5 * SR / 1024))
    pk, pr = signal.find_peaks(-Ef, prominence=0.45)
    kept = R.get("keeps_time")
    for i in pk[np.argsort(-pr["prominences"])]:
        tp = float(R["t"][i])
        far = all(max(a - tp, tp - b, 0) > (25 if k == "breath" else 15) for k, a, b, _ in ev)
        steady = kept is not None and float(np.interp(tp, R["t"], kept)) >= 0.5   # a groove that keeps time
        if 5 < tp < end - 10 and far and not steady:
            ev.append(("breath", tp - 0.3, tp + 0.3, 0.3))
    if R.get("fold"):                                      # the fold replaces whatever bend sat at the return
        tc, k = R["fold"]
        ev = [e for e in ev if not (e[0] != "ending" and tc - 8.0 <= e[2] <= tc + 2.0)]
        ev.append(("fold", tc - 2.2, tc, 1.0 + 0.35 * k))
    slow, sink = np.zeros(len(t)), np.zeros(len(t))
    for kind, c0, c1, d in ev:
        if kind == "ending":                       # a ritardando that never picks back up; pitch stays true
            slow = np.maximum(slow, d * ss((t - (c0 - 2.5)) / 4.5))
            continue
        tm = c0 + 0.4 * (c1 - c0)

        def dip(a, b):
            return np.where(t < tm, ss((t - a) / (tm - a)), 1 - ss((t - tm) / (b - tm)))
        if kind in ("drop", "fold"):               # a hard entry lands exactly in time and in tune
            slow = np.maximum(slow, d * dip(c0 - 1.4, c1))
            sink = np.maximum(sink, d * dip(c0 - 0.8, c1))
            continue
        slow = np.maximum(slow, d * dip(c0 - 1.4, c1 + 0.9))                      # slows through the last notes
        sink = np.maximum(sink, d * dip(c0 - 0.8, c1 + (0.45 if kind == "breath" else 0.15)))   # true again on entry
    return t, np.maximum(1 - dilate * slow, 0.25), -bend * sink, sorted(ev, key=lambda e: e[1])


def hpss(x):
    """Split into tonal and percussive parts that add back up to x exactly."""
    _, _, Z = signal.stft(x, fs=SR, nperseg=2048, noverlap=1536, axis=1)
    mag = np.abs(Z).sum(axis=0)
    H = ndimage.median_filter(mag, size=(1, 17))
    P = ndimage.median_filter(mag, size=(17, 1))
    _, xh = signal.istft(Z * (H ** 2 / (H ** 2 + P ** 2 + 1e-12))[None], fs=SR, nperseg=2048, noverlap=1536)
    out = np.zeros_like(x)
    m = min(x.shape[1], xh.shape[1])
    out[:, :m] = xh[:, :m]
    return out, x - out


def pv(x, a_pos, relock_from, relock_end):
    """Phase vocoder with identity phase locking. Frame m is read at a_pos[m] and written at m*HS."""
    C = x.shape[0]
    win = signal.get_window("hann", N, fftbins=True).astype(np.float32)
    xp = np.concatenate([np.zeros((C, HS), np.float32), x, np.zeros((C, N), np.float32)], axis=1)
    y = np.zeros((C, (len(a_pos) - 1) * HS + N), np.float32)
    wsum = np.zeros(y.shape[1], np.float32)
    kk = np.arange(N // 2 + 1)
    Yprev = None
    for m, a in enumerate(a_pos):
        X2 = sfft.rfft(xp[:, a + HS:a + HS + N] * win, axis=1)
        Y = X2
        if Yprev is not None and a < relock_end:
            X1 = sfft.rfft(xp[:, a:a + N] * win, axis=1)                 # the same place one hop earlier
            mag = np.abs(X2).sum(axis=0)
            c = mag[2:-2]
            pk = np.nonzero((c > mag[1:-3]) & (c > mag[:-4]) & (c >= mag[3:-1]) & (c >= mag[4:]))[0] + 2
            if len(pk):
                own = np.searchsorted((pk[:-1] + pk[1:]) // 2 + 1, kk, side="right")
                th = np.angle((Yprev[:, pk] * np.conj(X1[:, pk])).sum(axis=0))
                if a >= relock_from:
                    th = th - np.clip(th, -RELOCK, RELOCK)
                Y = X2 * np.exp(1j * th).astype(np.complex64)[own][None, :]
        Yprev = Y
        y[:, m * HS:m * HS + N] += sfft.irfft(Y, n=N, axis=1).astype(np.float32) * win
        wsum[m * HS:m * HS + N] += win ** 2
    return y / np.maximum(wsum, 1e-3)


def ola(x, a_pos):
    """Overlap-add with short frames and no phase processing: for the percussive part."""
    win = signal.get_window("hann", NP, fftbins=True).astype(np.float32)
    xp = np.concatenate([x, np.zeros((x.shape[0], NP), np.float32)], axis=1)
    fr = xp[:, np.asarray(a_pos)[:, None] + np.arange(NP)[None, :]] * win        # (C, frames, NP)
    y = np.zeros((x.shape[0], (len(a_pos) + 1) * HP), np.float32)
    ev, od = fr[:, 0::2], fr[:, 1::2]
    y[:, :ev.shape[1] * NP] += ev.reshape(x.shape[0], -1)
    y[:, HP:HP + od.shape[1] * NP] += od.reshape(x.shape[0], -1)
    return y


def varispeed(y, p):
    """Resample by the pitch ratio p (per sample of y). The total shift is made a whole number of samples."""
    M = y.shape[1]
    v = np.arange(M, dtype=np.float64)
    u = np.concatenate([[0.0], np.cumsum(1.0 / p[:-1])])
    E = u[-1] - v[-1]
    Ei = int(round(E))
    if E > 1e-9:
        u = v + (u - v) * (Ei / E)
    q = 4 * np.interp(np.arange(M + Ei, dtype=np.float64), u, v)
    y4 = signal.resample_poly(y, 4, 1, axis=1)
    i = np.clip(np.floor(q).astype(np.int64), 1, 4 * M - 3)
    f = (q - i).astype(np.float32)
    a, b, c, d = y4[:, i - 1], y4[:, i], y4[:, i + 1], y4[:, i + 2]
    return (b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))).astype(np.float32), Ei


def region(x, s_at, c_at, warp_end):
    """Warp one stretch of audio. s_at / c_at give speed and cents at a position (samples) inside x.
    Returns the warped audio and D: at its far end, output sample n is input sample n - D."""
    Lr = x.shape[1]
    pos, p_ = [], 0.0
    while p_ <= Lr - N:
        pos.append(p_)
        p_ += HP * float(s_at(p_) / 2 ** (c_at(p_) / 1200))          # stretch carries what the resampler will not
    pos = np.array(pos[:4 * ((len(pos) - 1) // 4) + 1])
    a_pos = np.round(pos).astype(np.int64)
    xh, xq = hpss(x)
    J = len(pos) - 1
    y = pv(xh, a_pos[::4], warp_end, warp_end + int(0.75 * SR))[:, :J * HP] + ola(xq, a_pos)[:, :J * HP]
    D = J * HP - int(a_pos[-1])
    cents = c_at(np.interp(np.arange(J * HP), np.arange(len(pos)) * HP, pos))
    if cents.min() < -1e-6:
        y, Ei = varispeed(y, 2.0 ** (cents / 1200))
        D += Ei
    return y, D


def apply(mix, R, n_song, dilate=0.28, bend=40.0, log=print):
    """Warp the finished mix. Returns the new mix (longer by the time the dilations add)."""
    L = mix.shape[1]
    t, speed, cents, ev = plan(R, n_song, L, dilate, bend)
    lab, _ = ndimage.label((speed < 1 - 1e-6) | (cents < -1e-6))
    regs = []
    for sl in ndimage.find_objects(lab):
        i0, i1 = sl[0].start, sl[0].stop
        A, we = max(0, i0 * HP - (N + 2 * HS)), i1 * HP
        B, to_end = min(L, we + int(0.75 * SR) + 3 * N + HS), i1 >= len(t) - 1
        if regs and A <= regs[-1][1]:
            regs[-1] = (regs[-1][0], B, we, to_end)
        else:
            regs.append((A, B, we, to_end))
    out, c, seam = [], 0, 0.0
    apply.untouched = []                      # (input start, input end, output offset) of everything left alone
    olen = lambda: sum(o.shape[1] for o in out)
    xf = np.linspace(0, 1, HS, dtype=np.float32)
    for A, B, we, to_end in regs:
        if to_end:
            B = L
        seg, D = region(mix[:, A:B], lambda q: np.interp((A + q) / SR, t, speed),
                        lambda q: np.interp((A + q) / SR, t, cents), we - A)
        apply.untouched.append((c, A + HS, olen() - c))
        out += [mix[:, c:A + HS], mix[:, A + HS:A + 2 * HS] * (1 - xf) + seg[:, HS:2 * HS] * xf]
        seam = max(seam, float(np.abs(mix[:, A + HS:A + 2 * HS] - seg[:, HS:2 * HS]).max()))
        if to_end:
            out.append(seg[:, 2 * HS:])
            c = L
            break
        e = (B - A) - 2 * N                                   # hand back to the untouched audio here
        out += [seg[:, 2 * HS:e + D], seg[:, e + D:e + D + HS] * (1 - xf) + mix[:, A + e:A + e + HS] * xf]
        seam = max(seam, float(np.abs(seg[:, e + D:e + D + HS] - mix[:, A + e:A + e + HS]).max()))
        c = A + e + HS
    apply.untouched.append((c, L, olen() - c))
    out.append(mix[:, c:])
    res = np.concatenate(out, axis=1)
    for kind, c0, c1, d in ev:
        log(f"  {kind:7s} {c0:6.1f}-{c1:6.1f}s  slowest {100 * (1 - dilate * d):3.0f}%"
            + ("" if kind == "ending" else f"  lowest {-bend * d:+.0f} cents")
            + ("  (lands exactly on the entry)" if kind in ("drop", "fold") else ""))
    log(f"time dilation: {len(ev)} moments, +{(res.shape[1] - L) / SR:.1f}s, seams differ by at most "
        f"{20 * np.log10(seam + 1e-9):.0f} dB")
    return res
