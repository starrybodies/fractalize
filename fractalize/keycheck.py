"""keycheck.py - is an added layer in tune with the song?   usage: fractalize-keycheck song.wav layer [layer ...]

Works on a 10-cent pitch-class grid (400-4000 Hz), so it sees mistuning as well as wrong notes.
  on-song   share of the layer's energy on pitches the song itself sounded in the last 8 s (within ~15 cents)
  match     similarity (0..1) between the layer's pitch content and the song's, moment by moment
  in-scale  share of the layer's energy within 20 cents of the song's seven main pitch classes
"""
import subprocess
import sys

import numpy as np

SR, N, HOP = 48000, 16384, 4096
fr = np.fft.rfftfreq(N, 1 / SR)
sel = (fr >= 400) & (fr <= 4000)
cb = np.round(120 * np.log2(fr[sel] / 440)).astype(int) % 120
M = np.zeros((int(sel.sum()), 120), np.float32)
M[np.arange(int(sel.sum())), cb] = 1
win = np.hanning(N).astype(np.float32)


def load(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.float32)


def cgram(x, T):
    x = np.pad(x, (0, max(0, T * HOP + N - len(x))))
    out = np.zeros((T, 120), np.float32)
    for a in range(0, T, 256):
        idx = (np.arange(a, min(T, a + 256)) * HOP)[:, None] + np.arange(N)[None, :]
        m = np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, sel]
        pk = m * ((m >= np.roll(m, 1, 1)) & (m >= np.roll(m, -1, 1)))
        out[a:a + 256] = (pk ** 2) @ M
    return out


def blur(c):
    return c + 0.5 * np.roll(c, 1, axis=-1) + 0.5 * np.roll(c, -1, axis=-1)


def song_ref(path):
    d = load(path)
    T = 1 + (len(d) - N) // HOP
    Cd = cgram(d, T)
    p10 = Cd.sum(0).reshape(12, 10).sum(0)
    k = int(np.argmax(p10))
    off = k * 10 if k <= 5 else (k - 10) * 10
    cs = np.cumsum(np.vstack([np.zeros((1, 120), np.float32), Cd]), axis=0)
    w = int(8 * SR / HOP)
    R = blur(cs[1:] - cs[np.maximum(0, np.arange(T) - w)])
    R /= R.max(axis=1, keepdims=True) + 1e-12
    semis = np.roll(Cd.sum(0), -off // 10 + 5).reshape(12, 10).sum(1)       # energy per semitone class, tuning-corrected
    top = np.argsort(semis)[-7:]
    scale = np.zeros(120, bool)
    for s in top:
        for dlt in (-2, -1, 0, 1, 2):
            scale[(s * 10 + off // 10 + dlt) % 120] = True
    return T, R, scale, off, p10 / p10.max(), sorted(top.tolist())


def score(path, T, R, scale):
    C = cgram(load(path), T)
    e = C.sum(1)
    ok = e > 1e-4 * e.max()
    sup = (C * np.minimum(1.0, R / 0.08)).sum(1) / (e + 1e-12)
    cos = (C * R).sum(1) / (np.linalg.norm(C, axis=1) * np.linalg.norm(R, axis=1) + 1e-12)
    wgt = e[ok] / e[ok].sum()
    return float((sup[ok] * wgt).sum()), float((cos[ok] * wgt).sum()), float(C[:, scale].sum() / C.sum())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        sys.exit(__doc__.strip())
    T, R, scale, off, p10, top = song_ref(argv[0])
    names = "A A# B C C# D D# E F F# G G#".split()
    print(f"song tuning: {off:+d} cents from A440   (energy by 10-cent offset: {np.round(p10, 2).tolist()})")
    print("song's main pitch classes:", " ".join(names[i] for i in top))
    print(f"{'layer':34s} on-song  match  in-scale")
    for p in argv[1:]:
        a, b, c = score(p, T, R, scale)
        print(f"{p[-34:]:34s}  {100 * a:5.1f}%  {b:5.2f}   {100 * c:5.1f}%")


if __name__ == "__main__":
    main()
