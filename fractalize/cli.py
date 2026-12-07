"""
fractalize - fold a song onto itself.

    fractalize song.mp3                          -> "song 9D.mp3" next to it
    fractalize song.mp3 out.wav --stems stems/   -> also every layer on its own
    fractalize song.mp3 out.mp3 --dilate 0 --bend 0     (no time dilation: v3)

Rule: nothing is synthesized. Every layer is the song's own partials - held, copied onto their own harmonics,
echoed or reversed - so the layer cannot be in a different key or tuning from the song.

  halo     the sustain. Its body steps back while a phrase is being sung and returns in the spaces;
           its colour drifts between "oo" and "ah" with the song's energy.
  bloom    the octave ladder (x2, x4, a little x3). It opens on notes the song holds: the longer a note is
           held the higher it climbs. In silences, whatever is ringing climbs the ladder by itself.
  gliss    climbing voices, let through in the spacious passages; plus the ringing chord sliding up
           one octave into phrase entries that follow a real pause.
  glints   now and then one harmonic that is already ringing catches the light and fades.
  space    echo and hall; at the end of each phrase the last notes are thrown into a longer hall.
  breaths  before a phrase that follows a pause, its own first notes, reversed, breathe in.
  time     around each real pause the whole piece slows, sinks a little in pitch, hangs, and picks back up,
           in tune again as the next phrase lands (warp.py). The ending slows and never picks back up.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from . import air
from . import grow as G
from . import halo as f1
from . import listen

SR = f1.SR


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def build(x, a):
    rng = np.random.default_rng(a.seed)
    N = x.shape[1]
    L, end = N + int(a.tail * SR), N / SR
    R = listen.analyze(x, lambda *_: None)
    P, phi = f1.estimate_beat(x.mean(axis=0), period=60.0 / a.bpm if a.bpm else None)
    log(f"beat {P:.4f}s ({60 / P:.1f} bpm), first beat at {phi:.2f}s")

    A, harm, act = G.tonal_split(x, L)
    T = A.shape[1]
    tt = G.frame_times(T)
    edges, band = G.band_layout()
    age = G.held_ages(A, edges)
    G.sustain(A, act, a.sustain, a.sustain_busy)
    Hs = f1.sharpen(A)
    log("held spectrum ready")

    # ---- what the song is doing
    sm = lambda v, sec: ndimage.uniform_filter1d(np.asarray(v, np.float64), max(1, int(sec * G.FPS)), mode="nearest")
    cv = lambda k: np.interp(tt, R["t"], R[k], left=0.0, right=0.0)
    Ef, S, bright = cv("Ef"), cv("S"), cv("bright")
    busy = sm(Ef, 0.8)                       # a phrase is sounding
    open_ = 1 - busy
    wide = 1 - sm(Ef, 2.5)                   # a spacious passage
    gap = np.zeros(T)
    for g0, g1 in R["gaps"]:
        gap[(tt >= g0 + 0.25) & (tt < g1)] = 1
    gap[tt >= end - 0.3] = 1
    lift2 = np.interp(tt - 0.6, tt, sm(gap, 1.2))          # silence opens the first rung...
    lift4 = np.interp(tt - 0.9, tt, lift2)                  # ...then the next
    thr = np.zeros(T)
    for e in R["ends"]:
        thr[(tt >= e - 1.6) & (tt <= e + 0.1)] = 1
    thr = sm(thr, 0.3)                                      # the last notes of each phrase

    # ---- halo
    VM = G.vowel_matrix()
    low = (1 / (1 + (G.FREQS / 900.0) ** 2)).astype(np.float32)
    vow = np.clip(0.15 + 0.85 * S + 0.1 * np.sin(2 * np.pi * tt / 23.0), 0, 1)

    def halo_shape(s0, s1):
        body = 1 - a.body * 0.6 * busy[s0:s1, None] * low[None, :]
        xo = vow[s0:s1]
        w = np.stack([np.clip(1 - 2 * xo, 0, 1), 1 - np.abs(2 * xo - 1), np.clip(2 * xo - 1, 0, 1)], axis=1)
        v = (1 - a.vowel) + a.vowel * (w @ VM)
        return (body * v * (0.85 + 0.25 * open_[s0:s1, None])).astype(np.float32)

    W = G.ladder(A, Hs, [(1.0, 1.0, None)], band)
    halo = G.render(W, L, rng, halo_shape)
    del W
    log("halo done")

    # ---- bloom: the ladder opens with how long each pitch has been held
    b2 = np.maximum(G.ring(G.ss((age - 0.35) / 1.0), 3.0), lift2[:, None].astype(np.float32))
    b3 = G.ring(G.ss((age - 1.6) / 2.4), 3.0)
    b4 = np.maximum(G.ring(G.ss((age - 1.0) / 1.8), 3.0), lift4[:, None].astype(np.float32))
    log(f"ladder open on average: x2 {b2.mean():.2f}  x3 {b3.mean():.2f}  x4 {b4.mean():.2f}")
    del age
    W = G.ladder(A, Hs, [(2.0, 0.55, b2), (3.0, 0.16, b3), (4.0, 0.30, b4), (8.0, 0.08, b4)], band)
    bloom = G.render(W, L, rng, lambda s0, s1: (0.75 + 0.5 * S[s0:s1, None]).astype(np.float32))
    bloom *= np.float32(10 ** ((air.rms_db(halo[:, :N]) + a.shimmer_db - air.rms_db(bloom[:, :N])) / 20))
    del b2, b3, b4

    # ---- glints: echo-timed after the song's own accents, and a few in the silences
    on_t, on_s = R["onsets"]
    glc = G.ss((S - 0.3) / 0.4) * (0.35 + 0.65 * bright) * (0.4 + 0.6 * open_) + 0.6 * lift2
    cand = [t0 + m * 0.75 * P for t0, s0 in zip(on_t, on_s) if s0 >= 0.5 for m in (1, 2)]
    for g0, g1 in R["gaps"]:
        cand += list(rng.uniform(g0, g1, int((g1 - g0) * 0.8)))
    cand = sorted(c for c in cand if rng.random() < a.glint * 0.55 * np.interp(c, tt, glc))
    keep = []
    for c in cand:
        if not keep or c - keep[-1] >= 0.4:
            keep.append(c)
    ev = G.pick_partials(W, keep, rng, lo=1600.0, hi=7000.0)
    del W
    log(f"bloom done, {len(ev)} glints chosen")

    # ---- glissando
    Sat = lambda t: float(np.interp(t, tt, S))
    ends = set(R["ends"])                  # a pause counts only when it ends a phrase, not inside a quiet passage
    rises = [(g1, float(np.clip(g1 - g0, 1.5, 2.5)), 0.4) for g0, g1 in R["gaps"]
             if g1 - g0 >= 1.5 and g1 < end - 3 and g0 in ends]
    rises += [(b, float(np.clip(b - a_, 3.0, 6.0)), 0.35) for a_, b in R["lifts"]
              if Sat(b) >= 0.6 and Sat(b) - Sat(a_) >= 0.2]
    W = np.zeros((2, T, G.F), np.float32)
    G.add_climb(W, Hs, P, phi, a.gliss * (0.12 + 0.88 * G.ss((wide - 0.45) / 0.3)))
    G.add_rises(W, Hs, [(t, D, a.gliss * am) for t, D, am in rises])
    gliss = G.render(W, L, rng)
    del W, Hs, A
    log(f"glissando done, {len(rises)} rises")

    ref_lu = air.loudness_db(x)                 # levels are set by loudness, so sub-bass doesn't pull the layer up
    g = 10 ** ((ref_lu + a.halo_db - air.loudness_db((halo + bloom + gliss)[:, :N])) / 20)
    dry = np.zeros((2, L), np.float32)
    dry[:, :N] = x
    # each glint is set against what is sounding around it, so it stays a glint in loud and quiet passages alike
    glint = air.glints(g * bloom, ev, rng, dry + g * (halo + bloom), a.glint_db) if ev else np.zeros((2, L), np.float32)

    # ---- space: v1's echo and hall, plus throws at phrase ends
    hbp = signal.sosfilt(signal.butter(2, [250, 5000], "band", fs=SR, output="sos"), harm, axis=1).astype(np.float32)
    echo = air.pingpong(hbp, a.echo_beats * P, 0.5)
    space = air.hall(0.6 * hbp + echo, a.hall) + 0.5 * echo
    gs = 10 ** ((ref_lu + a.space_db - air.loudness_db(space[:, :N])) / 20)
    thr_s = air.to_samples(thr, tt, L)
    e2 = air.pingpong(hbp * thr_s, a.echo_beats * P, 0.6, taps=7)
    throw = 0.9 * air.hall(hbp * thr_s + e2, 2 * a.hall, seed=11) + 0.7 * e2
    space = gs * (space * air.to_samples(0.8 + 0.2 * open_, tt, L) + a.throw * throw)
    del hbp, echo, e2, throw

    # ---- breaths
    swell = np.zeros((2, L), np.float32)
    nb = 0
    for k, (g0, g1) in enumerate(R["gaps"]):
        if a.swell > 0 and g1 - g0 >= 1.2 and g1 < end - 3 and g0 in ends:
            air.breath(swell, harm, g1, rel=0.18 * a.swell, seed=k)
            nb += 1
    log(f"space done, {len(R['ends'])} throws, {nb} breaths")

    stems = {"halo": g * halo, "bloom": g * bloom, "gliss": g * gliss,
             "glints": glint, "space": space, "breaths": swell}
    base = 1 - 0.1 * air.to_samples(act, tt, L)
    duck = base * a.depth
    # while the music plays the layer stays under the song; pauses that end a phrase, and the ending, may ring
    free = [(g0 - 0.25, g1 + 0.5) for g0, g1 in R["gaps"] if g0 in ends or g1 >= end - 0.5]
    cg, worst, share = air.ceiling_gain(dry, sum(stems.values()) * base, free, a.ceiling, N)
    if cg is not None:
        duck = duck * cg
        log(f"ceiling: held the layer under the song for {100 * share:.1f}% of it, by up to {worst:.1f} dB")
    fade = int(3 * SR)
    for k in stems:
        stems[k] = (stems[k] * duck).astype(np.float32)
        stems[k][:, -fade:] *= np.linspace(1, 0, fade, dtype=np.float32) ** 2
    return dry, stems, N, R


def export(sig, path, gain_db=0.0, limit=False, title=""):
    ext = path.lower().rsplit(".", 1)[-1]
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "x.wav")
        wavfile.write(tmp, SR, sig.T.astype(np.float32))
        if path.endswith(".lufs"):
            return f1.lufs(tmp)
        af = f"volume={gain_db:.2f}dB"
        if limit:
            af += f",alimiter=limit={0.84 if ext == 'mp3' else 0.89}:attack=5:release=80:level=0"
        codec = {"mp3": ["-c:a", "libmp3lame", "-b:a", "320k"], "flac": ["-c:a", "flac", "-sample_fmt", "s32"],
                 "wav": ["-c:a", "pcm_s24le"]}.get(ext, [])
        meta = ["-metadata", f"title={title}"] if title else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-af", af, *codec, *meta, path], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="fractalize", description="Fold a song onto itself: its 9th-dimension version.")
    p.add_argument("inp")
    p.add_argument("out", nargs="?", help='output file (.mp3, .wav or .flac); default "<input> 9D.mp3" next to the input')
    p.add_argument("--stems", help="folder to write each layer into (FLAC)")
    p.add_argument("--map", help="write where each moment of the song lands in the output (JSON), "
                                 "so a player can switch between the two and keep its place")
    p.add_argument("--depth", type=float, default=1.0, help="amount of the whole added layer")
    p.add_argument("--sustain", type=float, default=10.0, help="seconds notes ring on in the quiet")
    p.add_argument("--sustain-busy", type=float, default=3.5, help="seconds notes ring on while the song is full")
    p.add_argument("--body", type=float, default=1.0, help="how far the halo's body steps back under a sung phrase")
    p.add_argument("--vowel", type=float, default=0.55, help="0 = v1's organ tone, 1 = strongly voice-shaped")
    p.add_argument("--shimmer-db", type=float, default=-7.5, help="octave ladder level relative to the halo, dB")
    p.add_argument("--gliss", type=float, default=1.0, help="level of the glissando (0 = off)")
    p.add_argument("--glint", type=float, default=1.0, help="how often a harmonic glints (0 = never)")
    p.add_argument("--glint-db", type=float, default=-17.0, help="glint level relative to what is sounding around it")
    p.add_argument("--throw", type=float, default=1.0, help="echo and long hall on the last notes of phrases")
    p.add_argument("--swell", type=float, default=1.0, help="reversed breath before phrases (0 = off)")
    p.add_argument("--echo-beats", type=float, default=0.75)
    p.add_argument("--hall", type=float, default=4.0, help="hall decay, seconds")
    p.add_argument("--ceiling", type=float, default=-2.0,
                   help="while the music plays, the layer stays at least this many dB under the song (pauses exempt); "
                        "99 turns it off")
    p.add_argument("--halo-db", type=float, default=-8.6, help="loudness of halo+ladder+glissando relative to the song, dB")
    p.add_argument("--space-db", type=float, default=-13.3, help="loudness of echo+hall relative to the song, dB")
    p.add_argument("--dilate", type=float, default=0.28,
                   help="time dilation: how far the piece slows at its deepest pause (0.28 = to 72%% speed, 0 = off)")
    p.add_argument("--bend", type=float, default=40.0,
                   help="time dilation: how far pitch sinks at the deepest pause, in cents (0 = off)")
    p.add_argument("--tail", type=float, default=12.0)
    p.add_argument("--bpm", type=float, default=0.0,
                   help="the song's pulse, if detection is off; fine-tuned within 2%%, and the beat grid is still found")
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--title", default="")
    a = p.parse_args(argv)
    if shutil.which("ffmpeg") is None:
        sys.exit("fractalize needs ffmpeg on your PATH: https://ffmpeg.org/download.html")
    if not a.out:
        stem, ext = os.path.splitext(a.inp)
        a.out = stem + " 9D" + {".flac": ".flac", ".wav": ".wav", ".aif": ".wav", ".aiff": ".wav"}.get(ext.lower(), ".mp3")

    x = f1.decode(a.inp)
    log(f"loaded {x.shape[1] / SR:.1f}s")
    dry, stems, N, R = build(x, a)
    mix = dry + sum(stems.values())
    env = np.abs(mix).max(axis=0)
    loud = np.nonzero(env > env.max() * 10 ** (-66 / 20))[0]
    cut = max(N, min(mix.shape[1], int(loud[-1]) + int(1.5 * SR)))
    ramp = np.ones(cut, np.float32)
    if cut > N + SR:
        ramp[-SR:] = np.linspace(1, 0, SR, dtype=np.float32)
    mix = mix[:, :cut] * ramp
    knots = [[0.0, 0.0], [N / SR, N / SR]]
    if a.dilate > 0 or a.bend > 0:               # song and layer bend together, after everything else
        from . import warp
        mix = warp.apply(mix, R, N, a.dilate, a.bend, log)
        knots = []                               # song time -> output time, wherever the audio was left alone
        for s0, s1, off in warp.apply.untouched:
            for t in (s0, min(s1, N)):
                if t <= N and (not knots or t / SR > knots[-1][0]):
                    knots.append([t / SR, (t + off) / SR])
    li, lo = f1.lufs(a.inp), export(mix, "mix.lufs")
    gain = (li - lo) if (li is not None and lo is not None) else 0.0
    log(f"loudness in {li} LUFS, mix {lo} LUFS, gain {gain:+.2f} dB")
    export(mix, a.out, gain, limit=True, title=a.title)
    if a.map:
        with open(a.map, "w") as fh:
            json.dump({"song": round(N / SR, 3), "out": round(mix.shape[1] / SR, 3),
                       "knots": [[round(i, 3), round(o, 3)] for i, o in knots]}, fh)
    if a.stems:
        os.makedirs(a.stems, exist_ok=True)
        for k, v in stems.items():
            export(v[:, :cut] * ramp, os.path.join(a.stems, k + ".flac"), gain)
    log("wrote", a.out)


if __name__ == "__main__":
    main()
