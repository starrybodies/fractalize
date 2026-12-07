<p align="center"><img src="docs/banner.jpg" alt="Fractalize. A fluted glass wave folds onto itself." width="100%"></p>

# fractalize

[![Listen to the demo](https://img.shields.io/badge/listen-the%20demo-c6abf3?style=flat-square)](https://samu.quest/jams/fractalize/)
[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fstarrybodies%2Ffractalize%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&style=flat-square&color=f5a4cb)](#versions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-8fc3ef?style=flat-square)](#quick-start)
[![MIT license](https://img.shields.io/badge/license-MIT-a4e1d0?style=flat-square)](LICENSE)

Fold a song onto itself. Put a song through fractalize and you get its 9th-dimension version: held notes sustained and copied up their own harmonic series, voices that slide between those harmonics, an angelic echo, and time that slows down at the pauses and picks back up.

The song itself plays on top as recorded, except where time bends around its pauses. Everything fractalize adds sits underneath it and moves with it.

**[Hear it on samu.quest](https://samu.quest/jams/fractalize/).** A short demo plays a sketch and its 9D version, and you can switch between them while it plays.

## The rule

Nothing is synthesized. Every sound fractalize adds is made from partials that are already in the recording: held, copied onto their own harmonics (×2, ×3, ×4, ×8), echoed or reversed. So the added layer can't land in a different key or tuning from the song.

An earlier version broke this rule. It invented new voices from a guessed key and went out of tune. That's where the rule comes from.

## Quick start

You need Python 3.9 or newer and [ffmpeg](https://ffmpeg.org/download.html) on your PATH.

```bash
pip install git+https://github.com/starrybodies/fractalize
fractalize song.mp3                     # writes "song 9D.mp3" next to it
fractalize song.wav out.flac --stems stems/
```

Or run it from a clone without installing:

```bash
git clone https://github.com/starrybodies/fractalize
cd fractalize
pip install numpy scipy
python3 -m fractalize song.mp3
```

A five-minute song takes a minute or two on two CPU cores and needs about 3 GB of memory. Both grow with the song's length: an eight-minute symphony movement took about three minutes and 4.6 GB.

## What you hear

- **Halo.** Every held note keeps ringing, like a sustain pedal on the whole mix. It steps back while a phrase is sung and comes back in the spaces. Its color drifts between "oo" and "ah" with the song's energy.
- **Bloom.** Notes the song holds open copies of themselves an octave up, then two. The longer a note is held, the higher it climbs. In silences, whatever is ringing climbs on its own.
- **Glissando.** Voices climb that ladder in time with the beat, mostly in the spacious passages. Into a phrase that follows a real pause, and into the song's big lifts, the ringing chord slides up an octave.
- **Glints.** Now and then one harmonic that's already ringing catches the light and fades.
- **Space.** Echo and hall. The last notes of each phrase are thrown into a longer hall.
- **Breaths.** Before a phrase that follows a pause, its own first notes, reversed, breathe in.
- **Time.** Around each real pause the whole piece slows, sinks a little in pitch, hangs, then picks back up, in tune again by the time the next phrase lands. Longer pauses bend further. A hard entry, like a drop, lands exactly in time and in tune. The ending slows and never picks back up.

## Dials

| Option | Default | What it does |
| --- | --- | --- |
| `--depth` | 1.0 | Amount of the whole added layer |
| `--dilate` | 0.28 | How far time slows at the deepest pause. 0.28 means down to 72% speed; 0 turns it off |
| `--bend` | 40 | How far pitch sinks at the deepest pause, in cents; 0 turns it off |
| `--vowel` | 0.55 | 0 is a pure organ tone, 1 is strongly voice-shaped |
| `--shimmer-db` | -7.5 | Level of the octave ladder, relative to the halo |
| `--gliss` | 1.0 | Level of the glissando; 0 turns it off |
| `--glint` | 1.0 | How often a harmonic glints; 0 means never |
| `--throw` | 1.0 | Echo and long hall on the ends of phrases |
| `--swell` | 1.0 | Reversed breaths before phrases; 0 turns them off |
| `--sustain` | 10 | Seconds a note rings on in quiet passages |
| `--ceiling` | -2 | While the music plays, the layer stays at least this many dB under the song. Pauses and the ending are exempt; 99 turns it off |
| `--halo-db`, `--space-db` | -8.6, -13.3 | Loudness of the layer and the hall, relative to the song |
| `--bpm` | detected | The pulse you'd tap along to, if detection is off. fractalize fine-tunes it within 2% and still finds where the beats fall |
| `--stems DIR` | | Also write each layer as FLAC (before time dilation) |
| `--map FILE` | | Also write where each moment of the song lands in the output (JSON), so a player can switch between the two and keep its place |

`fractalize -h` lists every option.

Tempo and pitch are separate dials on purpose. A tape slowing to 72% would drop almost six semitones and sound like a broken machine; the default sinks less than half a semitone. Raise `--bend` for more sag, or set it to 0 for pure rubato.

## Earlier versions

```bash
fractalize song.mp3 --dilate 0 --bend 0   # v3: the responsive layer, no time dilation
fractalize-v1 song.mp3 out.mp3            # v1: the original halo, one technique across the whole song
```

## See what it hears

```bash
python3 -m fractalize.listen song.mp3
```

prints the pauses, phrase ends and lifts fractalize will respond to.

## Check the tuning

```bash
fractalize-keycheck song.wav layer.flac
```

reports how much of a layer's energy lands on pitches the song itself is sounding, at 10-cent resolution. Run it on the stems after you change the code.

## How it works

| File | Job |
| --- | --- |
| `listen.py` | Finds the song's energy, brightness, accents, pauses, phrase ends and lifts |
| `grow.py` | The spectral core: separates notes from hits, sustains the partials, builds the harmonic ladder, glissandi and rises, and resynthesizes with scattered phases so every pitch stays and every edge dissolves |
| `air.py` | Glints, echo, hall and breaths |
| `warp.py` | Time dilation: a phase-locked vocoder for the notes, short-frame overlap-add for the hits, true varispeed for pitch. Audio outside the dilated moments passes through sample for sample |
| `cli.py` | Conducts everything and matches the original's loudness |
| `halo.py` | v1, and the spectral helpers the rest builds on |

## Versions

- **v1.** The halo: sustain, harmonic copies, glissando and echo, the same everywhere in the song.
- **v2.** Invented new voices from a guessed key. Out of tune, and retired.
- **v3.** v1's sound, listening to the song.
- **v4.** v3 plus time dilation. The current default.

## Notes

- So far it's been tuned on four pieces: a tonal, voice-led piece with real pauses, a slow soul groove with a strings intro and a spoken passage, a bass track with drops, and the choral finale of Beethoven's Ninth.
- Levels are set by loudness, so a sub-heavy master doesn't push the layer up. The layer itself carries almost no sub-bass.
- Only a pause that ends a phrase counts. Gaps inside a quiet passage, like the silences between spoken lines, don't bend time. A song without real pauses only gets shallow dips at its deepest breath points.
- On slow grooves, tempo detection can lock onto double time. If the `beat` line in the log is twice what you'd tap, pass `--bpm` with the pulse you'd tap along to.
- Output is 48 kHz. The log lists every moment where time bends.
- Tested with Python 3.13, NumPy 2.5 and SciPy 1.18.

## License

MIT. See [LICENSE](LICENSE).
