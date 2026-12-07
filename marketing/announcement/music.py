"""Synthesizes the soundtrack for the announcement video (no samples, no downloads).

Usage: python music.py <out.wav>
Timings mirror the T table and event offsets in index.html.
"""
import sys
import wave

import numpy as np

SR = 48000
DUR = 36.0
N = int(SR * DUR)
rng = np.random.default_rng(7)
t_all = np.arange(N) / SR

SCENES = [0.0, 3.6, 8.0, 15.2, 22.0, 29.4, 32.4]
BPM = 96
BEAT = 60 / BPM


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def place(buf, sig, at):
    i = int(at * SR)
    j = min(N, i + len(sig))
    if i < N:
        buf[i:j] += sig[: j - i]


def env_adsr(n, a, r):
    e = np.ones(n)
    na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, na) ** 2
    e[n - nr:] *= np.linspace(1, 0, nr) ** 2
    return e


def pad_voice(freq, dur, bright=6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for detune in (-0.12, 0.0, 0.13):
        f = freq * 2 ** (detune / 12)
        ph = rng.uniform(0, 2 * np.pi)
        for h in range(1, bright + 1):
            out += np.sin(2 * np.pi * f * h * t + ph * h) / (h ** 1.6)
    trem = 1 + 0.06 * np.sin(2 * np.pi * 0.23 * t)
    return out * trem / 3


# chord per section: (start, end, midi notes)
CHORDS = [
    (0.0, 3.9, [41, 57, 60, 64, 69]),     # Fmaj7 (add9 colour)
    (3.6, 8.3, [45, 57, 60, 64, 67]),     # Am7
    (8.0, 11.9, [48, 55, 59, 64, 67]),    # Cmaj7
    (11.6, 15.5, [43, 55, 59, 62, 69]),   # G6/9
    (15.2, 18.9, [41, 57, 60, 64, 67]),   # Fmaj7
    (18.6, 22.3, [45, 57, 60, 64, 71]),   # Am9
    (22.0, 25.9, [48, 55, 60, 64, 71]),   # Cmaj7
    (25.6, 29.7, [43, 55, 59, 62, 67]),   # G
    (29.4, 32.7, [41, 57, 60, 65, 69]),   # F
    (32.4, 36.0, [36, 55, 60, 64, 67, 71, 74]),  # Cmaj9, final bloom
]

pad = np.zeros(N)
bass = np.zeros(N)
for a, b, notes in CHORDS:
    d = b - a
    e = env_adsr(int(d * SR), 0.5 if a > 0 else 1.6, 0.45)
    for k, m in enumerate(notes):
        if k == 0:
            n = int(d * SR)
            tt = np.arange(n) / SR
            bass_sig = np.sin(2 * np.pi * midi(m - 12) * tt) * 0.9 + np.sin(2 * np.pi * midi(m) * tt) * 0.25
            place(bass, bass_sig * e, a)
        else:
            place(pad, pad_voice(midi(m), d, bright=5 if a < 32 else 7) * e * 0.16, a)

# sidechain-style pulse on the bass and pad while the beat runs
beat_on = (t_all >= SCENES[1]) & (t_all < SCENES[6])
phase = ((t_all - SCENES[1]) % BEAT) / BEAT
duck = np.where(beat_on, 0.55 + 0.45 * np.clip(phase * 3.2, 0, 1) ** 0.7, 1.0)
pad *= 0.75 + 0.25 * duck
bass *= duck

drums = np.zeros(N)


def kick():
    n = int(0.32 * SR)
    t = np.arange(n) / SR
    f = 45 + 85 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 11) * 0.95


def hat(level=0.12):
    n = int(0.06 * SR)
    x = rng.standard_normal(n)
    x = np.diff(x, prepend=0)  # crude high-pass
    return x * np.exp(-np.arange(n) / SR * 70) * level


k = kick()
bt = SCENES[1]
i = 0
while bt < SCENES[6] - 0.01:
    level = 0.55 if bt < SCENES[2] else 0.8
    if SCENES[5] <= bt:  # quieter on the privacy line
        level = 0.45
    place(drums, k * level, bt)
    if SCENES[2] <= bt < SCENES[5]:
        place(drums, hat(0.10), bt + BEAT / 2)
        if i % 4 == 3:
            place(drums, hat(0.06), bt + BEAT * 0.75)
    bt += BEAT
    i += 1

fx = np.zeros(N)


def whoosh(length=0.7, peak=0.32):
    n = int(length * SR)
    x = rng.standard_normal(n)
    cutoff = np.linspace(300, 6000, n) ** 1.0
    y = np.zeros(n)
    acc = 0.0
    for j in range(n):
        a = 1 - np.exp(-2 * np.pi * cutoff[j] / SR)
        acc += a * (x[j] - acc)
        y[j] = acc
    shape = np.linspace(0, 1, n) ** 2.2
    shape[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))
    return y * shape * peak


def click(freq=1900, level=0.22):
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    s = np.sin(2 * np.pi * freq * t) * np.exp(-t * 55) + np.sin(2 * np.pi * freq * 1.5 * t) * np.exp(-t * 80) * 0.4
    s[:int(0.004 * SR)] += rng.standard_normal(int(0.004 * SR)) * 0.4
    return s * level


def pop(level=0.3):
    n = int(0.18 * SR)
    t = np.arange(n) / SR
    f = 520 + 600 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 22) * level


def boom():
    n = int(2.6 * SR)
    t = np.arange(n) / SR
    f = 38 + 50 * np.exp(-t * 6)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.6) * 0.9


w = whoosh()
for s in SCENES[1:]:
    place(fx, w, s - len(w) / SR + 0.05)

# opening shimmer on the logo
place(fx, pop(0.25), 0.15)
place(fx, click(2400, 0.15), 1.3)
# headline pill
place(fx, pop(0.28), 3.6 + 0.6)
# transform scene pill, conversion sparkle
place(fx, pop(0.22), 8.2)
for j in range(5):
    place(fx, click(2600 + j * 220, 0.08), 8.0 + 2.9 + j * 0.06)
# shortcut keys, pill, Enter, paste
for j, off in enumerate((1.0, 1.15, 1.3)):
    place(fx, click(1500 + j * 120, 0.26), 15.2 + off)
place(fx, pop(0.26), 15.2 + 1.45)
place(fx, click(2100, 0.28), 15.2 + 3.55)
place(fx, pop(0.2), 15.2 + 3.85)
# hands-free events
for at in (22.0 + 0.05, 22.0 + 1.55 + 0.55, 22.0 + 2.5 + 0.7, 22.0 + 3.6, 22.0 + 4.65):
    place(fx, pop(0.22), at)
# privacy lock and end card
place(fx, click(1700, 0.22), 29.45)
place(fx, boom(), 32.4)
place(fx, pop(0.3), 32.45)
place(fx, click(2200, 0.16), 32.4 + 0.95)

mix = pad * 0.9 + bass * 0.22 + drums * 0.55 + fx * 0.8
# stereo: slight pad widening via a short delay on the right channel
d = int(0.011 * SR)
pad_r = np.concatenate([np.zeros(d), pad[:-d]])
left = mix
right = mix - pad * 0.9 + pad_r * 0.9

fade_in = np.clip(t_all / 0.4, 0, 1)
fade_out = np.clip((DUR - t_all) / 1.4, 0, 1)
stereo = np.stack([left, right], axis=1) * (fade_in * fade_out)[:, None]
stereo = np.tanh(stereo / np.max(np.abs(stereo)) * 1.4) / np.tanh(1.4) * 0.89

out = sys.argv[1] if len(sys.argv) > 1 else 'music.wav'
with wave.open(out, 'wb') as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(SR)
    f.writeframes((stereo * 32767).astype('<i2').tobytes())
print(out)
