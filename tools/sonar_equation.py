"""Measure the terms of the sonar equation from a recording made by handsonar.py record.

  python -m tools.sonar_equation FILE

Levels are in dB relative to the mean square of a full-scale constant (dBFS), because the speakers and the
microphones are not calibrated."""
import sys

import numpy as np

from handsonar import FS, PATH_STEP, PATHS, PEAK, PERIOD, Bank, Noise, periods_of, probe_of, quiet_part, track, waveforms

GAIN_1M = -46.5                                 # dB, assumed gain from digital full scale to the microphone at 1 m
db = lambda power: 10 * np.log10(power)

d, (rows, _, profile) = track(sys.argv[1])
tones, phases = d["tones"], d["phases"]
y = periods_of(d["y"], int(d["drop"])).reshape(-1, 2).astype(float)
peak = profile.max((1, 2))

# source level of one tone
n = np.arange(PERIOD)
sent = PEAK / np.array([np.abs(np.cos(2 * np.pi * np.outer(n, f) / FS + p).sum(1)).max() for f, p in zip(tones, phases)])
wave = waveforms(probe_of(d))
print("amplitude of a tone, left and right", np.round(20 * np.log10(sent), 1), "dB re full scale;",
      "crest factor", np.round(20 * np.log10(np.abs(wave).max(1) / wave.std(1)), 1), "dB")
source = db(np.mean(sent**2) / 2)

# steps without a hand: noise density between the tones, and the static field at the tones
idle = [i for i in range(1500, len(peak) - 60, 7) if peak[i - 60:i + 60].max() < 30][:150]
size = 20 * PERIOD
w = np.kaiser(size, 12)[:, None]
freq = np.fft.rfftfreq(size, 1 / FS)
between = (np.abs(freq[:, None] - tones.ravel()).min(1) > 45) & (freq > 17000) & (freq < 23000) & ((freq < 19500) | (freq > 20400))
power = np.mean([np.abs(np.fft.rfft(y[(i + 1) * PERIOD - size:(i + 1) * PERIOD] * w, axis=0)) ** 2 for i in idle], 0)
density = db(power[between].mean() * 2 / (FS * (w**2).sum()))
at = np.round(tones / (FS / 4800)).astype(int)
static = np.mean([np.abs(np.fft.rfft(y[(i - 9) * PERIOD:(i + 1) * PERIOD], axis=0)[at] / 2400) ** 2 for i in idle], (0, 2, 3))

# echo amplitude from the whitened matched filter at the tracked path and speed
bank = Bank(probe_of(d), 4, np.arange(-4.0, 4.01, 0.2), slow=0.12, accel=0.3)
noise = Noise(tones, quiet_part(d["y"]).astype(float))
noise.feed(y[FS * 20:FS * 28])
filters, energy = (np.asarray(a) for a in bank.matrix(noise.density()))
filters = (np.einsum("spk,svkb->spvb", bank.delay.conj(), filters) / energy[..., None]).reshape(-1, len(bank.bins))
taper = np.asarray(bank.taper, float)
spectrum = lambda i: np.fft.rfft(y[(i + 1) * PERIOD - bank.window:(i + 1) * PERIOD] * taper, axis=0)[bank.bins]
some = np.arange(0, len(filters), 37)
floor = np.mean([np.abs(filters[some] @ spectrum(i)) ** 2 for i in idle], (0, 2))
echoes = []
for i in np.flatnonzero(peak > 100):
    if i < 400:
        continue
    for s in range(2):
        path, speed, here = rows[i, :, s]
        if here > 0.9 and 0.32 < path < 1.2:
            cell = np.ravel_multi_index((s, round((path - PATHS[0]) / PATH_STEP), np.abs(bank.speeds - speed).argmin()), bank.shape)
            level = np.mean(np.abs(filters[cell] @ spectrum(i)) ** 2)
            echoes.append((path, speed, db(4 * level / sent[s] ** 2), db(level / floor[np.abs(some - cell).argmin()])))
path, speed, loss, snr = np.array(echoes).T
moving = np.abs(speed) > 0.5
a, k = np.linalg.lstsq(np.stack([np.ones(moving.sum()), -np.log10(path[moving] / 2)], 1), loss[moving], rcond=None)[0]

bandwidth = db(FS * (taper**2).sum() / taper.sum() ** 2)
count = db(tones.shape[1])
print("static field relative to the sent tone, left and right", np.round(db(static / sent**2), 1), "dB")
print(f"echo relative to the sent tone: {a:.1f} - {k:.1f} log10(r / 1 m) dB, r half of the path; {len(path)} echoes")
print(f"target strength with the assumed gain of {GAIN_1M} dB: {a - GAIN_1M:.0f} dB, rigid sphere of radius {200 * 10 ** ((a - GAIN_1M) / 20):.0f} cm")
print(f"\nsource level {source:.1f} dBFS, noise density {density:.1f} dBFS/Hz, bandwidth {bandwidth:.1f} dB, tones {count:.1f} dB")
print("path [m]    echo/sent [dB]  echo level [dBFS]  SNR of a tone [dB]  SNR predicted [dB]  SNR measured [dB]  echoes")
for low in np.arange(0.3, 1.0, 0.1):
    q = (path >= low) & (path < low + 0.1)
    level = source + np.median(loss[q])
    one = level - density - bandwidth
    print(f"{low:.1f} to {low + 0.1:.1f} {np.median(loss[q]):12.1f} {level:16.1f} {one:18.1f} {one + count:19.1f} {np.median(snr[q]):18.1f} {q.sum():12d}")
