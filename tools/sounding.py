"""Measure the speakers, the microphones and the room between 17 and 23 kHz.

  python -m tools.sounding FILE        play tones for 10 s and save the microphone signals, then print the analysis;
                                       a FILE that exists is analyzed without a sound

--speaker and --mic choose other sound devices. The file contains all sound in the room, also speech."""
import argparse
import os
import subprocess
import tempfile
import time

import numpy as np

from handsonar import add_devices

FS = 48000
PERIOD = 4800                      # samples, 100 ms, so tones are 10 Hz apart
F_LOW, F_HIGH = 17000, 23000       # Hz
PEAK = 0.5                         # of full scale
BINS = np.arange(F_LOW * PERIOD // FS, F_HIGH * PERIOD // FS + 1)
# (seconds, step between tones, first tone of the left speaker, of the right speaker); None is silent
SEGMENTS = [(1, 1, None, None), (2, 1, 0, None), (2, 1, None, 0), (5, 2, 0, 1)]


def tones(bins):
    """One period of equal tones with Schroeder phases (low peak level), as a complex spectrum and a waveform."""
    k = np.arange(len(bins))
    spectrum = np.zeros(PERIOD // 2 + 1, complex)
    spectrum[bins] = np.exp(-1j * np.pi * k**2 / len(bins))
    wave = np.fft.irfft(spectrum, PERIOD)
    scale = PEAK / np.abs(wave).max()
    return spectrum * scale, wave * scale


def probe():
    """The stereo waveform; each segment fades in and out over 50 ms to avoid clicks."""
    out = []
    for seconds, step, *first in SEGMENTS:
        n = seconds * FS
        fade = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.05 * FS))
        fade = np.sin(np.pi / 2 * fade) ** 2
        side = [np.zeros(n) if f is None else np.tile(tones(BINS[f::step])[1], n // PERIOD) * fade for f in first]
        out.append(np.stack(side, 1))
    return np.concatenate(out)


def play(file, speaker, mic):
    """Play the tones and save the recording. speaker, mic: names of the ALSA devices."""
    x = probe()
    pcm = (x * (2**31 - 1)).astype("<i4").tobytes()
    fmt = ["-q", "-t", "raw", "-f", "S32_LE", "-r", str(FS), "-c", "2"]
    seconds = len(x) // FS + 2
    with tempfile.TemporaryFile() as raw:      # a pipe would fill up and stall the recorder
        recorder = subprocess.Popen(["arecord", "-D", mic, *fmt, "-d", str(seconds)], stdout=raw)
        time.sleep(1)                          # the microphones settle in the first half second
        player = subprocess.run(["aplay", "-D", speaker, *fmt], input=pcm)
        print("aplay exit", player.returncode, "arecord exit", recorder.wait())
        raw.seek(0)
        y = np.frombuffer(raw.read(), "<i4").reshape(-1, 2) / 2**31
    os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)
    np.savez_compressed(file, y=y.astype(np.float32), time=time.time())


def analyze(file):
    """Print the response, the noise, the clock difference and the stability."""
    y = np.load(file)["y"].astype(float)
    freq = BINS * FS / PERIOD
    b = y[: len(y) // PERIOD * PERIOD].reshape(-1, PERIOD, 2)
    Y = np.fft.rfft(b, axis=1)[:, BINS] / PERIOD                       # rectangular window: tones are orthogonal
    level = 10 * np.log10((np.abs(Y) ** 2).sum(1))
    A = np.abs(np.fft.rfft(b * np.hanning(PERIOD)[None, :, None], axis=1) / PERIOD) ** 2
    aud = 10 * np.log10(A[:, 10:1500].sum(1))
    for i in range(0, len(b), 5):
        print(f"{i/10:5.1f} s   17-23 kHz {level[i,0]:7.1f} {level[i,1]:7.1f} dBFS   0.1-15 kHz {aud[i,0]:7.1f} {aud[i,1]:7.1f} dBFS")
    quiet = np.median(level[6:15], 0)
    start = np.flatnonzero(level[8:, :].max(1) > quiet.max() + 6)[0] + 8   # first block of the left-speaker segment
    print("probe starts in block", start, " quiet level", quiet)
    noise = np.mean(np.abs(Y[start - 8 : start - 1]) ** 2, 0)

    for name, lo in (("left speaker", start + 2), ("right speaker", start + 22)):
        X = tones(BINS)[0][BINS] / PERIOD
        H = Y[lo : lo + 15] / X[None, :, None]
        for m in range(2):
            p = np.mean(np.abs(H[..., m]) ** 2, 0)
            s = 10 * np.log10(np.mean(np.abs(Y[lo : lo + 15, :, m]) ** 2, 0) / noise[:, m])
            print(f"\n{name} -> mic {m}: gain and SNR per tone in 100 ms, by 500 Hz band")
            for f in range(17000, 23000, 500):
                q = (freq >= f) & (freq < f + 500)
                print(f"  {f/1000:4.1f} kHz  gain {10*np.log10(p[q].mean()):6.1f} dB   SNR {np.mean(s[q]):5.1f} dB")

    # drift: a clock difference e turns the phase of the tone at f by 2 pi f e t
    lo = start + 42
    for name, first in (("left", 0), ("right", 1)):
        for m in range(2):
            Z = Y[lo : lo + 45, first::2, m]
            f = freq[first::2]
            step = np.angle(np.sum(Z[1:] * np.conj(Z[:-1]), 0))
            w = np.abs(Z).mean(0) ** 2
            e = np.sum(w * step / (2 * np.pi * f * PERIOD / FS)) / w.sum()
            rot = Z * np.exp(-2j * np.pi * f * e * np.arange(len(Z))[:, None] * PERIOD / FS)
            ref = rot.mean(0)
            resid = np.sum(np.abs(rot - ref) ** 2) / np.sum(np.abs(rot) ** 2)
            common = np.angle(np.sum(rot * np.conj(ref), 1))
            print(f"{name} -> mic {m}: clock difference {e*1e6:8.3f} ppm, residual change {10*np.log10(resid):6.1f} dB, "
                  f"common phase rms {np.std(common)*1e3:6.1f} mrad")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    add_devices(parser)
    args = parser.parse_args()
    if not os.path.exists(args.file):
        play(args.file, args.speaker, args.mic)
    analyze(args.file)
