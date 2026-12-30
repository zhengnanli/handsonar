"""Draw the spectrograms of the README.

  python -m tools.spectrograms FILE        FILE is made by handsonar.py record with the tone probe"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from handsonar import FS, PERIOD, low_edge, make_probe, periods_of, waveforms

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
COLORS = LinearSegmentedColormap.from_list("ir", np.array([     # white to dark blue
    [1, 1, 1], [0.9176, 0.9490, 0.9804], [0.7765, 0.8588, 0.9373], [0.6196, 0.7647, 0.8863], [0.4549, 0.6627, 0.8118],
    [0.2863, 0.5451, 0.7451], [0.1569, 0.4431, 0.6745], [0.0706, 0.3451, 0.5804], [0.0392, 0.2627, 0.4863],
    [0.0314, 0.2039, 0.4039], [0.0196, 0.1490, 0.3137], [0.0118, 0.0941, 0.2157], [0.0039, 0.0392, 0.1098]]))
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6})


def spectrogram(y, size, beta, hop):
    """Power of windows of `size` samples, (frequency, time), frequencies in Hz and window centres in s."""
    start = np.arange(0, len(y) - size + 1, hop)
    frames = y[start[:, None] + np.arange(size)] * np.kaiser(size, beta)
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T, np.fft.rfftfreq(size, 1 / FS), (start + (size - 1) / 2) / FS


def show(axis, power, f, t, limit, top):
    image = axis.pcolormesh(t, f, 10 * np.log10(power / top + 1e-20), cmap=COLORS, vmin=limit, vmax=0, shading="nearest", rasterized=True)
    axis.minorticks_on()
    return image


def probe(names, size, beta, hop, seconds, file, dpi=130):
    """The waveforms that are sent, one row for each waveform and one panel for each speaker."""
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 0.8 + 2.8 * len(names)), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for row, name in zip(axes, names):
        waves = np.tile(waveforms(make_probe(name)), (1, int(seconds * FS / PERIOD) + 8))
        for axis, x, side in zip(row, waves, ("left speaker", "right speaker")):
            power, f, t = spectrogram(np.roll(x, size // 2), size, beta, hop)       # the first window is centred on time 0
            low = min(low_edge(make_probe(name).tones) for name in names) / 1000
            use = (f > 1000 * low - 1000) & (f < 24000)
            image = show(axis, power[use], f[use] / 1000, (t - (size - 1) / 2 / FS) * 1000, -40, power.max())
            axis.set(xlim=(0, seconds * 1000), ylim=(low - 0.5, 23.5))
            axis.set_title({"tones": "Tones", "chirp": "Chirp", "fmcw": "FMCW", "wide": "Wide tones", "wide-fmcw": "Wide FMCW"}[name] + ", " + side, fontsize=9)
        row[0].set_ylabel("Frequency [kHz]")
    for axis in axes[-1]:
        axis.set_xlabel("Time [ms]")
    fig.colorbar(image, ax=axes, label="Level [dB]", pad=0.01)
    fig.savefig(os.path.join(DOCS, file), dpi=dpi)


def swipe(source, label, which, file):
    """Received signal in one cue: the whole band, and the band around one tone of each speaker."""
    d = np.load(source)
    y = periods_of(d["y"], int(d["drop"])).reshape(-1, 2).astype(float)
    start = d["times"][np.flatnonzero(d["labels"] == label)[which]] * PERIOD
    size = 8 * PERIOD                           # with the narrow taper about 40 ms are effective
    part = y[start - size // 2:start + 5 * FS // 2 + size // 2]
    both = [spectrogram(part[:, m], size, 30, 96) for m in range(2)]
    power, f, t = (both[0][0] + both[1][0]) / 2, both[0][1], both[0][2] - (size - 1) / 2 / FS
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained", width_ratios=(1.25, 1, 1))
    use = (f > 16400) & (f < 23600)
    image = show(axes[0], power[use], f[use] / 1000, t, -55, power[use].max())
    axes[0].set(ylabel="Frequency [kHz]", ylim=(16.5, 23.5))
    axes[0].set_title("Whole band", fontsize=9)
    for axis, tone, side in ((axes[1], d["tones"][0, 11], "left"), (axes[2], d["tones"][1, 11], "right")):
        near = np.abs(f - tone) <= 300
        show(axis, power[near], f[near] - tone, t, -55, power[use].max())
        axis.set(ylabel="Doppler shift [Hz]", ylim=(-300, 300))
        axis.set_title(f"Tone of the {side} speaker at {tone / 1000:.1f} kHz", fontsize=9)
    for axis in axes:
        axis.set(xlabel="Time after the cue [s]", xlim=(0.5, 2.4), xticks=(0.5, 1, 1.5, 2))
    fig.colorbar(image, ax=axes, label="Level [dB]", pad=0.01)
    fig.savefig(os.path.join(DOCS, file), dpi=130)


if __name__ == "__main__":
    probe(["tones"], 4 * PERIOD, 5, 48, 0.1, "spectrogram-tones.png")
    probe(["chirp", "fmcw"], 256, 30, 4, 0.02, "spectrogram-chirps.png")       # about 1.3 ms are effective
    probe(["wide"], 4 * PERIOD, 5, 48, 0.1, "spectrogram-wide.png", 300)          # so that a tone is wider than a pixel
    swipe(sys.argv[1], "swipe left", int(sys.argv[2]) if len(sys.argv) > 2 else 0, "spectrogram-swipe-left.png")
