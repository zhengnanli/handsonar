"""Draw examples of the matched filter output z(L, v) for the README.

  python -m tools.filter_output TONES SWITCHED        two recordings: with the tones only, and with switched waveforms"""
import os
import sys

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from handsonar import CUE_SECONDS, PATHS, PERIOD, Bank, MixingBank, Noise, Probe, periods_of, probe_of
from tools.spectrograms import COLORS, DOCS

SPEEDS = np.arange(-4.0, 4.01, 0.2)


def output(file, name, start, step, mix=False, clutter=True):
    """Output (speaker, path, speed) for the window that ends after `step` of the cue at `start`."""
    d = np.load(file)
    probe = Probe(*(d[f"{name}_{field}"] for field in Probe._fields)) if name else probe_of(d)
    y = periods_of(d["y"], int(d["drop"]))[start:start + CUE_SECONDS * 100 - 20].reshape(-1, 2)
    noise = Noise(probe.tones, np.zeros((0, 2)))
    noise.feed(y)
    bank = (MixingBank if mix else Bank)(probe, 4, SPEEDS, slow=0.12, accel=0.3)
    density = noise.density()
    if not clutter:
        bank.clutter, density = 0 * bank.clutter, np.ones(len(density))
    end = (step + 1) * PERIOD
    return np.asarray(bank.images(jnp.asarray(y[None, end - bank.window:end]), bank.matrix(density)))[0]


def draw(panels, file):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), sharex=True, sharey=True, layout="constrained")
    for axis, (title, z) in zip(axes, panels):
        path, speed = np.unravel_index(z.argmax(), z.shape)
        print(f"{title:40s} largest at {PATHS[path]:.2f} m, {SPEEDS[speed]:.1f} m/s")
        image = axis.pcolormesh(100 * PATHS, SPEEDS, 10 * np.log10(z.T / z.max()), cmap=COLORS, vmin=-10, vmax=0, shading="nearest", rasterized=True)
        axis.plot(100 * PATHS[path], SPEEDS[speed], "o", ms=13, mfc="none", mec="#D55E00", mew=1.6)
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("Path length [cm]")
        axis.minorticks_on()
    axes[0].set_ylabel("Path speed [m/s]")
    fig.colorbar(image, ax=axes, label="Level relative to the maximum [dB]", pad=0.01)
    fig.savefig(os.path.join(DOCS, file), dpi=130)


if __name__ == "__main__":
    tones, switched = sys.argv[1:3]
    swipe = output(tones, None, 8000, 140)
    draw([("Left speaker, C of white noise", output(tones, None, 8000, 140, clutter=False)[0]), ("Left speaker, full C", swipe[0]),
          ("Right speaker, full C", swipe[1])], "output-swipe-left.png")
    draw([("Tones", output(switched, "tones", 6800, 123)[0]), ("Chirp", output(switched, "chirp", 11200, 108)[0]),
          ("FMCW", output(switched, "fmcw", 23200, 113)[0]), ("FMCW, usual receiver", output(switched, "fmcw", 23200, 113, mix=True)[0])],
         "output-waveforms.png")
