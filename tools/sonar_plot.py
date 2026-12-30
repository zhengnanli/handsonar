"""Draw the sonar plot of the README: the echoes over range and time, and over range and bearing at some times.

  python -m tools.sonar_plot FILE CUE SECONDS [SECONDS ...]

FILE is made by handsonar.py record with one waveform. CUE is the number of a cue, from 0, and SECONDS are times after its
start, one polar panel for each. The two path lengths give a position only with an assumed height of the hand. The figure
goes to docs/ with the name of the gesture."""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from handsonar import ECHO, PATHS, SPAN, polar_cells, polar_level, track
from tools.spectrograms import COLORS, DOCS

RANGES = np.arange(0.10, 0.401, 0.0025)         # m
BEARINGS = np.radians(np.arange(-60, 60.1, 0.5))                # 0 is towards the user, positive to the right
ORANGE = "#D55E00"


def sector(level):
    """Mean of the two speakers, (range, bearing), for the echo level in dB (speaker, path)."""
    r, b = np.meshgrid(RANGES, BEARINGS, indexing="ij")
    return polar_level(level, polar_cells(r, b)).reshape(r.shape)


def echogram(axis, level, row, seconds, times):
    """Echo level (step, path) of one speaker, with its track and the times of the polar panels."""
    strongest = level.max(1)
    seen = strongest > 10 * np.log10(ECHO)      # the program ignores weaker echoes
    shown = np.where(seen[:, None], level - strongest[:, None], -np.inf)
    axis.pcolormesh(seconds, 50 * PATHS, shown.T, cmap=COLORS, vmin=-SPAN, vmax=0, shading="nearest", rasterized=True)
    axis.plot(seconds, np.where(seen & (row[:, 2] > 0.5), 50 * row[:, 0], np.nan), color=ORANGE, lw=1.4)
    for t in times:
        axis.axvline(t, color="#55534f", lw=0.9, ls="--")
    axis.set(xlabel="Time after the cue [s]", xlim=(0.8, 1.9), ylim=(65, 15))
    axis.minorticks_on()


def polar(axis, level):
    k, j = np.unravel_index(level.argmax(), level.shape)
    print(f"largest at {100 * RANGES[k]:.0f} cm, {np.degrees(BEARINGS[j]):+.0f} degrees")
    image = axis.pcolormesh(BEARINGS, 100 * RANGES, level - level.max(), cmap=COLORS, vmin=-SPAN, vmax=0, shading="nearest", rasterized=True)
    axis.plot(BEARINGS[j], 100 * RANGES[k], "o", ms=13, mfc="none", mec=ORANGE, mew=1.6)
    axis.set_theta_zero_location("S")           # the laptop is at the top, and the right of the user is right
    axis.set(thetamin=-60, thetamax=60, ylim=(0, 100 * RANGES[-1]), yticks=range(10, 41, 10))
    axis.set_xticks(np.radians(range(-60, 61, 30)))
    axis.tick_params(labelsize=8)
    axis.grid(color="#c9c8c4", lw=0.5)
    axis.text(0.17, 0.80, "Range [cm]", rotation=30, ha="center", va="center", transform=axis.transAxes)
    axis.set_xlabel("Bearing", labelpad=-4)
    return image


if __name__ == "__main__":
    d, (fast, _, profile) = track(sys.argv[1])
    cue, times = int(sys.argv[2]), [float(t) for t in sys.argv[3:]]
    steps = d["times"][cue] + np.arange(400)
    level, seconds = 10 * np.log10(profile[steps] + 1e-9), (np.arange(400) + 1) / 100          # a window ends at its time
    fig = plt.figure(figsize=(10, 5.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.1, 1))
    axes = top.subplots(1, 2, sharey=True)
    for s, side in enumerate(("Left", "Right")):
        echogram(axes[s], level[:, s], fast[steps][:, :, s], seconds, times)
        axes[s].set_title(f"{side} speaker", fontsize=9)
    axes[0].set_ylabel("Half of the path [cm]")
    polars = bottom.subplots(1, len(times), subplot_kw={"projection": "polar"}, squeeze=False)[0]
    for axis, t in zip(polars, times):
        image = polar(axis, sector(level[round(100 * t) - 1]))
        axis.set_title(f"{t:.2f} s", fontsize=9, pad=-14)
    top.colorbar(image, ax=axes, label="Level relative to\nthe strongest echo [dB]", pad=0.01)
    fig.savefig(os.path.join(DOCS, f"sonar-{str(d['labels'][cue]).replace(' ', '-')}.png"), dpi=130)
