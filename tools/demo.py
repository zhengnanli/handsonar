"""Draw the animation of the README from a recording.

  python -m tools.demo FILE FIRST LAST        cues FIRST to LAST - 1 of a recording made by handsonar.py record

The tracks and the names are the output of the program, without the examples of this recording. The hand position is
computed from the two paths, with the positions of the speakers and microphones in handsonar.py and a fixed height."""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

from handsonar import CUE_SECONDS, MICS, SPEAKERS, Gestures, track
from tools.simulate import path_lengths

LEFT, RIGHT, INK, GRAY = "#0072B2", "#D55E00", "#222222", "#8a8984"
HEIGHT = 0.15                                   # m
SPAN = 4                                        # s, time shown in the right panel

d, (fast, slow, profile) = track(sys.argv[1])
gestures = Gestures(without=os.path.basename(sys.argv[1]))
begin, end = d["times"][int(sys.argv[2])], d["times"][int(sys.argv[3]) - 1] + CUE_SECONDS * 100
level = profile.max((1, 2))

x, y = np.meshgrid(np.arange(-0.4, 0.401, 0.005), np.arange(0.0, 0.7, 0.005), indexing="ij")
grid = np.stack([x.ravel(), y.ravel(), np.full(x.size, HEIGHT)], 1)
paths = path_lengths(grid)
hand, names, feed = np.full((len(fast), 2), np.nan), [], gestures.motions.feed


def feed_and_place(row, strongest):
    """Keep the hand positions of each motion that the program finds."""
    found = feed(row, strongest)
    if found:
        first, motion = found
        both = np.stack([motion[:, 0] + motion[:, 1] / 2, motion[:, 0] - motion[:, 1] / 2], 1)
        place = grid[((paths[None] - both[:, None]) ** 2).sum(2).argmin(1), :2]
        g = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
        place = np.stack([np.convolve(np.pad(p, 6, "edge"), g / g.sum(), "valid") for p in place.T], 1)
        hand[first:first + 2 * len(place)] = np.repeat(place, 2, 0)[: len(hand) - first]
    return found


gestures.motions.feed = feed_and_place
for i in range(end):
    event = gestures.feed(fast[i], slow[i], level[i])
    if event and i >= begin:
        names.append((i, event[1]))
        print(f"{i / 100:.2f} s  {event[1]}")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.linewidth": 0.8, "xtick.color": INK, "ytick.color": INK})
fig, (top, side) = plt.subplots(1, 2, figsize=(9, 4.7), width_ratios=(1, 1.15))
fig.subplots_adjust(left=0.02, right=0.985, bottom=0.2, top=0.9, wspace=0.14)
top.set(xlim=(-0.34, 0.34), ylim=(0.56, -0.07), aspect="equal", xticks=[], yticks=[])
top.spines[:].set_visible(False)
top.set_title("Hand above the laptop, seen from above", fontsize=10, color=INK)
top.add_patch(FancyBboxPatch((-0.155, 0.0), 0.31, 0.215, boxstyle="round,pad=0,rounding_size=0.01", fc="#eceae6", ec=GRAY))
top.add_patch(FancyBboxPatch((-0.13, 0.055), 0.26, 0.075, boxstyle="round,pad=0,rounding_size=0.005", fc="#d9d6d0", ec="none"))
top.add_patch(FancyBboxPatch((-0.045, 0.145), 0.09, 0.055, boxstyle="round,pad=0,rounding_size=0.005", fc="#d9d6d0", ec="none"))
top.plot([-0.155, 0.155], [-0.012, -0.012], color="#55534f", lw=5, solid_capstyle="round")
for position, color in zip(SPEAKERS, (LEFT, RIGHT)):
    top.plot(position[0], position[1], "s", ms=9, color=color)
top.plot(MICS[:, 0], MICS[:, 1], "o", ms=5, mfc="white", mec=INK)
top.text(0.17, 0.085, "speakers", color=INK, fontsize=9, va="center")
top.text(0.05, -0.045, "microphones", color=INK, fontsize=9, va="center")
trail, = top.plot([], [], "-", color=INK, lw=3, alpha=0.25, solid_capstyle="round")
dot, = top.plot([], [], "o", ms=26, color=INK, alpha=0.85)
side.set(xlim=(-SPAN, 0), ylim=(65, 12), xlabel="Time [s]", ylabel="Half of the path [cm]")
side.grid(color="#e4e3df", lw=0.6)
side.set_title("Tracked by the echoes of each speaker", fontsize=10, color=INK)
tracks = [side.plot([], [], ".", ms=4, color=c, label=t)[0] for c, t in ((LEFT, "left speaker"), (RIGHT, "right speaker"))]
side.legend(loc="lower left", frameon=False, markerscale=3, fontsize=9, handletextpad=0.2)
label = fig.text(0.255, 0.075, "", ha="center", va="center", fontsize=24, fontweight="bold", color=INK)
steps = np.arange(begin, end, 8)                # a frame each 80 ms


def draw(i):
    recent = np.arange(max(i - SPAN * 100, 0), i)
    for k, line in enumerate(tracks):
        ok = (fast[recent, 2, k] > 0.5) & (level[recent] > 100)
        line.set_data((recent[ok] - i) / 100, 50 * fast[recent[ok], 0, k])
    past = hand[max(i - 45, 0):i + 1]
    trail.set_data(*past[~np.isnan(past[:, 0])].T)
    dot.set_data([hand[i, 0]], [hand[i, 1]])
    label.set_text(next((name for at, name in reversed(names) if 0 <= i - at < 170), ""))


FuncAnimation(fig, draw, steps).save(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "demo.gif"), PillowWriter(fps=12.5), dpi=90)
