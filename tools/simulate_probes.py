"""Compare the waveforms on simulated echoes of real motions.

  python -m tools.simulate_probes FILE [PROBE ...]        FILE is made by handsonar.py record with the tone probe

The hand positions reproduce the tracks of the recording, so all waveforms see the same motions. The echoes, the room,
the noise and the ultrasonic lines are simulated, with the same peak level for all waveforms and three sets of
random hands. The recognized gestures are not a measure of the accuracy with a real hand."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from handsonar import CUE_SECONDS, FS, KINDS, PERIOD, Bank, Gestures, MixingBank, Motions, Tracker, make_probe, periods_of, track, waveforms
from tools import simulate

STEPS = CUE_SECONDS * 100
HEIGHT = 0.15                                   # m, assumed height of the hand


def smooth(x, width=3.0):
    g = np.exp(-0.5 * (np.arange(-12, 13) / width) ** 2)
    return np.convolve(np.pad(x, 12, "edge"), g / g.sum(), "valid")


def positions(rows, level):
    """Hand positions (sample, 3) at a fixed height that reproduce the two tracked paths of one cue."""
    good = ((rows[:, 2] > 0.5) & (rows[:, 0] < 1.1)).all(1) & (level > 100) & (np.abs(rows[:, 0, 0] - rows[:, 0, 1]) < 0.27)
    known, steps = np.flatnonzero(good), np.arange(STEPS)
    x, y = np.meshgrid(np.arange(-0.4, 0.401, 0.01), np.arange(0.06, 0.75, 0.01), indexing="ij")
    grid = np.stack([x.ravel(), y.ravel(), np.full(x.size, HEIGHT)], 1)
    wanted = []
    for k in range(2):
        path = np.interp(steps, known, rows[known, 0, k])
        wanted.append(smooth(np.array([np.median(path[max(0, i - 5):i + 6]) for i in steps])))
    near = ((simulate.path_lengths(grid)[None] - np.stack(wanted, 1)[:, None]) ** 2).sum(2).argmin(1)
    at = np.arange(STEPS * PERIOD) / PERIOD - 0.5
    return np.stack([np.interp(at, steps, smooth(grid[near, k])) for k in range(3)], 1)


def process(source, motions, labels, name, mix, seed):
    """Returns (true path, true speed, tracked path, probability) for each step and speaker, and the number of right gestures."""
    probe = make_probe(name)
    tracker = Tracker.__new__(Tracker)          # only the filters for fast motion
    tracker.tones = probe.tones
    tracker.fast = (MixingBank if mix else Bank)(probe, 4, np.arange(-4.0, 4.01, 0.2), slow=0.12, accel=0.3)
    tracker.slow = Bank(probe, 4, np.arange(-0.4, 0.41, 0.4), slow=0.03, accel=0.03)
    waves, gestures, rows, right = waveforms(probe), Gestures(without=source), [], 0
    for i, (x, label) in enumerate(zip(motions, labels)):
        rng = np.random.default_rng(100 * seed + i)
        y, before = simulate.with_lines(simulate.record(waves, x, rng), rng)
        fast, _, profile = tracker.run(periods_of(y, 0), before)
        gestures.motions = Motions()
        found = [m for f, p in zip(fast, profile) if (m := gestures.motions.feed(f, p.max()))]
        right += label in KINDS and [g for _, m in found if (g := gestures.name(m)) in KINDS] == [label]
        truth = simulate.path_lengths(x)
        at = (np.arange(len(fast)) + 1) * PERIOD - tracker.fast.window // 2
        use = at >= 30 * PERIOD
        speed = np.abs(np.gradient(truth, 1 / FS, axis=0))
        rows.append(np.stack([truth[at[use]], speed[at[use]], fast[use][:, 0], fast[use][:, 2]], -1).reshape(-1, 4))
    return np.concatenate(rows), right


if __name__ == "__main__":
    d, (rows, _, profile) = track(sys.argv[1])
    cues = [(t, str(label)) for t, label in zip(d["times"], d["labels"]) if label != "no gesture"]
    motions = [positions(rows[t:t + STEPS], profile[t:t + STEPS].max((1, 2))).astype(np.float32) for t, _ in cues]
    labels = [label for _, label in cues]
    names = sys.argv[2:] or ["tones", "chirp", "fmcw"]
    variants = [(name, False) for name in names] + [("fmcw", True)] * ("fmcw" in names)
    jobs = [(os.path.basename(sys.argv[1]), motions, labels, *v, seed) for v in variants for seed in range(3)]
    with ProcessPoolExecutor(6, get_context("spawn")) as pool:
        results = list(pool.map(process, *zip(*jobs)))
    print(f"{'':28s}tracked within 10 cm at path speeds [m/s] of   wrong    track on a   gestures\n"
          f"{'waveform and receiver':28s}{'0.3 to 1':>12s}{'1 to 2':>12s}{'above 2':>12s}{'tracks':>16s}{'still hand':>14s}{'right':>11s}")
    for i, (name, mix) in enumerate(variants):
        part = results[3 * i:3 * i + 3]
        r = np.concatenate([p[0] for p in part])
        r = r[r[:, 0] < 1.0]
        seen = r[:, 3] > 0.5
        hit = seen & (np.abs(r[:, 2] - r[:, 0]) < 0.1)
        shares = [hit[(r[:, 1] >= a) & (r[:, 1] < b)].mean() for a, b in ((0.3, 1), (1, 2), (2, 9))]
        print(f"{name + (', mixing' if mix else ', matched filters'):28s}" + "".join(f"{s:12.0%}" for s in shares)
              + f"{(seen & ~hit)[r[:, 1] > 0.3].mean():16.0%}{seen[r[:, 1] < 0.1].mean():14.0%}{sum(p[1] for p in part):6d} of {3 * sum(k in KINDS for k in labels)}")
