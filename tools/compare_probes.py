"""Compare the waveforms of a recording in which the waveform changes from cue to cue.

  python handsonar.py record FILE --probes tones chirp fmcw --repeats 3
  python -m tools.compare_probes FILE

Each cue is processed alone, with filters for the noise of that cue. FMCW is processed twice: with the whitened
matched filters, and with the usual receiver that mixes the echo with the sweep.

The examples of the program come from recordings with the tones, which can favor the tones. The second count therefore
compares each cue only with the other cues of the same file, from all waveforms with the matched filters."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from handsonar import CUE_SECONDS, KINDS, PERIOD, Gestures, Noise, Probe, Tracker, periods_of

LENGTH = CUE_SECONDS * 100 - 20                 # steps; the next waveform can start 0.2 s before the next cue


def process(file, name, mix):
    """Track all cues of one waveform. Returns (label, names, echo level, tracked steps, share of steps that fit the speed, motions)."""
    d = np.load(file)
    probe = Probe(*(d[f"{name}_{field}"] for field in Probe._fields))
    tracker, gestures = Tracker(probe, mix), Gestures(without=os.path.basename(file), needed=False)
    y = periods_of(d["y"], int(d["drop"]))
    out = []
    for start, label, which in zip(d["times"], d["labels"], d["which"]):
        part = y[start:start + LENGTH]
        if d["probes"][which] != name or len(part) < LENGTH:
            continue
        noise = Noise(probe.tones, np.zeros((0, 2)))
        noise.feed(part.reshape(-1, 2))
        fast, _, profile = (np.asarray(a) for a in tracker.step(tracker.start(), part, tracker.matrices(noise.density()))[1])
        level = profile.max((1, 2))
        gestures.motions.__init__()
        motions = [m[1] for f, p in zip(np.concatenate([fast, 0 * fast[:50]]), np.concatenate([level, np.zeros(50)]))
                   if (m := gestures.motions.feed(f, p))]
        names = [g for m in motions if (g := gestures.name(m)) in KINDS]
        seen = (fast[:, 2] > 0.5) & (level > 100)[:, None]
        both = seen[1:] & seen[:-1]
        error = np.abs(np.diff(fast[:, 0], axis=0) - (fast[1:, 1] + fast[:-1, 1]) / 2 * PERIOD / 48000)
        peak = 10 * np.log10(np.quantile(level[seen.any(1)], 0.9)) if seen.any() else np.nan
        out.append((str(label), names, peak, int(seen.any(1).sum()), float((error[both] < 0.02).mean()) if both.any() else np.nan, motions))
    return out


def count_right(cues, names):
    """Gestures with the right name, and other cues without a gesture."""
    right = [n == ([c[0]] if c[0] in KINDS else []) for c, n in zip(cues, names)]
    real = [c[0] in KINDS for c in cues]
    return f"{sum(r and k for r, k in zip(right, real)):2d} of {sum(real):2d}   {sum(r and not k for r, k in zip(right, real)):2d} of {len(cues) - sum(real):2d}"


def names_within(results, jobs, which, gestures):
    """Names of the cues of one variant, with the other cues of the file as examples."""
    out = []
    for i, cue in enumerate(results[which]):
        use = [c for (name, mix), cues in zip(jobs, results) if not mix
               for j, c in enumerate(cues) if c[5] and not (name == jobs[which][0] and j == i)]
        gestures.examples, gestures.labels = [max(c[5], key=len) for c in use], [c[0] for c in use]
        out.append([g for m in cue[5] if (g := gestures.name(m)) in KINDS])
    return out


if __name__ == "__main__":
    file = sys.argv[1]
    names = [str(p) for p in np.load(file)["probes"]]
    jobs = [(name, False) for name in names] + [(name, True) for name in names if name == "fmcw"]
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:
        results = list(pool.map(process, *zip(*[(file, *job) for job in jobs])))
    if not Gestures(without=os.path.basename(file), needed=False).examples:
        print("There are no examples from other recordings, so the first table has no right gestures.\n")
    print(f"{'':32s} gestures  other cues without  echo above   time with a track    steps where path\n"
          f"{'waveform and receiver':32s} right     a false gesture     noise [dB]   per gesture [s]      and speed agree")
    for (name, mix), cues in zip(jobs, results):
        real = [c for c in cues if c[0] in KINDS]
        print(f"{name + (', mixing' if mix else ', matched filters'):32s} {count_right(cues, [c[1] for c in cues])}"
              f"{np.nanmedian([c[2] for c in real]):22.1f} {np.median([c[3] for c in real]) / 100:14.2f} {np.nanmean([c[4] for c in real]):20.0%}")
    print("\nwith the other cues of this file as examples")
    for i, (name, mix) in enumerate(jobs):
        print(f"{name + (', mixing' if mix else ', matched filters'):32s} {count_right(results[i], names_within(results, jobs, i, Gestures(needed=False)))}")
    print("\nwrong cues")
    for (name, mix), cues in zip(jobs, results):
        wrong = [f"{c[0]}: {', '.join(c[1]) or '-'}" for c in cues if c[1] != ([c[0]] if c[0] in KINDS else [])]
        print(f"  {name}{', mixing' if mix else ''}: " + ("; ".join(wrong) or "none"))
