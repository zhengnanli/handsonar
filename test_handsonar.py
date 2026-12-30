"""Tests on simulated recordings. A waveform and a number of hands per gesture are optional.

  python test_handsonar.py [tones] [3]

The examples of gestures also come from simulated hands, with other positions and speeds than the tested ones.
python handsonar.py replay tests the names on a real recording. The limits are for the tones: with fmcw, a slow push
can get the name push."""
import sys

import numpy as np

from handsonar import FS, KINDS, PERIOD, RENEW, SYNC_REPEATS, Gestures, Motions, Noise, Tracker, low_edge, make_probe, periods_of, sync_signal, synchronize, waveforms
from tools import simulate

LEARN = 3                                       # simulated hands for the examples of each gesture


def simulate_and_track(tracker, waves, kind, seed, examples=((), ())):
    rng = np.random.default_rng(seed)
    t, x, span = simulate.hand_path(kind, rng)
    y, before = simulate.with_lines(simulate.record(waves, x, rng), rng)
    fast, slow, profile = tracker.run(periods_of(y, 0), before)
    gestures, motions, events, found, slider = Gestures(needed=False), Motions(), [], [], []
    gestures.examples, gestures.labels = examples
    for f, s, p in zip(fast, slow, profile):
        e, m = gestures.feed(f, s, p.max()), motions.feed(f, p.max())
        events += [e[1]] if e else []
        found += [m[1]] if m else []
        slider.append(gestures.slider)
    return x, span, fast, events, found, np.array(slider)


def simulated_examples(tracker, waves):
    """Motions and labels of simulated hands that are not used in the test."""
    motions, labels = [], []
    for kind in (*KINDS, "slow push"):
        for seed in range(1000, 1000 + LEARN):
            found = simulate_and_track(tracker, waves, kind, seed)[4]
            if found:
                motions.append(max(found, key=len)), labels.append(kind)
    return motions, labels


def check_synchronization(probe):
    """The recording must be cut at the start of a period, also when it starts n samples later."""
    waves, low = waveforms(probe), low_edge(probe.tones)
    sent = np.concatenate([np.zeros((2, FS)), np.tile(sync_signal(low), SYNC_REPEATS), np.tile(waves, 150)], 1)
    size = sent.shape[1] + FS // 10
    response = simulate.room(np.fft.rfftfreq(size, 1 / FS))
    y = np.fft.irfft(np.einsum("sf,sfm->fm", np.fft.rfft(sent, size), response), size, axis=0)
    rng = np.random.default_rng(0)
    found = []
    for shift in (0, 1, 137, 479, 2400, 4799):
        z = np.concatenate([np.zeros((shift, 2)), y]) + rng.normal(0, simulate.NOISE, (len(y) + shift, 2))
        found.append(int(synchronize(z, low) - shift + PERIOD // 2) % PERIOD - PERIOD // 2)
    print(f"synchronization: errors {found} samples")
    assert max(map(abs, found)) <= 1


def check_live_path(tracker, waves):
    """The live step and the offline run must give the same track."""
    rng = np.random.default_rng(3)
    y, before = simulate.with_lines(simulate.record(waves, simulate.hand_path("swipe left", rng, 2.0)[1], rng), rng)
    y = periods_of(y, 0)
    offline, state, differ = tracker.run(y, before), tracker.start(), 0
    matrices = tracker.matrices(Noise(tracker.tones, before).density())
    for i in range(min(len(y), RENEW)):
        state, out = tracker.step(state, y[i:i + 1], matrices)
        differ += any(np.abs(np.asarray(a)[0] - b[i]).max() > 1e-2 for a, b in zip(out[:2], offline))
    print(f"live and offline tracks differ by more than 0.01 in {differ} of {len(y)} steps")
    assert differ <= 0.02 * len(y)              # rounding decides where two echoes are equally likely


def check_gestures(tracker, waves, hands):
    examples = simulated_examples(tracker, waves)
    print(f"{'':12s} {'recognized':>10s}  other events; share of the gesture tracked within 10 cm; median errors")
    correct, tracked, rise = [], [], []
    for kind in (*KINDS, "still", "slow push"):
        other, good, inside, path, speed = {}, 0, [], [], []
        for seed in range(hands):
            x, (a, b), fast, events, _, slider = simulate_and_track(tracker, waves, kind, seed, examples)
            if kind == "slow push":
                rise.append(slider[int((b + 0.2) * 100)] - slider[int(a * 100)])
            wanted = [kind] if kind in KINDS else []
            good += events == wanted
            if events != wanted:
                key = ", ".join(events) or "none"
                other[key] = other.get(key, 0) + 1
            truth = simulate.path_lengths(x)
            v = np.gradient(truth, 1 / FS, axis=0)
            at = (np.arange(len(fast)) + 1) * PERIOD - tracker.fast.window // 2     # centre of each window
            use = at >= 0
            p, q, here = fast[use].transpose(1, 0, 2)
            at = at[use]
            on = ((at / FS > a) & (at / FS < b))[:, None] & (np.abs(v[at]) > 0.3)
            inside.append(((np.abs(p - truth[at]) < 0.1) & (here > 0.5))[on])
            path.append(np.abs(p - truth[at])[on & (here > 0.5)])
            speed.append(np.abs(q - v[at])[on & (here > 0.5)])
        inside, path, speed = map(np.concatenate, (inside, path, speed))
        correct.append(good / hands)
        tracked.append(inside.mean() if len(inside) else np.nan)
        errors = f"{inside.mean():4.0%}  {100 * np.median(path):.1f} cm  {np.median(speed):.2f} m/s" if kind in KINDS else ""
        print(f"{kind:12s} {good:4d} of {hands:3d}  {other or ''}  {errors}")
    print(f"slider rise in a slow push of {simulate.SLOW_TRAVEL * 100:.0f} cm: median {np.median(rise):.2f}, "
          f"smallest {min(rise):.2f}, largest {max(rise):.2f}")
    return np.array(correct), np.array(tracked), np.array(rise)


if __name__ == "__main__":
    probe = make_probe(*sys.argv[1:2])
    hands = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tracker, waves = Tracker(probe), waveforms(probe)
    check_synchronization(probe)
    check_live_path(tracker, waves)
    correct, tracked, rise = check_gestures(tracker, waves, hands)
    assert (tracked[: len(KINDS)] >= 0.9).all(), "a gesture is tracked within 10 cm in less than 90 % of the steps"
    assert correct[: len(KINDS)].mean() >= 0.8, "less than 80 % of the gestures get the right name"
    assert (correct[len(KINDS):] == 1).all(), "a still or slow hand gives a gesture"
    assert np.median(rise) > 0.25 and min(rise) > 0
