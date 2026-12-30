"""Choose the tones of the two speakers by the highest sidelobe of the wideband ambiguity function.

A tone at f that travels a path of length p, changing at the speed q, is received at f (1 - q/c).
The sidelobe is the largest response of either speaker's replica to an echo of either speaker,
outside the main lobe, relative to the matched response.

  python -m tools.design_probe show                     sidelobes and levels of the waveforms of handsonar.py
  python -m tools.design_probe regular                  sidelobes of regular combs
  python -m tools.design_probe search LOW TONES SECONDS SEED    search between LOW and 23000 Hz and print a table for
                                        handsonar.py; it has 17000 12 40 0 and 5000 44 60 0"""
import sys
import time

import numpy as np

from handsonar import C, FS, PEAK, PROBES, make_probe, waveforms

WINDOW = 1920                                   # samples, 40 ms
BETA = 6.0                                      # Kaiser window
REACH = 1.2                                     # m, largest path difference between replica and echo
SPEEDS = np.arange(-4, 4.01, 0.2)               # m/s, path speed of the replica
TRUE = np.array([0.0, 1.0, 2.0, 3.6])           # m/s, path speed of the echo
MAIN_PATH, MAIN_SPEED = 0.10, 1.05              # half widths of the main lobe

_n = np.arange(WINDOW) - (WINDOW - 1) / 2
_w = np.kaiser(WINDOW, BETA)
_nu = np.arange(0, FS / 2 + 1, 2.0)
_W = (np.fft.rfft(_w, FS // 2) * np.exp(1j * np.pi * _nu * (WINDOW - 1) / FS)).real / _w.sum()


def spectrum(nu):
    return np.interp(np.abs(nu), _nu, _W)


def sidelobe(tones, phases, amps=None, step=0.005):
    """tones: two arrays in Hz; phases: two arrays in rad; amps: two arrays, or None for equal tones; step: in path, m.
    Returns the peak and the rms sidelobe in dB."""
    PATHS = np.arange(-REACH, REACH, step)
    peak, power, count = 0, 0, 0
    weights = [w / np.linalg.norm(w) for w in (amps if amps is not None else [np.ones(len(t)) for t in tones])]
    for a in range(2):                          # replica
        steer = np.exp(2j * np.pi * np.outer(tones[a], PATHS) / C) * weights[a][:, None]
        for b in range(2):                      # echo
            echo = tones[b][None, :] * (1 - TRUE[:, None] / C)
            look = tones[a][None, :] * (1 - SPEEDS[:, None] / C)
            G = spectrum(look[None, :, :, None] - echo[:, None, None, :])      # echo speed, speed, tone, tone
            G = (G * weights[b] * np.exp(1j * phases[b])).sum(-1) * np.exp(-1j * phases[a])
            A = np.abs(G @ steer) ** 2                                          # echo speed, speed, path
            if a == b:
                main = (np.abs(SPEEDS[None, :, None] - TRUE[:, None, None]) < MAIN_SPEED) & (np.abs(PATHS) < MAIN_PATH)
                A = np.where(main, 0, A)
            peak, power, count = max(peak, A.max()), power + A.sum(), count + A.size
    return 10 * np.log10(peak), 10 * np.log10(power / count)


def schroeder(n):
    return -np.pi * np.arange(n) ** 2 / n


def regular(step):
    f = np.arange(17000, 23001, step, dtype=float)
    return [f[0::2], f[1::2]]


def search(low, count, seconds, seed):
    """Random start, then exchange one tone (or redraw one phase) at a time and keep improvements."""
    rng = np.random.default_rng(seed)
    grid = np.arange(low, 23001, 100.0)
    step = 0.02 if low == 17000 else 0.01       # m, a third to a half of the resolution
    best = None
    end = time.time() + seconds
    while time.time() < end:
        if best is None:
            pick = rng.permutation(len(grid))[: 2 * count]
            phase = rng.uniform(0, 2 * np.pi, 2 * count)
        else:
            pick, phase = best[1].copy(), best[2].copy()
            i = rng.integers(2 * count)
            if rng.random() < 0.7:
                pick[i] = rng.choice(np.setdiff1d(np.arange(len(grid)), pick))
            phase[i] = rng.uniform(0, 2 * np.pi)
        s = sidelobe([grid[pick[:count]], grid[pick[count:]]], [phase[:count], phase[count:]], step=step)
        if best is None or s[0] < best[0][0]:
            best = s, pick, phase
    order = [np.argsort(best[1][:count]), count + np.argsort(best[1][count:])]
    return best[0], [grid[best[1][o]] for o in order], [best[2][o] for o in order]


if __name__ == "__main__":
    if sys.argv[1] == "show":
        for name in PROBES:
            probe = make_probe(name)
            x = waveforms(probe)
            rms = 20 * np.log10(x.std(1))
            print(f"{name}: sidelobes peak %.1f dB, rms %.1f dB; " % sidelobe(*probe)
                  + f"level {rms[0]:.1f} and {rms[1]:.1f} dBFS, crest factor {20 * np.log10(PEAK) - rms[0]:.1f} and {20 * np.log10(PEAK) - rms[1]:.1f} dB")
    elif sys.argv[1] == "regular":
        for step in (100, 200, 300, 400, 500):
            t = regular(step)
            print(f"regular {step} Hz, {len(t[0])}+{len(t[1])} tones: peak %.1f dB, rms %.1f dB" % sidelobe(t, [schroeder(len(x)) for x in t]))
    else:
        s, t, p = search(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
        print(f"searched {sys.argv[3]} tones per speaker, seed {sys.argv[5]}: peak {s[0]:.1f} dB, rms {s[1]:.1f} dB, "
              f"closest spacing {np.diff(np.sort(np.concatenate(t))).min():.0f} Hz")
        for table, form in ((np.array(t) / 100, "{:.0f}"), (np.array(p), "{:.2f}")):
            print("(" + ",\n ".join("(" + ", ".join(form.format(v) for v in row) + ")" for row in table) + "),")
