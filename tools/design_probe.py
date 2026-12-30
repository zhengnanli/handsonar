"""Choose the tones of the two speakers by the highest sidelobe of the wideband ambiguity function.

A tone at f that travels a path of length p, changing at the speed q, is received at f (1 - q/c).
The sidelobe is the largest response of either speaker's replica to an echo of either speaker,
outside the main lobe, relative to the matched response. The tones in handsonar.py come from an earlier version of
this search, which changed one tone at a time.

  python -m tools.design_probe show                     sidelobes and levels of the waveforms of handsonar.py
  python -m tools.design_probe regular                  sidelobes of regular combs
  python -m tools.design_probe search LOW TONES STARTS SEED     optimize tones between LOW and 23000 Hz from random starts
                                        and print a table for handsonar.py, for example 17000 12 64 0
  python -m tools.design_probe draw LOW TONES STARTS SEED       the same, and draw the optimization for the README"""
import os
import sys
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from handsonar import C, FS, PEAK, PROBES, make_probe, waveforms

WINDOW = 1920                                   # samples, 40 ms
BETA = 6.0                                      # Kaiser window
REACH = 1.2                                     # m, largest path difference between replica and echo
SPEEDS = np.arange(-4, 4.01, 0.2)               # m/s, path speed of the replica
TRUE = np.array([0.0, 1.0, 2.0, 3.6])           # m/s, path speed of the echo
MAIN_PATH, MAIN_SPEED = 0.10, 1.05              # half widths of the main lobe
HIGH, GRID = 23000, 100                         # Hz, highest tone and spacing of the possible tones
FREE, FIXED = 400, 200                          # steps with free tones, then steps with the tones on the grid
RATE, PULL = 0.03, 0.2                          # step size of Adam, and weight of the terms for the grid
SOFT, SHARP = 20, 500                           # sharpness of the smooth maximum in the first and in the last step
BATCH = 16                                      # starts at the same time

_nu = np.arange(0, FS / 2 + 1, 2.0)
_w = np.kaiser(WINDOW, BETA)
_W = jnp.asarray((np.fft.rfft(_w, FS // 2) * np.exp(1j * np.pi * _nu * (WINDOW - 1) / FS)).real / _w.sum(), jnp.float32)


def spectrum(nu):
    """Transform of the window, interpolated between frequencies 2 Hz apart."""
    x = jnp.clip(jnp.abs(nu) / 2, 0, len(_W) - 1.001)
    i = x.astype(int)
    return _W[i] + (x - i) * (_W[i + 1] - _W[i])


def response(tones, phases, amps, paths):
    """Power (replica, echo, speed of the echo, speed of the replica, path difference), 1 for the matched replica.
    tones: two arrays in Hz; phases: two arrays in rad; amps: two arrays."""
    weights = [w / jnp.linalg.norm(w) for w in amps]
    power = []
    for a in range(2):                          # replica
        steer = jnp.exp(2j * jnp.pi * jnp.outer(tones[a], paths) / C) * weights[a][:, None]
        for b in range(2):                      # echo
            echo = tones[b] * (1 - TRUE[:, None] / C)
            look = tones[a] * (1 - SPEEDS[:, None] / C)
            G = spectrum(look[None, :, :, None] - echo[:, None, None, :])       # speed of the echo, speed, tone, tone
            G = (G * weights[b] * jnp.exp(1j * phases[b])).sum(-1) * jnp.exp(-1j * phases[a])
            z = G @ steer
            power.append(z.real**2 + z.imag**2)
    return jnp.stack(power).reshape(2, 2, *power[0].shape)


def sidelobes(tones, phases, amps, step):
    """`response` without the main lobe. step: in path, m."""
    paths = np.arange(-REACH, REACH, step)
    main = (np.abs(SPEEDS[:, None] - TRUE[:, None, None]) < MAIN_SPEED) & (np.abs(paths) < MAIN_PATH)
    return jnp.where(main & np.eye(2, dtype=bool)[:, :, None, None, None], 0, response(tones, phases, amps, paths))


@jax.jit
def sidelobe(tones, phases, amps):
    """The peak and the rms sidelobe in dB."""
    power = sidelobes(tones, phases, amps, 0.005)
    return 10 * jnp.log10(power.max()), 10 * jnp.log10(power.mean())


def regular(step):
    f = np.arange(17000, HIGH + 1, step, dtype=float)
    return [f[0::2], f[1::2]]


@partial(jax.jit, static_argnums=(1, 2))
@partial(jax.vmap, in_axes=(0, None, None))
def optimize(key, low, count):
    """Minimize the highest sidelobe with Adam from a random start. Returns tones and phases (step, speaker, tone).

    The loss is a smooth maximum of the sidelobes, which becomes sharper. The tones move freely at first, and two growing
    terms pull them to different points of the grid. Then they stay on the grid, and only the phases change."""
    first, second = jax.random.split(key)
    start = jax.random.permutation(first, jnp.arange(low, HIGH + 1, GRID))[: 2 * count].reshape(2, count)
    share = jnp.clip((start - low) / (HIGH - low), 0.01, 0.99)
    values = {"tones": jnp.log(share / (1 - share)), "phases": jax.random.uniform(second, (2, count), maxval=2 * jnp.pi)}
    adam = optax.adam(optax.cosine_decay_schedule(RATE, FREE + FIXED))

    def probe(values, i):
        tones = low + (HIGH - low) * jax.nn.sigmoid(values["tones"])            # always inside the band
        return jnp.where(i < FREE, tones, jax.lax.stop_gradient(jnp.round(tones / GRID) * GRID)), values["phases"]

    def loss(values, i):
        tones, phases = probe(values, i)
        sharp = SOFT + (SHARP - SOFT) * i / (FREE + FIXED)
        power = sidelobes(tones, phases, jnp.ones((2, count)), 0.02 if low == 17000 else 0.01)  # a third to a half of the resolution
        away = jnp.mean(jnp.sin(jnp.pi * tones / GRID) ** 2)                    # 0 on the grid
        close = jnp.sum(jnp.maximum(1 - jnp.diff(jnp.sort(tones.ravel())) / GRID, 0) ** 2)      # 0 if the tones differ by GRID
        return jax.nn.logsumexp(sharp * power) / sharp + PULL * jnp.minimum(i / FREE, 1) ** 2 * (away + close)

    def step(carry, i):
        values, state = carry
        change, state = adam.update(jax.grad(loss)(values, i), state)
        change["tones"] *= i < FREE             # the momentum of Adam would still move them
        return (optax.apply_updates(values, change), state), probe(values, i)

    (values, _), history = jax.lax.scan(step, (values, adam.init(values)), jnp.arange(FREE + FIXED))
    return jax.tree.map(lambda past, last: jnp.concatenate([past, last[None]]), history, probe(values, FREE))


def draw(tones, phases):
    """Figure of the optimization for the README, for the output of `search`."""
    import matplotlib.pyplot as plt

    from tools.spectrograms import COLORS, DOCS
    count, steps = tones.shape[-1], np.arange(0, FREE + FIXED + 1, 5)
    level = jax.jit(jax.vmap(lambda t, p: sidelobe(t, p, jnp.ones((2, count)))[0]))
    fig, ((top, right), low) = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
    for i in range(min(len(tones), BATCH) - 1, -1, -1):
        top.plot(steps, level(tones[i, steps], phases[i, steps]), color="#c9c8c4" if i else "#0072B2", lw=1.8 if i == 0 else 0.7)
    top.set(xlabel="Step", ylabel="Highest sidelobe [dB]", xlim=(0, steps[-1]))
    for speaker, color, name in ((0, "#0072B2", "Left speaker"), (1, "#D55E00", "Right speaker")):
        lines = right.plot(tones[0, :, speaker] / 1000, color=color, lw=1.1, ls=("-", "--")[speaker])
        lines[0].set_label(name)
    right.set(xlabel="Step", ylabel="Frequency of the tones [kHz]", xlim=(0, steps[-1]))
    fig.legend(*right.get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False)
    for axis in (top, right):
        axis.axvline(FREE, color="#55534f", lw=0.9, ls=":")
        axis.minorticks_on()
    top.annotate("tones on the grid", (FREE, 0.96), (6, 0), xycoords=("data", "axes fraction"), textcoords="offset points", va="top", fontsize=8)
    paths = np.arange(-REACH, REACH, 0.005)
    for axis, i, title in zip(low, (0, -1), ("Random start", "Last step")):
        power = response(tones[0, i], phases[0, i], np.ones((2, count)), paths)[0, 0, 1]
        image = axis.pcolormesh(100 * paths, SPEEDS - TRUE[1], 10 * np.log10(power + 1e-9), cmap=COLORS, vmin=-20, vmax=0, shading="nearest", rasterized=True)
        axis.set(xlabel="Difference in path length [cm]", ylabel="Difference in path speed [m/s]")
        axis.set_title(title, fontsize=9)
        axis.minorticks_on()
    fig.colorbar(image, ax=low, label="Response [dB]", pad=0.01)
    fig.savefig(os.path.join(DOCS, "optimization-tones.png"), dpi=130)


def search(low, count, starts, seed):
    """The optimizations with the lowest sidelobes first: tones and phases (start, step, speaker, tone), and the sidelobes in dB."""
    keys = jax.random.split(jax.random.key(seed), starts)
    parts = [jax.tree.map(np.asarray, optimize(keys[i:i + BATCH], low, count)) for i in range(0, starts, BATCH)]
    tones, phases = (np.concatenate(p) for p in zip(*parts))
    level = np.array([sidelobe(t[-1], p[-1], np.ones((2, count)))[0] for t, p in zip(tones, phases)])
    level[np.diff(np.sort(tones[:, -1].reshape(starts, -1))).min(1) < GRID] = np.inf            # two equal tones
    order = np.argsort(level)
    return tones[order], phases[order], level[order]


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
            phases = [-np.pi * np.arange(len(x)) ** 2 / len(x) for x in t]      # Schroeder
            print(f"regular {step} Hz, {len(t[0])}+{len(t[1])} tones: peak %.1f dB, rms %.1f dB" % sidelobe(t, phases, [np.ones(len(x)) for x in t]))
    else:
        begin, (low, count, starts, seed) = time.time(), map(int, sys.argv[2:6])
        tones, phases, level = search(low, count, starts, seed)
        order = np.argsort(tones[0, -1])
        t, p = np.take_along_axis(tones[0, -1], order, 1), np.take_along_axis(phases[0, -1], order, 1) % (2 * np.pi)
        print(f"{count} tones for each speaker, {starts} starts, seed {seed}, {time.time() - begin:.0f} s: highest sidelobe {level[0]:.2f} dB, "
              f"median of the starts {np.median(level):.2f} dB, closest spacing {np.diff(np.sort(t.ravel())).min():.0f} Hz")
        for table, form in ((t / 100, "{:.0f}"), (p, "{:.2f}")):
            print("(" + ",\n ".join("(" + ", ".join(form.format(v) for v in row) + ")" for row in table) + "),")
        if sys.argv[1] == "draw":
            draw(tones, phases)
