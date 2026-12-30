"""Simulate the two microphones: a computed room and noise, plus a moving hand, forearm and body.

The axes are those of handsonar.py. The levels of the room and of the noise are similar to those measured with a real
laptop. The target strengths are assumptions."""
import jax
import jax.numpy as jnp
import numpy as np

from handsonar import C, FS, MICS, PERIOD, SPEAKERS, low_edge, path_lengths

LEVEL_1M = -46.5            # dB, gain from digital full scale to the microphone at 1 m, from the 7.7 ms reflection
HAND_TS, ARM_TS, BODY_TS = -32.0, -32.0, -12.0      # dB, assumed target strengths
REST = np.array([0.12, 0.42, 0.02])                 # the hand between gestures
CENTRE = np.array([0.0, 0.20, 0.15])                # the middle of a gesture
ELBOW = np.array([0.22, 0.50, -0.05])
SLOW_TRAVEL = 0.08                                  # m, of the slow push and pull


DIRECT = -43.0                                      # dB, gain from digital full scale to the microphone, direct sound
REFLECTIONS = -45.0                                 # dB, all reflections together
DECAY = 0.004                                       # s, time in which the amplitude of the reflections falls to 1/e
NOISE = np.sqrt(10 ** (-112 / 10) * FS / 2)         # rms per sample of white noise with -112 dBFS/Hz
LOW_NOISE = -109.0                                  # dBFS/Hz, instead of the white noise below 17 kHz


def room(f):
    """Response at the frequencies f in Hz of the four paths without a hand, (speaker, frequency, microphone)."""
    rng, H = np.random.default_rng(0), np.zeros((2, len(f), 2), complex)
    for s in range(2):
        for m in range(2):
            first = np.linalg.norm(SPEAKERS[s] - MICS[m]) / C
            after = rng.uniform(0, 0.03, 200)
            gain = rng.normal(0, 1, 200) * np.exp(-after / DECAY)
            gain *= 10 ** (REFLECTIONS / 20) / np.linalg.norm(gain)
            H[s, :, m] = np.exp(-2j * np.pi * np.outer(f, np.append(first, first + after))) @ np.append(10 ** (DIRECT / 20), gain)
    return H


def low_noise(n, low, rng):
    """The part of the noise (n, 2) between low - 1 kHz and 17 kHz that is above the white noise."""
    f = np.fft.rfftfreq(n, 1 / FS)
    level = np.sqrt((10 ** (LOW_NOISE / 10) * FS / 2 - NOISE**2)) * ((f > low - 1000) & (f < 17000))
    return np.fft.irfft(np.fft.rfft(rng.normal(0, 1, (n, 2)), axis=0) * level[:, None], n, axis=0)


def ease(t, start, seconds):
    """Minimum-jerk step from 0 to 1."""
    u = np.clip((t - start) / seconds, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def hand_path(kind, rng, seconds=3.4):
    """Hand centre: approach, gesture and return to rest without a stop. A slow or still hand stays for 1 s. Returns times, positions and (start, stop)."""
    t = np.arange(int(seconds * FS)) / FS
    centre = CENTRE + rng.normal(0, 0.02, 3)
    size = rng.uniform(0.85, 1.15)
    side, depth = np.array([0.15, 0, 0.01]) * size, np.array([0, 0.08, 0.01]) * size
    slow = np.array([0, SLOW_TRAVEL, 0])
    a, b = {"swipe left": (side, -side), "swipe right": (-side, side), "push": (depth, -depth), "pull": (-depth, depth),
            "double tap": (depth * 0.4, depth * 0.4), "slow push": (slow / 2, -slow / 2), "still": (0 * side, 0 * side)}[kind]
    start = 1.0 + rng.uniform(-0.1, 0.1)
    length = {"double tap": 0.6, "slow push": 1.0, "still": 1.0}.get(kind, rng.uniform(0.3, 0.45))
    come = ease(t, start - 0.55, 0.55)
    x = np.outer(1 - come, REST) + np.outer(come, centre + a)
    if kind == "double tap":
        for i in range(2):
            u = np.clip((t - start) / (length / 2) - i, 0, 1)
            x -= np.outer(np.sin(np.pi * u) ** 2, np.array([0, 0.07, 0.02]) * size)
    x += np.outer(ease(t, start, length), b - a)
    x += np.outer(ease(t, start + length, 0.6), REST - centre - b)
    return t, x, (start, start + length)


@jax.jit
def _echoes(table, t_samples, position, sway, follow, direction, fixed, gain):
    """Sum of the echoes of all points; a point is at follow * position + sway * direction + fixed."""
    fine = (table.shape[1] - 1) // PERIOD

    def one(total, point):
        f, d, o, g = point
        x = f * position + sway[:, None] * d + o
        to = [jnp.linalg.norm(x - q, axis=1) for q in jnp.asarray(SPEAKERS, jnp.float32)]
        back = [jnp.linalg.norm(x - q, axis=1) for q in jnp.asarray(MICS, jnp.float32)]
        out = []
        for b in back:
            y = 0
            for s, a in enumerate(to):
                u = ((t_samples - (a + b) * (FS / C)) % PERIOD) * fine
                i = jnp.clip(u.astype(int), 0, PERIOD * fine - 1)
                y = y + ((1 - (u - i)) * table[s][i] + (u - i) * table[s][i + 1]) / (a * b)
            out.append(g * y)
        return total + jnp.stack(out, 1), None

    return jax.lax.scan(one, jnp.zeros((len(t_samples), 2)), (follow, direction, fixed, gain))[0]


def record(waves, position, rng, body=True):
    """Microphone samples, aligned to the probe's period, for the speaker waveforms (2, PERIOD) and the hand path."""
    n = len(position)
    X = np.fft.rfft(waves, axis=1) / PERIOD
    f = np.arange(PERIOD // 2 + 1) * FS // PERIOD
    low = low_edge(f[np.abs(X).max(0) > 1e-6])
    used = (f >= low) & (f <= 23000)
    Y = np.zeros((len(f), 2), complex)
    Y[used] = np.einsum("sf,sfm->fm", X[:, used], room(f[used]))
    y = np.tile(np.fft.irfft(Y * PERIOD, PERIOD, axis=0), (n // PERIOD + 1, 1))[:n]

    k = int(rng.integers(3, 13))                                # few points give deep fades
    follow, direction = np.concatenate([np.ones(k), 1 - np.linspace(0.25, 0.9, 6), np.zeros(12)]), np.zeros((k + 18, 3))
    fixed = np.zeros((k + 18, 3))
    fixed[:k] = rng.uniform([-0.045, -0.01, -0.08], [0.045, 0.01, 0.08], (k, 3))
    fixed[k:k + 6] = np.outer(np.linspace(0.25, 0.9, 6), ELBOW) + rng.normal(0, 0.01, (6, 3))
    fixed[k + 6:] = rng.uniform([-0.18, 0.55, -0.05], [0.18, 0.65, 0.4], (12, 3))
    direction[k + 6:] = [0.2, 1, 0]
    level = np.repeat([HAND_TS, ARM_TS, BODY_TS if body else -300], [k, 6, 12])
    count = np.repeat([k, 6, 12], [k, 6, 12])
    gain = 10 ** ((LEVEL_1M + level) / 20) / np.sqrt(count) * rng.normal(0, 1, k + 18)
    t = np.arange(n) / FS
    phase = rng.uniform(0, 2 * np.pi, 2)                        # breathing and a slow sway of the torso
    sway = 0.002 * np.sin(2 * np.pi * 0.3 * t + phase[0]) + 0.008 * np.sin(2 * np.pi * 0.25 * t + phase[1])
    fine = 64                                                   # oversampled period, then linear interpolation
    table = np.fft.irfft(np.fft.rfft(waves, axis=1), PERIOD * fine) * fine
    table = np.concatenate([table, table[:, :1]], 1)
    single = lambda a: jnp.asarray(a, jnp.float32)
    y = y + np.asarray(_echoes(single(table), single(np.arange(n) % PERIOD), *map(single, (position, sway, follow, direction, fixed, gain))))
    y = y + rng.normal(0, NOISE, y.shape)
    return y + low_noise(len(y), low, rng) if low < 17000 else y


def with_lines(y, rng):
    """Add the ultrasonic lines found in the first real recording, and return them with a time before the probe."""
    n = FS * 2 // 5
    t = np.arange(n + len(y)) / FS
    lines = sum(2 * 10 ** (db / 20) * np.cos(2 * np.pi * (f + rng.uniform(-60, 60)) * t + rng.uniform(0, 6.28))
                for f, db in ((19645, -96), (19775, -86), (19905, -87), (20040, -81), (20170, -93)))
    both = np.concatenate([rng.normal(0, NOISE, (n, 2)), y]) + lines[:, None]
    return both[n:], both[:n]
