"""Hand sonar with the speakers and microphones of a laptop.

  handsonar.py live            play the probe, track the hand and show it; swipes flip pages in the window in focus
  handsonar.py record FILE     ask for gestures one after another and save the microphone signals
  handsonar.py learn FILE      add the gestures of a recording to the examples
  handsonar.py replay FILE     compare a recording with the examples from other recordings; --show displays it

Fast motion gives a gesture (swipe left, swipe right, push, pull, double tap); slow motion moves a slider."""
import argparse
import base64
import collections
import fcntl
import os
import queue
import re
import select
import shutil
import struct
import subprocess
import sys
import termios
import threading
import time
import tty
import zlib
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_factor, cho_solve

C = 343.0                                       # m/s
FS = 48000
PERIOD = 480                                    # samples, 10 ms: period of the probe and time step of the tracker
PEAK = 0.5                                      # of full scale
SPEAKER_DEVICE, MIC_DEVICE = "hw:Generic_1", "hw:acp63"

# Assumed positions in metres: x to the right, y from the screen towards the user, z up from the keyboard.
SPEAKERS = np.array([[-0.13, 0.08, 0.0], [0.13, 0.08, 0.0]])
MICS = np.array([[-0.03, -0.03, 0.22], [0.03, -0.03, 0.22]])

PATH_STEP = 0.01
PATHS = np.arange(0.30, 1.40, PATH_STEP)        # m, speaker to hand to microphone
KINDS = ("swipe left", "swipe right", "push", "pull", "double tap")
PROBES = ("tones", "chirp", "fmcw", "wide", "wide-fmcw")          # the wide ones are audible


# ---------------------------------------------------------------- probe and synchronization

class Probe(NamedTuple):
    """A periodic waveform for each speaker as a sum of cosines, each array (speaker, tone)."""
    tones: np.ndarray                           # Hz, multiples of 100 Hz
    phases: np.ndarray                          # rad
    amps: np.ndarray


# Tones of the left and the right speaker in units of 100 Hz, and their phases in rad. Found by an earlier version of
# tools/design_probe.py, which changed one tone at a time.
TONES = (((170, 172, 174, 178, 179, 183, 190, 197, 200, 210, 212, 226),
          (171, 173, 181, 189, 192, 194, 203, 205, 207, 209, 213, 219)),
         ((2.91, 0.55, 1.05, 1.75, 2.14, 1.55, 0.89, 1.26, 1.60, 3.99, 0.38, 1.12),
          (3.14, 5.82, 4.89, 3.48, 6.12, 1.25, 4.78, 0.66, 0.42, 0.54, 5.92, 3.61)))
WIDE_TONES = (((50, 55, 60, 63, 69, 88, 89, 92, 103, 104, 115, 118, 120, 125, 131, 138, 141, 147, 149, 155, 157, 160,
               162, 165, 167, 168, 173, 174, 176, 185, 188, 189, 192, 193, 195, 198, 200, 203, 209, 212, 213, 220, 222, 224),
              (51, 52, 53, 61, 65, 66, 73, 78, 80, 85, 86, 91, 94, 102, 111, 114, 121, 126, 132, 134, 137, 142,
               144, 148, 152, 153, 156, 159, 164, 166, 180, 181, 182, 184, 187, 190, 197, 199, 202, 204, 208, 223, 225, 227)),
              ((0.85, 5.33, 4.30, 4.10, 3.34, 4.67, 0.37, 5.59, 0.80, 2.55, 5.73, 4.76, 6.03, 1.94, 0.68, 1.25, 2.39, 3.68,
               5.72, 2.41, 4.29, 2.16, 5.17, 2.23, 2.89, 2.61, 5.75, 3.07, 1.70, 4.04, 5.09, 4.41, 5.21, 3.47, 0.06, 5.42,
               1.99, 1.83, 3.21, 1.15, 5.14, 2.32, 4.83, 3.54),
              (3.63, 5.39, 1.89, 2.05, 6.27, 3.31, 2.97, 1.55, 6.15, 1.84, 1.15, 2.77, 1.23, 4.56, 1.45, 2.06, 2.03, 0.51,
               5.72, 4.97, 1.05, 5.41, 4.70, 1.18, 6.17, 0.89, 3.59, 3.53, 2.49, 2.01, 5.89, 4.28, 3.29, 3.78, 3.06, 3.63,
               0.55, 5.69, 0.04, 0.45, 4.49, 4.41, 3.65, 4.23)))
BAND, WIDE_BAND = (17000, 23000), (5000, 23000)                   # Hz, start and end of a sweep
SWEEP = 240                                     # samples, 5 ms: a sweep starts this often, left up and right down


def sweeps(length, edge, band=BAND):
    """Linear sweeps as sums of cosines. length: of the sweep in s; edge: share of it at each end that fades."""
    period, size = SWEEP / FS, 4800
    t = np.arange(size) * period / size
    fade = np.clip(np.minimum(t, length - t) / (edge * length), 0, 1) if edge else t < length
    tones = np.arange(band[0], band[1] + 1, 1 / period)
    lines = []
    for start, end in (band, band[::-1]):
        x = np.sin(np.pi / 2 * fade) ** 2 * np.exp(2j * np.pi * (start * t + (end - start) / length * t**2 / 2))
        lines.append(np.fft.fft(x)[np.round(tones * period).astype(int)] / size)
    lines = np.array(lines)
    return Probe(np.stack([tones, tones]), np.angle(lines), np.abs(lines) / np.abs(lines).max())


def make_probe(name="tones"):
    """name: one of PROBES."""
    if name in ("tones", "wide"):
        tones, phases = np.array(TONES if name == "tones" else WIDE_TONES)
        return Probe(100 * tones, phases, np.ones(tones.shape))
    return sweeps(0.0025, 0.1) if name == "chirp" else sweeps(0.005, 0, WIDE_BAND if name == "wide-fmcw" else BAND)


def low_edge(tones):
    """Lower edge of the band of a probe in Hz, a multiple of 1 kHz."""
    return int(np.min(tones) // 1000 * 1000)


def probe_of(d):
    """Probe of a recording. Recordings without amplitudes have equal tones."""
    return Probe(d["tones"], d["phases"], d["amps"] if "amps" in d else np.ones(d["tones"].shape))


def waveforms(probe):
    """One period of each speaker's waveform, (speaker, sample)."""
    n = np.arange(PERIOD)
    x = np.stack([np.cos(2 * np.pi * np.outer(n, f) / FS + p) @ a for f, p, a in zip(*probe)])
    return PEAK * x / np.abs(x).max(1, keepdims=True)


SYNC = 10 * PERIOD                              # samples, period of the synchronization signal
SYNC_BINS = np.arange(1700, 2301)               # 17 to 23 kHz, 10 Hz apart; odd bins left, even bins right
SYNC_REPEATS = 8


def sync_signal(low=17000):
    """One period of the synchronization signal: dense tones from `low` to 23 kHz with Schroeder phases, (speaker, sample)."""
    X = np.zeros((2, SYNC // 2 + 1), complex)
    for s in range(2):
        b = np.arange(low // 10, SYNC_BINS[-1] + 1)[1 - s::2]
        X[s, b] = np.exp(-1j * np.pi * np.arange(len(b)) ** 2 / len(b))
    x = np.fft.irfft(X, SYNC, axis=1)
    return PEAK * x / np.abs(x).max(1, keepdims=True)


class SyncError(Exception):
    pass


def synchronize(y, low=17000):
    """Find the start of the probe's period in a recording that begins before the synchronization signal.

    low: lower edge of the synchronization signal in Hz; only the part from 17 kHz is used.
    Returns the number of samples to drop, so that sample 0 is the start of a period leaving the speakers."""
    blocks = y[: len(y) // SYNC * SYNC].reshape(-1, SYNC, 2)
    Y = np.fft.rfft(blocks, axis=1)[:, SYNC_BINS]
    level = 10 * np.log10((np.abs(Y) ** 2).sum((1, 2)) + 1e-30)
    quiet = level[5]                            # the microphones settle in the first half second
    loud = np.flatnonzero(level[6:] > quiet + 10)
    if not len(loud):
        raise SyncError(f"the probe is not heard: {level[6:].max() - quiet:.0f} dB above the noise, 10 dB needed")
    first = loud[0] + 6
    mean = Y[first + 1 : first + SYNC_REPEATS - 2].mean(0)
    X = np.fft.rfft(sync_signal(low), axis=1)[:, SYNC_BINS]
    fine = 4                                    # evaluate the delay profile every quarter sample
    arrivals = []
    for s in range(2):
        use = np.abs(X[s]) > 1e-6
        H = np.zeros((SYNC * fine, 2), complex)
        H[SYNC_BINS[use]] = mean[use] / X[s, use, None] * np.kaiser(use.sum(), 6)[:, None]
        # tones 20 Hz apart repeat the profile after half a sync period, which is a whole number of probe periods
        profile = np.abs(np.fft.ifft(H, axis=0))[: SYNC * fine // 2]
        for m in range(2):
            arrivals.append((profile[:, m].argmax() / fine) % PERIOD - np.linalg.norm(SPEAKERS[s] - MICS[m]) / C * FS)
    turn = np.angle(np.exp(2j * np.pi * np.array(arrivals) / PERIOD).mean())
    offset = int(round(turn / (2 * np.pi) * PERIOD)) % PERIOD
    start = (first + SYNC_REPEATS + 1) * SYNC   # the synchronization signal has ended
    return start + offset


# ---------------------------------------------------------------- receiver

@jax.jit
def noise_power(y, taper, bins, clean):
    """Power of y (sample, microphone) in the bins of the noise, interpolated between the bins `clean`, an index into them."""
    power = (jnp.abs(jnp.fft.rfft(y * taper, axis=0)[bins]) ** 2).mean(1)
    return jnp.exp(jnp.interp(jnp.arange(len(bins)), clean, jnp.log(power[clean])))


@jax.jit
def noise_density(spectra):
    """Median of the spectra (time, bin) relative to its median over frequency. Rows of NaN do not count."""
    power = jnp.nanmedian(spectra, 0)
    return jnp.maximum(power / jnp.median(power), 0.1)


class Noise:
    """Spectrum of everything that is not the probe: the median of the last 8 s, which short gestures do not change."""
    SIZE = 20 * PERIOD                          # samples, 200 ms, so bins are 5 Hz apart
    FREQ = np.fft.rfftfreq(SIZE, 1 / FS)
    COUNT = 80                                  # spectra in 8 s

    @classmethod
    def used(cls, tones):
        """Which bins of FREQ belong to the band of the probe, with 1 kHz more on each side."""
        return (cls.FREQ > low_edge(tones) - 1000) & (cls.FREQ < 23900)

    def __init__(self, tones, before):
        """before: microphone samples from before the probe."""
        self.bins = np.flatnonzero(self.used(tones))
        self.clean = np.flatnonzero(np.abs(self.FREQ[self.bins, None] - np.ravel(tones)).min(1) >= 25)          # without the probe
        self.taper = np.kaiser(self.SIZE, 9)[:, None]
        self.last = np.zeros((0, 2))
        self.spectra = [self._power(before[i:i + self.SIZE], np.arange(len(self.bins)))
                        for i in range(0, len(before) - self.SIZE + 1, self.SIZE // 2)]
        self.first = len(self.spectra)

    def _power(self, y, clean):
        return np.asarray(noise_power(y, self.taper, self.bins, clean))

    def feed(self, y):
        """Add samples (n, 2)."""
        self.last = np.concatenate([self.last, y])
        while len(self.last) >= self.SIZE:
            self.spectra.append(self._power(self.last[: self.SIZE], self.clean))
            self.last = self.last[self.SIZE // 2:]
        if len(self.spectra) > self.first + 20:                 # 2 s of the present replace the time before the probe
            self.spectra, self.first = self.spectra[self.first:], 0
        self.spectra = self.spectra[-self.COUNT:]

    def density(self):
        """Power density relative to its median over frequency."""
        spectra = np.full((self.COUNT, len(self.bins)), np.nan, np.float32)         # always the same size, so JAX compiles once
        for row, power in zip(spectra, self.spectra[-self.COUNT:]):
            row[:] = power
        return noise_density(spectra)


class Bank:
    """Matched filters for all paths and path speeds, whitened against noise and against static and slow echoes.

    An echo is a sum over the tones, and the path only turns the phase of each tone. The filters therefore run once for
    each tone and path speed, and the sums over the tones with the phases of each path give the outputs for all paths."""

    def __init__(self, probe, periods, speeds, slow, accel, lowest=0, clutter_db=60.0, slow_db=30.0, snr_db=12.0):
        """lowest: lowest frequency in Hz that the filters use."""
        tones, phases, amps = probe
        self.window = periods * PERIOD
        self.speeds = speeds
        self.shape = (2, len(PATHS), len(speeds))
        n = np.arange(self.window) - (self.window - 1) / 2      # path length refers to the centre of the window
        t0 = (self.window - 1) / 2 / FS
        taper = np.kaiser(self.window, 5.0)
        freq = np.fft.rfftfreq(self.window, 1 / FS)
        reach = np.abs(speeds).max() * 23000 / C + 3 * FS / self.window
        self.bins = np.flatnonzero((np.abs(freq[:, None] - np.ravel(tones)).min(1) < reach) & (freq > lowest))
        nu = np.arange(0, FS / 2 + 1, 2.0)                      # transform of the taper, which is real and even
        lobe = (np.fft.rfft(taper, FS // 2) * np.exp(2j * np.pi * nu * t0)).real
        f_bins = freq[self.bins]

        def echoes(s, paths, speeds):
            """Phases (path, tone) and spectra (speed, tone, bin). The echo is the sum of their products over the tones."""
            received = tones[s] * (1 - speeds[:, None] / C)
            shape = np.interp(np.abs(f_bins - received[:, :, None]), nu, lobe) * amps[s][:, None]
            delay = np.exp(1j * (phases[s] + 2 * np.pi * tones[s] * (t0 - paths[:, None] / C)))
            return delay, shape * np.exp(-2j * np.pi * f_bins * t0)

        # A line at f gives the spectrum lobe(bins - f), so the noise covariance is a sum over the noise density.
        turn = np.exp(-2j * np.pi * f_bins * t0)
        self.lines = np.interp(np.abs(f_bins - Noise.FREQ[Noise.used(tones)][:, None]), nu, lobe) * np.sqrt(FS / Noise.SIZE / FS)
        self.turn = turn[:, None] * turn.conj()
        everywhere = np.arange(0, C * PERIOD / FS, 0.03 * 6000 / (23000 - low_edge(tones)))         # about half the path resolution
        self.clutter = np.zeros_like(self.turn)
        for s in range(2):
            for q, level in ((np.zeros(1), clutter_db), (np.linspace(-slow, slow, 7), slow_db)):
                r = np.einsum("pk,vkb->pvb", *echoes(s, everywhere, q)).reshape(-1, len(self.bins))
                power = np.mean(np.sum(np.abs(r) ** 2, 1)) / np.sum(taper**2)
                self.clutter += 10 ** (level / 10) / power * (r.T @ r.conj()) / len(r)
        self.delay, self.tone = (np.stack(a) for a in zip(*(echoes(s, PATHS, speeds) for s in range(2))))
        self.taper = jnp.asarray(taper, jnp.float32)[:, None]

        step = speeds[1] - speeds[0]
        cells = np.arange(len(speeds))
        kernel = np.exp(-0.5 * ((cells[:, None] - cells) * step / accel) ** 2)
        self.kernel = jnp.asarray(kernel / kernel.sum(0).max(), jnp.float32)            # change of speed in one step
        shift = speeds * PERIOD / FS / PATH_STEP                # path cells per time step
        self.low = jnp.asarray(np.floor(shift).astype(int))
        self.part = jnp.asarray(shift - np.floor(shift), jnp.float32)
        self.snr = 10 ** (snr_db / 10)
        birth = np.exp(-np.abs(speeds) / 0.5)                   # a hand starts from rest
        self.birth = jnp.asarray(np.broadcast_to(birth / birth.sum() / len(PATHS), self.shape[1:]), jnp.float32)
        apart = np.linalg.norm(SPEAKERS[0] - SPEAKERS[1]) + 2 * PATH_STEP
        self.close = jnp.asarray(np.abs(PATHS[:, None] - PATHS) <= apart, jnp.float32)

    def matrix(self, density):
        """For a noise density from Noise: whitened filters (speaker, speed, tone, bin) and the energy of the sums (speaker, path, speed)."""
        with jax.enable_x64(True):              # the static echoes are 60 dB above the noise, too much for 32 bits
            return self._matrix(np.asarray(density, float))

    @partial(jax.jit, static_argnums=0)
    def _matrix(self, density):
        cover = self.turn * ((self.lines.T * density) @ self.lines) + self.clutter
        tone = self.tone.reshape(-1, len(self.bins))
        filters = cho_solve(cho_factor(cover, lower=True), tone.T).conj().T.reshape(self.tone.shape)            # tone* times the inverse
        products = filters @ self.tone.transpose(0, 1, 3, 2)                    # speaker, speed, tone, tone
        energy = jnp.einsum("spk,svkl,spl->spv", self.delay.conj(), products, self.delay).real
        return filters.astype(jnp.complex64), energy.astype(jnp.float32)

    def spectra(self, frames):
        """Spectra of windows (count, sample, microphone) in the bins of the filters: (bin, count and microphone)."""
        Y = jnp.fft.rfft(frames * self.taper, axis=1)[:, self.bins].astype(jnp.complex64)
        return Y.transpose(1, 0, 2).reshape(len(self.bins), -1)

    def images(self, frames, matrix):
        """Echo power of windows (count, sample, microphone), mean of the microphones: (count, speaker, path, speed)."""
        filters, energy = matrix
        x = (filters.reshape(-1, len(self.bins)) @ self.spectra(frames)).reshape(*filters.shape[:3], -1)
        z = jnp.einsum("spk,svkn->spvn", jnp.asarray(self.delay.conj(), jnp.complex64), x)
        power = (z.real**2 + z.imag**2).reshape(*self.shape, len(frames), 2).mean(4) / energy[..., None]
        return jnp.moveaxis(power, 3, 0)

    def update(self, belief, z, lose=0.005, jump=0.005, appear=0.01):
        """One Bayes update. belief: (speaker, path, speed); the rest of the probability is 'no moving hand'.

        In one step a track ends with probability `lose` and restarts elsewhere with probability `jump`.
        Both also keep the prior of new hypotheses above the rounding error of 1 - belief.sum()."""
        def shift(b, low, part):
            i = jnp.arange(len(b))
            take = lambda j: jnp.where((j >= 0) & (j < len(b)), b[jnp.clip(j, 0, len(b) - 1)], 0)
            return (1 - part) * take(i - low) + part * take(i - low - 1)

        moved = jax.vmap(jax.vmap(shift, (1, 0, 0), 1), (0, None, None))(belief, self.low, self.part)
        moved = moved @ self.kernel
        here = jnp.minimum(belief.sum((1, 2), keepdims=True), 1)
        prior = (1 - lose - jump) * moved + (jump * here + appear * (1 - here)) * self.birth
        # Both speakers see the same hand, so the two paths differ by at most the distance between the speakers.
        other = prior[::-1].sum(2)
        agree = other @ self.close + jnp.maximum(1 - other.sum(1, keepdims=True), 0)
        prior = prior * jnp.maximum(agree, 1e-3)[..., None]
        none = jnp.maximum(1 - prior.sum((1, 2), keepdims=True), 0)
        z = z / (1 + MISMATCH * z.max())                                            # a hand is not one ideal point
        ratio = 2 * z * self.snr / (1 + self.snr) - 2 * jnp.log1p(self.snr)         # Rayleigh echo, two microphones
        post = jnp.log(prior + 1e-20) + ratio                                       # exp(ratio) can overflow
        top = jnp.maximum(post.max((1, 2), keepdims=True), jnp.log(none + 1e-20))
        post = jnp.exp(post - top)
        return post / (post.sum((1, 2), keepdims=True) + none * jnp.exp(-top))

    def summary(self, belief):
        """Mean path, mean speed and probability of a moving hand, for each speaker."""
        here = belief.sum((1, 2))
        return jnp.stack([(belief.sum(2) @ PATHS) / (here + 1e-9), (belief.sum(1) @ self.speeds) / (here + 1e-9), here])


class MixingBank(Bank):
    """The usual FMCW receiver: subtract the previous sweep, mix with the sent sweep, Fourier transform within
    a sweep (path) and across the sweeps (speed). Written as linear filters, so that the tracker does not change."""

    def __init__(self, probe, periods, speeds, slow, accel):
        super().__init__(probe, periods, speeds, slow, accel)
        n = np.arange(self.window)
        sweep, t = n // SWEEP, n % SWEEP / FS
        doppler = np.mean(BAND) * speeds[:, None] / C
        filters = []
        for start, end in (BAND, BAND[::-1]):
            slope = (end - start) / (SWEEP / FS)
            sent = np.exp(2j * np.pi * (start * t + slope * t**2 / 2)) * np.sin(np.pi * t * FS / SWEEP) ** 2 * (sweep > 0)
            for path in PATHS:
                q = sent * np.exp(-2j * np.pi * ((slope * path / C + doppler) * t + doppler * sweep * SWEEP / FS))
                before = (np.abs(q) ** 2).sum(1)
                q = q - np.roll(q, -SWEEP, 1)
                filters.append(q / np.sqrt(np.maximum((np.abs(q) ** 2).sum(1), before / 4))[:, None])
        freq = np.fft.rfftfreq(self.window, 1 / FS)
        self.bins = np.flatnonzero((freq > 16000) & (freq < 23900))
        self.taper = jnp.ones((self.window, 1))
        self.filters = jnp.asarray(np.fft.fft(np.concatenate(filters), axis=1)[:, self.bins].conj() / self.window, jnp.complex64)

    def matrix(self, density):
        return self.filters

    def images(self, frames, matrix):
        z = matrix @ self.spectra(frames)
        return (z.real**2 + z.imag**2).reshape(-1, len(frames), 2).mean(2).T.reshape(-1, *self.shape)


RENEW = 200                                     # periods between two updates of the filters to the measured noise
CATCH_UP = 4                                    # periods in one step when the program is behind; less time for each period
MISMATCH = 0.03                                 # -15 dB, error of the point model relative to the strongest echo
MEDIAN = 0.839                                  # median of the mean of two unit exponential variables


class Tracker:
    """Processes one 10 ms period at a time. A track row holds path, speed and probability for each speaker."""

    def __init__(self, probe, mix=False):
        """mix: use the usual FMCW receiver for fast motion instead of the whitened matched filters."""
        self.tones = probe.tones
        self.fast = (MixingBank if mix else Bank)(probe, 4, np.arange(-4.0, 4.01, 0.2), slow=0.12, accel=0.3)
        # The Doppler shift of a slow hand at low frequencies is too small to separate it from the static echoes.
        self.slow = Bank(probe, 16, np.arange(-0.8, 0.81, 0.05), slow=0.03, accel=0.03, lowest=16900)

    def start(self):
        return jnp.zeros((16 * PERIOD, 2)), (jnp.zeros(self.fast.shape), jnp.zeros(self.slow.shape), jnp.zeros(2), jnp.zeros((), int))

    def matrices(self, density):
        return self.fast.matrix(density), self.slow.matrix(density)

    @partial(jax.jit, static_argnums=0)
    def step(self, state, y, matrices):
        """Periods (count, PERIOD, 2). Returns the state and, for each period, fast row, slow row and path profile."""
        buffer, beliefs = state
        samples = jnp.concatenate([buffer, y.reshape(-1, 2)])
        end = (jnp.arange(len(y)) + 17) * PERIOD
        images = [bank.images(samples[end[:, None] - bank.window + jnp.arange(bank.window)], m)
                  for bank, m in zip((self.fast, self.slow), matrices)]
        beliefs, out = jax.lax.scan(self.filter, beliefs, tuple(images))
        return (samples[-16 * PERIOD:], beliefs), out

    def run(self, periods, before):
        """A whole recording, with filters renewed at the same times as in live use."""
        noise, state, out = Noise(self.tones, before), self.start(), []
        for i in range(0, len(periods), RENEW):
            y = periods[i:i + RENEW]
            state, o = self.step(state, y, self.matrices(noise.density()))
            out.append([np.asarray(a) for a in o])
            noise.feed(y.reshape(-1, 2))
        return [np.concatenate(a) for a in zip(*out)]

    def filter(self, beliefs, images):
        fast, slow, noise, age = beliefs
        now = jnp.log(jnp.stack([jnp.median(z[:, ::4, ::3]) for z in images]) / MEDIAN + 1e-30)
        seen = jnp.stack([fast.sum((1, 2)).max(), slow.sum((1, 2)).max()]) > 0.5
        rate = jnp.where(age < 16, 1.0, jnp.where(age < 50, 0.1, jnp.where(seen, 0.001, 0.01)))
        noise = noise + rate * (now - noise)                    # log power, follows the median of the image
        ready = age >= 30
        fast = ready * self.fast.update(fast, images[0] * jnp.exp(-noise[0]))
        slow = ready * self.slow.update(slow, images[1] * jnp.exp(-noise[1]))
        rows = self.fast.summary(fast), self.slow.summary(slow)
        return (fast, slow, noise, age + 1), (*rows, images[0].max(2) * jnp.exp(-noise[0]))


# ---------------------------------------------------------------- gestures and slider

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings", "examples.npz")          # written by learn
NEAR = 0.60                                     # m, a gesture comes closer than this mean path
RISE = 0.10                                     # m, and the mean path is longer by this before and after
ECHO = 100                                      # 20 dB, a moving hand has a stronger echo than this
PAUSE, SHORTEST = 40, 25                        # steps without a hand that end a motion, fewest steps with a hand
SCALE = np.array([0.15, 0.05, 1.5, 0.5])        # mean path, path difference (m), mean speed, speed difference (m/s)
NEIGHBOURS = 3
SLIDER_SPAN = 0.15                              # m of hand travel from 0 to 1


ROWS = 200                                      # motions are padded to a multiple of this, so that JAX compiles `warp` once


@jax.jit
def warp(x, n, y, sizes, reach):
    """`compare` for the first n rows of x and the first `sizes` rows of the examples y (example, row, 4)."""
    i, j, each = jnp.arange(len(x)), jnp.arange(y.shape[1]), jnp.arange(len(y))
    cost = jnp.minimum(jnp.abs(x[:, None] - y[:, None]) / SCALE, 3).sum(3)
    allowed = (jnp.abs(i[:, None] - j) <= jnp.maximum(reach, jnp.abs(n - sizes))[:, None, None]) & (j < sizes[:, None, None])
    cost = jnp.where(allowed, cost, jnp.inf)

    def diagonal(last, d):                      # total cost of the cells (i, d - i), from the two diagonals before
        one, two = last
        inside = (d - i >= 0) & (d - i < len(j))
        here = jnp.where(inside, cost[:, i, jnp.clip(d - i, 0, len(j) - 1)], jnp.inf)
        above, corner = (jnp.pad(t[:, :-1], ((0, 0), (1, 0)), constant_values=jnp.inf) for t in (one, two))
        total = here + jnp.where(d == 0, 0, jnp.minimum(jnp.minimum(one, above), corner))
        return (total, one), total[:, n - 1]

    start = jnp.full((len(y), len(x)), jnp.inf)
    _, ends = jax.lax.scan(diagonal, (start, start), jnp.arange(len(x) + len(j) - 1))
    return ends[n + sizes - 2, each] / (n + sizes) + jnp.abs(jnp.log(n / sizes))


def compare(x, examples, reach=20):
    """Dynamic time warping distance of a motion (steps, 4) to each example, plus the log ratio of the durations.

    All examples are computed together, one anti-diagonal at a time. reach is the largest time shift in steps."""
    sizes = np.array([len(e) for e in examples])
    padded = lambda size: -(-size // ROWS) * ROWS
    a, y = np.zeros((padded(len(x)), 4), np.float32), np.zeros((len(examples), padded(sizes.max()), 4), np.float32)
    a[: len(x)] = x
    for row, e in zip(y, examples):
        row[: len(e)] = e
    return np.asarray(warp(a, len(x), y, sizes, reach))


# A small network that names a motion. Each character is a weight, and O is 0: 5 filters with 16 weights and an offset, then
# the weights of the 5 filters for the KINDS and "no gesture". It was trained with 141 motions of one person and changed copies.
NETWORK = b"DO9OSO]ODO}OMOLOFdO1OPPGO@NRO2PEO>]R?PAP2L'NhKELfP=ZLBNBN7Q1OcQFRbN?GO+OYO]OGOoOAO8OeEE(kDCCDbWFml4OG<?6}YNCFRQR7oH"


def golf(motion):
    """Name of a motion (steps, 4) without examples: matched filters slide over the motion, and their largest outputs are weighed."""
    weights = np.array([*NETWORK]) - ord("O")
    filters, layer = weights[:85].reshape(5, 17), weights[85:].reshape(5, 6)
    closest = motion[:, 0].argmin()
    rows = motion[np.clip(np.arange(closest - 32, closest + 32), 0, len(motion) - 1)] - [motion[closest, 0], 0, 0, 0]
    blocks = (rows / SCALE).reshape(16, 4, 4).mean(1)           # 80 ms each
    pieces = np.stack([blocks[i:i + 4].ravel() for i in range(13)])
    peaks = np.maximum(pieces @ filters[:, :16].T + filters[:, 16], 0).max(0)
    return (*KINDS, "no gesture")[np.argmax(peaks @ layer)]


class Motions:
    """Cuts the track into motions, which end when no hand is seen for PAUSE steps."""

    def __init__(self):
        self.time, self.rows, self.active = 0, [], []

    def feed(self, fast, level):
        """fast: (path, speed, probability) for each speaker, level: strongest echo. Returns (first step, motion) or None.

        A motion has a row for each 20 ms: mean path, path difference, mean speed, speed difference."""
        self.time += 1
        active = ((fast[2] > 0.5) & (fast[0] < 1.05)).any() and level > ECHO
        if active or self.rows:
            self.rows.append(fast)
            self.active.append(active)
        if not self.rows or any(self.active[-PAUSE:]):
            return None
        rows, count = np.array(self.rows[:-PAUSE]), sum(self.active)
        first, self.rows, self.active = self.time - len(self.rows), [], []
        if count < SHORTEST:
            return None
        seen = (rows[:, 2] > 0.5) & (rows[:, 0] < 1.05)
        at = np.arange(len(rows))
        track = np.empty((len(rows), 2, 2))     # step, quantity, speaker
        for k in range(2):
            use = k if seen[:, k].sum() > 5 else 1 - k          # a speaker that never sees the hand copies the other
            known = np.flatnonzero(seen[:, use])
            for quantity in range(2):
                track[:, quantity, k] = np.interp(at, known, rows[known, quantity, use])
        motion = np.stack([track[:, 0].mean(1), track[:, 0, 0] - track[:, 0, 1],
                           track[:, 1].mean(1), track[:, 1, 0] - track[:, 1, 1]], 1)
        return first, motion[::2]


class Gestures:
    """Names each motion after the most similar recorded examples, and moves the slider."""

    def __init__(self, without=None, needed=True, golf=False):
        """without: name of a recording whose examples are not used; needed: stop if there are no examples;
        golf: use the small network in NETWORK instead of the examples."""
        self.examples, self.labels, self.golf = [], [], golf
        if os.path.exists(EXAMPLES):
            d = np.load(EXAMPLES)
            parts = np.split(d["motions"], np.cumsum(d["sizes"])[:-1])
            use = [i for i, s in enumerate(d["sources"]) if s != without]
            self.examples, self.labels = [parts[i] for i in use], [str(d["labels"][i]) for i in use]
        if needed and not self.examples:
            raise SystemExit("no examples of gestures" + (f" from recordings other than {without}" if without else "")
                             + "; make them with: handsonar.py record FILE, then handsonar.py learn FILE")
        self.motions = Motions()
        self.since_fast, self.sliding, self.slider = 1000, 0, 0.5

    def feed(self, fast, slow, level):
        """Rows are (path, speed, probability) for each speaker. Returns (first step, name of the gesture) or None."""
        self._slide(fast, slow)
        found = self.motions.feed(fast, level)
        name = self.name(found[1]) if found else None
        return (found[0], name) if name in KINDS else None

    def name(self, motion):
        path, closest = motion[:, 0], motion[:, 0].argmin()
        if path[closest] > NEAR or min(path[: closest + 1].max(), path[closest:].max()) < path[closest] + RISE:
            return "no gesture"
        if self.golf or not self.examples:
            return golf(motion) if self.golf else "no gesture"
        distance = compare(motion, self.examples)
        votes = {}
        for i in np.argsort(distance)[:NEIGHBOURS]:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + 1 / distance[i]
        return max(votes, key=votes.get)

    def _slide(self, fast, slow):
        moving = (fast[2] > 0.5) & (np.abs(fast[1]) > 0.5)
        self.since_fast = 0 if moving.any() else self.since_fast + 1
        near = (slow[2] > 0.5) & (slow[0] < 0.82)
        if self.since_fast > 25 and near.any():
            self.sliding += 1
            if self.sliding > 15:
                self.slider -= slow[1][near].mean() / 2 * PERIOD / FS / SLIDER_SPAN       # closer is higher
                self.slider = min(max(self.slider, 0.0), 1.0)
        else:
            self.sliding = 0


# ---------------------------------------------------------------- audio

class Audio:
    """Plays the synchronization signal and then the probe, and yields aligned periods from the microphones."""
    FORMAT = ["-q", "-t", "raw", "-f", "S32_LE", "-r", str(FS), "-c", "2"]

    START = 260                                 # periods, 2.6 s: silence, then the synchronization signal

    def __init__(self, waves, low, level, speaker, mic, order=(0,), keep=False):
        """waves: (waveform, speaker, PERIOD); low: lower edge of their band in Hz; level: change of the level in dB;
        speaker, mic: names of the ALSA devices;
        order: the waveform of each interval of CUE_SECONDS, the last one stays.
        keep: save all microphone signals in `samples`, not only the start."""
        self.waves, self.order, self.keep, self.low = waves, order, keep, low
        self.speaker, self.mic, self.gain = speaker, mic, 10 ** (level / 20)
        self.blocks = queue.Queue()
        self.stop = threading.Event()
        self.problem = None
        self.samples = []                       # recorded signals, as (n, 2) float32

    def __enter__(self):
        pipe = dict(stderr=subprocess.PIPE, start_new_session=True)     # Ctrl-C reaches only this program
        self.recorder = subprocess.Popen(["arecord", "-D", self.mic, *self.FORMAT], stdout=subprocess.PIPE, **pipe)
        self.player = subprocess.Popen(["aplay", "-D", self.speaker, *self.FORMAT], stdin=subprocess.PIPE, **pipe)
        for work in (self._play, self._record, lambda: self._watch(self.recorder), lambda: self._watch(self.player)):
            threading.Thread(target=work, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.recorder.terminate()
        try:
            self.player.wait(2)                 # plays the fade-out
        except subprocess.TimeoutExpired:
            self.player.terminate()
        try:
            self.player.stdin.close()
        except BrokenPipeError:                 # the player ended first
            pass

    def _watch(self, process):
        for line in process.stderr:             # arecord and aplay write only when something is wrong
            if not self.stop.is_set():
                self.problem = line.decode().strip()

    def _play(self):
        pcm = lambda x: (x.T * self.gain * (2**31 - 1)).astype("<i4").tobytes()
        sync = np.tile(sync_signal(self.low), SYNC_REPEATS)
        fade = np.sin(np.linspace(0, np.pi / 2, PERIOD * 5)) ** 2       # 50 ms, so that no step is audible
        sync[:, : PERIOD * 5] *= fade
        sync[:, -PERIOD * 5:] *= fade[::-1]
        which = lambda i: self.order[min(i // (CUE_SECONDS * 20), len(self.order) - 1)]
        blocks, i = np.tile(self.waves, 5), 0   # blocks of 50 ms
        try:
            self.player.stdin.write(pcm(np.zeros((2, FS))) + pcm(sync))
            while not self.stop.is_set():
                block = blocks[which(i)]
                if i == 0 or which(i - 1) != which(i):
                    block = block * fade
                if which(i + 1) != which(i):
                    block = block * fade[::-1]
                self.player.stdin.write(pcm(block))
                i += 1
            self.player.stdin.write(pcm(blocks[which(i)] * fade[::-1]))
            self.player.stdin.close()
        except (BrokenPipeError, ValueError):   # the player has ended
            pass

    def _record(self):
        while not self.stop.is_set():
            data = self.recorder.stdout.read(PERIOD * 8)
            if len(data) < PERIOD * 8:
                break
            self.blocks.put(np.frombuffer(data, "<i4").reshape(-1, 2).astype(np.float32) / 2**31)
        self.blocks.put(None)

    def read(self):
        while True:
            try:
                block = self.blocks.get(timeout=0.2)
            except queue.Empty:
                block = False
            if self.problem or block is None:
                raise SystemExit(f"audio stopped: {self.problem or 'the recorder ended'}")
            if block is not False:
                if self.keep or len(self.samples) < self.START:
                    self.samples.append(block)
                return block

    def periods(self):
        while len(self.samples) < self.START:
            self.read()
        y = np.concatenate(self.samples)
        self.drop = synchronize(y, self.low)
        self.before = quiet_part(y)
        rest = y[self.drop:]
        need = max(self.drop - len(y), 0)
        while True:
            while len(rest) >= PERIOD:
                yield rest[:PERIOD]
                rest = rest[PERIOD:]
            block = self.read()
            rest = np.concatenate([rest, block[need:]])
            need = max(need - len(block), 0)


# ---------------------------------------------------------------- display

HEIGHT = 0.15                                   # m, assumed height of the hand above the keyboard for the polar plot
CENTER = np.concatenate([SPEAKERS, MICS]).mean(0)               # range 0 of the polar plot
SPAN = 3                                        # dB, levels further below the strongest echo are white


def path_lengths(position):
    """Path from each speaker via the hand to the microphones (mean of the two), (time, 2)."""
    back = np.mean([np.linalg.norm(position - q, axis=1) for q in MICS], 0)
    return np.stack([np.linalg.norm(position - q, axis=1) + back for q in SPEAKERS], 1)


def polar_cells(r, b):
    """Path cells (speaker, position) for ranges in m and bearings in rad, 0 towards the user and positive to the right."""
    r, b = np.ravel(r), np.ravel(b)
    paths = path_lengths(np.stack([CENTER[0] + r * np.sin(b), CENTER[1] + r * np.cos(b), np.full(r.shape, HEIGHT)], 1))
    return split((paths.T - PATHS[0]) / PATH_STEP)


def split(cells):
    """Whole path cells and the parts between them, for `between`."""
    i = np.clip(cells, 0, len(PATHS) - 2).astype(int)
    return i, np.clip(cells - i, 0, 1).astype(np.float32)


def between(level, cells):
    """Linear interpolation of the echo level (..., path) at the cells from `split`."""
    i, part = cells
    lower = level[..., i]
    return lower + part * (level[..., i + 1] - lower)


def polar_level(level, cells, speakers=(0, 1)):
    """Mean of the speakers at the positions of polar_cells, for the echo level in dB (speaker, path)."""
    i, part = cells
    return sum(between(level[s], (i[s], part[s])) for s in speakers) / len(speakers)


SHADES = 248                                    # color numbers from white to dark blue, then the other colors
GRID, ORANGE, CLEAR = SHADES, SHADES + 1, SHADES + 2
PALETTE = np.array([[np.interp(i * 3 / (SHADES - 1), range(4), c) for c in ((255, 134, 42, 13), (255, 182, 120, 54), (255, 239, 214, 107))]
                    for i in range(SHADES)] + [[205] * 3, [213, 94, 0], [0] * 3]).astype(np.uint8)


def shade(level, empty):
    """Color numbers for levels in dB relative to the strongest echo. Below -SPAN, the color number is `empty`."""
    number = np.maximum(level * ((SHADES - 1) / SPAN) + SHADES - 1, 0).astype(np.uint8)
    return np.where(number > 0, number, empty)


def shows_images():
    """Ask the terminal if it draws images (kitty graphics protocol, for example Ghostty). All terminals answer the second question."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    before, answer, end = termios.tcgetattr(sys.stdin), b"", time.monotonic() + 1
    try:
        tty.setcbreak(sys.stdin)
        sys.stdout.write("\x1b_Gi=1,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\\x1b[c")
        sys.stdout.flush()
        while not re.search(rb"\x1b\[\?[\d;]*c", answer) and select.select([sys.stdin], [], [], max(end - time.monotonic(), 0))[0]:
            answer += os.read(sys.stdin.fileno(), 1024)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSANOW, before)
    return b"_Gi=1;OK" in answer


def character_size():
    """Width and height of a character in pixels, or (0, 0) if the terminal does not tell."""
    try:
        lines, columns, width, height = struct.unpack("4H", fcntl.ioctl(sys.stdout, termios.TIOCGWINSZ, bytes(8)))
        return width // columns, height // lines
    except (OSError, ValueError, ZeroDivisionError):            # not a terminal
        return 0, 0


def png(image):
    """PNG file of an array of color numbers."""
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    lines = np.pad(image, ((0, 0), (1, 0)))     # each line starts with the filter type 0
    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", *image.shape[::-1], 8, 3, 0, 0, 0)) + part(b"PLTE", PALETTE.tobytes())
            + part(b"tRNS", bytes([255] * CLEAR + [0])) + part(b"IDAT", zlib.compress(lines.tobytes(), 1)) + part(b"IEND", b""))


class Display:
    """Echoes over path length (across) and time (down), one image for each speaker. Below them are the polar plot and,
    in a window that is wide enough, the trajectory of the hand.

    The images are arrays of color numbers. A terminal that draws images gets them as PNG files. For the others, a
    character shows two pixels, one above the other."""
    ROWS, FAN = 24, 13                          # largest height of the images and smallest height of the polar plot, in lines
    REACH, NEAREST, WIDEST = 0.4, 0.1, np.radians(60)           # m, m, rad: largest and smallest range, largest bearing
    FADE = 0.5                                  # dB in 50 ms, so an echo leaves the polar plot after at most 0.3 s
    MARGIN = 6                                  # characters for the ranges on the left of the polar plot
    LOW = 11                                    # smallest height of the polar plot with the trajectory beside it, in lines
    TRAIL, JOIN, WAIT = 200, 0.05, 3            # steps in the trajectory; largest distance in m and steps between two positions

    def __enter__(self):
        columns, lines = shutil.get_terminal_size()
        width, height = character_size()
        self.images = width > 0 and shows_images()
        aspect = height / width if width else 2
        coarse = max(round(height / 24), 1)     # the terminal enlarges the images on a screen with small pixels
        self.pixels = (width // coarse, height // coarse) if self.images else (1, 2)            # of a character
        self.rows = min(max(lines - self.FAN - 12, 6), self.ROWS)
        one, two = (min(lines - 12 - self.rows, int(space / (2 * np.sin(self.WIDEST) * aspect)), 24)
                    for space in (columns - self.MARGIN, (columns - self.MARGIN - 4) / 2))
        self.pair = two >= self.LOW             # the trajectory beside the polar plot
        self.fan = two if self.pair else one
        if self.fan < self.FAN and not self.pair:               # no polar plot in a small window
            self.fan, self.rows = 0, min(max(lines - 9, 6), self.ROWS)
        self.pending, self.drawn, self.event, self.when, self.count = [], {}, "", 0, 0
        self.terminal = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
        if self.terminal:                       # keys do not write into the images, also Page Up and Page Down of a swipe
            quiet = self.terminal.copy()
            quiet[3] &= ~termios.ECHO
            termios.tcsetattr(sys.stdin, termios.TCSANOW, quiet)
        labels = [(1, 1, "Left speaker"), (self.rows + 3, 1, "Half of the path length. New echoes appear at the bottom. Orange: track.")]
        labels += self._start_echoes(min((columns - 4) // 2, len(PATHS)))
        if self.fan:
            labels += self._start_polar(aspect)
        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J" + "".join(f"\x1b[{line};{column}H{text}" for line, column, text in labels))
        self.waiting = queue.Queue()
        self.painter = threading.Thread(target=self._paint, daemon=True)
        self.painter.start()
        return self

    def __exit__(self, *_):
        self.waiting.put(None)
        self.painter.join()
        sys.stdout.write("".join(f"\x1b_Ga=d,d=I,i={i},q=2\x1b\\" for i in (1, 2, 3)) * self.images + "\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        if self.terminal:
            termios.tcsetattr(sys.stdin, termios.TCSAFLUSH, self.terminal)              # drops the keys that nothing has read

    def _start_echoes(self, width):
        """Empty images, width in characters. Returns the labels as (line, column, text)."""
        w, h = self.pixels
        self.at = np.linspace(0, len(PATHS) - 1, width * w)     # path cell of each pixel
        self.cells = split(self.at)
        self.repeat = max(round(h / 10), 1)     # pixels for a line
        self.line = np.zeros(width * w, np.uint8)
        labels = [(1, width + 3, "Right speaker")]
        for d in range(20, 70, 10):
            x = int(np.abs(np.interp(self.at, np.arange(len(PATHS)), PATHS) - 2 * d / 100).argmin())
            self.line[x] = GRID
            labels += [(self.rows + 2, max(x // w - 1, 1) + side * (width + 2), f"{d} cm") for side in range(2)]
        gap = np.full(2 * w, CLEAR, np.uint8)
        self.echoes = np.tile(np.concatenate([self.line, gap, self.line]), (self.rows * h, 1))
        return labels

    def _add_echoes(self, level, fast):
        """Add lines at the bottom for the echo level in dB (step, speaker, path) and the track (step, quantity, speaker)."""
        if not self.images:                     # a line shows 50 ms instead of 10 ms
            level, fast = level.max(0, keepdims=True), fast[-1:]
        strongest = level.max(2, keepdims=True)
        seen = strongest > 10 * np.log10(ECHO)
        image = shade(np.where(seen, between(level, self.cells) - strongest, -SPAN), self.line)
        path = (fast[:, 0, :, None] - PATHS[0]) / PATH_STEP
        image[seen & (fast[:, 2, :, None] > 0.5) & (np.abs(self.at - path) < max(3 * self.at[1], 0.5))] = ORANGE
        image, width = np.repeat(image, self.repeat, 0), len(self.at)
        self.echoes[:-len(image)] = self.echoes[len(image):]
        self.echoes[-len(image):, :width], self.echoes[-len(image):, -width:] = image[:, 0], image[:, 1]

    def _start_polar(self, aspect):
        """Positions of the pixels, seen from above with the laptop at the top. Returns the labels as (line, column, text)."""
        w, h = self.pixels
        size = self.REACH / (self.fan * h)      # m, height of a pixel
        across = size * h / w / aspect          # m, width of a pixel
        width = int(2 * self.REACH * np.sin(self.WIDEST) / (across * w)) + 1                    # characters
        x, y = np.meshgrid((np.arange(width * w) - (width * w - 1) / 2) * across, (np.arange(self.fan * h) + 0.5) * size)
        r, b = np.hypot(x, y), np.arctan2(x, y)
        self.valid = (r >= self.NEAREST) & (r <= self.REACH) & (np.abs(b) <= self.WIDEST)
        self.x, self.y = x[self.valid].astype(np.float32), y[self.valid].astype(np.float32)
        self.places = polar_cells(r[self.valid], b[self.valid])
        self.empty = np.where((np.abs((r + 0.05) % 0.1 - 0.05) < size / 2) & (r > 0.05), GRID, 0).astype(np.uint8)
        for bearing in np.radians((-30, 0, 30) if self.images else (0,)):
            self.empty[np.abs(r * np.sin(b - bearing)) < across / 2 + 1e-9] = GRID
        self.empty[(r > self.REACH) | (np.abs(b) > self.WIDEST)] = CLEAR
        self.glow = np.full(len(self.x), -SPAN, np.float32)
        labels = [(self.rows + 11, 1, "From above, laptop at the top. Orange: strongest. Arc: one speaker.")]
        starts = [self.MARGIN + 1]              # columns of the plots
        if self.pair:
            starts.append(self.MARGIN + width + 3)
            labels = [(self.rows + 11, 1, "From above. Orange: strongest. Arc: one speaker."),
                      (self.rows + 11, starts[1], "Hand, last 2 s. Laptop at the top.")]
            each = max(round(0.003 / size), 1)  # pixels between two possible positions
            inside = np.zeros(x.shape, bool)
            inside[::each, ::each] = self.empty[::each, ::each] != CLEAR
            self.spots = np.stack([x[inside], y[inside]], 1)                    # possible positions of the hand and their path cells
            self.spot_cells = sum(polar_cells(r[inside], b[inside])).astype(np.float32)
            self.trail = collections.deque(np.full((self.TRAIL, 2), np.nan), self.TRAIL)
            self.pixel, self.beside = np.array([across, size]), starts[1]
        for ring in (0.1, 0.2, 0.3, 0.4):       # at the left edge
            line = int(ring * np.cos(self.WIDEST) / (size * h))
            edge = min((line + 1) * size * h * np.tan(self.WIDEST), self.REACH * np.sin(self.WIDEST))       # m, to the left end of the plot
            column = width / 2 - max(ring * np.sin(self.WIDEST) / (across * w), edge / (across * w) + 4 - self.MARGIN)
            labels.append((self.rows + 12 + line, max(int(column), 1), f"{100 * ring:.0f} cm"))
        for bearing in (-60, -30, 0, 30, 60):   # below the largest range
            text = f"{bearing}°"
            tick = width / 2 + self.REACH * np.sin(np.radians(bearing)) / (across * w)
            start = min(max(round(tick + (np.sign(bearing) - 1) * len(text) / 2), 0), width - len(text))
            near = max(start - width / 2, width / 2 - start - len(text), 0) * across * w        # m, from the axis to the text
            line = self.rows + 12 + int(np.ceil(np.sqrt(self.REACH**2 - near**2) / (size * h) - 1e-6))
            labels += [(line, column + start, text) for column in starts]
        return labels

    def _polar(self, level):
        """Polar plot after 50 ms, for the echo level in dB (speaker, path). Echoes fade, because a swipe is short.

        A bearing needs the echoes of both speakers. The echo of one speaker gives an arc of all positions with its path."""
        heard = np.flatnonzero(level.max(1) > 10 * np.log10(ECHO))
        if not len(heard) and self.glow.max() <= -SPAN:
            return self.empty
        self.glow = np.maximum(self.glow - self.FADE, -SPAN)
        mark = False
        if len(heard) == 1:                     # an echo from outside the plot gives no arc
            self.glow = np.maximum(self.glow, polar_level(level, self.places, heard) - level[heard].max())
        elif len(heard) == 2:
            now = polar_level(level, self.places)
            top = now.argmax()
            self.glow = np.maximum(self.glow, now - now[top])
            square = (self.x - self.x[top]) ** 2 + (self.y - self.y[top]) ** 2
            mark = (square < 0.024**2) & (square > 0.020**2) if self.images else square < 0.02**2
        image = self.empty.copy()
        image[self.valid] = np.where(mark, np.uint8(ORANGE), shade(self.glow, self.empty[self.valid]))
        return image

    def _follow(self, level, fast):
        """Add the position of the hand in each step to the trail: the place with the two measured path lengths, or NaN if there is none."""
        heard = (level.max(2) > 10 * np.log10(ECHO)) & (fast[:, 2] > 0.5)
        for both, path in zip(heard.all(1), fast[:, 0]):
            self.trail.append(np.full(2, np.nan))
            if both:
                miss = np.abs(self.spot_cells - np.float32((path[:, None] - PATHS[0]) / PATH_STEP)).max(0)
                if miss.min() < max(0.01, 2 * self.pixel[1]) / PATH_STEP:
                    self.trail[-1] = self.spots[miss.argmin()]

    def _trajectory(self):
        """Lines between the positions in the trail, darker for later ones. A position far from the one before is a wrong echo."""
        trail, image = np.array(self.trail), self.empty.copy()
        known = np.flatnonzero(~np.isnan(trail[:, 0]))
        a, b = known[:-1], known[1:]
        joined = (b - a <= self.WAIT) & (np.hypot(*(trail[b] - trail[a]).T) < self.JOIN)
        a, b = a[joined], b[joined]

        def dots(places, radius, color):
            reach = np.ceil(radius / self.pixel).astype(int)
            brush = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in reach)), 2).reshape(-1, 2)
            brush = brush[np.hypot(*(brush * self.pixel).T) <= radius]
            i, j = (np.round(places / self.pixel + [(image.shape[1] - 1) / 2, -0.5]).astype(int)[:, None] + brush).reshape(-1, 2).T
            seen = (i >= 0) & (i < image.shape[1]) & (j >= 0) & (j < image.shape[0])
            image[j[seen], i[seen]] = np.repeat(color, len(brush))[seen]

        part = np.linspace(0, 1, 13)[:, None]
        lines = (trail[a][:, None] + part * (trail[b] - trail[a])[:, None]).reshape(-1, 2)
        dots(lines, 0.003, np.repeat(np.interp(b, (0, self.TRAIL), (SHADES // 4, SHADES - 1)).astype(np.uint8), len(part)))
        if len(b) and b[-1] >= self.TRAIL - 10:                 # the hand was there in the last 0.1 s
            dots(trail[b[-1:]], 0.012, np.array([ORANGE], np.uint8))
        return image

    def _draw(self, number, image, line, column):
        """Text that shows an image with its upper left corner at a character. Nothing if the image did not change."""
        if number in self.drawn and (self.drawn[number] == image).all():
            return ""
        self.drawn[number] = image.copy()
        if self.images:
            data = base64.b64encode(png(image)).decode()
            parts = [data[i:i + 4096] for i in range(0, len(data), 4096)]
            size = f"c={image.shape[1] // self.pixels[0]},r={image.shape[0] // self.pixels[1]}"
            first = f"a=T,f=100,i={number},p=1,C=1,q=2,{size},"
            return f"\x1b[{line};{column}H" + "".join(
                f"\x1b_G{first if i == 0 else ''}m={int(i < len(parts) - 1)};{part}\x1b\\" for i, part in enumerate(parts))
        out, color = [], [";".join(map(str, c)) for c in PALETTE]
        for i, (top, bottom) in enumerate(zip(image[::2].tolist(), image[1::2].tolist())):
            out.append(f"\x1b[{line + i};{column}H")
            last = None
            for p, q in zip(top, bottom):
                if p == q == CLEAR:
                    out.append("\x1b[C")        # keep the labels
                    continue
                if (p, q) != last:
                    back = "49" if CLEAR in (p, q) else f"48;2;{color[q]}"
                    out.append(f"\x1b[38;2;{color[q if p == CLEAR else p]};{back}m")
                    last = p, q
                out.append("▄" if p == CLEAR else "▀")
        return "".join(out) + "\x1b[0m"

    def add(self, profile, fast, slow, event, slider, message=""):
        self.pending.append((profile, fast))
        self.count += 1
        if event:
            self.event, self.when = event, self.count
        if len(self.pending) < 5:               # draw after each 50 ms
            return
        text = "  ".join(f"{name} {fast[0][s] * 50:4.0f} cm {fast[1][s]:+5.1f} m/s" if fast[2][s] > 0.5 else f"{name}    -            "
                         for s, name in enumerate(("left", "right")))
        bar = "█" * int(slider * 30) + "░" * (30 - int(slider * 30))
        event = self.event if self.count - self.when < 150 and self.event else "-"
        self.waiting.put((self.pending, (f"track    {text}", f"slider   {bar} {slider:4.0%}", f"gesture  \x1b[1m{event}\x1b[0m", message, "Ctrl-C stops")))
        self.pending = []

    def _paint(self):
        """Draw in a thread, so that the receiver does not wait. When the drawing is late, it skips pictures."""
        while (item := self.waiting.get()) is not None:
            steps, text = item
            level = 10 * np.log10(np.array([p for p, _ in steps], np.float32) + 1e-9)
            fast = np.array([f for _, f in steps])
            self._add_echoes(level, fast)
            if self.pair:
                self._follow(level, fast)
            if not self.waiting.empty():
                continue
            out = ["\x1b[?2026h", self._draw(1, self.echoes, 2, 1)]             # the terminal shows all changes at the same time
            out += [f"\x1b[{self.rows + 5 + i};1H{line}\x1b[K" for i, line in enumerate(text)]
            if self.fan:
                out.append(self._draw(2, self._polar(level[-1]), self.rows + 12, self.MARGIN + 1))
            if self.pair:
                out.append(self._draw(3, self._trajectory(), self.rows + 12, self.beside))
            sys.stdout.write("".join(out) + "\x1b[?2026l")
            sys.stdout.flush()


# ---------------------------------------------------------------- pages

PAGE_KEYS = {"swipe left": 109, "swipe right": 104}             # Page Down and Page Up in linux/input-event-codes.h


class Keyboard:
    """A virtual keyboard with the keys of PAGE_KEYS, made by the kernel. The window in focus gets the keys."""

    def __init__(self):
        self.device = open("/dev/uinput", "wb", buffering=0)    # the keyboard disappears when the file is closed
        fcntl.ioctl(self.device, 0x40045564, 1)                 # UI_SET_EVBIT, EV_KEY
        for key in PAGE_KEYS.values():
            fcntl.ioctl(self.device, 0x40045565, key)           # UI_SET_KEYBIT
        fcntl.ioctl(self.device, 0x405C5503, struct.pack("4H80sI", 6, 0, 0, 0, b"handsonar", 0))        # UI_DEV_SETUP, BUS_VIRTUAL
        fcntl.ioctl(self.device, 0x5501)                        # UI_DEV_CREATE

    def press(self, key):
        for event in ((1, key, 1), (0, 0, 0), (1, key, 0), (0, 0, 0)):          # down, report, up, report
            self.device.write(struct.pack("llHHi", 0, 0, *event))


# ---------------------------------------------------------------- commands

def quiet_part(y):
    """The time before the probe: the microphones settle in the first half second, the probe starts at about 1 s."""
    return y[FS // 2 : FS * 9 // 10]


def periods_of(y, drop):
    y = y[drop:]
    return y[: len(y) // PERIOD * PERIOD].reshape(-1, PERIOD, 2).astype(np.float32)


def add_devices(parser):
    """Options for the sound devices."""
    parser.add_argument("--speaker", default=SPEAKER_DEVICE, metavar="DEVICE", help="ALSA device from aplay -l, default %(default)s")
    parser.add_argument("--mic", default=MIC_DEVICE, metavar="DEVICE", help="ALSA device from arecord -l, default %(default)s")


def live(args):
    probe = make_probe(args.probe)
    tracker, gestures = Tracker(probe, args.mix), Gestures(needed=False, golf=args.golf)
    keyboard, hint = None, ""
    try:
        keyboard = Keyboard()
    except OSError as error:
        hint = f"swipes do not flip pages: /dev/uinput, {error.strerror}"
    if not (gestures.examples or args.golf):
        hint = "no names yet: use record and learn, or --golf"
    hiss = np.random.default_rng(0).normal(size=(Noise.SIZE, 2))                # compile before the audio starts
    noise = Noise(probe.tones, hiss)
    noise.feed(hiss)
    first = tracker.matrices(noise.density())
    for count in (1, CATCH_UP):
        tracker.step(tracker.start(), np.zeros((count, PERIOD, 2), np.float32), first)
    if gestures.examples:
        compare(gestures.examples[0], gestures.examples)
    state, renewed, i = tracker.start(), queue.Queue(), 0
    with Audio(waveforms(probe)[None], low_edge(probe.tones), args.level, args.speaker, args.mic) as audio, Display() as display:
        periods = audio.periods()
        try:
            while True:
                count = CATCH_UP if audio.blocks.qsize() > CATCH_UP and i else 1
                y = np.stack([next(periods) for _ in range(count)])
                if i == 0:
                    noise = Noise(probe.tones, audio.before)
                    matrices = tracker.matrices(noise.density())
                state, out = tracker.step(state, y, matrices)
                noise.feed(y.reshape(-1, 2))
                late = audio.blocks.qsize()
                for fast, slow, profile in zip(*map(np.asarray, out)):
                    event = gestures.feed(fast, slow, profile.max())
                    if keyboard and event and event[1] in PAGE_KEYS:
                        keyboard.press(PAGE_KEYS[event[1]])
                    display.add(profile, fast, slow, event and event[1], gestures.slider, f"behind by {late * 10} ms" if late > 10 else hint)
                if i // RENEW != (i + count) // RENEW:      # in a thread, because it takes longer than one period
                    # Not a daemon: the program can hang at its end when Python stops a thread inside a calculation.
                    threading.Thread(target=lambda: renewed.put(tracker.matrices(noise.density()))).start()
                if not renewed.empty():
                    matrices = renewed.get()
                i += count
        except KeyboardInterrupt:
            pass


CUES = (*KINDS, "slow push and pull", "no gesture")
CUE_SECONDS = 4


def high_pass(y, low):
    """Remove all sound that is more than 1 kHz below the band of the probe: speech, if the band starts at 17 kHz."""
    Y = np.fft.rfft(y, axis=0)
    Y[: int((low - 1000) * len(y) / FS)] = 0
    return np.fft.irfft(Y, len(y), axis=0).astype(np.float32)


def record(args):
    os.makedirs(os.path.dirname(os.path.abspath(args.file)), exist_ok=True)
    probes = [make_probe(name) for name in args.probes]
    cues = [(p, label) for p in range(len(probes)) for label in CUES for _ in range(args.repeats)]
    cues = [cues[i] for i in np.random.default_rng().permutation(len(cues))]
    which = [p for p, _ in cues]
    times, low = [], min(low_edge(p.tones) for p in probes)
    if low < 16000:
        print(f"The probe is audible, and the file keeps all sound above {low // 1000 - 1} kHz, also a part of speech.")
    print(f"{len(cues)} cues, {CUE_SECONDS} s each, {len(cues) * CUE_SECONDS / 60:.1f} minutes. "
          "Do each gesture once when it is shown, then take the hand back.", flush=True)
    with Audio(np.stack([waveforms(p) for p in probes]), low, args.level, args.speaker, args.mic, which[:1] + which, keep=True) as audio:
        try:
            for i, _ in enumerate(audio.periods()):
                k, phase = divmod(i, CUE_SECONDS * 100)
                if k > len(cues):
                    break
                if phase == 0 and k >= 1:       # the first interval is quiet
                    times.append(i)
                    print(f"\r\x1b[K{k:3d} of {len(cues)}   \x1b[1m{cues[k - 1][1]}\x1b[0m", end="", flush=True)
                if phase == 300 and k >= 1:
                    print("\r\x1b[K", end="", flush=True)
        except KeyboardInterrupt:
            pass
    print()
    if len(probes) == 1:
        sent = probes[0]._asdict()
    else:                                       # waveform of each cue, and the fields of each waveform
        sent = {f"{name}_{field}": x for name, p in zip(args.probes, probes) for field, x in p._asdict().items()}
        sent.update(probes=args.probes, which=which[: len(times)])
    np.savez_compressed(args.file, y=high_pass(np.concatenate(audio.samples), low), drop=audio.drop, times=np.array(times),
                        labels=np.array([label for _, label in cues[: len(times)]]), level=args.level, **sent)
    print(f"saved {args.file} with {len(times)} cues")


def track(file):
    """Recording and tracker output of a file."""
    d = np.load(file)
    if "probes" in d:
        raise SystemExit(f"{file} has several waveforms; use tools/compare_probes.py")
    return d, Tracker(probe_of(d)).run(periods_of(d["y"], int(d["drop"])), quiet_part(d["y"]))


def learn(args):
    d, (fast, _, profile) = track(args.file)
    source, motions = os.path.basename(args.file), Motions()
    found = [m for f, p in zip(fast, profile) if (m := motions.feed(f, p.max()))]
    parts, labels, sources = [], [], []
    if os.path.exists(EXAMPLES):                # keep the examples of the other recordings
        old = np.load(EXAMPLES)
        for part, label, name in zip(np.split(old["motions"], np.cumsum(old["sizes"])[:-1]), old["labels"], old["sources"]):
            if name != source:
                parts.append(part), labels.append(label), sources.append(name)
    before = len(parts)
    for start, label in zip(d["times"], d["labels"]):
        inside = [m for first, m in found if start <= first < start + CUE_SECONDS * 100]
        if inside:                              # the longest motion of a cue is the gesture
            parts.append(max(inside, key=len)), labels.append(label), sources.append(source)
    os.makedirs(os.path.dirname(EXAMPLES), exist_ok=True)
    np.savez_compressed(EXAMPLES, motions=np.concatenate(parts), sizes=[len(p) for p in parts], labels=labels, sources=sources)
    print(f"{len(parts) - before} examples from {source}, {len(parts)} in total")


def replay(args):
    d, (fast, slow, profile) = track(args.file)
    gestures = Gestures(without=os.path.basename(args.file), needed=not args.golf, golf=args.golf)
    print("named by the small network in the program" if args.golf else f"compared with {len(gestures.examples)} examples from other recordings")
    if args.show:
        with Display() as display:
            for i in range(len(fast)):
                event = gestures.feed(fast[i], slow[i], profile[i].max())
                display.add(profile[i], fast[i], slow[i], event and event[1], gestures.slider)
                time.sleep(PERIOD / FS)
        return
    events = [e for f, s, p in zip(fast, slow, profile) if (e := gestures.feed(f, s, p.max()))]
    right = {True: 0, False: 0}
    for start, label in zip(d["times"], d["labels"]):
        got = [name for first, name in events if start <= first < start + CUE_SECONDS * 100]
        ok = got == ([label] if label in KINDS else [])
        right[label in KINDS] += ok
        print(f"{start / 100:7.2f} s  {label:20s} {', '.join(got) or '-':30s} {'' if ok else 'wrong'}")
    count = int(np.isin(d["labels"], KINDS).sum())
    print(f"{right[True]} of {count} gestures recognized, {right[False]} of {len(d['times']) - count} other cues without a false gesture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    c = commands.add_parser("live")
    c.add_argument("--probe", default="tones", choices=PROBES)
    c.add_argument("--mix", action="store_true", help="use the usual FMCW receiver (only with --probe fmcw)")
    c.set_defaults(run=live)
    c = commands.add_parser("record")
    c.add_argument("file")
    c.add_argument("--repeats", type=int, default=5)
    c.add_argument("--probes", nargs="+", default=["tones"], choices=PROBES, help="the waveform changes from cue to cue")
    c.set_defaults(run=record)
    c = commands.add_parser("learn")
    c.add_argument("file")
    c.set_defaults(run=learn)
    c = commands.add_parser("replay")
    c.add_argument("file")
    c.add_argument("--show", action="store_true")
    c.set_defaults(run=replay)
    for name in ("live", "replay"):
        commands.choices[name].add_argument("--golf", action="store_true", help="name gestures with a small network of 115 characters instead of your examples")
    for name in ("live", "record"):
        commands.choices[name].add_argument("--level", type=float, default=0, metavar="DB", help="0 or lower, change of the level of the sound in dB")
        add_devices(commands.choices[name])
    args = parser.parse_args()
    if getattr(args, "level", 0) > 0:
        parser.error("--level must be 0 or lower")
    if getattr(args, "mix", False) and args.probe != "fmcw":
        parser.error("--mix needs --probe fmcw")
    args.run(args)
