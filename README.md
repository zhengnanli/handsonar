# handsonar

**Active sonar for hand gestures, with the speakers and microphones that your laptop already has.**
It plays tones between 17 and 23 kHz, tracks the echo of your hand, and names the gesture: swipe left,
swipe right, push, pull or double tap. It needs no camera and no extra hardware.

![A hand moves above a laptop, and the program names a double tap, a push, a swipe left and a swipe right](docs/demo.gif)

*Four gestures of a real recording at normal speed. Right: the distances that the program tracked. The names appear when
the program gives them, and its examples come from a different recording. Left: a reconstruction, not a video. The
position of the hand is computed from the lengths of the two echo paths after each motion, with an assumed height of
15 cm and estimated positions of the speakers and microphones, and then smoothed. It is less accurate sideways than
in distance. The four gestures were selected because they follow each other and are all correct. In the whole
recording, 20 of 25 gestures are correct.*

## Why handsonar

- **Your laptop is the sonar.** Two speakers send, two microphones receive, and the CPU does the rest. A time step
  of 10 ms needs about 0.7 ms of computing.
- **15 of 15 gestures correct** in a recording that was not used for any setting, and no false gesture in 6 other
  cues. The recording has one person and one laptop, so the 95% confidence interval is 78% to 100%.
- **It learns your hand.** Record yourself for 2.3 minutes, and one command saves your gestures as the examples for `live`.
- **It adapts to other ultrasound.** The receiver measures the noise spectrum and adapts its filters each 2 s. In the first real
  recording, lines from an unknown source were up to 30 dB above the noise.
- **The physics agrees.** The sonar equation predicts the measured signal-to-noise ratio within 1 dB for echo paths
  between 0.3 and 1.0 m.
- **Three waveforms to compare.** Tones, chirps and FMCW use the same receiver, and one recording can
  switch between them from cue to cue.
- **No speech in the recordings.** `live` saves nothing, and `record` keeps only the band above 16 kHz, except with the [wide band](#wide-band). The program
  does not use the network.

## Quick start

You need Linux with ALSA, Python 3.11 or newer, and a laptop with two speakers and two microphones that work up to
23 kHz. handsonar is developed on a ThinkPad with Python 3.13 and JAX 0.9.1.

```sh
git clone https://github.com/zhengnanli/handsonar && cd handsonar
pip install numpy jax matplotlib
python handsonar.py live
```

The program tracks your hand immediately. To let it name gestures, record examples of your own as described in
[Setup from scratch](#setup-from-scratch). On a different laptop, first change the sound devices as described there.

The program opens the ALSA devices directly. Other programs cannot use the speakers or the microphones while it
runs, and the mute switch of PipeWire has no effect on it.

## Gestures

Start with the hand away from the laptop, come closer than about 30 cm, and take the hand away again. The name appears 0.4 s
after the hand has left.

| Gesture | Motion |
|---|---|
| Swipe left, swipe right | The hand passes in front of the screen |
| Push | The hand comes in fast, stays for a moment, and leaves more slowly |
| Pull | The hand comes in and leaves immediately |
| Double tap | Two short taps toward the screen |

**Swipes flip pages.** While `live` runs, a swipe to the left presses Page Down and a swipe to the right presses Page Up. The
window in focus gets the key, for example a PDF viewer, a browser or slides. The program makes a virtual keyboard with
`/dev/uinput`, which works with Wayland and with X11. If your user cannot write to this file, the display says so. The
following rule for udev gives access to the user at the screen after a restart:

```sh
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/60-uinput.rules
```

## Setup from scratch

The repository contains only code and pictures of results. All data that you record stays in `recordings/`, which git ignores.

1. **Name the sound devices.** List them with `aplay -l` and `arecord -l`, and write the names of the built-in speakers and
   microphones into `SPEAKER_DEVICE` and `MIC_DEVICE` at the top of `handsonar.py`. The options `--speaker` and `--mic` of `live`,
   `record` and `tools/sounding.py` choose other devices for one run. The prefix `plughw` instead of `hw` converts
   the sample format and the number of channels.

   ```sh
   python handsonar.py live --speaker plughw:Audio --mic plughw:Audio
   ```

   The speakers and the microphones need the same clock. A clock difference of 1 ppm changes the measured path length by 2 cm in one minute.
2. **Measure the positions.** Write the positions of the speakers and the microphones in meters into `SPEAKERS` and `MICS`, a few
   lines below. The values in the file are estimates for a ThinkPad.
3. **Check the hardware.** The command plays tones for 10 s and prints the gain, the signal-to-noise ratio and the clock
   difference. The file contains all sound in the room, also speech.

   ```sh
   python -m tools.sounding recordings/sounding.npz
   ```

4. **Track your hand.** `live` shows the tracks without any preparation. It does not name gestures yet, because the
   repository contains no recordings and no examples.

   ```sh
   python handsonar.py live
   ```

   The option `--golf` names gestures without examples. It uses a small network, whose weights are 115 characters in the
   program. The network was trained with the gestures of one person. In recordings of the same person that were not used for the
   training, 93 of 120 gestures are correct on average, and 99 of 120 with examples.

   ```sh
   python handsonar.py live --golf
   ```

5. **Teach it your gestures.** The program shows 35 cues in random order, which takes 2.3 minutes. `learn` then saves the
   tracks of your gestures in `recordings/examples.npz`, and `live` names new gestures with them.

   ```sh
   python handsonar.py record recordings/first.npz
   python handsonar.py learn recordings/first.npz
   python handsonar.py live
   ```

6. **Test it with a new recording.** `replay` prints how many gestures get the right name. A recording is never compared
   with its own examples. `learn` can add the second recording to the examples.

   ```sh
   python handsonar.py record recordings/second.npz
   python handsonar.py replay recordings/second.npz
   ```

## How it works

1. A synchronization signal of dense tones gives the delay between the speakers and the microphones.
2. Each speaker then plays its own 12 tones. The echo of a moving hand has a Doppler shift, and the direct sound and the echoes of the
   room do not.
3. For each speaker, a bank of matched filters covers all path lengths from 0.3 to 1.4 m and all path speeds up to 4 m/s. The filters are whitened
   against the measured noise, the static echoes and the slow echoes.
4. A Bayes filter on a grid of path length and path speed tracks the hand.
5. A motion ends when no hand is seen for 0.4 s. It gets the name of the most similar recorded examples, measured by dynamic time warping.

Below the equations, *Implementation* opens the lines of the program that compute them. An equation without it is a model or an
estimate that the program does not compute.

### Waveform

![Spectrogram of the tones](docs/spectrogram-tones.png)

*Spectrogram of the tones, as sent. Kaiser window of 40 ms.*

Speaker $s$ sends $K$ tones without interruption

$$x_s(t) = A \sum_{k=1}^{K} \cos\left(2\pi f_{s,k} t + \varphi_{s,k}\right)$$

<details>
<summary>Implementation: <code>waveforms</code> in <code>handsonar.py</code></summary>

`PEAK` sets the amplitude $A$.

```python
def waveforms(probe):
    """One period of each speaker's waveform, (speaker, sample)."""
    n = np.arange(PERIOD)
    x = np.stack([np.cos(2 * np.pi * np.outer(n, f) / FS + p) @ a for f, p, a in zip(*probe)])
    return PEAK * x / np.abs(x).max(1, keepdims=True)
```

</details>

The path from the speaker via the hand to the microphone has the length $L$ at the center $t_\mathrm{c}$ of the receiver's window, and it changes at the speed $v$. The echo is a delayed copy of the waveform. As a complex signal, the echo model is

$$h_s(t; L, v) = \sum_{k=1}^{K} A_{s,k} \exp\left(j 2\pi f_{s,k} \left[t - \frac{L + v (t - t_\mathrm{c})}{c}\right] + j \varphi_{s,k}\right)$$

where $t = 0$ is the start of a period of the waveform. The relative amplitudes $A_{s,k}$ are 1 for the tones.

<details>
<summary>Implementation: <code>Bank.__init__</code> in <code>handsonar.py</code></summary>

The function computes the Fourier coefficients of the echo model, not its samples. The speed changes the frequency of a tone to `received`, and the path length only changes its phase. `t0` is $t_\mathrm{c}$, and `lobe` is the transform of the window (see the covariance matrix).

```python
def echoes(s, paths, speeds):
    """Phases (path, tone) and spectra (speed, tone, bin). The echo is the sum of their products over the tones."""
    received = tones[s] * (1 - speeds[:, None] / C)
    shape = np.interp(np.abs(f_bins - received[:, :, None]), nu, lobe) * amps[s][:, None]
    delay = np.exp(1j * (phases[s] + 2 * np.pi * tones[s] * (t0 - paths[:, None] / C)))
    return delay, shape * np.exp(-2j * np.pi * f_bins * t0)
```

</details>

| Symbol | Meaning | Value |
|---|---|---|
| $f_{s,k}$ | Frequencies of the tones | Multiples of 100 Hz between 17 and 23 kHz, different for the two speakers |
| $\varphi_{s,k}$ | Phases of the tones | From the search |
| $A$ | Amplitude of a tone | -23.9 dB (left) and -23.5 dB (right) relative to full scale |
| $K$ | Tones for each speaker | 12 |
| $c$ | Speed of sound | 343 m/s |

A path of 1.4 m has a delay of 4.1 ms, and path speeds between -4 and 4 m/s have Doppler shifts over a range of 536 Hz.
The product is 2.2. A regular pulse train cannot measure both without ambiguity when this product is larger than 1. The tones
therefore have irregular spacing. The highest sidelobe of their wideband ambiguity function is -8.7 dB, and it is -1.3 dB
for a regular comb of tones 100 Hz apart.

**Optimization of the tones.** `tools/design_probe.py` minimizes the highest sidelobe with Adam from the library optax. The frequencies must be multiples of $\Delta f = 100$ Hz, because the waveform repeats after 10 ms. A gradient needs continuous frequencies, so the loss contains two terms for this grid:

$$J = \frac{1}{\gamma} \ln \sum_i e^{\gamma R_i} + \lambda \left[\frac{1}{2K} \sum_{k=1}^{2K} \sin^2\left(\frac{\pi f_k}{\Delta f}\right) + \sum_{k=1}^{2K-1} \max\left(1 - \frac{f_{k+1} - f_k}{\Delta f}, 0\right)^2\right]$$

where $R_i$ are the powers of all sidelobes relative to the main lobe, and $f_k$ are the tones of both speakers in ascending order. The first term is a smooth maximum, and its sharpness $\gamma$ grows from 20 to 500. The second term pulls the tones to the grid, and the third term keeps them at least $\Delta f$ apart. Their weight $\lambda$ grows from 0 to 0.2.

1. For 400 steps, Adam changes the frequencies and the phases.
2. The frequencies are rounded to the grid. For 200 steps, Adam changes only the phases.

The result depends on the random start. The program therefore optimizes many starts and prints the best tones.

![Optimization of the tones](docs/optimization-tones.png)

*Optimization of 12 tones for each speaker from 64 random starts. Top left: highest sidelobe of the best start (blue) and of the next 15 starts (gray). Top right: tones of the best start. Bottom: output of the matched filters of the left speaker for its own echo with a path speed of 1 m/s, before and after the optimization. The highest sidelobe of the best start falls from -4.9 dB to -9.3 dB.*

```sh
pip install optax
python -m tools.design_probe search 17000 12 64 0             # lowest tone in Hz, tones for each speaker, starts, seed
```

The program still uses the tones of an earlier search, which changed one tone at a time and reached -8.7 dB. All measurements on this page were made with them. The new tones have not been tested with a real hand.

<details>
<summary>Implementation: <code>response</code>, <code>sidelobes</code> and <code>optimize</code> in <code>tools/design_probe.py</code></summary>

`response` computes the output of the matched filters of both speakers for the echoes of both speakers. In `loss`, `power` contains the $R_i$, `sharp` is $\gamma$, and `away` and `close` are the two terms for the grid.

```python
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
```

</details>

### Matched filters

The receiver takes the last $N$ samples of a microphone, multiplies them by a Kaiser window $w[n]$, and computes the Fourier coefficients

$$y_b = \sum_{n=0}^{N-1} w[n] y[n] \exp\left(-j \frac{2\pi b n}{N}\right)$$

<details>
<summary>Implementation: <code>Bank.spectra</code> in <code>handsonar.py</code></summary>

`taper` is the window $w[n]$, and `bins` are the bins $b$.

```python
def spectra(self, frames):
    """Spectra of windows (count, sample, microphone) in the bins of the filters: (bin, count and microphone)."""
    Y = jnp.fft.rfft(frames * self.taper, axis=1)[:, self.bins].astype(jnp.complex64)
    return Y.transpose(1, 0, 2).reshape(len(self.bins), -1)
```

</details>

The vector $\mathbf{y}$ contains the coefficients of all bins $b$ that the echo of a moving hand can reach. The vector $\mathbf{h}_s(L, v)$ contains the same coefficients of the echo model. The received vector is the sum of an echo with an unknown complex amplitude $a$ and a disturbance $\mathbf{n}$:

$$\mathbf{y} = a \mathbf{h}_s(L, v) + \mathbf{n}$$

The disturbance has a complex Gaussian distribution with the covariance matrix $\mathbf{C} = E[\mathbf{n} \mathbf{n}^H]$. The amplitude with the largest likelihood is

$$\hat{a} = \frac{\mathbf{h}_s^H \mathbf{C}^{-1} \mathbf{y}}{\mathbf{h}_s^H \mathbf{C}^{-1} \mathbf{h}_s}$$

<details>
<summary>Implementation: the amplitude in <code>tools/sonar_equation.py</code></summary>

The tracker needs only $z_s$ below. The measurement of the sonar equation computes the amplitude: `filters[cell] @ spectrum(i)` is $\hat{a}$.

```python
filters, energy = (np.asarray(a) for a in bank.matrix(noise.density()))

filters = (np.einsum("spk,svkb->spvb", bank.delay.conj(), filters) / energy[..., None]).reshape(-1, len(bank.bins))

spectrum = lambda i: np.fft.rfft(y[(i + 1) * PERIOD - bank.window:(i + 1) * PERIOD] * taper, axis=0)[bank.bins]

level = np.mean(np.abs(filters[cell] @ spectrum(i)) ** 2)
```

</details>

The log-likelihood with this amplitude, minus the log-likelihood without an echo, is

$$z_s(L, v) = \frac{\left|\mathbf{h}_s^H \mathbf{C}^{-1} \mathbf{y}\right|^2}{\mathbf{h}_s^H \mathbf{C}^{-1} \mathbf{h}_s}$$

<details>
<summary>Implementation: <code>Bank._matrix</code> and <code>Bank.images</code> in <code>handsonar.py</code></summary>

`cover` is $\mathbf{C}$. The path length only changes the phases `delay` of the tones, so the filters run once for each tone and speed. The sums over the tones then give the outputs for all path lengths. `energy` is the denominator.

```python
tone = self.tone.reshape(-1, len(self.bins))
filters = cho_solve(cho_factor(cover, lower=True), tone.T).conj().T.reshape(self.tone.shape)            # tone* times the inverse
products = filters @ self.tone.transpose(0, 1, 3, 2)                    # speaker, speed, tone, tone
energy = jnp.einsum("spk,svkl,spl->spv", self.delay.conj(), products, self.delay).real

filters, energy = matrix
x = (filters.reshape(-1, len(self.bins)) @ self.spectra(frames)).reshape(*filters.shape[:3], -1)
z = jnp.einsum("spk,svkn->spvn", jnp.asarray(self.delay.conj(), jnp.complex64), x)
power = (z.real**2 + z.imag**2).reshape(*self.shape, len(frames), 2).mean(4) / energy[..., None]
return jnp.moveaxis(power, 3, 0)
```

</details>

Without an echo, $z_s$ has an exponential distribution with mean 1. The scale of the noise in $\mathbf{C}$ is relative, so the tracker estimates the mean from the median of $z_s$ over all path lengths and speeds. The program computes $z_s$ for 110 path lengths and 41 path speeds in each step of 10 ms. The mean over the two microphones goes to the tracker.

![Output of the matched filters in a swipe to the left](docs/output-swipe-left.png)

*Example of $z_s(L, v)$, 1.41 s after the start of the cue in the spectrogram below. The circles show the maxima. In the left panel, the covariance matrix contains white noise only, and the static echoes at the speed 0 are the maximum. In the other panels, the covariance matrix is complete, and the hand is the maximum. Its path from the left speaker is 45 cm long and becomes shorter at 2.0 m/s. Its path from the right speaker is 40 cm long and becomes shorter at 1.0 m/s.*

### Covariance matrix

The disturbance has three parts, the noise, the static echoes, and the slow echoes of the body and the arm:

$$\mathbf{C} = \mathbf{C}_\mathrm{noise} + \mathbf{C}_\mathrm{static} + \mathbf{C}_\mathrm{slow}$$

<details>
<summary>Implementation: <code>Bank._matrix</code> in <code>handsonar.py</code></summary>

The first term is $\mathbf{C}_\mathrm{noise}$, and `clutter` is the sum of the other two.

```python
cover = self.turn * ((self.lines.T * density) @ self.lines) + self.clutter
```

</details>

**The noise is measured.** The program computes spectra of $N_0$ samples of the microphone signals, with the frequencies $\nu_i$. The density $S(\nu_i)$ is the median of the spectra of the last 8 s, so a short gesture does not change it. Within 25 Hz of a tone, the density is interpolated from the neighboring bins, because the direct sound is stronger than the noise there. The program divides the density by its median over frequency and computes new filters each 2 s. A noise component at the frequency $\nu$ appears in bin $b$ with the weight $W(f_b - \nu)$, where

$$W(\nu) = \sum_{n=0}^{N-1} w[n] \exp\left(-j \frac{2\pi \nu n}{f_\mathrm{s}}\right)$$

is the transform of the window and $f_\mathrm{s}$ is the sampling rate.

<details>
<summary>Implementation: <code>Bank.__init__</code> in <code>handsonar.py</code></summary>

$W(\nu)$ is `lobe` times $\exp(-j 2\pi \nu t_0)$ with `t0` as $t_0$. The program interpolates `lobe` between frequencies 2 Hz apart.

```python
t0 = (self.window - 1) / 2 / FS

taper = np.kaiser(self.window, 5.0)

nu = np.arange(0, FS / 2 + 1, 2.0)                      # transform of the taper, which is real and even
lobe = (np.fft.rfft(taper, FS // 2) * np.exp(2j * np.pi * nu * t0)).real
```

</details>

Noise at different frequencies is uncorrelated, so the elements of the first matrix are

$$\left[\mathbf{C}_\mathrm{noise}\right]_{b b'} = \frac{1}{N_0} \sum_i S(\nu_i) W(f_b - \nu_i) W^{\ast}(f_{b'} - \nu_i)$$

<details>
<summary>Implementation: <code>Bank.__init__</code> and <code>Bank._matrix</code> in <code>handsonar.py</code></summary>

`density` is $S(\nu_i)$, and `lines` contains the weights $W$ without their phases, which are in `turn`. The sum uses the frequencies between 16 and 23.9 kHz.

```python
turn = np.exp(-2j * np.pi * f_bins * t0)

self.lines = np.interp(np.abs(f_bins - Noise.FREQ[Noise.used(tones)][:, None]), nu, lobe) * np.sqrt(FS / Noise.SIZE / FS)

self.turn = turn[:, None] * turn.conj()

cover = self.turn * ((self.lines.T * density) @ self.lines) + self.clutter
```

</details>

**The echoes are modeled.** Static echoes can come from all path lengths. The model has uncorrelated echoes with the same mean power for all $N_\mathrm{s}$ speakers and at $P$ path lengths $L_p$, which are uniformly spaced over one period of the waveform:

$$\mathbf{C}_\mathrm{static} = \frac{\beta_0}{P} \sum_{s=1}^{N_\mathrm{s}} \sum_{p=1}^{P} \mathbf{h}_s(L_p, 0) \mathbf{h}_s^H(L_p, 0)$$

The slow echoes also have $Q$ path speeds $v_q$, which are uniformly spaced between $-v_\mathrm{slow}$ and $v_\mathrm{slow}$:

$$\mathbf{C}_\mathrm{slow} = \frac{\beta_1}{P Q} \sum_{s=1}^{N_\mathrm{s}} \sum_{p=1}^{P} \sum_{q=1}^{Q} \mathbf{h}_s(L_p, v_q) \mathbf{h}_s^H(L_p, v_q)$$

<details>
<summary>Implementation of both equations: <code>Bank.__init__</code> in <code>handsonar.py</code></summary>

The inner loop runs once for the static echoes and once for the slow echoes. `everywhere` contains the path lengths $L_p$, and `power` scales the echoes.

```python
everywhere = np.arange(0, C * PERIOD / FS, 0.03 * 6000 / (23000 - low_edge(tones)))         # about half the path resolution
self.clutter = np.zeros_like(self.turn)
for s in range(2):
    for q, level in ((np.zeros(1), clutter_db), (np.linspace(-slow, slow, 7), slow_db)):
        r = np.einsum("pk,vkb->pvb", *echoes(s, everywhere, q)).reshape(-1, len(self.bins))
        power = np.mean(np.sum(np.abs(r) ** 2, 1)) / np.sum(taper**2)
        self.clutter += 10 ** (level / 10) / power * (r.T @ r.conj()) / len(r)
```

</details>

In both equations, the vectors $\mathbf{h}_s$ are scaled so that their mean energy is equal to the power of white noise with $S = 1$ in one bin. The levels $\beta_0$ and $\beta_1$ relative to the noise are chosen and not measured. The filters therefore have almost no output for path speeds near 0.

| Symbol | Meaning | Value |
|---|---|---|
| $f_\mathrm{s}$ | Sampling rate | 48 kHz |
| $N$ | Samples in a window | 1920 (40 ms) |
| $N_0$ | Samples in a spectrum of the noise | 9600 (200 ms, frequencies 5 Hz apart) |
| $N_\mathrm{s}$ | Speakers | 2 |
| $P$ | Path lengths in the model of the echoes | 115 (from 0 to 3.42 m, 3 cm apart) |
| $Q$ | Path speeds in the model of the slow echoes | 7 |
| $v_\mathrm{slow}$ | Largest path speed of the slow echoes | 0.12 m/s |
| $\beta_0$ | Level of the static echoes | 60 dB |
| $\beta_1$ | Level of the slow echoes | 30 dB |

![Spectrogram of a swipe to the left](docs/spectrogram-swipe-left.png)

*Spectrogram of the received signal in the same swipe to the left (`hand2.npz`, cue at 80 s), mean of the two microphones. The horizontal lines are the direct sound and the static echoes. The shift is positive while the hand comes closer and negative while it moves away. It changes its sign first for the right speaker, because the hand passes that speaker first.*

### Sonar plot

![Sonar plot of a swipe to the left](docs/sonar-swipe-left.png)

*Sonar plot of the same swipe to the left. The top row shows the echo level over time and half of the path length, with the track of the program (orange). Between 1.24 and 1.31 s, the right track follows a different echo. The bottom row shows the echo level over range and bearing at the times of the dashed lines, seen from above, with the laptop at the top and the user at the bottom. The circles show the maxima. The hand moves from a bearing of 30° on the right to 28° on the left at a range of 14 to 16 cm. Levels more than 3 dB below the strongest echo of the same time are white. In the top row, times without an echo of 20 dB above the noise are blank. The three times were selected in the swipe. At 1.33 s, the maximum is at 60°, the edge of the plot.*

The position with the range $r$ and the bearing $\theta$ has the path length $L_s(r, \theta)$ from speaker $s$. The level in the polar panels is the mean over the speakers

$$D(r, \theta) = \frac{1}{N_\mathrm{s}} \sum_{s=1}^{N_\mathrm{s}} 10 \log_{10} \max_v z_s\left(L_s(r, \theta), v\right)$$

where $z_s$ is the mean over the two microphones. The range starts at the center of the speakers and the microphones. The height of the hand is assumed to be 15 cm.

<details>
<summary>Implementation: <code>Tracker.filter</code>, <code>Display._paint</code> and the functions of the polar plot in <code>handsonar.py</code></summary>

The first line takes the maximum over the speeds, and the second line computes the level in dB. `path_lengths` is $L_s(r, \theta)$, and `polar_level` is the mean over the speakers.

```python
return (fast, slow, noise, age + 1), (*rows, images[0].max(2) * jnp.exp(-noise[0]))

level = 10 * np.log10(np.array([p for p, _ in steps], np.float32) + 1e-9)

def path_lengths(position):
    """Path from each speaker via the hand to the microphones (mean of the two), (time, 2)."""
    back = np.mean([np.linalg.norm(position - q, axis=1) for q in MICS], 0)
    return np.stack([np.linalg.norm(position - q, axis=1) + back for q in SPEAKERS], 1)


def polar_cells(r, b):
    """Path cells (speaker, position) for ranges in m and bearings in rad, 0 towards the user and positive to the right."""
    r, b = np.ravel(r), np.ravel(b)
    paths = path_lengths(np.stack([CENTER[0] + r * np.sin(b), CENTER[1] + r * np.cos(b), np.full(r.shape, HEIGHT)], 1))
    return split((paths.T - PATHS[0]) / PATH_STEP)

def between(level, cells):
    """Linear interpolation of the echo level (..., path) at the cells from `split`."""
    i, part = cells
    lower = level[..., i]
    return lower + part * (level[..., i + 1] - lower)


def polar_level(level, cells, speakers=(0, 1)):
    """Mean of the speakers at the positions of polar_cells, for the echo level in dB (speaker, path)."""
    i, part = cells
    return sum(between(level[s], (i[s], part[s])) for s in speakers) / len(speakers)
```

</details>

The bearing comes from the difference between the two path lengths. It is less accurate than the range. At a range of 15 cm, the difference changes by the resolution of 5.7 cm when the hand moves from 0° to 19°.

`live` and `replay --show` draw the polar plot below the images of the two speakers. All images show the levels within 3 dB of the strongest echo, and the track is orange. In the polar plot, the numbers on the left show the range, and the numbers below the outer arc show the bearing, which is positive to the right. The strongest echo is orange, and older echoes fade within 0.3 s. The strongest echo has a position only while both speakers have an echo of 20 dB above the noise. When only one speaker has such an echo, the plot shows an arc of all positions with its path length, without the orange circle. The part of an arc beyond a range of 40 cm is not drawn. The plot beside the polar plot shows the trajectory of the hand in the last 2 s, also from above. Older parts are lighter, and the orange dot is the hand. A position needs the echoes of both speakers, and its two path lengths must fit a place within 40 cm at the assumed height. The line connects two positions only if they are less than 5 cm and at most 30 ms apart, because larger jumps come from wrong echoes. The line is not smoothed. A still hand does not appear, because the filters remove the echoes of objects that do not move. In a terminal with the graphics protocol of kitty, for example Ghostty, the program draws images. In other terminals, it draws with colored characters. The window needs at least 31 lines and 70 columns for the polar plot, and 49 lines to show the images above it in full height. The trajectory needs about 110 columns.

```sh
python -m tools.sonar_plot recordings/first.npz 0 1.4 1.5     # number of the cue, then times after the cue in seconds
```

### Sonar equation

The signal-to-noise ratio (SNR) at the output of the matched filter is

$$\mathrm{SNR} = SL + TS - 40 \log_{10} r - NL - 10 \log_{10} B + 10 \log_{10} K$$

where $SL$ is the source level of one tone, $TS$ is the target strength of the hand, $r$ is half of the path length in metres, $NL$ is the noise density, and $B$ is the bandwidth of the window. The speakers and the microphones are not calibrated. The levels are therefore relative to digital full scale (dBFS), and $TS$ includes the gains of the speaker and the microphone.

<details>
<summary>Implementation: the terms in <code>tools/sonar_equation.py</code></summary>

`source` is $SL$, `density` is $NL$, and `loss` is the measured $TS - 40 \log_{10} r$. The SNR is `one + count`.

```python
source = db(np.mean(sent**2) / 2)

density = db(power[between].mean() * 2 / (FS * (w**2).sum()))

bandwidth = db(FS * (taper**2).sum() / taper.sum() ** 2)

count = db(tones.shape[1])

level = source + np.median(loss[q])
one = level - density - bandwidth
```

</details>

Measured in a real recording (`tools/sonar_equation.py`):

| Term | Value |
|---|---|
| $SL$ | -26.7 dBFS |
| $TS - 40 \log_{10} r$, median for paths of 0.5 to 0.6 m | -53.5 dB |
| Echo level | -80.2 dBFS |
| $NL$ | -115.7 dBFS/Hz |
| $10 \log_{10} B$, window of 40 ms | 15.3 dB |
| SNR of one tone | 20.2 dB |
| $10 \log_{10} K$ | 10.8 dB |
| SNR from the equation | 31.0 dB |
| SNR measured at the output of the matched filter | 31.6 dB |

- The equation agrees with the measured SNR within 1.0 dB for all paths between 0.3 and 1.0 m. The measured SNR falls from 37.0 to 20.0 dB over this range.
- The measured level of the echo relative to the sent tone is $-76.1 - 38.5 \log_{10} r$ dB, which is close to spherical spreading in both directions.
- The direct sound and the static echoes are 15 to 16 dB stronger than the echo of the hand at a path of 0.5 to 0.6 m. Only the Doppler shift separates the hand from them.
- With an assumed gain of -46.5 dB from digital full scale to the microphone at 1 m, the target strength of the hand is about -30 dB. A rigid sphere with a radius of 7 cm has the same target strength. The gain is not calibrated.

### Chirp and FMCW

![Spectrograms of the chirp and of FMCW](docs/spectrogram-chirps.png)

*Spectrograms of the chirp and of FMCW, as sent. The Kaiser window has an effective length of about 1.3 ms.*

Both waveforms sweep between $f_0$ and $f_1$ and repeat after $T_\mathrm{r} = 5$ ms. One period is

$$x(t) = A g(t) \cos\left(2\pi \left[f_0 t + \frac{\alpha t^2}{2}\right]\right), \quad \alpha = \frac{f_1 - f_0}{T}$$

where $T$ is the length of the sweep, $\alpha$ is the sweep rate and $g(t)$ is the envelope. The left speaker sweeps up from 17 to 23 kHz and the right speaker sweeps down. All waveforms have the same peak level.

<details>
<summary>Implementation: <code>sweeps</code> in <code>handsonar.py</code></summary>

`x` is the complex form of one period for $A = 1$. `start` and `end` are $f_0$ and $f_1$, and `length` is $T$.

```python
period, size = SWEEP / FS, 4800
t = np.arange(size) * period / size
fade = np.clip(np.minimum(t, length - t) / (edge * length), 0, 1) if edge else t < length

x = np.sin(np.pi / 2 * fade) ** 2 * np.exp(2j * np.pi * (start * t + (end - start) / length * t**2 / 2))
```

</details>

| Waveform | $T$ | $\alpha$ | $g(t)$ |
|---|---|---|---|
| Chirp | 2.5 ms, then a pause of 2.5 ms | 2.4 kHz/ms | 1, with raised-cosine edges of 0.25 ms |
| Frequency-modulated continuous wave (FMCW) | 5 ms, no pause | 1.2 kHz/ms | 1 |

**Matched filters.** A periodic waveform is a sum of tones at the multiples of $1/T_\mathrm{r} = 200$ Hz:

$$x(t) = \sum_k A_k \cos\left(2\pi f_k t + \varphi_k\right)$$

<details>
<summary>Implementation: <code>waveforms</code> in <code>handsonar.py</code></summary>

The function is the same as for the tones, and `a` contains the amplitudes $A_k$.

```python
x = np.stack([np.cos(2 * np.pi * np.outer(n, f) / FS + p) @ a for f, p, a in zip(*probe)])
```

</details>

The amplitudes and phases are the Fourier coefficients of one period:

$$A_k e^{j\varphi_k} = \frac{A}{T_\mathrm{r}} \int_0^{T_\mathrm{r}} g(t) \exp\left(j 2\pi \left[f_0 t + \frac{\alpha t^2}{2} - f_k t\right]\right) dt$$

<details>
<summary>Implementation: <code>sweeps</code> in <code>handsonar.py</code></summary>

A sum over 4800 samples of a period replaces the integral. The amplitudes are relative to the largest one.

```python
tones = np.arange(band[0], band[1] + 1, 1 / period)

lines.append(np.fft.fft(x)[np.round(tones * period).astype(int)] / size)

lines = np.array(lines)
return Probe(np.stack([tones, tones]), np.angle(lines), np.abs(lines) / np.abs(lines).max())
```

</details>

The program uses the 31 tones between 17 and 23 kHz. With the amplitudes $A_k$ in the echo model, the matched filters above also work for the chirp and for FMCW. They compress each sweep and add the eight sweeps of a window coherently.

**Resolution and ambiguity.** The resolution in path length is

$$\Delta L = \frac{c}{B}$$

where $B$ is the bandwidth. It is 5.7 cm for a bandwidth of 6 kHz.

An echo with the path speed $v$ changes its phase by $-2\pi f_\mathrm{c} v T_\mathrm{r} / c$ from one sweep to the next. Two path speeds give the same phase, apart from full turns, when they differ by

$$v_\mathrm{a} = \frac{c}{f_\mathrm{c} T_\mathrm{r}}$$

The difference is 3.4 m/s at the center frequency $f_\mathrm{c} = 20$ kHz. A hand at -3 m/s therefore also gives a high output near 0.4 m/s. The highest sidelobe is -1.9 dB for the chirp and -2.6 dB for FMCW, and -8.7 dB for the tones with irregular spacing.

![Output of the matched filters for three waveforms](docs/output-waveforms.png)

*Output for the left speaker during pushes with similar speeds. The circles show the maxima. The windows were selected because the tracker follows the hand clearly there. The chirp and FMCW have a second maximum at a path speed that is about 3.4 m/s higher. In the last panel, a wrong path speed of 4.0 m/s has the highest output.*

**Usual FMCW receiver.** The receiver first subtracts the previous sweep, which removes static echoes. For sweep $m$ of the window, the difference is

$$d_m(t) = y(m T_\mathrm{r} + t) - y((m - 1) T_\mathrm{r} + t)$$

<details>
<summary>Implementation: <code>MixingBank.__init__</code> in <code>handsonar.py</code></summary>

The program writes the receiver as linear filters `q`. It takes the difference of the filters instead of the samples, which gives the same output.

```python
q = q - np.roll(q, -SWEEP, 1)
```

</details>

Mixing with the sent sweep turns the delay $L/c$ into a constant beat frequency

$$f_\mathrm{b} = \frac{\alpha L}{c} + \frac{f_\mathrm{c} v}{c}$$

<details>
<summary>Implementation: <code>MixingBank.__init__</code> in <code>handsonar.py</code></summary>

The beat frequency is `slope * path / C + doppler`.

```python
doppler = np.mean(BAND) * speeds[:, None] / C

slope = (end - start) / (SWEEP / FS)

q = sent * np.exp(-2j * np.pi * ((slope * path / C + doppler) * t + doppler * sweep * SWEEP / FS))
```

</details>

An echo with $L = 0.5$ m and $v = 0$ has a beat frequency of 1.7 kHz. A Fourier transform within each sweep and a second one across the sweeps give the output

$$z(L, v) = \left|\sum_{m=1}^{M-1} e^{j 2\pi f_\mathrm{c} v m T_\mathrm{r} / c} \int_0^{T_\mathrm{r}} u(t) d_m(t) e^{-j 2\pi (f_0 t + \alpha t^2 / 2)} e^{j 2\pi f_\mathrm{b} t} dt\right|^2$$

where $M = 8$ is the number of sweeps in a window, and $u(t) = \sin^2(\pi t / T_\mathrm{r})$ reduces the sidelobes in path length. The program divides $z(L, v)$ by the energy of the filter. The receiver does not use the covariance matrix $\mathbf{C}$, so it does not reduce slow echoes or other ultrasound.

<details>
<summary>Implementation: <code>MixingBank</code> in <code>handsonar.py</code></summary>

`sent` contains the sent sweep and $u(t)$. Each filter is divided by the square root of its energy. The program computes the sum over the samples in the frequency domain.

```python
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

self.filters = jnp.asarray(np.fft.fft(np.concatenate(filters), axis=1)[:, self.bins].conj() / self.window, jnp.complex64)

z = matrix @ self.spectra(frames)
return (z.real**2 + z.imag**2).reshape(-1, len(frames), 2).mean(2).T.reshape(-1, *self.shape)
```

</details>

**Comparison.** In a recording that changes the waveform from cue to cue, each waveform has 15 gestures:

| Waveform and receiver | Correct, examples recorded with the tones | Correct, examples from all waveforms | Echo above the noise |
|---|---|---|---|
| Tones, matched filters | 15 | 12 | 36.0 dB |
| Chirp, matched filters | 14 | 14 | 39.6 dB |
| FMCW, matched filters | 12 | 13 | 40.8 dB |
| FMCW, usual receiver | 10 | 8 | 37.6 dB |

With the matched filters, the recording does not show a difference between the waveforms, because the order depends on the examples.
The usual FMCW receiver has the fewest correct gestures in both cases.

```sh
python handsonar.py live --probe chirp             # or fmcw; --probe fmcw --mix uses the usual receiver
python handsonar.py record recordings/compare.npz --probes tones chirp fmcw --repeats 3
python -m tools.compare_probes recordings/compare.npz
```

### Wide band

![Spectrogram of the wide tones](docs/spectrogram-wide.png)

*Spectrogram of the wide tones, as sent. Kaiser window of 40 ms.*

The probes `wide` (44 tones for each speaker) and `wide-fmcw` (a sweep) use the band from 5 to 23 kHz. **They are audible.** The bandwidth of 18 kHz has two effects:

- The resolution in path length is 1.9 cm instead of 5.7 cm.
- The ambiguity in path speed depends on the frequency. For sweeps that repeat after 5 ms, it is 13.7 m/s at 5 kHz and 3.0 m/s at 23 kHz, so the wrong peaks of the different frequencies do not add up.

The table shows the highest sidelobe of the ambiguity function, and the results with simulated echoes of recorded motions:

| Waveform, matched filters | Highest sidelobe | Tracked within 10 cm at 0.3 to 1 m/s | 1 to 2 m/s | Above 2 m/s | Gestures |
|---|---|---|---|---|---|
| Tones, 17 to 23 kHz | -8.7 dB | 92% | 94% | 90% | 42 of 75 |
| FMCW, 17 to 23 kHz | -2.6 dB | 96% | 95% | 90% | 45 of 75 |
| Tones, 5 to 23 kHz | -13.1 dB | 91% | 95% | 92% | 31 of 75 |
| FMCW, 5 to 23 kHz | -11.0 dB | 97% | 97% | 96% | 44 of 75 |

In the simulation, the wide sweep tracks fast motion best. The wide tones miss more gestures, because the echo of the hand is weaker in each cell of path length and is often below the threshold of 20 dB. The hand is larger than the resolution, and the room has more noise between 12 and 16 kHz. **The wide band has not been tested with a real hand.** The simulation uses a computed room with the same response at all frequencies.

```sh
python handsonar.py live --probe wide-fmcw --level -10
python handsonar.py record recordings/wide.npz --probes tones wide wide-fmcw --repeats 3
python -m tools.compare_probes recordings/wide.npz
```

`--level` reduces the level of the sound in dB. A recording with a wide probe keeps all sound above 4 kHz, which includes a part of speech.

All measurements, also the failures of the first versions, are in [docs/measurements.md](docs/measurements.md).

## Limits

- The accuracy is known for one person, one laptop and one room. Between two earlier recordings of the same person, 20 of 25
  gestures were correct. The pull caused most of the errors in one of them. More examples of your own gestures may help.
- `live` also shows a slider for slow motion toward the screen. It does not work reliably, because
  a slow push of a real hand is nearly as fast as a gesture.
- Young people and animals can hear a part of the band between 17 and 23 kHz.
- The levels are not calibrated, and the positions of the speakers and microphones are estimates.

## Files

| File | Purpose |
|---|---|
| `handsonar.py` | The program: `live`, `record`, `replay` and `learn` |
| `test_handsonar.py` | Tests the synchronization, the tracks, the names and the slider with simulated hands, without sound |
| `tools/sounding.py` | Measures the speakers, the microphones and the room |
| `tools/design_probe.py` | Searches for tones with low sidelobes |
| `tools/compare_probes.py` | Compares the waveforms on a real recording |
| `tools/simulate_probes.py` | Compares the waveforms on simulated echoes of recorded motions |
| `tools/sonar_equation.py` | Measures the terms of the sonar equation in a recording |
| `tools/spectrograms.py`, `tools/filter_output.py`, `tools/sonar_plot.py`, `tools/demo.py` | Draw the figures |
| `tools/simulate.py` | Simulated hand, room and noise |
| `docs/` | Pictures and the log of the measurements |
| `recordings/` | Your recordings and examples, not in the repository |

Run the scripts in `tools/` from the main folder, for example `python -m tools.sonar_equation recordings/first.npz`.
