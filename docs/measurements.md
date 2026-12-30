# Measurements

The log of the measurements behind the README, all made on 2026-12-29 with one laptop, one room and one person.
The recordings are not in the repository.

## Speakers, microphones and room (`sounding.npz`)

- The clock difference between speakers and microphones is 0.1 to 0.2 ppm.
- The SNR of a tone in 100 ms is 16 to 34 dB, with the speaker control at -23 dB.
- The level between 0.1 and 15 kHz does not change when the probe plays.

## First real recording (`hand1.npz`)

![Tracks of six cues](tracks-hand1.png)

*Echo level and track (orange) for six cues.*

- The echo of the hand is 26 to 45 dB above the noise.
- Another ultrasonic source produces drifting lines between 19.5 and 20.3 kHz, up to 30 dB above the noise. The lines exist before the probe starts. The source is unknown.
- With the first version, which assumed white noise, the lines looked like a moving hand and none of the 25 gestures was recognized.
- The slow push and pull was as fast as a push, so the slider did not work.

## Second real recording (`hand2.npz`)

![Tracks of all cues](tracks-hand2.png)

*Tracks of all 35 cues. The title of a panel is the name that the program gave with the examples of the first recording.*

The first two rows were computed before any change to the program, so the second recording was new to both methods.
The present matcher was chosen with both recordings, so its numbers may be too high for a new recording.

| Method | Examples | Test | Gestures recognized | Other cues without a false gesture |
|---|---|---|---|---|
| Rules for the closest point (removed) | none | `hand2` | 12 of 25 | 8 of 10 |
| First matcher, given the time of each cue | `hand1` | `hand2` | 19 of 25 | 6 of 10 |
| Present program | `hand1` | `hand2` | 20 of 25 | 8 of 10 |
| Present program | `hand2` | `hand1` | 20 of 25 | 9 of 10 |
| Present program | both, without the tested cue | both | 44 of 50 | 16 of 20 |

- Four of the five pulls in `hand2` get a wrong name when the examples come from `hand1` only. The pulls of the two recordings have different shapes.
- A slow push and pull is often named push, because the two motions have the same shape and nearly the same speed.
- The name appears 0.4 s after the hand has left.

## Third real recording (`hand3.npz`)

![Tracks of the gestures with three waveforms](tracks-hand3.png)

*Tracks of all gestures, one row for each gesture. The title of a panel is the name that the program gave.*

The waveform changed from cue to cue, so the three waveforms saw the same hand in the same session. The recording was not used to choose any setting.

| Waveform and receiver | Gestures, examples from `hand1` and `hand2` | Gestures, examples from `hand3` | Other cues without a false gesture | Echo above the noise |
|---|---|---|---|---|
| Tones, matched filters | 15 of 15 | 12 of 15 | 6 of 6 | 36.0 dB |
| Chirp, matched filters | 14 of 15 | 14 of 15 | 5 of 6 | 39.6 dB |
| FMCW, matched filters | 12 of 15 | 13 of 15 | 6 of 6 | 40.8 dB |
| FMCW, usual receiver | 10 of 15 | 8 of 15 | 6 of 6 | 37.6 dB |

The last two columns use the examples from `hand1` and `hand2`, which were all recorded with the tones. The third column compares each cue only with the other cues of `hand3`, which come from the three waveforms in equal parts.

- The recording does not show a difference between the three waveforms with the matched filters. The order depends on the source of the examples.
- The usual FMCW receiver has the fewest correct gestures with both sets of examples.
- With 15 of 15 correct gestures, the 95% confidence interval of the accuracy with the tones is 78% to 100%.

## Waveforms

The chirp and FMCW sweep between 17 and 23 kHz and repeat after 5 ms. The left speaker sweeps up and the right speaker sweeps down. The chirp is a pulse of 2.5 ms, and the frequency-modulated continuous wave (FMCW) has no pause. All waveforms have the same peak level.

| Waveform | Mean level [dBFS] | Crest factor [dB] | Highest sidelobe of the ambiguity function [dB] |
|---|---|---|---|
| Tones | -16.1 and -15.7 | 10.1 and 9.7 | -8.7 |
| Chirp | -13.5 | 7.5 | -1.9 |
| FMCW | -10.2 | 4.2 | -2.6 |
| Tones, 5 to 23 kHz | -15.2 and -16.2 | 9.2 and 10.2 | -13.1 |
| FMCW, 5 to 23 kHz | -10.1 | 4.1 | -11.0 |

Simulated echoes of the motions of `hand2.npz` (`tools/simulate_probes.py`):

| Waveform and receiver | Tracked within 10 cm at path speeds of 0.3 to 1 m/s | 1 to 2 m/s | above 2 m/s | Wrong tracks | Track on a still hand | Gestures |
|---|---|---|---|---|---|---|
| Tones, matched filters | 92% | 94% | 90% | 3% | 3% | 42 of 75 |
| Chirp, matched filters | 95% | 96% | 90% | 4% | 6% | 43 of 75 |
| FMCW, matched filters | 96% | 95% | 90% | 4% | 10% | 45 of 75 |
| FMCW, usual receiver | 87% | 91% | 85% | 9% | 76% | 45 of 75 |
| Tones, 5 to 23 kHz, matched filters | 91% | 95% | 92% | 3% | 3% | 31 of 75 |
| FMCW, 5 to 23 kHz, matched filters | 97% | 97% | 96% | 2% | 8% | 44 of 75 |

The room and the noise are computed, with levels similar to the measured ones. The response of the speakers below 17 kHz has not been measured.

The three waveforms between 17 and 23 kHz track the simulated hand equally well with the matched filters, and the numbers of recognized gestures do not differ by more than chance. The usual FMCW receiver often gives a track when the hand is still. The simulated hands give fewer correct gestures than the real hand (20 of 25 with the tones), so the last column is not a measure of the real accuracy.
