"""Real-time noise with a freely shaped spectrum.

Every hop the engine draws a fresh random spectrum (a complex Gaussian per FFT bin, scaled by the target
magnitude), turns it into a frame of samples with an inverse FFT, and overlap-adds the frames under a
sqrt-Hann window at 50% overlap. The squared windows sum to one, so the level stays constant, and a new
target spectrum crossfades in over a single hop (about 85 ms) without clicks.
"""

from __future__ import annotations

import numpy as np
import sounddevice as sd

from spectrum import a_weighting_db

RATE = 48000
N = 8192  # frame length: 5.9 Hz resolution, fine enough to shape the bottom octave
HOP = N // 2
TARGET_A_DBFS = -20.0  # A-weighted RMS at full volume, so every spectrum plays at a similar loudness
MAX_RMS_DBFS = -13.0  # but never above this plain RMS, which keeps peaks below full scale
HIGHPASS_HZ = 15.0  # stops a steep low end from piling up inaudible subsonic energy
SCOPE = 16384  # samples kept for the analyzer (2.9 Hz resolution)


class NoiseEngine:
    def __init__(self) -> None:
        self.freqs = np.fft.rfftfreq(N, 1 / RATE)
        self._window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N))
        r = (self.freqs / HIGHPASS_HZ) ** 4
        self._highpass = r / (1 + r)  # 2nd-order Butterworth, as a power response
        self._a_power = 10 ** (a_weighting_db(self.freqs) / 10)
        self._mag = np.zeros(len(self.freqs))
        self.stereo = True
        self._vol = self._vol_target = 0.0
        self._env = self._env_target = 0.0
        self._env_step = 1.0
        self._stopping = False
        self._rng = np.random.default_rng()
        self._tail = np.zeros((N - HOP, 2), np.float32)
        self._pending = np.zeros((0, 2), np.float32)
        self._scope = np.zeros(SCOPE, np.float32)
        self._scope_pos = 0
        self._stream: sd.OutputStream | None = None

    # Control, from the GUI thread
    def set_levels(self, level_db: np.ndarray) -> None:
        """Target spectrum: a level in dB for each bin of self.freqs."""
        power = 10 ** (np.asarray(level_db, dtype=float) / 10) * self._highpass
        power[0] = power[-1] = 0.0
        # Per-sample variance of the output: complex Gaussian bins through irfft (1/N) give 4*sum(P)/N^2.
        var = 4 * power.sum() / N**2
        var_a = 4 * (power * self._a_power).sum() / N**2
        if var <= 0:
            self._mag = np.zeros_like(power)
            return
        scale = min(10 ** (TARGET_A_DBFS / 10) / max(var_a, 1e-30), 10 ** (MAX_RMS_DBFS / 10) / var)
        self._mag = np.sqrt(power * scale)

    def set_volume(self, amplitude: float) -> None:
        self._vol_target = float(amplitude)

    @property
    def active(self) -> bool:
        """The stream is running (possibly fading out)."""
        return self._stream is not None and self._stream.active

    @property
    def playing(self) -> bool:
        return self.active and not self._stopping

    def start(self) -> None:
        self._stopping = False
        self._fade(1.0, 0.3)
        if not self.active:
            if self._stream is not None:
                self._stream.close()
            self._env = 0.0
            self._vol = self._vol_target
            self._stream = sd.OutputStream(
                samplerate=RATE, channels=2, dtype="float32", latency=0.12, callback=self._callback
            )
            self._stream.start()

    def stop(self, fade: float = 0.25) -> None:
        """Fade out, then close the stream by itself."""
        self._stopping = True
        self._fade(0.0, fade)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.abort()
            self._stream.close()
            self._stream = None

    def recent(self) -> np.ndarray:
        """The last SCOPE samples sent to the left channel, oldest first."""
        return np.roll(self._scope, -self._scope_pos)

    def _fade(self, target: float, seconds: float) -> None:
        self._env_step = 1.0 / (max(seconds, 1e-3) * RATE)
        self._env_target = target

    # Audio thread
    def _next_hop(self) -> np.ndarray:
        mag = self._mag
        shape = (2 if self.stereo else 1, len(mag))
        spec = (self._rng.standard_normal(shape) + 1j * self._rng.standard_normal(shape)) * mag
        frame = (np.fft.irfft(spec, n=N, axis=1) * self._window).T.astype(np.float32)
        if frame.shape[1] == 1:
            frame = np.repeat(frame, 2, axis=1)
        out = self._tail + frame[:HOP]
        self._tail = frame[HOP:]
        return out

    def _callback(self, outdata, frames, _time, _status) -> None:
        while len(self._pending) < frames:
            self._pending = np.concatenate((self._pending, self._next_hop()))
        block = self._pending[:frames]
        self._pending = self._pending[frames:]
        k = np.arange(1, frames + 1)
        # Volume glides with a 40 ms time constant, so moving the slider never clicks.
        glide = np.exp(-1 / (0.04 * RATE)) ** k
        vol = self._vol_target + (self._vol - self._vol_target) * glide
        self._vol = float(vol[-1])
        # The envelope ramps linearly toward its target and is squared, so fades sound even.
        if self._env_target >= self._env:
            env = np.minimum(self._env + self._env_step * k, self._env_target)
        else:
            env = np.maximum(self._env - self._env_step * k, self._env_target)
        self._env = float(env[-1])
        out = np.clip(block * (vol * env * env)[:, None], -1.0, 1.0)
        outdata[:] = out
        self._record(out[:, 0])
        if self._stopping and self._env <= 0.0:
            raise sd.CallbackStop

    def _record(self, x: np.ndarray) -> None:
        n = len(x)
        if n >= SCOPE:
            self._scope[:] = x[-SCOPE:]
            self._scope_pos = 0
            return
        end = self._scope_pos + n
        if end <= SCOPE:
            self._scope[self._scope_pos : end] = x
        else:
            cut = SCOPE - self._scope_pos
            self._scope[self._scope_pos :] = x[:cut]
            self._scope[: n - cut] = x[cut:]
        self._scope_pos = end % SCOPE


_SCOPE_WINDOW = np.hanning(SCOPE)
_SCOPE_FREQS = np.fft.rfftfreq(SCOPE, 1 / RATE)


def analyze(samples: np.ndarray, centers: np.ndarray) -> np.ndarray | None:
    """Mean power in dB over a 1/6-octave band around each center frequency (at least 5 bins wide, so the
    bottom octaves are not single noisy bins), or None for silence."""
    if float(np.sqrt(np.mean(samples.astype(float) ** 2))) < 1e-6:
        return None
    power = np.abs(np.fft.rfft(samples * _SCOPE_WINDOW)) ** 2
    cum = np.concatenate(([0.0], np.cumsum(power)))
    half = np.maximum(centers * (2 ** (1 / 12) - 1), 2.5 * RATE / SCOPE)
    lo = np.searchsorted(_SCOPE_FREQS, centers - half)
    hi = np.maximum(np.searchsorted(_SCOPE_FREQS, centers + half), lo + 1)
    return 10 * np.log10((cum[hi] - cum[lo]) / (hi - lo) + 1e-20)
