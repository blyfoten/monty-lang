"""Biological Cochlear Audio Encoder & Controlled Formant Speech Synthesizer.

Stage A of the Level 1 -> Level 3 Auditory Monty hierarchy:
  1. **CochlearAudioEncoder:** Pure NumPy/SciPy model of the inner ear's basilar
     membrane + relative spectral geometry (log-Mel filterbank, cepstral shape,
     frequency-axis slope/curvature ``df``/``d2f``, and temporal flux ``dt``),
     emitting 48-D frame vectors and sparse k-WTA Cochlear SDRs for any 16 kHz
     PCM audio waveform or ``.wav`` file.
  2. **FormantSpeechSynthesizer:** Zero-dependency Klatt-inspired articulatory
     formant synthesizer mapping arbitrary English words/phrases into audible
     16 kHz PCM speech waveforms with explicit physical controls for:
       - ``speed`` (speaking rate: 0.7x slow, 1.0x normal, 1.35x fast)
       - ``pitch_hz`` (fundamental glottal frequency: male vs. female voice)
       - ``vocal_tract_scale`` (formant frequency scaling across speakers)
       - ``noise_snr_db`` (controlled acoustic noise for multisensory tests)
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.fftpack import dct
from scipy.signal import lfilter

from monty_lang.llm_bridge.projection import compute_kwta_sdr

SAMPLE_RATE = 16000


def _unit(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _hz_to_mel(hz: float | npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_filterbank(
    *,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_mels: int = 32,
    fmin: float = 80.0,
    fmax: float = 7600.0,
) -> npt.NDArray[np.float64]:
    """Triangular log-spaced cochlear Mel filterbank matrix of shape (n_mels, n_fft//2 + 1)."""
    mel_min = float(_hz_to_mel(fmin))
    mel_max = float(_hz_to_mel(min(fmax, sample_rate * 0.49)))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1)
        right = max(right, center + 1)
        for k in range(left, min(center, n_freqs)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(center, min(right, n_freqs)):
            fb[m - 1, k] = (right - k) / float(right - center)
    # Normalize each filter's area so higher wider bands don't dominate energy
    row_sums = np.maximum(fb.sum(axis=1, keepdims=True), 1e-8)
    return fb / row_sums


@dataclass
class CochlearStream:
    """Time-series output of the biological cochlear encoder for one audio clip."""

    sample_rate: int
    duration_sec: float
    frame_times_sec: npt.NDArray[np.float64]  # (T,)
    log_mel: npt.NDArray[np.float64]  # (T, n_mels)
    frame_vecs: npt.NDArray[np.float64]  # (T, 48) unit relative acoustic features
    frame_sdrs: npt.NDArray[np.float64]  # (T, sdr_size) sparse k-WTA binary SDRs
    spectral_flux: npt.NDArray[np.float64]  # (T,) normalized acoustic change per frame
    frame_energy: npt.NDArray[np.float64]  # (T,) normalized frame loudness


class CochlearAudioEncoder:
    """Pure-NumPy/SciPy cochlear encoder extracting relative spectral geometry & SDRs."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = 512,
        win_ms: float = 25.0,
        hop_ms: float = 10.0,
        n_mels: int = 32,
        sdr_size: int = 256,
        sdr_k: int = 16,
        seed: int = 101,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_len = round(sample_rate * win_ms / 1000.0)
        self.hop_len = round(sample_rate * hop_ms / 1000.0)
        self.n_mels = n_mels
        self.feature_dim = 48
        self.sdr_size = sdr_size
        self.sdr_k = sdr_k

        self._mel_fb = _build_mel_filterbank(
            sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels
        )
        self._window = np.hanning(self.win_len).astype(np.float64)
        rng = np.random.default_rng(seed)
        self._sdr_proj = rng.standard_normal((self.feature_dim, sdr_size)).astype(
            np.float64
        )

    def encode_waveform(
        self,
        waveform: npt.NDArray[np.float64],
        *,
        sample_rate: int = SAMPLE_RATE,
        trim_silence: bool = True,
    ) -> CochlearStream:
        """Encode raw mono audio samples into relative cochlear frame vectors + SDRs."""
        sig = np.asarray(waveform, dtype=np.float64).reshape(-1)
        if sample_rate != self.sample_rate and sig.size > 1:
            # Linear resample to encoder's native 16 kHz cochlear clock
            new_len = max(1, round(sig.size * self.sample_rate / float(sample_rate)))
            x_old = np.linspace(0.0, 1.0, sig.size)
            x_new = np.linspace(0.0, 1.0, new_len)
            sig = np.interp(x_new, x_old, sig)

        if sig.size < self.win_len:
            sig = np.pad(sig, (0, self.win_len - sig.size))

        # Remove DC offset & normalize peak amplitude
        sig = sig - float(np.mean(sig))
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-8:
            sig = sig / peak

        # Trim leading/trailing dead silence so speech onset aligns cleanly
        if trim_silence and sig.size > self.win_len * 2:
            env = np.convolve(np.abs(sig), np.ones(160) / 160.0, mode="same")
            active = np.where(env > 0.025)[0]
            if active.size >= self.win_len:
                start = max(0, int(active[0]) - 80)
                end = min(sig.size, int(active[-1]) + 80)
                if end - start >= self.win_len:
                    sig = sig[start:end]

        # Pre-emphasis (biological middle-ear high-frequency equalization)
        emph = np.empty_like(sig)
        emph[0] = sig[0]
        emph[1:] = sig[1:] - 0.97 * sig[:-1]

        # Frame slicing (10 ms hop = 100 Hz streaming clock)
        n_frames = max(1, 1 + (emph.size - self.win_len) // self.hop_len)
        frames = np.zeros((n_frames, self.win_len), dtype=np.float64)
        for t in range(n_frames):
            s = t * self.hop_len
            chunk = emph[s : s + self.win_len]
            frames[t, : chunk.size] = chunk
        frames *= self._window[None, :]

        # Power spectrum -> 32-band Log-Mel Cochleagram
        spec = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = (np.abs(spec) ** 2) / float(self.n_fft)
        mel_energy = np.maximum(power @ self._mel_fb.T, 1e-10)
        log_mel = np.log(mel_energy)

        # Frame loudness envelope (0..1)
        raw_e = np.mean(log_mel, axis=1)
        e_span = max(float(np.max(raw_e) - np.min(raw_e)), 1e-6)
        frame_energy = (raw_e - float(np.min(raw_e))) / e_span

        # Utterance-level Cepstral Mean Normalization (cancels mic EQ & steady pitch bias)
        norm_mel = log_mel - np.mean(log_mel, axis=0, keepdims=True)
        mel_std = np.maximum(np.std(norm_mel, axis=0, keepdims=True), 0.25)
        norm_mel = norm_mel / mel_std

        # Stream 1 (16-D): Relative Spectral Shape (DCT coefficients C1..C16, skipping C0 volume)
        cep = dct(norm_mel, type=2, axis=1, norm="ortho")[:, 1:17]

        # Stream 2 (16-D): Frequency-axis slope (df) & local spectral curvature (d2f)
        # Pitch-shift invariant local geometry across the basilar membrane!
        df = np.diff(norm_mel, axis=1)  # (T, 31)
        d2f = np.diff(df, axis=1)  # (T, 30)
        # Pool df into 8 bins + d2f into 8 bins = 16 dims
        df_8 = np.array_split(df, 8, axis=1)
        d2f_8 = np.array_split(d2f, 8, axis=1)
        freq_geom = np.hstack(
            [np.mean(b, axis=1, keepdims=True) for b in df_8]
            + [np.mean(b, axis=1, keepdims=True) for b in d2f_8]
        )

        # Stream 3 (16-D): Temporal acoustic derivative (dt over +/- 20 ms)
        padded = np.pad(cep, ((2, 2), (0, 0)), mode="edge")
        dt_cep = 0.5 * (padded[4:] - padded[:-4])  # (T, 16)

        # Assemble 48-D unit-normalized frame vectors + sparse k-WTA Cochlear SDRs
        raw_feat = np.hstack([1.25 * cep, 0.90 * freq_geom, 0.75 * dt_cep])
        norms = np.linalg.norm(raw_feat, axis=1, keepdims=True)
        frame_vecs = np.where(norms > 1e-8, raw_feat / np.maximum(norms, 1e-8), 0.0)

        frame_sdrs = np.zeros((n_frames, self.sdr_size), dtype=np.float64)
        for t in range(n_frames):
            frame_sdrs[t] = compute_kwta_sdr(
                frame_vecs[t],
                sdr_size=self.sdr_size,
                k_active=self.sdr_k,
                projection=self._sdr_proj,
            )

        # Spectral flux (acoustic change velocity between adjacent frames)
        flux = np.zeros(n_frames, dtype=np.float64)
        if n_frames > 1:
            diffs = np.linalg.norm(frame_vecs[1:] - frame_vecs[:-1], axis=1)
            f_max = max(float(np.max(diffs)), 1e-6)
            flux[1:] = diffs / f_max

        frame_times = (np.arange(n_frames) * self.hop_len) / float(self.sample_rate)
        return CochlearStream(
            sample_rate=self.sample_rate,
            duration_sec=float(sig.size) / float(self.sample_rate),
            frame_times_sec=frame_times,
            log_mel=log_mel,
            frame_vecs=frame_vecs,
            frame_sdrs=frame_sdrs,
            spectral_flux=flux,
            frame_energy=frame_energy,
        )

    def encode_wav_bytes(self, wav_bytes: bytes) -> CochlearStream:
        """Decode standard PCM .wav bytes (mono or stereo, 8/16-bit) and encode."""
        samples, sr = wav_bytes_to_float(wav_bytes)
        return self.encode_waveform(samples, sample_rate=sr)

    def encode_wav_file(self, path: str | Path) -> CochlearStream:
        return self.encode_wav_bytes(Path(path).read_bytes())


def float_to_wav_bytes(
    waveform: npt.NDArray[np.float64],
    *,
    sample_rate: int = SAMPLE_RATE,
) -> bytes:
    """Serialize normalized [-1, 1] mono float waveform to 16-bit PCM .wav bytes."""
    sig = np.asarray(waveform, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 1e-8:
        sig = 0.85 * (sig / peak)
    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def wav_bytes_to_float(wav_bytes: bytes) -> tuple[npt.NDArray[np.float64], int]:
    """Read standard 16-bit or 8-bit PCM .wav bytes into mono float64 samples in [-1, 1]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, sr


# ---------------------------------------------------------------------------
# Klatt-Inspired Articulatory Formant Speech Synthesizer (Zero External Deps)
# ---------------------------------------------------------------------------
# Each phoneme entry: (f1_hz, f2_hz, f3_hz, bw1, bw2, bw3, voiced_amp, noise_amp, base_ms)
_PHONEME_TABLE: dict[str, tuple[float, float, float, float, float, float, float, float, float]] = {
    # Vowels (distinct vocal-tract resonances F1/F2/F3)
    "a": (730, 1090, 2440, 80, 110, 140, 1.0, 0.02, 115),
    "e": (530, 1840, 2480, 70, 100, 140, 1.0, 0.02, 105),
    "i": (270, 2290, 3010, 60, 90, 130, 1.0, 0.02, 100),
    "o": (570, 840, 2410, 75, 100, 140, 1.0, 0.02, 115),
    "u": (300, 870, 2240, 65, 95, 130, 1.0, 0.02, 105),
    "y": (310, 2100, 2900, 65, 100, 130, 0.9, 0.03, 90),
    # Nasals & Liquids
    "m": (280, 1100, 2200, 90, 150, 200, 0.65, 0.02, 80),
    "n": (280, 1650, 2550, 90, 140, 190, 0.65, 0.02, 75),
    "l": (360, 1050, 2700, 80, 120, 170, 0.80, 0.02, 75),
    "r": (490, 1350, 1690, 85, 115, 140, 0.82, 0.03, 80),
    "w": (300, 610, 2200, 75, 100, 160, 0.78, 0.02, 75),
    # Voiced fricatives / stops
    "v": (320, 1250, 2500, 110, 180, 240, 0.55, 0.35, 75),
    "z": (320, 1800, 4400, 120, 220, 360, 0.50, 0.55, 80),
    "b": (240, 850, 2100, 110, 160, 220, 0.45, 0.25, 60),
    "d": (260, 1750, 2600, 110, 160, 220, 0.45, 0.30, 60),
    "g": (260, 2100, 2850, 110, 160, 220, 0.45, 0.28, 60),
    "j": (310, 2200, 3100, 120, 190, 260, 0.50, 0.40, 70),
    # Unvoiced fricatives & plosives
    "s": (400, 2400, 5200, 250, 420, 600, 0.0, 0.85, 90),
    "f": (450, 1500, 3600, 250, 420, 550, 0.0, 0.65, 85),
    "h": (600, 1500, 2600, 220, 340, 450, 0.0, 0.55, 70),
    "p": (300, 900, 2200, 160, 260, 350, 0.0, 0.45, 55),
    "t": (380, 2000, 3900, 180, 280, 420, 0.0, 0.55, 55),
    "k": (350, 2400, 3100, 180, 260, 380, 0.0, 0.50, 58),
    "c": (360, 2350, 3150, 180, 260, 380, 0.0, 0.50, 58),
    "q": (340, 2200, 3000, 180, 260, 380, 0.0, 0.48, 60),
    "x": (380, 2350, 4800, 220, 360, 520, 0.0, 0.72, 85),
    # Pause / word boundary
    " ": (0, 0, 0, 100, 100, 100, 0.0, 0.0, 65),
}


def _apply_resonator(
    excitation: npt.NDArray[np.float64],
    freq_hz: float,
    bw_hz: float,
    sr: int = SAMPLE_RATE,
) -> npt.NDArray[np.float64]:
    """2-pole Klatt vocal-tract formant resonator."""
    if freq_hz <= 20.0 or freq_hz >= sr * 0.48:
        return np.zeros_like(excitation)
    r = float(np.exp(-np.pi * bw_hz / sr))
    theta = 2.0 * np.pi * freq_hz / sr
    a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
    b = np.array([1.0 - 2.0 * r * np.cos(theta) + r * r], dtype=np.float64)
    return np.asarray(lfilter(b, a, excitation), dtype=np.float64)


def synthesize_spoken_text(
    text: str,
    *,
    speed: float = 1.0,
    pitch_hz: float = 135.0,
    vocal_tract_scale: float = 1.0,
    noise_snr_db: float | None = None,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 42,
) -> npt.NDArray[np.float64]:
    """Synthesize an audible 16 kHz formant speech waveform with speed/pitch/noise controls."""
    rng = np.random.default_rng(seed)
    clean = "".join(ch if (ch.isalpha() or ch == " ") else " " for ch in text.lower())
    clean = " ".join(clean.split())
    if not clean:
        clean = "a"

    speed_clamped = float(np.clip(speed, 0.45, 2.2))
    segments: list[npt.NDArray[np.float64]] = []
    phase = 0.0

    # Gentle natural pitch contour (slight rise then declarative fall)
    total_chars = max(len(clean), 1)

    for idx, ch in enumerate(clean):
        params = _PHONEME_TABLE.get(ch, _PHONEME_TABLE[" "])
        f1, f2, f3, bw1, bw2, bw3, v_amp, n_amp, base_ms = params
        dur_sec = (base_ms / 1000.0) / speed_clamped
        n_samp = max(64, round(dur_sec * sample_rate))

        if v_amp == 0.0 and n_amp == 0.0:
            segments.append(np.zeros(n_samp, dtype=np.float64))
            continue

        # Prosody pitch contour + tiny human micro-jitter
        frac = idx / float(total_chars)
        local_f0 = pitch_hz * (1.06 - 0.14 * frac)
        t_axis = np.arange(n_samp, dtype=np.float64) / float(sample_rate)

        # Voiced glottal pulse train (rich harmonics via sawtooth/Rosenberg-like impulse)
        inst_phase = phase + 2.0 * np.pi * local_f0 * t_axis
        phase = float(inst_phase[-1] % (2.0 * np.pi))
        glottal = np.zeros(n_samp, dtype=np.float64)
        if v_amp > 0.0:
            # Sum of harmonics up to 3.5 kHz for crisp vocal-tract excitation
            for h in range(1, 14):
                if h * local_f0 >= sample_rate * 0.45:
                    break
                glottal += (1.0 / float(h**0.85)) * np.sin(h * inst_phase)
            glottal = glottal / max(float(np.max(np.abs(glottal))), 1e-6)

        noise = rng.standard_normal(n_samp) * 0.65 if n_amp > 0.0 else np.zeros(n_samp)
        exc = v_amp * glottal + n_amp * noise

        # Parallel 3-formant vocal tract scaled by speaker's vocal_tract_scale!
        y = (
            1.00 * _apply_resonator(exc, f1 * vocal_tract_scale, bw1, sample_rate)
            + 0.72 * _apply_resonator(exc, f2 * vocal_tract_scale, bw2, sample_rate)
            + 0.42 * _apply_resonator(exc, f3 * vocal_tract_scale, bw3, sample_rate)
        )

        # Smooth coarticulation envelope (no clicks between phonemes)
        ramp = min(n_samp // 4, 96)
        env = np.ones(n_samp, dtype=np.float64)
        if ramp > 1:
            env[:ramp] = np.linspace(0.0, 1.0, ramp)
            env[-ramp:] = np.linspace(1.0, 0.0, ramp)
        segments.append(y * env)

    # Tiny lead/tail silence padding (40 ms)
    pad = np.zeros(int(0.04 * sample_rate), dtype=np.float64)
    wave_out = np.concatenate([pad, *segments, pad])
    peak = float(np.max(np.abs(wave_out)))
    if peak > 1e-8:
        wave_out = 0.85 * (wave_out / peak)

    # Optional controlled additive acoustic noise (SNR in dB)
    if noise_snr_db is not None:
        sig_power = float(np.mean(wave_out**2))
        snr_linear = 10.0 ** (noise_snr_db / 10.0)
        noise_std = float(np.sqrt(max(sig_power / max(snr_linear, 1e-8), 1e-10)))
        wave_out = wave_out + rng.normal(0.0, noise_std, size=wave_out.shape)
        peak2 = float(np.max(np.abs(wave_out)))
        if peak2 > 1e-8:
            wave_out = 0.85 * (wave_out / peak2)

    return wave_out
