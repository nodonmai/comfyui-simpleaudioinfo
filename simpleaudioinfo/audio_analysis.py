"""Minimal NumPy/SciPy audio analysis helpers for Simple Audio Info.

Extracted from ``nodes/audio/librosa_replacements.py`` in
ComfyUI_RyanOnTheInside (Copyright (c) 2024 RyanOnTheInside, MIT License;
see the pack's LICENSE and NOTICE.md). Only the functions needed by the
standalone AudioInfo node are kept, and their behavior matches the source
implementations:

* ``beat_track`` estimates tempo from an onset-strength envelope.
* ``feature_chroma_for_key_detection`` computes an energy-weighted,
  tuning-compensated, HPSS harmonic chroma profile via a CQT.

Dependencies: numpy and scipy only.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal.windows import hann as scipy_hann


# =============================================================================
# Helpers
# =============================================================================

def midi_to_hz(notes):
    """Convert MIDI note numbers to frequencies in Hz."""
    notes = np.asarray(notes, dtype=float)
    return 440.0 * (2.0 ** ((notes - 69.0) / 12.0))


def _get_window(win_length):
    """Periodic Hann window matching librosa's default."""
    return scipy_hann(win_length, sym=False)


def stft(y, n_fft=2048, hop_length=None, win_length=None, center=True):
    """Short-time Fourier transform matching librosa defaults."""
    if hop_length is None:
        hop_length = n_fft // 4
    if win_length is None:
        win_length = n_fft

    if np.ndim(y) > 1:
        return np.stack([
            stft(yi, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=center)
            for yi in y
        ])

    window = _get_window(win_length)

    if center:
        y = np.pad(y, n_fft // 2, mode="constant")

    if win_length < n_fft:
        pad_left = (n_fft - win_length) // 2
        pad_right = n_fft - win_length - pad_left
        window = np.pad(window, (pad_left, pad_right))

    n_frames = 1 + (len(y) - n_fft) // hop_length
    stft_matrix = np.empty((1 + n_fft // 2, n_frames), dtype=np.complex128)

    for i in range(n_frames):
        start = i * hop_length
        frame = y[start:start + n_fft] * window
        stft_matrix[:, i] = np.fft.rfft(frame, n=n_fft)

    return stft_matrix


# =============================================================================
# Mel filterbank
# =============================================================================

def _hz_to_mel(hz):
    """Convert Hz to mel using Slaney's Auditory Toolbox formula."""
    hz = np.asarray(hz, dtype=float)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        hz < min_log_hz,
        hz / f_sp,
        min_log_mel + np.log(np.maximum(hz, 1e-10) / min_log_hz) / logstep,
    )


def _mel_to_hz(mel):
    """Convert mel to Hz using Slaney's Auditory Toolbox formula."""
    mel = np.asarray(mel, dtype=float)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mel < min_log_mel,
        mel * f_sp,
        min_log_hz * np.exp(logstep * (mel - min_log_mel)),
    )


def _mel_filterbank(sr, n_fft, n_mels=128, fmin=0.0, fmax=None):
    """Mel filterbank matrix matching librosa's mel() with norm='slaney'."""
    if fmax is None:
        fmax = sr / 2.0

    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ramps = hz_points[:, np.newaxis] - fft_freqs[np.newaxis, :]
    fdiff = np.diff(hz_points)

    filterbank = np.zeros((n_mels, len(fft_freqs)))
    for i in range(n_mels):
        lower = -ramps[i] / (fdiff[i] + 1e-10)
        upper = ramps[i + 2] / (fdiff[i + 1] + 1e-10)
        filterbank[i] = np.maximum(0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_points[2:n_mels + 2] - hz_points[:n_mels])
    filterbank *= enorm[:, np.newaxis]
    return filterbank


def _mel_spectrogram(y, sr, n_fft=2048, hop_length=512, n_mels=128):
    """Compute a power mel spectrogram."""
    S = np.abs(stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    mel_basis = _mel_filterbank(sr, n_fft, n_mels=n_mels)
    return mel_basis @ S


# =============================================================================
# Beat / tempo estimation
# =============================================================================

def onset_strength(y, sr, hop_length=512, n_fft=2048, n_mels=128, lag=1, center=True):
    """Compute an onset-strength envelope. Returns a 1D array."""
    mel_S = _mel_spectrogram(y, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    S_db = 10.0 * np.log10(np.maximum(mel_S, 1e-10))
    S_db = S_db - np.max(S_db)
    S_db = np.maximum(S_db, -80.0)

    onset_env = S_db[:, lag:] - S_db[:, :-lag]
    onset_env = np.maximum(0.0, onset_env)
    onset_env = np.mean(onset_env, axis=0)

    pad_width = lag
    if center:
        pad_width += n_fft // (2 * hop_length)
    onset_env = np.pad(onset_env, (pad_width, 0), mode="constant")
    onset_env = onset_env[:S_db.shape[1]]
    return onset_env


def beat_track(y, sr, hop_length=512, start_bpm=120.0):
    """Estimate tempo and beat positions.

    Returns (tempo, beat_frames) with tempo as a 0-d NumPy array and beats as
    an integer array, matching the source helper's convention.
    """
    onset_env = onset_strength(y, sr, hop_length=hop_length)

    if len(onset_env) < 4:
        return np.array(start_bpm), np.array([], dtype=int)

    bpm_min, bpm_max = 30.0, 300.0
    sr_onset = sr / hop_length

    lag_min = max(1, int(np.round(60.0 * sr_onset / bpm_max)))
    lag_max = min(len(onset_env) - 1, int(np.round(60.0 * sr_onset / bpm_min)))

    if lag_max <= lag_min:
        return np.array(start_bpm), np.array([], dtype=int)

    onset_centered = onset_env - np.mean(onset_env)
    corr = np.correlate(onset_centered, onset_centered, mode="full")
    corr = corr[len(onset_centered) - 1:]

    start_lag = 60.0 * sr_onset / start_bpm
    lags = np.arange(len(corr), dtype=float)
    bpm_prior = np.exp(-0.5 * ((lags - start_lag) / (start_lag * 0.5)) ** 2)
    weighted_corr = corr * bpm_prior

    search_range = weighted_corr[lag_min:lag_max + 1]
    best_lag = lag_min + np.argmax(search_range)
    tempo = 60.0 * sr_onset / best_lag

    beat_period = best_lag
    beats = []

    threshold = np.mean(onset_env) + 0.5 * np.std(onset_env)
    first_beat = 0
    for i in range(min(beat_period * 2, len(onset_env))):
        if onset_env[i] > threshold:
            first_beat = i
            break

    pos = first_beat
    search_window = max(1, beat_period // 4)
    while pos < len(onset_env):
        start = max(0, pos - search_window)
        end = min(len(onset_env), pos + search_window + 1)
        local_peak = start + np.argmax(onset_env[start:end])
        beats.append(local_peak)
        pos = local_peak + beat_period

    return np.array(tempo), np.array(beats, dtype=int)


# =============================================================================
# Pitch / key detection
# =============================================================================

def piptrack(y, sr, n_fft=2048, hop_length=None, fmin=150.0, fmax=4000.0, threshold=0.1):
    """Pitch tracking via parabolic interpolation on STFT magnitude peaks."""
    if hop_length is None:
        hop_length = n_fft // 4

    S = stft(y, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(S)
    n_bins, n_frames = mag.shape

    pitches = np.zeros_like(mag)
    magnitudes = np.zeros_like(mag)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    freq_resolution = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    mag_threshold = threshold * np.max(mag)

    for t in range(n_frames):
        for i in range(1, n_bins - 1):
            if freqs[i] < fmin or freqs[i] > fmax:
                continue
            if mag[i, t] < mag_threshold:
                continue
            if mag[i, t] > mag[i - 1, t] and mag[i, t] > mag[i + 1, t]:
                alpha = np.log(mag[i - 1, t] + 1e-10)
                beta = np.log(mag[i, t] + 1e-10)
                gamma = np.log(mag[i + 1, t] + 1e-10)
                denom = alpha - 2 * beta + gamma
                if abs(denom) > 1e-10:
                    p = 0.5 * (alpha - gamma) / denom
                else:
                    p = 0.0
                freq_interp = freqs[i] + p * freq_resolution
                if fmin <= freq_interp <= fmax:
                    pitches[i, t] = freq_interp
                    magnitudes[i, t] = mag[i, t]

    return pitches, magnitudes


def _softmask(X, X_ref, power=2.0):
    """Wiener-style soft mask: X^power / (X^power + X_ref^power)."""
    X_p = np.abs(X) ** power
    X_ref_p = np.abs(X_ref) ** power
    denom = X_p + X_ref_p
    return np.where(denom > 0, X_p / denom, 0.5)


def hpss(S, kernel_size=31):
    """Harmonic-Percussive Source Separation via median filtering."""
    k = kernel_size
    H_med = median_filter(S, size=(1, k))
    P_med = median_filter(S, size=(k, 1))
    mask_H = _softmask(H_med, P_med)
    mask_P = _softmask(P_med, H_med)
    return S * mask_H, S * mask_P


def estimate_tuning(y, sr, n_fft=2048, fmin=150.0, fmax=4000.0):
    """Estimate tuning offset in fractions of a semitone, in [-0.5, 0.5)."""
    pitches, mags = piptrack(y, sr, n_fft=n_fft, fmin=fmin, fmax=fmax)
    mask = pitches > 0
    if not np.any(mask):
        return 0.0
    p = pitches[mask]
    residuals = (12.0 * np.log2(p / 440.0)) % 1.0
    residuals = np.where(residuals >= 0.5, residuals - 1.0, residuals)
    bins = np.linspace(-0.5, 0.5, 65)
    counts, edges = np.histogram(residuals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(centers[np.argmax(counts)])


def cqt(y, sr, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, tuning=0.0):
    """Constant-Q Transform via time-domain spectral kernels."""
    if fmin is None:
        fmin = midi_to_hz(24)
    fmin = fmin * 2.0 ** (tuning / bins_per_octave)

    Q = 1.0 / (2.0 ** (1.0 / bins_per_octave) - 1.0)

    freqs = fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)
    lengths = np.ceil(Q * sr / freqs).astype(int)
    max_len = int(lengths[0])

    kernel = np.zeros((n_bins, max_len), dtype=np.complex128)
    for k in range(n_bins):
        N_k = int(lengths[k])
        n = np.arange(N_k)
        window = scipy_hann(N_k, sym=False)
        start = (max_len - N_k) // 2
        kernel[k, start:start + N_k] = (
            window * np.exp(-2j * np.pi * freqs[k] * n / sr) / N_k
        )

    y_padded = np.pad(y, max_len // 2, mode="constant")
    n_frames = 1 + (len(y_padded) - max_len) // hop_length

    cqt_out = np.empty((n_bins, n_frames), dtype=np.complex128)
    chunk_size = 2048
    win_idx = np.arange(max_len)
    for c_start in range(0, n_frames, chunk_size):
        c_end = min(c_start + chunk_size, n_frames)
        offsets = np.arange(c_start, c_end) * hop_length
        frames = y_padded[offsets[:, None] + win_idx[None, :]]
        cqt_out[:, c_start:c_end] = kernel @ frames.T

    return cqt_out


def feature_chroma_for_key_detection(y, sr, n_fft=4096, hop_length=512):
    """Compute an energy-weighted 12-element chroma profile for key detection."""
    tuning = estimate_tuning(y, sr)

    fmin_c2 = midi_to_hz(36)
    C = cqt(y, sr, hop_length=hop_length, fmin=fmin_c2, n_bins=72,
            bins_per_octave=12, tuning=tuning)

    C_mag = np.abs(C)
    C_harm, _ = hpss(C_mag)
    C_harm_power = C_harm ** 2

    chroma = np.zeros((12, C_harm_power.shape[1]))
    for i in range(12):
        chroma[i] = np.sum(C_harm_power[i::12], axis=0)

    frame_energy = np.sum(C_harm_power, axis=0)
    total_energy = np.sum(frame_energy)
    if total_energy < 1e-10:
        return np.ones(12) / 12.0

    chroma_profile = chroma @ frame_energy / total_energy
    return chroma_profile
